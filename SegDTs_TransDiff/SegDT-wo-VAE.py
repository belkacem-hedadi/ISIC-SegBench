# Training SegDT (DiT-XS/2) with Rectified Flow + auxiliary Dice loss
# No VAE – masks are downsampled to 32x32 for diffusion and upsampled for evaluation.
# Added bootstrap inference for mean ± std metrics.
# Adapted for ISIC 2017 dataset.

import torch
import random
import os
import numpy as np
from SegDT.models.dit.base import DiT_XS_2
from DatasetLoader.isicloader import ISICDataset
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.utils as vutils
from medpy import metric
import torch.nn as nn

# Import Rectified Flow and utility
from diffusion.rectified_flow import create_rflow
from SegDT.schedulers.utils import mean_flat

# Import SegDT modules for conditioning network
from SegDT.models.modules import (
    Attention,
    get_2d_sincos_pos_embed,
)
from timm.models.vision_transformer import PatchEmbed as TimmPatchEmbed, Mlp

# ------------------------------------------------------------------------------
# Functions for additional metrics and bootstrap evaluation
# ------------------------------------------------------------------------------
def compute_metrics(pred_bin: np.ndarray, gt_bin: np.ndarray) -> dict:
    """
    Compute segmentation metrics: Dice, IoU, HD95, Accuracy, Precision, Recall, Specificity.
    """
    pred_bin = pred_bin.astype(bool)
    gt_bin = gt_bin.astype(bool)

    if not gt_bin.any():
        return None

    tp = np.logical_and(pred_bin, gt_bin).sum()
    fp = np.logical_and(pred_bin, ~gt_bin).sum()
    fn = np.logical_and(~pred_bin, gt_bin).sum()
    tn = np.logical_and(~pred_bin, ~gt_bin).sum()

    eps = 1e-8
    dice = 2 * tp / (2 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    acc = (tp + tn) / (tp + tn + fp + fn + eps)
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    spec = tn / (tn + fp + eps)

    # Calculate HD95 safely
    if not pred_bin.any():
        # GT has lesion, but model predicted nothing: apply maximum distance penalty
        hd95 = float(max(pred_bin.shape))
    else:
        try:
            from medpy.metric.binary import hd95 as medpy_hd95
            hd95 = float(medpy_hd95(pred_bin, gt_bin))
        except Exception:
            hd95 = float('nan')

    return {
        'dice': dice,
        'iou': iou,
        'hd95': hd95,
        'acc': acc,
        'prec': prec,
        'rec': rec,
        'spec': spec
    }

class BootstrapDataset(Dataset):
    """Wrapper to create a dataset from lists of images and masks."""
    def __init__(self, images, masks):
        self.images = images
        self.masks = masks

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx], self.masks[idx]

def evaluate_bootstrap(model, cond_net, rflow, dataloader, device, dtype, threshold=0.2):
    """
    Evaluate metrics on a bootstrap dataloader.
    Returns averaged metrics over all valid samples (those with foreground in GT).
    """
    model.eval()
    cond_net.eval()

    metric_accum = {k: [] for k in ['dice', 'iou', 'hd95', 'acc', 'prec', 'rec', 'spec']}

    with torch.no_grad():
        for data in dataloader:
            images = data[0].float().to(device)
            masks = data[1].float().to(device)

            # Ensure mask is single-channel
            if masks.shape[1] != 1:
                masks = masks.mean(dim=1, keepdim=True)

            # Start from random noise (shape: B, 1, 32, 32)
            z = torch.randn(images.shape[0], 1, 32, 32, device=device, dtype=dtype)
            y_cond = cond_net(images)
            model_kwargs = dict(y=y_cond)

            # Rectified Flow sampling
            samples_32 = rflow.p_sample_loop(
                model, z.shape, z, clip_denoised=False,
                model_kwargs=model_kwargs, device=device, progress=False
            )

            # Upsample to 256x256
            samples_256 = torch.nn.functional.interpolate(samples_32, size=(256, 256), mode='bilinear', align_corners=False)

            # Threshold
            pred_mask = (samples_256 < threshold).float()
            gt_mask = (masks < threshold).float()

            for b in range(pred_mask.shape[0]):
                p_np = pred_mask[b, 0].cpu().numpy()
                g_np = gt_mask[b, 0].cpu().numpy()
                metrics = compute_metrics(p_np, g_np)
                if metrics is not None:
                    for k in metric_accum.keys():
                        metric_accum[k].append(metrics[k])

    avg_metrics = {}
    for k, v in metric_accum.items():
        if v:
            avg_metrics[k] = np.nanmean(v)
        else:
            avg_metrics[k] = float('nan')
    return avg_metrics

# ------------------------------------------------------------------------------
# Dice Loss for binary segmentation
# ------------------------------------------------------------------------------
def dice_loss(pred, target, smooth=1e-6):
    """
    pred: (B, 1, H, W) probabilities after sigmoid (values in [0,1])
    target: (B, 1, H, W) binary mask (0 or 1)
    """
    pred = pred.contiguous().view(pred.shape[0], -1)
    target = target.contiguous().view(target.shape[0], -1)
    intersection = (pred * target).sum(dim=1)
    dice = (2. * intersection + smooth) / (pred.sum(dim=1) + target.sum(dim=1) + smooth)
    return 1 - dice.mean()


# ------------------------------------------------------------------------------
# Conditioning Network (unchanged)
# ------------------------------------------------------------------------------
class ConditioningNetwork(nn.Module):
    """
    Conditioning network built with SegDT modules.
    Transforms input image (3, 256, 256) into a feature map (256, 32, 32).
    Uses patch embedding + transformer encoder (self-attention) + reshape.
    """
    def __init__(self, embed_dim=256, depth=4, num_heads=8):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_embed = TimmPatchEmbed(
            img_size=256,
            patch_size=8,          # 256/8 = 32 patches per side
            in_chans=3,
            embed_dim=embed_dim,
            bias=True
        )
        num_patches = self.patch_embed.num_patches  # 1024
        # Fixed sin-cos positional embedding
        self.register_buffer('pos_embed', torch.zeros(1, num_patches, embed_dim))
        pos_embed_np = get_2d_sincos_pos_embed(embed_dim, int(num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed_np).float().unsqueeze(0))

        # Transformer encoder blocks using SegDT Attention
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                'norm1': nn.LayerNorm(embed_dim),
                'attn': Attention(dim=embed_dim, num_heads=num_heads, qkv_bias=True),
                'norm2': nn.LayerNorm(embed_dim),
                'mlp': Mlp(in_features=embed_dim, hidden_features=embed_dim*4, act_layer=nn.GELU, drop=0.)
            }) for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        # x: (B, 3, 256, 256)
        x = self.patch_embed(x)  # (B, 1024, embed_dim)
        x = x + self.pos_embed

        for blk in self.blocks:
            # Self-attention with pre-norm
            residual = x
            x = blk['norm1'](x)
            x = blk['attn'](x)  # SegDT Attention
            x = residual + x

            residual = x
            x = blk['norm2'](x)
            x = blk['mlp'](x)
            x = residual + x

        x = self.norm(x)  # (B, 1024, embed_dim)

        # Reshape to (B, embed_dim, 32, 32)
        B, N, C = x.shape
        H = W = int(N ** 0.5)
        x = x.permute(0, 2, 1).reshape(B, C, H, W)  # (B, embed_dim, 32, 32)
        return x


# ------------------------------------------------------------------------------
# Training step functions (with auxiliary Dice loss)
# ------------------------------------------------------------------------------
def forward_step(model, cond_net, rflow, images, masks, device, dtype,
                 num_timesteps, seg_loss_weight=0.1):
    """
    Forward pass with Rectified Flow + auxiliary Dice loss.
    - masks: (B, C, 256, 256) binary ground truth (may be 3-channel RGB)
    - images: (B, 3, 256, 256) RGB conditioning
    - seg_loss_weight: weight for Dice loss (0 = disable)
    """
    # Ensure masks are single-channel (B, 1, H, W)
    if masks.shape[1] != 1:
        masks = masks.mean(dim=1, keepdim=True)

    # Downsample mask to 32x32 (nearest neighbour to preserve binary values)
    masks_32 = torch.nn.functional.interpolate(masks, size=(32, 32), mode='nearest')
    x_start = masks_32  # (B, 1, 32, 32)  (clean latent)

    # Conditioning feature map
    y_cond = cond_net(images)  # (B, 256, 32, 32)

    # Sample timesteps (balanced half-half for antithetic sampling)
    batch_size = x_start.shape[0]
    if batch_size % 2 == 0:
        t = torch.randint(0, num_timesteps, (batch_size // 2,), device=device)
        t = torch.concat([t, num_timesteps - t - 1])
    else:
        t = torch.randint(0, num_timesteps, (batch_size,), device=device)

    # Generate noise
    noise = torch.randn_like(x_start)

    # Forward process: noisy sample
    x_t = rflow.q_sample(x_start, t, noise)

    # Model forward
    model_kwargs = dict(y=y_cond)
    model_output = model(x_t, t, **model_kwargs)

    # Split output if learn_sigma=True
    if model_output.shape[1] == x_start.shape[1] * 2:
        velocity_pred, _ = model_output.chunk(2, dim=1)
    else:
        velocity_pred = model_output

    # Rectified Flow MSE loss
    velocity_target = rflow.get_velocity_target(x_start, noise)
    mse_loss = mean_flat((velocity_pred - velocity_target).pow(2)).mean()

    # Auxiliary Dice loss (if weight > 0)
    if seg_loss_weight > 0:
        # Reconstruct x0 from predicted velocity: x0_pred = velocity_pred + noise  (since v = x0 - noise)
        x0_pred = velocity_pred + noise
        # Apply sigmoid to get probabilities in [0,1]
        x0_prob = torch.sigmoid(x0_pred)
        # Dice loss against ground truth x_start (binary)
        seg_loss = dice_loss(x0_prob, x_start)
        loss = mse_loss + seg_loss_weight * seg_loss
    else:
        loss = mse_loss
        seg_loss = torch.tensor(0.0, device=device)

    return loss, mse_loss, seg_loss if seg_loss_weight > 0 else None


def backward_step(loss, optimizer, lr_scheduler=None):
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if lr_scheduler is not None:
        lr_scheduler.step()
    return loss


@torch.no_grad()
def visualize(model, cond_net, rflow, dataloader, device, dtype, threshold=0.2, num_vis_samples=4):
    """
    Generate samples from validation set and return images, ground truth masks, and predictions.
    """
    model.eval()
    cond_net.eval()
    vis_batch = None
    for data in dataloader:
        image = data[0].float().to(device)
        mask = data[1].float().to(device)

        # Ensure mask is single-channel
        if mask.shape[1] != 1:
            mask = mask.mean(dim=1, keepdim=True)

        # Start from random noise (shape: B, 1, 32, 32)
        z = torch.randn(image.shape[0], 1, 32, 32, device=device, dtype=dtype)
        y_cond = cond_net(image)
        model_kwargs = dict(y=y_cond)

        # Rectified Flow sampling (Euler method) -> returns (B, 1, 32, 32)
        samples_32 = rflow.p_sample_loop(
            model, z.shape, z, clip_denoised=False,
            model_kwargs=model_kwargs, device=device, progress=False
        )

        # Upsample to 256x256 for evaluation
        samples_256 = torch.nn.functional.interpolate(samples_32, size=(256, 256), mode='bilinear', align_corners=False)

        # Convert to binary masks (threshold)
        pred_mask = (samples_256 < threshold).float()
        gt_mask = (mask < threshold).float()

        # Store first batch for visualization
        if vis_batch is None:
            vis_batch = {
                'image': image[:num_vis_samples].cpu(),
                'gt': gt_mask[:num_vis_samples].cpu(),
                'pred': pred_mask[:num_vis_samples].cpu()
            }
            break
    return vis_batch


@torch.no_grad()
def evaluate(model, cond_net, rflow, dataloader, device, dtype, threshold=0.2):
    """
    Evaluate Dice and IoU on a dataloader.
    """
    model.eval()
    cond_net.eval()
    dice = 0.0
    iou = 0.0
    count = 0
    for data in dataloader:
        image = data[0].float().to(device)
        mask = data[1].float().to(device)

        # Ensure mask is single-channel
        if mask.shape[1] != 1:
            mask = mask.mean(dim=1, keepdim=True)

        z = torch.randn(image.shape[0], 1, 32, 32, device=device, dtype=dtype)
        y_cond = cond_net(image)
        model_kwargs = dict(y=y_cond)

        samples_32 = rflow.p_sample_loop(
            model, z.shape, z, clip_denoised=False,
            model_kwargs=model_kwargs, device=device, progress=False
        )

        samples_256 = torch.nn.functional.interpolate(samples_32, size=(256, 256), mode='bilinear', align_corners=False)

        pred_mask = (samples_256 < threshold).float()
        gt_mask = (mask < threshold).float()

        for b in range(pred_mask.shape[0]):
            p_np = pred_mask[b, 0].cpu().numpy().astype(bool)
            g_np = gt_mask[b, 0].cpu().numpy().astype(bool)

            if g_np.any():
                dice += metric.binary.dc(p_np, g_np)
                iou += metric.binary.jc(p_np, g_np)
                count += 1

    avg_dice = dice / count if count > 0 else 0
    avg_iou = iou / count if count > 0 else 0
    return avg_dice, avg_iou


# ------------------------------------------------------------------------------
# Main training script
# ------------------------------------------------------------------------------
def main():
    # Setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32

    # Rectified Flow parameters
    num_timesteps = 1000          # training timesteps
    num_sampling_steps = 15       # inference steps (SegDT uses 15)

    # Auxiliary segmentation loss weight (0 = disable)
    seg_loss_weight = 0.1

    # Load DiT backbone (XS/2) with 1 input channel and learn_sigma=True
    model = DiT_XS_2(
        input_size=32,
        in_channels=1,
        learn_sigma=True,          # model outputs 2 channels; first used for velocity
    ).to(device)

    # Get hidden_size from the model's x_embedder (should be 192 for XS/2)
    hidden_size = model.x_embedder.proj.out_channels

    # Replace y_embedder to accept conditioning feature map (256, 32, 32)
    model.y_embedder = TimmPatchEmbed(
        img_size=32,
        patch_size=2,
        in_chans=256,
        embed_dim=hidden_size,
        bias=True
    ).to(device)
    # Initialize weights (similar to original)
    nn.init.xavier_uniform_(model.y_embedder.proj.weight.view([model.y_embedder.proj.weight.shape[0], -1]))
    if model.y_embedder.proj.bias is not None:
        nn.init.constant_(model.y_embedder.proj.bias, 0)

    # Conditioning network
    cond_net = ConditioningNetwork(embed_dim=256, depth=4, num_heads=8).to(device)

    # Corrected Rectified Flow
    rflow = create_rflow(
        num_timesteps=num_timesteps,
        num_sampling_steps=num_sampling_steps,
    )

    print(f"Model: DiT-XS/2 with in_channels=1, learn_sigma=True")
    print(f"Conditioning network: embed_dim=256, depth=4")
    print(f"Rectified Flow: {num_timesteps} training steps, {num_sampling_steps} sampling steps")
    print(f"Auxiliary Dice loss weight: {seg_loss_weight}")

    # Optimizer
    optimizer = optim.AdamW(list(model.parameters()) + list(cond_net.parameters()), lr=1e-4)
    lr_scheduler = None

    # --------------------------------------------------------------------------
    # DATASET – ISIC 2017
    # --------------------------------------------------------------------------
    data_root = "/mnt/c/Users/Utilisateur/Desktop/ISIC2017"
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])

    trainSet = ISICDataset(None, data_root, transform, mode='Training')
    valSet = ISICDataset(None, data_root, transform, mode='Validation')
    testSet = ISICDataset(None, data_root, transform, mode='Test')

    trainloader = DataLoader(trainSet, batch_size=8, num_workers=4, shuffle=True, pin_memory=True)
    valloader = DataLoader(valSet, batch_size=8, num_workers=4, shuffle=False, pin_memory=True)
    testloader = DataLoader(testSet, batch_size=8, num_workers=4, shuffle=False, pin_memory=True)

    # Create directories
    os.makedirs("visualizations_FullRes_ISIC2017", exist_ok=True)
    os.makedirs("weights_FullRes_ISIC2017", exist_ok=True)
    os.makedirs("test_visualizations_FullRes_ISIC2017", exist_ok=True)
    os.makedirs("bootstrap_results_FullRes_ISIC2017", exist_ok=True)

    best_dice = 0.0
    global_step = 0

    # Training loop
    for epoch_num in tqdm(range(100), ncols=70):
        model.train()
        cond_net.train()
        allloss = 0.0
        all_mse = 0.0
        all_seg = 0.0
        count = 0

        for datanum, data in enumerate(trainloader):
            images = data[0].float().to(device)
            masks = data[1].float().to(device)

            # Forward step with auxiliary loss
            loss, mse_loss, seg_loss = forward_step(
                model=model,
                cond_net=cond_net,
                rflow=rflow,
                images=images,
                masks=masks,
                device=device,
                dtype=dtype,
                num_timesteps=num_timesteps,
                seg_loss_weight=seg_loss_weight
            )

            # Backward step
            backward_step(loss, optimizer, lr_scheduler)

            allloss += loss.item()
            all_mse += mse_loss.item()
            if seg_loss is not None:
                all_seg += seg_loss.item()
            count += 1
            if count % 10 == 1:
                print(f"epoch:{epoch_num} batch:{datanum} loss:{loss.item():.6f} (mse:{mse_loss.item():.6f}, seg:{seg_loss.item() if seg_loss is not None else 0:.6f})")
            global_step += 1

        epoch_loss = allloss / count
        epoch_mse = all_mse / count
        epoch_seg = all_seg / count if seg_loss_weight > 0 else 0
        print(f"epoch:{epoch_num} loss:{epoch_loss:.6f} (mse:{epoch_mse:.6f}, seg:{epoch_seg:.6f})")

        # Validation every 10 epochs
        if epoch_num % 10 == 9:
            # Evaluate on validation set
            val_dice, val_iou = evaluate(
                model, cond_net, rflow, valloader, device, dtype, threshold=0.2
            )
            print(f"Validation Dice: {val_dice:.4f} IoU: {val_iou:.4f}")

            # Save best model
            if val_dice > best_dice:
                best_dice = val_dice
                torch.save(model.state_dict(), "weights_FullRes_ISIC2017/best_model_rf_fullres_segloss_isic2017.pth")
                torch.save(cond_net.state_dict(), "weights_FullRes_ISIC2017/best_cond_net_rf_fullres_segloss_isic2017.pth")
                print(f"New best model saved with Dice: {best_dice:.4f}")

            # Visualize – saved in new folder
            vis_batch = visualize(
                model, cond_net, rflow, valloader, device, dtype, threshold=0.2, num_vis_samples=4
            )
            if vis_batch is not None:
                grid_imgs = []
                for i in range(vis_batch['image'].shape[0]):
                    grid_imgs.append(vis_batch['image'][i])
                    grid_imgs.append((1 - vis_batch['gt'][i]).repeat(3, 1, 1))
                    grid_imgs.append((1 - vis_batch['pred'][i]).repeat(3, 1, 1))
                grid = vutils.make_grid(grid_imgs, nrow=3, padding=2)
                vutils.save_image(grid, f"visualizations_FullRes_ISIC2017/epoch_{epoch_num:03d}_rf_fullres_segloss_isic2017.png")

            # Log results
            with open("./result_XS_2_RF_fullres_segloss_ISIC2017.tsv", "a") as f:
                f.write(f"{epoch_num}\t{epoch_loss:.6f}\t{epoch_mse:.6f}\t{epoch_seg:.6f}\t{val_dice:.4f}\t{val_iou:.4f}\n")

            # Save checkpoint every 10 epochs
            torch.save(model.state_dict(), f"weights_FullRes_ISIC2017/model_epoch_{epoch_num}_rf_fullres_segloss_isic2017.pth")
            torch.save(cond_net.state_dict(), f"weights_FullRes_ISIC2017/cond_net_epoch_{epoch_num}_rf_fullres_segloss_isic2017.pth")

    # --------------------------------------------------------------------------
    # Bootstrap inference with 5 seeds (no retraining)
    # --------------------------------------------------------------------------
    print("\nTraining complete. Performing bootstrap inference on test set...")

    best_model_path = "weights_FullRes_ISIC2017/best_model_rf_fullres_segloss_isic2017.pth"
    best_cond_path = "weights_FullRes_ISIC2017/best_cond_net_rf_fullres_segloss_isic2017.pth"
    if not (os.path.exists(best_model_path) and os.path.exists(best_cond_path)):
        print("Best model not found. Skipping bootstrap evaluation.")
        return

    # Load best model
    model.load_state_dict(torch.load(best_model_path))
    cond_net.load_state_dict(torch.load(best_cond_path))

    # Load all test data into memory
    print("Loading test dataset into memory...")
    test_images = []
    test_masks = []
    for data in tqdm(testloader, desc="Loading test data"):
        # data is (image, mask, filename) because test mode returns 3 items
        images, masks = data[0], data[1]
        test_images.append(images)
        test_masks.append(masks)
    # Concatenate all batches
    test_images = torch.cat(test_images, dim=0)
    test_masks = torch.cat(test_masks, dim=0)
    print(f"Loaded {len(test_images)} test samples.")

    # Define bootstrap seeds
    bootstrap_seeds = [42, 123, 456, 789, 2024]
    bootstrap_results = []  # list of dicts, one per seed

    for seed in bootstrap_seeds:
        print(f"\n--- Bootstrap run with seed {seed} ---")
        # Set seeds for reproducibility
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        # Sample indices with replacement
        n = len(test_images)
        indices = np.random.choice(n, size=n, replace=True)

        # Create bootstrap dataset
        bootstrap_images = test_images[indices]
        bootstrap_masks = test_masks[indices]
        bootstrap_dataset = BootstrapDataset(bootstrap_images, bootstrap_masks)
        bootstrap_loader = DataLoader(
            bootstrap_dataset,
            batch_size=8,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )

        # Evaluate
        metrics = evaluate_bootstrap(
            model, cond_net, rflow, bootstrap_loader, device, dtype, threshold=0.2
        )
        print(f"  Dice: {metrics['dice']:.4f}, IoU: {metrics['iou']:.4f}, HD95: {metrics['hd95']:.4f}")
        bootstrap_results.append(metrics)

    # Aggregate mean and std across bootstrap runs
    print("\n--- Aggregated Bootstrap Results ---")
    metric_names = ['dice', 'iou', 'hd95', 'acc', 'prec', 'rec', 'spec']
    aggregated = {}
    for name in metric_names:
        values = [res[name] for res in bootstrap_results]
        mean_val = np.nanmean(values)
        std_val = np.nanstd(values, ddof=1)  # sample std
        aggregated[name] = (mean_val, std_val)
        print(f"{name}: mean = {mean_val:.4f} ± {std_val:.4f}")

    # Save to file
    with open("bootstrap_results_FullRes_ISIC2017/mean_std_metrics.txt", "w") as f:
        f.write("Metric\tMean\tStd\n")
        for name in metric_names:
            mean_val, std_val = aggregated[name]
            f.write(f"{name}\t{mean_val:.6f}\t{std_val:.6f}\n")
    print("Mean/std results saved to bootstrap_results_FullRes_ISIC2017/mean_std_metrics.txt")

    # Save individual run results
    with open("bootstrap_results_FullRes_ISIC2017/individual_runs.txt", "w") as f:
        f.write("Seed\t" + "\t".join(metric_names) + "\n")
        for seed, res in zip(bootstrap_seeds, bootstrap_results):
            f.write(f"{seed}\t" + "\t".join(f"{res[n]:.6f}" for n in metric_names) + "\n")
    print("Individual run results saved to bootstrap_results_FullRes_ISIC2017/individual_runs.txt")

    print("Done.")

if __name__ == '__main__':
    main()