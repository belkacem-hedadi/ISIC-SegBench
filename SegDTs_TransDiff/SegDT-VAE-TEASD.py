# Modified version using TinyAutoencoder and CORRECTED Rectified Flow
# This matches the SegDT paper description properly
# Adapted for ISIC 2017 dataset

import torch
import random
import os
import numpy as np
from diffusers.models import AutoencoderTiny
from SegDT.models.dit.base import DiT_XS_2
from DatasetLoader.isicloader import ISICDataset
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.utils as vutils
from medpy import metric
import torch.nn as nn

# Import CORRECTED Rectified Flow
from diffusion.rectified_flow import create_rflow

# Import SegDT modules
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

def evaluate_bootstrap(model, cond_net, vae, rflow, dataloader, device, dtype, threshold=0.2):
    """
    Evaluate metrics on a bootstrap dataloader.
    Returns averaged metrics over all valid samples (those with foreground in GT).
    """
    model.eval()
    cond_net.eval()

    metric_accum = {k: [] for k in ['dice', 'iou', 'hd95', 'acc', 'prec', 'rec', 'spec']}

    with torch.no_grad():
        for images, masks in dataloader:
            images = images.float().to(device)
            masks = masks.float().to(device)

            # Start from random noise
            z = torch.randn(images.shape[0], 4, 32, 32, device=device, dtype=dtype)
            y_cond = cond_net(images)
            model_kwargs = dict(y=y_cond)

            # Rectified Flow sampling
            samples = rflow.p_sample_loop(
                model, z.shape, z, clip_denoised=False,
                model_kwargs=model_kwargs, device=device, progress=False
            )

            # Decode
            samples = vae.decode(samples).sample

            # Convert to grayscale
            samples_gray = samples.mean(dim=1, keepdim=True)
            mask_gray = masks.mean(dim=1, keepdim=True)

            # Threshold
            pred_mask = (samples_gray < threshold).float()
            gt_mask = (mask_gray < threshold).float()

            for b in range(pred_mask.shape[0]):
                p_np = pred_mask[b, 0].cpu().numpy()
                g_np = gt_mask[b, 0].cpu().numpy()
                metrics = compute_metrics(p_np, g_np)
                if metrics is not None:
                    for k in metric_accum.keys():
                        metric_accum[k].append(metrics[k])

    # Average metrics
    avg_metrics = {}
    for k, v in metric_accum.items():
        if v:
            avg_metrics[k] = np.nanmean(v)  # ignore NaNs (if any)
        else:
            avg_metrics[k] = float('nan')
    return avg_metrics

# ------------------------------------------------------------------------------
# Conditioning Network (built with SegDT modules)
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
# Training step functions (adapted for Rectified Flow)
# ------------------------------------------------------------------------------
def forward_step(vae, model, cond_net, rflow, images, masks, device, dtype, num_timesteps):
    """
    Forward pass: encode masks to latents, encode images via cond_net, sample timesteps, compute loss.
    Returns loss tensor.
    """
    with torch.no_grad():
        # Encode mask to latent (z) using TinyAutoencoder
        z = vae.encode(masks).latents
    
    # Process conditioning image through cond_net
    y_cond = cond_net(images)  # (B, 256, 32, 32)

    # Sample timesteps uniformly
    batch_size = z.shape[0]
    if batch_size % 2 == 0:
        t = torch.randint(0, num_timesteps, (batch_size // 2,), device=device)
        t = torch.concat([t, num_timesteps - t - 1])
    else:
        t = torch.randint(0, num_timesteps, (batch_size,), device=device)

    model_kwargs = dict(y=y_cond)
    
    # Rectified Flow training losses (velocity prediction)
    loss_dict = rflow.training_losses(model, z, t, model_kwargs=model_kwargs, noise=None)
    loss = loss_dict["loss"].mean()
    return loss

def backward_step(loss, optimizer, lr_scheduler=None):
    """
    Backward pass: zero grad, backward, step optimizer, step lr scheduler.
    """
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if lr_scheduler is not None:
        lr_scheduler.step()
    return loss

@torch.no_grad()
def visualize(model, cond_net, vae, rflow, dataloader, device, dtype, threshold=0.2, num_vis_samples=4):
    """
    Generate samples from validation set and return images, ground truth masks, and predictions.
    """
    model.eval()
    cond_net.eval()
    vis_batch = None
    for data in dataloader:
        image = data[0].float().to(device)
        mask = data[1].float().to(device)

        # Start from random noise
        z = torch.randn(image.shape[0], 4, 32, 32, device=device, dtype=dtype)
        y_cond = cond_net(image)
        model_kwargs = dict(y=y_cond)

        # Rectified Flow sampling (Euler method)
        samples = rflow.p_sample_loop(
            model, z.shape, z, clip_denoised=False,
            model_kwargs=model_kwargs, device=device, progress=False
        )

        # Decode back to image space using TinyAutoencoder
        samples = vae.decode(samples).sample

        # Convert to grayscale for binary metrics
        samples_gray = samples.mean(dim=1, keepdim=True)
        mask_gray = mask.mean(dim=1, keepdim=True)

        # Threshold
        pred_mask = (samples_gray < threshold).float()
        gt_mask = (mask_gray < threshold).float()

        # Store first batch for visualization
        if vis_batch is None:
            vis_batch = {
                'image': image[:num_vis_samples].cpu(),
                'gt': gt_mask[:num_vis_samples].cpu(),
                'pred': pred_mask[:num_vis_samples].cpu()
            }
            break  # Only one batch
    return vis_batch

@torch.no_grad()
def evaluate(model, cond_net, vae, rflow, dataloader, device, dtype, threshold=0.2):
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

        z = torch.randn(image.shape[0], 4, 32, 32, device=device, dtype=dtype)
        y_cond = cond_net(image)
        model_kwargs = dict(y=y_cond)

        # Rectified Flow sampling (Euler method)
        samples = rflow.p_sample_loop(
            model, z.shape, z, clip_denoised=False,
            model_kwargs=model_kwargs, device=device, progress=False
        )

        # Decode using TinyAutoencoder
        samples = vae.decode(samples).sample

        samples_gray = samples.mean(dim=1, keepdim=True)
        mask_gray = mask.mean(dim=1, keepdim=True)

        pred_mask = (samples_gray < threshold).float()
        gt_mask = (mask_gray < threshold).float()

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
    
    # Rectified Flow parameters (matching SegDT paper)
    num_timesteps = 1000  # Training timesteps
    num_sampling_steps = 15  # Inference steps (SegDT uses 15, vs 35 for IDDPM)

    # Load DiT backbone (XS/2)
    model = DiT_XS_2(
        input_size=32,
        in_channels=4,
        learn_sigma=True,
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

    # TinyAutoencoder (as used in SegDT paper)
    vae = AutoencoderTiny.from_pretrained("madebyollin/taesd").to(device)
    vae.eval()  # VAE is frozen
    
    print(f"VAE loaded: {type(vae).__name__}")
    print(f"Rectified Flow: {num_timesteps} training steps, {num_sampling_steps} sampling steps")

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
    os.makedirs("visualizations_isic2017", exist_ok=True)
    os.makedirs("weights_isic2017", exist_ok=True)
    os.makedirs("test_visualizations_isic2017", exist_ok=True)

    best_dice = 0.0
    global_step = 0

    # Training loop
    for epoch_num in tqdm(range(100), ncols=70):
        model.train()
        cond_net.train()
        allloss = 0.0
        count = 0

        for datanum, data in enumerate(trainloader):
            images = data[0].float().to(device)
            masks = data[1].float().to(device)

            # Forward step
            loss = forward_step(
                vae=vae,
                model=model,
                cond_net=cond_net,
                rflow=rflow,
                images=images,
                masks=masks,
                device=device,
                dtype=dtype,
                num_timesteps=num_timesteps
            )

            # Backward step
            backward_step(loss, optimizer, lr_scheduler)

            allloss += loss.item()
            count += 1
            if count % 10 == 1:
                print(f"epoch:{epoch_num} batch:{datanum} loss:{loss.item():.6f}")
            global_step += 1

        epoch_loss = allloss / count
        print(f"epoch:{epoch_num} loss:{epoch_loss:.6f}")

        # Validation every 10 epochs
        if epoch_num % 10 == 9:
            # Evaluate on validation set
            val_dice, val_iou = evaluate(
                model, cond_net, vae, rflow, valloader, device, dtype, threshold=0.2
            )
            print(f"Validation Dice: {val_dice:.4f} IoU: {val_iou:.4f}")

            # Save best model
            if val_dice > best_dice:
                best_dice = val_dice
                torch.save(model.state_dict(), "weights_isic2017/best_model_rf_fixed_isic2017.pth")
                torch.save(cond_net.state_dict(), "weights_isic2017/best_cond_net_rf_fixed_isic2017.pth")
                print(f"New best model saved with Dice: {best_dice:.4f}")

            # Visualize – saved in new folder
            vis_batch = visualize(
                model, cond_net, vae, rflow, valloader, device, dtype, threshold=0.2, num_vis_samples=4
            )
            if vis_batch is not None:
                grid_imgs = []
                for i in range(vis_batch['image'].shape[0]):
                    grid_imgs.append(vis_batch['image'][i])
                    grid_imgs.append((1 - vis_batch['gt'][i]).repeat(3, 1, 1))
                    grid_imgs.append((1 - vis_batch['pred'][i]).repeat(3, 1, 1))
                grid = vutils.make_grid(grid_imgs, nrow=3, padding=2)
                vutils.save_image(grid, f"visualizations_isic2017/epoch_{epoch_num:03d}_rf_fixed_isic2017.png")

            # Log results
            with open("./result_XS_2_RF_ISIC2017.tsv", "a") as f:
                f.write(f"{epoch_num}\t{epoch_loss:.6f}\t{val_dice:.4f}\t{val_iou:.4f}\n")

            # Save checkpoint every 10 epochs
            torch.save(model.state_dict(), f"weights_isic2017/model_epoch_{epoch_num}_rf_fixed_isic2017.pth")
            torch.save(cond_net.state_dict(), f"weights_isic2017/cond_net_epoch_{epoch_num}_rf_fixed_isic2017.pth")

    # --------------------------------------------------------------------------
    # Bootstrap inference with 5 seeds (no retraining)
    # --------------------------------------------------------------------------
    print("\nTraining complete. Performing bootstrap inference on test set...")

    best_model_path = "weights_isic2017/best_model_rf_fixed_isic2017.pth"
    best_cond_path = "weights_isic2017/best_cond_net_rf_fixed_isic2017.pth"
    if not (os.path.exists(best_model_path) and os.path.exists(best_cond_path)):
        print("Best model not found. Skipping test evaluation.")
        return

    # Load best model
    model.load_state_dict(torch.load(best_model_path))
    cond_net.load_state_dict(torch.load(best_cond_path))

    # Load all test data into memory
    print("Loading test dataset into memory...")
    test_images = []
    test_masks = []
    for batch in tqdm(testloader, desc="Loading test data"):
        # testloader returns (image, mask, img_file) because mode='Test'
        images, masks, _ = batch  # unpack the three elements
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
            model, cond_net, vae, rflow, bootstrap_loader, device, dtype, threshold=0.2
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
    with open("mean_std_metrics_ISIC2017.txt", "w") as f:
        f.write("Metric\tMean\tStd\n")
        for name in metric_names:
            mean_val, std_val = aggregated[name]
            f.write(f"{name}\t{mean_val:.6f}\t{std_val:.6f}\n")
    print("Results saved to mean_std_metrics_ISIC2017.txt")

    # Save individual run results
    with open("bootstrap_runs_ISIC2017.txt", "w") as f:
        f.write("Seed\t" + "\t".join(metric_names) + "\n")
        for seed, res in zip(bootstrap_seeds, bootstrap_results):
            f.write(f"{seed}\t" + "\t".join(f"{res[n]:.6f}" for n in metric_names) + "\n")

    print("Done.")

if __name__ == '__main__':
    main()