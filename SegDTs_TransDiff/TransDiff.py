# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Adapted for ISIC 2017 dataset.

import torch
import random
import os
import numpy as np
from diffusion import create_diffusion
from diffusers.models import AutoencoderKL
from model.network import MainModel
from DatasetLoader.isicloader import ISICDataset
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.utils as vutils
from medpy import metric

# ------------------------------------------------------------------------------
# Helper functions for bootstrap evaluation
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

def evaluate_bootstrap(model, vae, diffusion, dataloader, device, scaling_factor, threshold=0.2):
    """
    Evaluate metrics on a bootstrap dataloader.
    Returns averaged metrics over all valid samples (those with foreground in GT).
    """
    model.eval()
    metric_accum = {k: [] for k in ['dice', 'iou', 'hd95', 'acc', 'prec', 'rec', 'spec']}

    with torch.no_grad():
        for data in dataloader:
            image = data[0].float().to(device)
            mask = data[1].float().to(device)

            # Start from random noise
            z = torch.randn(image.shape[0], 4, 32, 32, device=device)
            y = image
            model_kwargs = dict(y=y)

            samples = diffusion.p_sample_loop(
                model, z.shape, z, clip_denoised=False,
                model_kwargs=model_kwargs, progress=False, device=device
            )

            samples = vae.decode(samples / scaling_factor).sample

            samples_gray = samples.mean(dim=1, keepdim=True)
            mask_gray = mask.mean(dim=1, keepdim=True)

            pred_mask = (samples_gray < threshold).float()
            gt_mask = (mask_gray < threshold).float()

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
# Original code below (unchanged except folder names and final bootstrap)
# ------------------------------------------------------------------------------
def worker_init_fn(worker_id):
    random.seed(worker_id)

def main():
    # Setup PyTorch:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_sampling_steps = 300

    # Load model:
    image_size = 256
    assert image_size in [256, 512], "We only provide pre-trained models for resolutions 256 and 512."
    model = MainModel().to(device)
    diffusion = create_diffusion(str(num_sampling_steps), diffusion_steps=300)
    
    # Load VAE and set to eval mode
    # The scaling_factor defaults to 0.18215 in AutoencoderKL
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device)
    vae.eval()
    scaling_factor = vae.config.scaling_factor
    
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)

    # --------------------------------------------------------------------------
    # DATASET – ISIC 2017
    # --------------------------------------------------------------------------
    data_root = "/mnt/c/Users/Utilisateur/Desktop/ISIC2017"
    # Transform for all sets (resize + tensor)
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])

    # Datasets
    trainSet = ISICDataset(None, data_root, transform, mode='Training')
    valSet = ISICDataset(None, data_root, transform, mode='Validation')
    testSet = ISICDataset(None, data_root, transform, mode='Test')

    # DataLoaders
    trainloader = DataLoader(trainSet, batch_size=8, num_workers=4,
                             shuffle=True, pin_memory=True)
    valloader = DataLoader(valSet, batch_size=8, num_workers=4,
                           shuffle=False, pin_memory=True)
    testloader = DataLoader(testSet, batch_size=8, num_workers=4,
                            shuffle=False, pin_memory=True)

    # Create directories for outputs
    os.makedirs("visualizations_TransDiff_ISIC2017", exist_ok=True)
    os.makedirs("weights_TransDiff_ISIC2017", exist_ok=True)
    os.makedirs("test_visualizations_TransDiff_ISIC2017", exist_ok=True)
    os.makedirs("bootstrap_results_TransDiff_ISIC2017", exist_ok=True)

    # Initialize best validation Dice score
    best_dice = 0.0

    # Training loop
    iterator = tqdm(range(100), ncols=70)
    for epoch_num in iterator:
        # ----- Training -----
        torch.set_grad_enabled(True)
        model.train()
        allloss = 0.0
        count = 0
        for datanum, data in enumerate(trainloader):
            image = data[0].float().to(device)
            mask = data[1].float().to(device)
            
            # VAE encoding of the mask
            with torch.no_grad():
                # Extract latents and scale them for the diffusion model
                # Formula: z = z * scaling_factor
                z = vae.encode(x=mask).latent_dist.sample()
                z = z * scaling_factor
            
            y = image   # conditioning on input image

            # Sample timesteps
            if z.shape[0] % 2 == 0:
                t = torch.tensor(np.random.randint(num_sampling_steps, size=z.shape[0] // 2)).long()
                t = torch.concat([t, num_sampling_steps - t - 1]).to(device)
            else:
                t = torch.tensor(np.random.randint(num_sampling_steps, size=z.shape[0])).long().to(device)

            model_kwargs = dict(y=y)
            loss = diffusion.training_losses(
                model, z, t, model_kwargs=model_kwargs, noise=None
            )["loss"].mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            allloss += loss.item()
            count += 1
            if count % 10 == 1:
                print(f"batch:{datanum}  loss: {loss.item():f} t: {t[0]}")

        epoch_loss = allloss / count
        print(f"epoch:{epoch_num}  loss: {epoch_loss:f}")

        # ----- Validation & Visualization (every 10 epochs) -----
        if epoch_num % 10 == 9:
            model.eval()
            torch.set_grad_enabled(False)
            dice_val = 0.0
            iou_val = 0.0
            count_val = 0
            vis_batch = None

            for data in valloader:
                image = data[0].float().to(device)
                mask = data[1].float().to(device)
                
                # Start from random noise in latent space (already unit variance)
                z = torch.randn(image.shape[0], 4, 32, 32, device=device)
                y = image
                model_kwargs = dict(y=y)
                
                # Diffusion sampling produces latents in the scaled space
                samples = diffusion.p_sample_loop(
                    model, z.shape, z, clip_denoised=False,
                    model_kwargs=model_kwargs, progress=False, device=device
                )
                
                # Decode back to image space
                # Formula: z = 1 / scaling_factor * z
                samples = vae.decode(samples / scaling_factor).sample

                # Convert to grayscale for binary metrics
                samples_gray = samples.mean(dim=1, keepdim=True)
                mask_gray = mask.mean(dim=1, keepdim=True)

                # Thresholding: 
                # Based on the visualization, the ground truth has lesion=0 (black) and bg=1 (white).
                # So we use < 0.5 to extract the lesion.
                pred_mask = (samples_gray < 0.2).float()
                gt_mask = (mask_gray < 0.2).float()

                for b in range(pred_mask.shape[0]):
                    p_np = pred_mask[b, 0].cpu().numpy().astype(bool)
                    g_np = gt_mask[b, 0].cpu().numpy().astype(bool)
                    
                    if g_np.any(): # Only compute if ground truth has lesion
                        dice_val += metric.binary.dc(p_np, g_np)
                        iou_val += metric.binary.jc(p_np, g_np)
                        count_val += 1

                if vis_batch is None:
                    vis_batch = {
                        'image': image[:4].cpu(),
                        'gt': gt_mask[:4].cpu(),
                        'pred': pred_mask[:4].cpu()
                    }

            avg_dice = dice_val / count_val if count_val > 0 else 0
            avg_iou = iou_val / count_val if count_val > 0 else 0
            print(f"Validation Dice: {avg_dice:.4f}  IoU: {avg_iou:.4f}")

            # ----- Check for best model based on Dice -----
            if avg_dice > best_dice:
                best_dice = avg_dice
                torch.save(model.state_dict(), "weights_TransDiff_ISIC2017/best_model_isic2017.pth")
                print(f"New best model saved with Dice: {best_dice:.4f}")

            # ----- Visualization -----
            if vis_batch is not None:
                grid_imgs = []
                for i in range(vis_batch['image'].shape[0]):
                    grid_imgs.append(vis_batch['image'][i])
                    # Ground Truth: Invert back to match original appearance (lesion black, bg white)
                    grid_imgs.append((1 - vis_batch['gt'][i]).repeat(3, 1, 1))
                    # Prediction: Same inversion for consistency
                    grid_imgs.append((1 - vis_batch['pred'][i]).repeat(3, 1, 1))
                
                grid = vutils.make_grid(grid_imgs, nrow=3, padding=2)
                vutils.save_image(grid, f"visualizations_TransDiff_ISIC2017/epoch_{epoch_num:03d}_isic2017.png")

            # Log results (only when validation runs)
            with open("./result_TransDiff_ISIC2017.tsv", "a") as f:
                f.write(f"{epoch_num}\t{epoch_loss:.6f}\t{avg_dice:.4f}\t{avg_iou:.4f}\n")

            # Save model weights every 10 epochs
            torch.save(model.state_dict(), f"weights_TransDiff_ISIC2017/model_epoch_{epoch_num}_isic2017.pth")

    # --------------------------------------------------------------------------
    # Bootstrap inference with 5 seeds (no retraining)
    # --------------------------------------------------------------------------
    print("\nTraining complete. Performing bootstrap inference on test set...")
    best_model_path = "weights_TransDiff_ISIC2017/best_model_isic2017.pth"
    if not os.path.exists(best_model_path):
        print("Best model not found. Skipping bootstrap evaluation.")
        return

    # Load best model
    model.load_state_dict(torch.load(best_model_path))
    model.eval()

    # Load all test data into memory (testloader returns (image, mask, filename) because mode='Test')
    print("Loading test dataset into memory...")
    test_images = []
    test_masks = []
    for data in tqdm(testloader, desc="Loading test data"):
        # data is (image, mask, filename)
        images, masks = data[0], data[1]
        test_images.append(images)
        test_masks.append(masks)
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
            model, vae, diffusion, bootstrap_loader, device, scaling_factor, threshold=0.2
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
    with open("bootstrap_results_TransDiff_ISIC2017/mean_std_metrics.txt", "w") as f:
        f.write("Metric\tMean\tStd\n")
        for name in metric_names:
            mean_val, std_val = aggregated[name]
            f.write(f"{name}\t{mean_val:.6f}\t{std_val:.6f}\n")
    print("Mean/std results saved to bootstrap_results_TransDiff_ISIC2017/mean_std_metrics.txt")

    # Save individual run results
    with open("bootstrap_results_TransDiff_ISIC2017/individual_runs.txt", "w") as f:
        f.write("Seed\t" + "\t".join(metric_names) + "\n")
        for seed, res in zip(bootstrap_seeds, bootstrap_results):
            f.write(f"{seed}\t" + "\t".join(f"{res[n]:.6f}" for n in metric_names) + "\n")
    print("Individual run results saved to bootstrap_results_TransDiff_ISIC2017/individual_runs.txt")

    print("Done.")

if __name__ == '__main__':
    main()