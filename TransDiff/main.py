# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Adapted for the ISIC 2016, 2017 and 2018 datasets.

import argparse
import torch
import random
import os
import numpy as np
from diffusion import create_diffusion
from diffusers.models import AutoencoderKL
from model.network import MainModel
from DatasetLoader.isicloader import ISICDataset2016, ISICDataset2017, ISICDataset2018
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.utils as vutils
from medpy import metric

DATASETS = {
    "isic2016": ISICDataset2016,
    "isic2017": ISICDataset2017,
    "isic2018": ISICDataset2018,
}


def compute_metrics(pred_bin: np.ndarray, gt_bin: np.ndarray) -> dict:
    """
    Compute segmentation metrics: Dice, IoU, HD95, Accuracy, Precision,
    Recall, Specificity. Only valid if gt_bin contains foreground pixels.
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

    try:
        hd95 = metric.binary.hd95(pred_bin, gt_bin)
    except Exception:
        hd95 = float('nan')

    return {
        'dice': dice, 'iou': iou, 'hd95': hd95,
        'acc': acc, 'prec': prec, 'rec': rec, 'spec': spec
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


def evaluate_bootstrap(model, vae, diffusion, dataloader, device,
                       scaling_factor, threshold=0.2):
    """
    Evaluate metrics on a bootstrap dataloader. Returns averaged metrics
    over all valid samples (those with foreground in GT).
    """
    model.eval()
    metric_accum = {k: [] for k in
                    ['dice', 'iou', 'hd95', 'acc', 'prec', 'rec', 'spec']}

    with torch.no_grad():
        for data in dataloader:
            image = data[0].float().to(device)
            mask = data[1].float().to(device)

            z = torch.randn(image.shape[0], 4, 32, 32, device=device)
            y = image
            model_kwargs = dict(y=y)

            samples = diffusion.p_sample_loop(
                model, z.shape, z, clip_denoised=False,
                model_kwargs=model_kwargs, progress=False, device=device
            )

            # Decode. SD VAE output is in [-1, 1] and the threshold is
            # applied on that same range.
            samples = vae.decode(samples / scaling_factor).sample

            samples_gray = samples.mean(dim=1, keepdim=True)
            mask_gray = mask.mean(dim=1, keepdim=True)

            # Foreground is bright (lesion=1, background=0)
            pred_mask = (samples_gray > threshold).float()
            gt_mask = (mask_gray > threshold).float()

            for b in range(pred_mask.shape[0]):
                p_np = pred_mask[b, 0].cpu().numpy()
                g_np = gt_mask[b, 0].cpu().numpy()
                m = compute_metrics(p_np, g_np)
                if m is not None:
                    for k in metric_accum.keys():
                        metric_accum[k].append(m[k])

    avg_metrics = {}
    for k, v in metric_accum.items():
        avg_metrics[k] = np.nanmean(v) if v else float('nan')
    return avg_metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Train and test TransDiff on ISIC.")
    parser.add_argument("--dataset_name", required=True, choices=list(DATASETS))
    parser.add_argument("--base_dir", required=True,
                        help="folder that holds the official ISIC folders for that year")
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_class = DATASETS[args.dataset_name]
    name = args.dataset_name
    tag = name.upper()
    vis_dir = f"visualizations_TransDiff_{tag}"
    weights_dir = f"weights_TransDiff_{tag}"
    bootstrap_dir = f"bootstrap_results_TransDiff_{tag}"
    best_model_path = f"{weights_dir}/best_model_{name}.pth"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_sampling_steps = 300

    # Reproducibility
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    model = MainModel().to(device)
    diffusion = create_diffusion(str(num_sampling_steps), diffusion_steps=300)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params / 1e6:.2f} M")

    # Frozen SD VAE
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device)
    vae.eval()
    for p in vae.parameters():
        p.requires_grad = False
    scaling_factor = vae.config.scaling_factor

    optimizer = optim.AdamW(model.parameters(), lr=1e-4)

    data_root = args.base_dir

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])

    trainSet = dataset_class(None, data_root, transform, mode='Training')
    valSet = dataset_class(None, data_root, transform, mode='Validation')
    testSet = dataset_class(None, data_root, transform, mode='Test')

    trainloader = DataLoader(trainSet, batch_size=8, num_workers=8,
                             shuffle=True, pin_memory=True)
    valloader = DataLoader(valSet, batch_size=8, num_workers=8,
                           shuffle=False, pin_memory=True)
    testloader = DataLoader(testSet, batch_size=8, num_workers=8,
                            shuffle=False, pin_memory=True)

    os.makedirs(vis_dir, exist_ok=True)
    os.makedirs(weights_dir, exist_ok=True)
    os.makedirs(bootstrap_dir, exist_ok=True)

    best_dice = 0.0

    for epoch_num in tqdm(range(100), ncols=70):
        # Training
        torch.set_grad_enabled(True)
        model.train()
        allloss = 0.0
        count = 0
        for datanum, data in enumerate(trainloader):
            image = data[0].float().to(device)
            mask = data[1].float().to(device)

            # Encode the mask with the SD VAE. SD VAE expects [-1, 1],
            # but ToTensor() gives [0, 1], so normalize before encoding.
            with torch.no_grad():
                mask_for_vae = mask * 2 - 1
                z = vae.encode(x=mask_for_vae).latent_dist.sample()
                z = z * scaling_factor

            # The conditioning signal is the raw image; the Swin encoder
            # inside MainModel produces the 256-channel feature map.
            y = image

            # Symmetric timestep pairing (matches the original repo).
            if z.shape[0] % 2 == 0:
                t = torch.tensor(np.random.randint(
                    num_sampling_steps, size=z.shape[0] // 2)).long()
                t = torch.concat([t, num_sampling_steps - t - 1]).to(device)
            else:
                t = torch.tensor(np.random.randint(
                    num_sampling_steps, size=z.shape[0])).long().to(device)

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
                print(f"batch:{datanum}  loss: {loss.item():f}  t: {t[0]}")

        epoch_loss = allloss / count
        print(f"epoch:{epoch_num}  loss: {epoch_loss:f}")

        # Validation and visualization (every 10 epochs)
        if epoch_num % 10 == 9:
            model.eval()
            torch.set_grad_enabled(False)
            dice_val = 0.0
            iou_val = 0.0
            count_val = 0
            vis_batch = None
            first_batch = True

            for data in valloader:
                image = data[0].float().to(device)
                mask = data[1].float().to(device)

                z = torch.randn(image.shape[0], 4, 32, 32, device=device)
                y = image
                model_kwargs = dict(y=y)

                samples = diffusion.p_sample_loop(
                    model, z.shape, z, clip_denoised=False,
                    model_kwargs=model_kwargs, progress=False, device=device
                )

                # Decode. SD VAE output is in [-1, 1]; threshold on that
                # same range (matches the original repo convention).
                samples = vae.decode(samples / scaling_factor).sample

                samples_gray = samples.mean(dim=1, keepdim=True)
                mask_gray = mask.mean(dim=1, keepdim=True)

                pred_mask = (samples_gray > 0.2).float()
                gt_mask = (mask_gray > 0.2).float()

                if first_batch:
                    print(f"GT mean: {gt_mask.mean().item():.4f} | "
                          f"Pred mean: {pred_mask.mean().item():.4f}")
                    first_batch = False

                for b in range(pred_mask.shape[0]):
                    p_np = pred_mask[b, 0].cpu().numpy().astype(bool)
                    g_np = gt_mask[b, 0].cpu().numpy().astype(bool)
                    if g_np.any():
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

            if avg_dice > best_dice:
                best_dice = avg_dice
                torch.save(model.state_dict(), best_model_path)
                print(f"New best model saved with Dice: {best_dice:.4f}")

            if vis_batch is not None:
                grid_imgs = []
                for i in range(vis_batch['image'].shape[0]):
                    grid_imgs.append(vis_batch['image'][i])
                    grid_imgs.append(vis_batch['gt'][i].repeat(3, 1, 1))
                    grid_imgs.append(vis_batch['pred'][i].repeat(3, 1, 1))
                grid = vutils.make_grid(grid_imgs, nrow=3, padding=2)
                vutils.save_image(
                    grid,
                    f"{vis_dir}/epoch_{epoch_num:03d}_{name}.png"
                )

            with open(f"./result_TransDiff_{tag}.tsv", "a") as f:
                f.write(f"{epoch_num}\t{epoch_loss:.6f}\t"
                        f"{avg_dice:.4f}\t{avg_iou:.4f}\n")

            torch.save(
                model.state_dict(),
                f"{weights_dir}/last_model_{name}.pth"
            )

        torch.set_grad_enabled(True)

    # Bootstrap inference on test set (5 seeds, no retraining)
    print("\nTraining complete. Performing bootstrap inference on test set...")
    if not os.path.exists(best_model_path):
        print("Best model not found. Skipping bootstrap evaluation.")
        return

    model.load_state_dict(torch.load(best_model_path))
    model.eval()

    print("Loading test dataset into memory...")
    test_images, test_masks = [], []
    for data in tqdm(testloader, desc="Loading test data"):
        test_images.append(data[0])
        test_masks.append(data[1])
    test_images = torch.cat(test_images, dim=0)
    test_masks = torch.cat(test_masks, dim=0)
    print(f"Loaded {len(test_images)} test samples.")

    bootstrap_seeds = [42, 123, 456, 789, 2024]
    bootstrap_results = []

    for seed in bootstrap_seeds:
        print(f"\n--- Bootstrap run with seed {seed} ---")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        n = len(test_images)
        indices = np.random.choice(n, size=n, replace=True)

        bootstrap_dataset = BootstrapDataset(
            test_images[indices], test_masks[indices]
        )
        bootstrap_loader = DataLoader(
            bootstrap_dataset, batch_size=8, shuffle=False,
            num_workers=4, pin_memory=True
        )

        metrics = evaluate_bootstrap(
            model, vae, diffusion, bootstrap_loader,
            device, scaling_factor, threshold=0.2
        )
        print(f"  Dice: {metrics['dice']:.4f}, IoU: {metrics['iou']:.4f}, "
              f"HD95: {metrics['hd95']:.4f}")
        bootstrap_results.append(metrics)

    print("\n--- Aggregated Bootstrap Results ---")
    metric_names = ['dice', 'iou', 'hd95', 'acc', 'prec', 'rec', 'spec']
    aggregated = {}
    for name in metric_names:
        values = [res[name] for res in bootstrap_results]
        mean_val = np.nanmean(values)
        std_val = np.nanstd(values, ddof=1)
        aggregated[name] = (mean_val, std_val)
        print(f"{name}: mean = {mean_val:.4f} ± {std_val:.4f}")

    with open(f"{bootstrap_dir}/mean_std_metrics.txt", "w") as f:
        f.write("Metric\tMean\tStd\n")
        for name in metric_names:
            mean_val, std_val = aggregated[name]
            f.write(f"{name}\t{mean_val:.6f}\t{std_val:.6f}\n")

    with open(f"{bootstrap_dir}/individual_runs.txt", "w") as f:
        f.write("Seed\t" + "\t".join(metric_names) + "\n")
        for seed, res in zip(bootstrap_seeds, bootstrap_results):
            f.write(f"{seed}\t" +
                    "\t".join(f"{res[n]:.6f}" for n in metric_names) + "\n")

    print(f"Bootstrap results saved to {bootstrap_dir}/")
    print("Done.")


if __name__ == '__main__':
    main()
