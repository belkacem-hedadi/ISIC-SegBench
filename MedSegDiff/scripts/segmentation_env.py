import sys
sys.path.append(".")

import argparse
import os
import json
import random
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from scipy.spatial import cKDTree

# ------------------- Metric functions (exact copy from segmentation_sample.py, with HD95 fix) -------------------
def iou_score(pred_mask, gt_mask):
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    if union == 0:
        return 1.0
    return intersection / union

def dice_score(pred_mask, gt_mask):
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    denom = pred_mask.sum() + gt_mask.sum()
    if denom == 0:
        return 1.0
    return (2. * intersection) / denom

def accuracy(pred_mask, gt_mask):
    return (pred_mask == gt_mask).mean()

def precision_recall_specificity(pred_mask, gt_mask):
    tp = np.logical_and(pred_mask, gt_mask).sum()
    fp = np.logical_and(pred_mask, np.logical_not(gt_mask)).sum()
    fn = np.logical_and(np.logical_not(pred_mask), gt_mask).sum()
    tn = np.logical_and(np.logical_not(pred_mask), np.logical_not(gt_mask)).sum()
    eps = 1e-8
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    spec = tn / (tn + fp + eps)
    return prec, rec, spec

def hausdorff95(pred_mask, gt_mask):
    pred_points = np.argwhere(pred_mask)
    gt_points = np.argwhere(gt_mask)
    
    if len(pred_points) == 0 and len(gt_points) == 0:
        return 0.0 
    elif len(pred_points) == 0 or len(gt_points) == 0:
        return np.sqrt(pred_mask.shape[0]**2 + pred_mask.shape[1]**2) 
        
    tree_pred = cKDTree(pred_points)
    tree_gt = cKDTree(gt_points)
    
    d_pred_to_gt, _ = tree_gt.query(pred_points)
    d_gt_to_pred, _ = tree_pred.query(gt_points)
    
    hd95_1 = np.percentile(d_pred_to_gt, 95)
    hd95_2 = np.percentile(d_gt_to_pred, 95)
    
    return max(hd95_1, hd95_2)

def eval_seg_single(pred_tensor, gt_tensor, threshold=0.5):
    """
    pred_tensor: [1, H, W] or [H, W] (torch tensor) – assumed in [0,1]
    gt_tensor:   [1, H, W] or [H, W] (torch tensor) – binary or in [0,1]
    Returns dict of all 7 metrics.
    """
    if pred_tensor.dim() == 3:
        pred = pred_tensor.squeeze().cpu().numpy()
    else:
        pred = pred_tensor.cpu().numpy()
    if gt_tensor.dim() == 3:
        gt = gt_tensor.squeeze().cpu().numpy()
    else:
        gt = gt_tensor.cpu().numpy()
    
    # Binarize at threshold
    pred_bin = (pred >= threshold).astype(np.uint8)
    gt_bin = (gt >= threshold).astype(np.uint8)
    
    prec, rec, spec = precision_recall_specificity(pred_bin, gt_bin)
    
    return {
        'iou': iou_score(pred_bin, gt_bin),
        'dice': dice_score(pred_bin, gt_bin),
        'acc': accuracy(pred_bin, gt_bin),
        'prec': prec,
        'rec': rec,
        'spec': spec,
        'hd95': hausdorff95(pred_bin, gt_bin)
    }

def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

# ------------------- Main bootstrap evaluation -------------------
def main():
    parser = argparse.ArgumentParser(description="Bootstrap evaluation for segmentation (exact protocol as segmentation_sample.py)")
    parser.add_argument("--inp_pth", type=str, required=True,
                        help="Directory containing prediction images (*_ens.png)")
    parser.add_argument("--out_pth", type=str, required=True,
                        help="Directory containing ground truth images (*.png)")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Threshold for binarizing predictions (default: 0.5)")
    parser.add_argument("--bootstrap_seeds", type=str, default="42,123,456,789,2024",
                        help="Comma-separated list of seeds for bootstrap iterations")
    parser.add_argument("--output_dir", type=str, default="./bootstrap_results",
                        help="Directory to save result files")
    parser.add_argument("--image_size", type=int, default=256,
                        help="Size to resize images (predictions are already resized, but GT may need resizing)")
    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Parse bootstrap seeds
    bootstrap_seeds = [int(s.strip()) for s in args.bootstrap_seeds.split(',')]
    num_bootstrap = len(bootstrap_seeds)

    # Collect all prediction files (expecting names like "XXX_ens.png")
    pred_files = [f for f in os.listdir(args.inp_pth) if f.endswith('_ens.png')]
    pred_files.sort()
    if not pred_files:
        raise FileNotFoundError(f"No prediction files ending with '_ens.png' found in {args.inp_pth}")

    # Build list of (pred_path, gt_path) pairs
    pairs = []
    for pf in pred_files:
        # extract base name (remove '_ens.png')
        base = pf.replace('_ens.png', '')
        # ground truth file is base + '.png'
        gt_file = base + '.png'
        gt_path = os.path.join(args.out_pth, gt_file)
        if not os.path.exists(gt_path):
            print(f"Warning: ground truth {gt_file} not found for prediction {pf}, skipping.")
            continue
        pred_path = os.path.join(args.inp_pth, pf)
        pairs.append((pred_path, gt_path))

    if not pairs:
        raise RuntimeError("No valid image pairs found.")

    total_images = len(pairs)
    print(f"Found {total_images} image pairs.")

    # Define transform for resizing and converting to tensor
    transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor()
    ])

    # Preload all images into memory as tensors (to speed up bootstrap)
    data = []
    for pred_path, gt_path in pairs:
        # Load prediction (grayscale, already a probability map in [0,1])
        pred_img = Image.open(pred_path).convert('L')
        pred_tensor = transform(pred_img)   # [1, H, W]
        # Load ground truth (grayscale, binary 0/255)
        gt_img = Image.open(gt_path).convert('L')
        gt_tensor = transform(gt_img)       # [1, H, W]
        # Normalize ground truth to [0,1] and ensure binary
        gt_tensor = (gt_tensor > 0.5).float()
        data.append((pred_tensor, gt_tensor))

    # Bootstrap evaluation
    all_bootstrap_metrics = []  # list of dict per bootstrap

    for seed_idx, seed in enumerate(bootstrap_seeds):
        print(f"--- Bootstrap iteration {seed_idx+1}/{num_bootstrap}, seed={seed} ---")
        set_seed(seed)

        # Resample with replacement
        indices = random.choices(range(total_images), k=total_images)
        sample_metrics = []  # per-sample metrics for this bootstrap

        for idx in indices:
            pred_tensor, gt_tensor = data[idx]
            metrics = eval_seg_single(pred_tensor, gt_tensor, threshold=args.threshold)
            sample_metrics.append(metrics)

        # Average over the bootstrap sample
        if sample_metrics:
            avg_metrics = {k: np.mean([m[k] for m in sample_metrics]) for k in sample_metrics[0].keys()}
        else:
            avg_metrics = {}
        all_bootstrap_metrics.append(avg_metrics)
        print(f"Bootstrap {seed_idx+1}: " + ", ".join([f"{k}={v:.4f}" for k, v in avg_metrics.items()]))

    # Compute mean and std across bootstrap runs
    if all_bootstrap_metrics:
        metric_names = all_bootstrap_metrics[0].keys()
        stats = {}
        for name in metric_names:
            values = [m[name] for m in all_bootstrap_metrics]
            mean_val = np.mean(values)
            std_val = np.std(values, ddof=1)
            stats[name] = {'mean': mean_val, 'std': std_val}
            print(f"{name}: Mean={mean_val:.4f} ± {std_val:.4f}")

        # Save mean/std to file
        output_file = os.path.join(args.output_dir, 'mean_std_metrics.txt')
        with open(output_file, 'w') as f:
            f.write("Metric\tMean\tStd\n")
            for name, stat in stats.items():
                f.write(f"{name}\t{stat['mean']:.6f}\t{stat['std']:.6f}\n")
        print(f"Saved mean/std metrics to {output_file}")

        # Save full bootstrap results
        full_results_file = os.path.join(args.output_dir, 'bootstrap_results.json')
        with open(full_results_file, 'w') as f:
            json.dump(all_bootstrap_metrics, f, indent=2)
        print(f"Saved full bootstrap results to {full_results_file}")
    else:
        print("No metrics computed.")

if __name__ == "__main__":
    main()