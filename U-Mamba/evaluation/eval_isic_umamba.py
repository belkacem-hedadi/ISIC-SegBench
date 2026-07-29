import os
import numpy as np
from PIL import Image
import argparse
import csv
from sklearn.metrics import confusion_matrix
import random
import sys

import scipy.ndimage as ndimage
from scipy.spatial import cKDTree


def compute_metrics(gt, pred):
    """Compute Dice, IoU, Accuracy, Precision, Recall, Specificity from binary arrays."""
    gt = gt > 0
    pred = pred > 0

    tn, fp, fn, tp = confusion_matrix(gt.flatten(), pred.flatten(), labels=[0, 1]).ravel()

    dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        'dice': dice,
        'iou': iou,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'specificity': specificity
    }


def get_surface_points(mask):
    """Extract surface voxels of a binary mask."""
    from scipy.ndimage import binary_erosion
    structure = np.ones((3, 3))
    eroded = binary_erosion(mask, structure=structure)
    surface = mask & ~eroded
    return np.column_stack(np.where(surface))


def compute_hd95(gt, pred, spacing=(1.0, 1.0)):
    gt_bin = (gt > 0.5).astype(np.uint8)
    pred_bin = (pred > 0.5).astype(np.uint8)

    sum_gt = np.sum(gt_bin)
    sum_pred = np.sum(pred_bin)

    if sum_gt == 0 and sum_pred == 0:
        return 0.0
    if sum_gt == 0 or sum_pred == 0:
        return float(np.sqrt(gt.shape[0]**2 + gt.shape[1]**2))

    gt_border = gt_bin ^ ndimage.binary_erosion(gt_bin)
    pred_border = pred_bin ^ ndimage.binary_erosion(pred_bin)
    
    # Extract surface points and apply physical spacing
    gt_surf = np.argwhere(gt_border) * np.array(spacing)
    pred_surf = np.argwhere(pred_border) * np.array(spacing)

    if len(gt_surf) == 0 or len(pred_surf) == 0:
        return float(np.sqrt(gt.shape[0]**2 + gt.shape[1]**2))

    tree_gt = cKDTree(gt_surf)
    tree_pred = cKDTree(pred_surf)

    d_pred_to_gt, _ = tree_gt.query(pred_surf)
    d_gt_to_pred, _ = tree_pred.query(gt_surf)

    p95_pred_to_gt = np.percentile(d_pred_to_gt, 95)
    p95_gt_to_pred = np.percentile(d_gt_to_pred, 95)

    return float(max(p95_pred_to_gt, p95_gt_to_pred))


def load_image_as_binary(path):
    """
    Load a PNG as a binary mask.
    Assumes the image contains either 0/1 or 0-255 values.
    Any positive value is considered foreground.
    """
    img = np.array(Image.open(path).convert('L'))
    return (img > 0).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description='Bootstrap evaluation for ISIC segmentation')
    parser.add_argument('--gt_dir', type=str, required=True,
                        help='Directory containing ground truth PNG masks')
    parser.add_argument('--pred_dir', type=str, required=True,
                        help='Directory containing predicted PNG masks')
    parser.add_argument('--output_csv', type=str, default='per_case_metrics.csv',
                        help='Output CSV for per-case metrics')
    parser.add_argument('--output_summary', type=str, default='bootstrap_summary.txt',
                        help='Text file with bootstrap mean ± std')
    parser.add_argument('--seeds', type=str, default='42,123,456,789,2024',
                        help='Comma-separated list of random seeds for bootstrap')
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(',')]
    print(f"Using bootstrap seeds: {seeds}")

    # Gather all prediction files (assuming they match GT filenames)
    pred_files = sorted([f for f in os.listdir(args.pred_dir) if f.endswith('.png')])
    if not pred_files:
        print("No prediction PNG files found in", args.pred_dir, file=sys.stderr)
        sys.exit(1)

    # Check one prediction file for debugging
    sample_pred = os.path.join(args.pred_dir, pred_files[0])
    sample_img = np.array(Image.open(sample_pred).convert('L'))
    print(f"Sample prediction file: {pred_files[0]}, unique pixel values: {np.unique(sample_img)}")

    # Load all cases and compute per-case metrics
    per_case = []          # list of dicts with all metrics
    case_names = []
    for fname in pred_files:
        pred_path = os.path.join(args.pred_dir, fname)
        gt_path = os.path.join(args.gt_dir, fname)
        if not os.path.isfile(gt_path):
            print(f"Warning: Ground truth {gt_path} not found, skipping {fname}")
            continue

        gt = load_image_as_binary(gt_path)
        pred = load_image_as_binary(pred_path)

        # Ensure same shape
        if gt.shape != pred.shape:
            from skimage.transform import resize
            pred = (resize(pred, gt.shape, order=0, preserve_range=True) > 0.5).astype(np.uint8)

        metrics = compute_metrics(gt, pred)
        metrics['hd95'] = compute_hd95(gt, pred)
        per_case.append(metrics)
        case_names.append(os.path.splitext(fname)[0])

    if not per_case:
        print("No valid cases loaded. Exiting.", file=sys.stderr)
        sys.exit(1)

    metric_names = ['dice', 'iou', 'hd95', 'accuracy', 'precision', 'recall', 'specificity']
    n_cases = len(per_case)

    # Compute overall mean (no bootstrap) for reference
    overall_mean = {m: np.mean([d[m] for d in per_case]) for m in metric_names}

    # Bootstrap resampling
    bootstrap_means = {m: [] for m in metric_names}
    for seed in seeds:
        np.random.seed(seed)
        random.seed(seed)
        # Sample with replacement
        indices = np.random.choice(n_cases, size=n_cases, replace=True)
        sampled = [per_case[i] for i in indices]
        for m in metric_names:
            bootstrap_means[m].append(np.mean([d[m] for d in sampled]))

    # Compute mean and sample standard deviation across bootstrap runs
    bootstrap_stats = {}
    for m in metric_names:
        bootstrap_stats[m] = {
            'mean': np.mean(bootstrap_means[m]),
            'std': np.std(bootstrap_means[m], ddof=1)   # sample standard deviation
        }

    print("\n=== Bootstrap results (mean ± std) ===")
    for m in metric_names:
        print(f"{m.upper():>12}: {bootstrap_stats[m]['mean']:.4f} ± {bootstrap_stats[m]['std']:.4f}")

    # Save per-case CSV
    with open(args.output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Case'] + [m.upper() for m in metric_names])
        for name, data in zip(case_names, per_case):
            writer.writerow([name] + [data[m] for m in metric_names])
        # Write overall mean row
        writer.writerow(['OVERALL_MEAN'] + [overall_mean[m] for m in metric_names])

    # Save bootstrap summary
    with open(args.output_summary, 'w') as f:
        f.write(f"Bootstrap mean ± std (seeds: {seeds})\n")
        f.write("Metric\tMean\tStd\n")
        for m in metric_names:
            f.write(f"{m.upper()}\t{bootstrap_stats[m]['mean']:.6f}\t{bootstrap_stats[m]['std']:.6f}\n")
        f.write("\nOverall mean (all cases, no bootstrap)\n")
        f.write("Metric\tMean\n")
        for m in metric_names:
            f.write(f"{m.upper()}\t{overall_mean[m]:.6f}\n")

    print(f"\nPer-case metrics saved to: {args.output_csv}")
    print(f"Bootstrap summary saved to: {args.output_summary}")


if __name__ == '__main__':
    main()