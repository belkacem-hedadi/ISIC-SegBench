import os
import numpy as np
from PIL import Image
import csv
import random
import sys
from sklearn.metrics import confusion_matrix

# Try to import SimpleITK for HD95; fallback to a manual version if not available
try:
    import SimpleITK as sitk
    HAS_SITK = True
except ImportError:
    HAS_SITK = False
    print("SimpleITK not found. HD95 will be computed using a fallback method.", file=sys.stderr)


# ------------------------- Configuration (edit these paths as needed) -------------------------
GT_DIR = '/home/belkacem/Swin-UMamba/data/nnUNet_raw/Dataset417_ISIC2017_Task1/labelsTs'
PRED_DIR = '/home/belkacem/Swin-UMamba/data/nnUNet_results/Dataset417_ISIC2017_Task1/nnUNetTrainerSwinUMamba__nnUNetPlans__2d/fold_all/predection'
OUTPUT_CSV = 'per_case_metrics_swin.csv'
OUTPUT_SUMMARY = 'bootstrap_summary_swin.txt'
BOOTSTRAP_SEEDS = [42, 123, 456, 789, 2024]
# --------------------------------------------------------------------------------------------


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
    """
    Compute the 95th percentile Hausdorff Distance between two binary masks.
    Uses SimpleITK if available, otherwise falls back to a manual surface-distance implementation.
    """
    if HAS_SITK:
        try:
            gt_sitk = sitk.GetImageFromArray(gt.astype(np.uint8))
            pred_sitk = sitk.GetImageFromArray(pred.astype(np.uint8))
            gt_sitk.SetSpacing(spacing)
            pred_sitk.SetSpacing(spacing)
            hd_filter = sitk.HausdorffDistanceImageFilter()
            hd_filter.Execute(gt_sitk, pred_sitk)
            return hd_filter.GetHausdorffDistance()
        except Exception:
            # Fall through to manual method
            pass

    # Manual fallback
    if np.sum(gt) == 0 or np.sum(pred) == 0:
        return 0.0
    gt_surf = get_surface_points(gt)
    pred_surf = get_surface_points(pred)
    if len(gt_surf) == 0 or len(pred_surf) == 0:
        return 0.0

    # Directed distances: from GT to pred and vice versa
    dists = []
    for pts, other in [(gt_surf, pred_surf), (pred_surf, gt_surf)]:
        for p in pts:
            diff = other - p
            dists.append(np.sqrt(np.min(np.sum(diff * diff, axis=1))))

    if not dists:
        return 0.0
    return float(np.percentile(dists, 95))


def load_image_as_binary(path):
    """Load a PNG as a binary mask (any positive value becomes foreground)."""
    img = np.array(Image.open(path).convert('L'))
    return (img > 0).astype(np.uint8)


def main():
    print("Using bootstrap seeds:", BOOTSTRAP_SEEDS)

    # Gather prediction files
    pred_files = sorted([f for f in os.listdir(PRED_DIR) if f.endswith('.png')])
    if not pred_files:
        print("No prediction PNG files found in", PRED_DIR, file=sys.stderr)
        sys.exit(1)

    # Debug: print unique values of first prediction
    sample_pred = os.path.join(PRED_DIR, pred_files[0])
    sample_img = np.array(Image.open(sample_pred).convert('L'))
    print(f"Sample prediction file: {pred_files[0]}, unique pixel values: {np.unique(sample_img)}")

    # Load all cases and compute per-case metrics
    per_case = []          # list of dicts with all metrics
    case_names = []
    for fname in pred_files:
        pred_path = os.path.join(PRED_DIR, fname)
        gt_path = os.path.join(GT_DIR, fname)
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

    # Overall mean (no bootstrap) for reference
    overall_mean = {m: np.mean([d[m] for d in per_case]) for m in metric_names}

    # Bootstrap resampling
    bootstrap_means = {m: [] for m in metric_names}
    for seed in BOOTSTRAP_SEEDS:
        np.random.seed(seed)
        random.seed(seed)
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
    with open(OUTPUT_CSV, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Case'] + [m.upper() for m in metric_names])
        for name, data in zip(case_names, per_case):
            writer.writerow([name] + [data[m] for m in metric_names])
        writer.writerow(['OVERALL_MEAN'] + [overall_mean[m] for m in metric_names])

    # Save bootstrap summary
    with open(OUTPUT_SUMMARY, 'w') as f:
        f.write(f"Bootstrap mean ± std (seeds: {BOOTSTRAP_SEEDS})\n")
        f.write("Metric\tMean\tStd\n")
        for m in metric_names:
            f.write(f"{m.upper()}\t{bootstrap_stats[m]['mean']:.6f}\t{bootstrap_stats[m]['std']:.6f}\n")
        f.write("\nOverall mean (all cases, no bootstrap)\n")
        f.write("Metric\tMean\n")
        for m in metric_names:
            f.write(f"{m.upper()}\t{overall_mean[m]:.6f}\n")

    print(f"\nPer-case metrics saved to: {OUTPUT_CSV}")
    print(f"Bootstrap summary saved to: {OUTPUT_SUMMARY}")


if __name__ == '__main__':
    main()