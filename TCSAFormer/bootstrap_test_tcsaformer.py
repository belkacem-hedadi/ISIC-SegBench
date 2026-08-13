"""Bootstrap-resampled evaluation, matching bootstrap_test_spatialmamba.py /
bootstrap_test_mambavision.py: N resampled runs (with replacement) over the test
set, reporting mean +- std of Dice, IoU, Accuracy, Precision, Recall, Specificity,
and HD95. The metric math (compute_per_image_metrics / compute_hd95) is adapted
from bootstrap_test_spatialmamba.py, it's pure numpy/scipy on the predicted and
ground-truth masks and doesn't depend on mmengine at all.
"""
import argparse
import os
import json
import gc

import numpy as np
import torch
import cv2

from loader import binary_class
import albumentations as A
from albumentations.pytorch import ToTensorV2
from TCSAFormer.TCSAFormer import TCSAFormer

try:
    from monai.metrics import HausdorffDistanceMetric
    MONAI_AVAILABLE = True
except ImportError:
    MONAI_AVAILABLE = False
    print('monai not installed; HD95 will use the scipy distance transform fallback.')

from sklearn.metrics import confusion_matrix
from scipy.ndimage import distance_transform_edt, binary_erosion


def parse_args():
    parser = argparse.ArgumentParser(description='Bootstrap evaluation for TCSAFormer')
    parser.add_argument('--dataset', type=str, required=True, help='.../test, from prepare_isic.py')
    parser.add_argument('--model', type=str, required=True, help='checkpoint file')
    parser.add_argument('--work-dir', type=str, default='.', help='where to write the results JSON')
    parser.add_argument('--out', type=str, default='bootstrap_metrics.json')
    parser.add_argument('--num-bootstraps', type=int, default=5)
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 123, 456, 789, 2024])
    return parser.parse_args()


def get_transform():
    return A.Compose([
        A.Resize(256, 256),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])


# ---------- Metric functions ----------
def compute_per_image_metrics(pred_mask, gt_mask, num_classes=2):
    """Compute Dice, IoU, Accuracy, Precision, Recall, Specificity, HD95."""
    pred_flat = pred_mask.ravel()
    gt_flat = gt_mask.ravel()
    eps = 1e-7

    cm = confusion_matrix(gt_flat, pred_flat, labels=range(num_classes))
    ious, dices = [], []
    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        denom_iou = tp + fp + fn
        iou = tp / denom_iou if denom_iou > 0 else 0.0
        denom_dice = 2 * tp + fp + fn
        dice = 2 * tp / denom_dice if denom_dice > 0 else 0.0
        ious.append(iou)
        dices.append(dice)
    mIoU = np.mean(ious)
    mDice = np.mean(dices)
    acc = np.sum(np.diag(cm)) / np.sum(cm)

    tn, fp, fn, tp = cm.ravel()
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    specificity = (tn + eps) / (tn + fp + eps)
    pred_bin = (pred_mask == 1).astype(np.uint8)
    gt_bin = (gt_mask == 1).astype(np.uint8)
    hd95_val = compute_hd95(pred_bin, gt_bin)

    return {
        'mDice': mDice,
        'mIoU': mIoU,
        'Accuracy': acc,
        'Precision': precision,
        'Recall': recall,
        'Specificity': specificity,
        'HD95': hd95_val
    }


def compute_hd95(pred_bin, gt_bin):
    """Computes the 95th percentile of the Surface Hausdorff Distance memory efficiently."""
    if MONAI_AVAILABLE:
        pred_t = torch.from_numpy(pred_bin).unsqueeze(0).unsqueeze(0).float()
        gt_t = torch.from_numpy(gt_bin).unsqueeze(0).unsqueeze(0).float()
        metric = HausdorffDistanceMetric(percentile=95, include_background=False)
        metric(pred_t, gt_t)
        return metric.aggregate().item()
    else:
        pred_mask = pred_bin.astype(bool)
        gt_mask = gt_bin.astype(bool)

        
        sum_pred = np.sum(pred_mask)
        sum_gt = np.sum(gt_mask)

        if sum_pred == 0 and sum_gt == 0:
            return 0.0
        if sum_pred == 0 or sum_gt == 0:
            return float(np.sqrt(pred_mask.shape[0] ** 2 + pred_mask.shape[1] ** 2))

        pred_edge = pred_mask ^ binary_erosion(pred_mask)
        gt_edge = gt_mask ^ binary_erosion(gt_mask)

        if not np.any(pred_edge): pred_edge = pred_mask
        if not np.any(gt_edge): gt_edge = gt_mask

        dt_gt = distance_transform_edt(~gt_edge)
        distances_pred_to_gt = dt_gt[pred_edge]

        dt_pred = distance_transform_edt(~pred_edge)
        distances_gt_to_pred = dt_pred[gt_edge]

        hd95_pred_to_gt = np.percentile(distances_pred_to_gt, 95)
        hd95_gt_to_pred = np.percentile(distances_gt_to_pred, 95)

        return float(max(hd95_pred_to_gt, hd95_gt_to_pred))


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    test_files = sorted(os.listdir(os.path.join(args.dataset, 'images')))
    total_samples = len(test_files)
    print(f'Test dataset size: {total_samples}')

    test_dataset = binary_class(args.dataset, test_files, get_transform())

    model = TCSAFormer()
    model_w = torch.load(args.model, map_location=device)
    model.load_state_dict(model_w)
    model = model.to(device)
    model.eval()

    # Run inference once, reuse the predictions across all bootstrap resamples -
    # the model doesn't change between resamples, only which images get counted.
    all_preds, all_gts = [], []
    with torch.no_grad():
        for img, mask, image_id in test_dataset:
            img_t = img.unsqueeze(0).float().to(device)
            pred = model(img_t)
            pred = torch.sigmoid(pred)
            pred = (pred >= 0.5).float()
            pred_np = pred.squeeze().cpu().numpy().astype(np.uint8)
            gt_np = (mask.squeeze().cpu().numpy() >= 0.5).astype(np.uint8)
            all_preds.append(pred_np)
            all_gts.append(gt_np)

    seeds = args.seeds[:args.num_bootstraps]
    if len(seeds) < args.num_bootstraps:
        import time
        for _ in range(args.num_bootstraps - len(seeds)):
            seeds.append(int(time.time() * 1000) % 100000)

    all_run_metrics = []
    for run_idx in range(args.num_bootstraps):
        seed = seeds[run_idx]
        print(f"\n--- Bootstrap run {run_idx + 1}/{args.num_bootstraps} (seed={seed}) ---")
        rng = np.random.RandomState(seed)
        indices = rng.choice(total_samples, size=total_samples, replace=True)

        metric_list = []
        for idx in indices:
            m = compute_per_image_metrics(all_preds[idx], all_gts[idx], num_classes=2)
            metric_list.append(m)

        avg_metrics = {}
        for key in metric_list[0].keys():
            values = [m[key] for m in metric_list if not np.isnan(m[key])]
            avg_metrics[key] = np.mean(values) if values else np.nan
        all_run_metrics.append(avg_metrics)
        print(f"  Run metrics: {avg_metrics}")
        gc.collect()

    print("\n+--------------------------+--------------------+--------------------+")
    print("| {:<24} | {:<18} | {:<18} |".format("Metric", "Mean", "Std"))
    print("+--------------------------+--------------------+--------------------+")

    final_mean, final_std = {}, {}
    for key in all_run_metrics[0].keys():
        values = [m[key] for m in all_run_metrics if not np.isnan(m[key])]
        final_mean[key] = np.mean(values) if values else np.nan
        final_std[key] = np.std(values, ddof=1) if len(values) > 1 else 0.0
        if key == 'HD95':
            print("| {:<24} | {:<18.4f} | {:<18.4f} |".format(key, final_mean[key], final_std[key]))
        else:
            print("| {:<24} | {:<18.4f} | {:<18.4f} |".format(key, final_mean[key] * 100, final_std[key] * 100))
    print("+--------------------------+--------------------+--------------------+")

    os.makedirs(args.work_dir, exist_ok=True)
    out_path = os.path.join(args.work_dir, args.out)
    with open(out_path, 'w') as f:
        json.dump({
            'num_bootstraps': args.num_bootstraps,
            'seeds': seeds,
            'mean': final_mean,
            'std': final_std,
            'runs': all_run_metrics
        }, f, indent=4)
    print(f"\nSaved bootstrap results to: {out_path}")


if __name__ == '__main__':
    main()
