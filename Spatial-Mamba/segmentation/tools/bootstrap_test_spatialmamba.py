# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import os
import os.path as osp
import sys
import random
import json
import gc
import numpy as np
import torch
from torch.utils.data import Subset, DataLoader
from mmengine.config import Config, DictAction
from mmengine.runner import load_checkpoint
from mmengine.dataset import pseudo_collate

# This registers mmseg transforms (PackSegInputs, etc.)
import mmseg
from mmseg.utils import register_all_modules
# CRITICAL: explicitly import transforms to register them with mmengine
import mmseg.datasets.transforms  # noqa: F401
from mmseg.registry import DATASETS, MODELS

# Register all mmseg modules manually before accessing models or datasets
register_all_modules(True)

# Add parent directory to path for custom modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import model      # registers MM_SpatialMamba
import datasets   # registers ISIC dataset classes

# Optional HD95 (monai or scipy fallback)
try:
    from monai.metrics import HausdorffDistanceMetric
    MONAI_AVAILABLE = True
except ImportError:
    MONAI_AVAILABLE = False
    print('monai not installed; HD95 will use highly optimized scipy distance transform fallback.')

from sklearn.metrics import confusion_matrix
from scipy.ndimage import distance_transform_edt, binary_erosion


def parse_args():
    parser = argparse.ArgumentParser(
        description='Bootstrap inference for Spatial-Mamba (like test.py but with bootstrapping)')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument(
        '--work-dir',
        help='if specified, the evaluation metric results will be dumped '
             'into the directory as json')
    parser.add_argument(
        '--out',
        type=str,
        default='bootstrap_metrics.json',
        help='output JSON file for mean/std results')
    parser.add_argument(
        '--num-bootstraps',
        type=int,
        default=5,
        help='number of bootstrap samples')
    parser.add_argument(
        '--seeds',
        nargs='+',
        type=int,
        default=[42, 123, 456, 789, 2024],
        help='seeds for each bootstrap run')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher (ignored for now)')
    parser.add_argument(
        '--local_rank', '--local-rank', type=int, default=0,
        help='local rank for distributed (ignored)')
    return parser.parse_args()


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

    if num_classes == 2:
        tn, fp, fn, tp = cm.ravel()
        precision = (tp + eps) / (tp + fp + eps)
        recall = (tp + eps) / (tp + fn + eps)
        specificity = (tn + eps) / (tn + fp + eps)
        pred_bin = (pred_mask == 1).astype(np.uint8)
        gt_bin = (gt_mask == 1).astype(np.uint8)
        hd95_val = compute_hd95(pred_bin, gt_bin)
    else:
        precision = recall = specificity = hd95_val = np.nan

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
        
        if not np.any(pred_mask) or not np.any(gt_mask):
            return float('inf')
        
        # Isolate boundaries using morphological XOR to compute surface metrics
        pred_edge = pred_mask ^ binary_erosion(pred_mask)
        gt_edge = gt_mask ^ binary_erosion(gt_mask)
        
        # Prevent edge vanishing if target mask objects are exceptionally thin/small
        if not np.any(pred_edge): pred_edge = pred_mask
        if not np.any(gt_edge): gt_edge = gt_mask
        
        # Distance map from prediction contours to ground-truth contours
        dt_gt = distance_transform_edt(~gt_edge)
        distances_pred_to_gt = dt_gt[pred_edge]
        
        # Distance map from ground-truth contours to prediction contours
        dt_pred = distance_transform_edt(~pred_edge)
        distances_gt_to_pred = dt_pred[gt_edge]
        
        hd95_pred_to_gt = np.percentile(distances_pred_to_gt, 95)
        hd95_gt_to_pred = np.percentile(distances_gt_to_pred, 95)
        
        return float(max(hd95_pred_to_gt, hd95_gt_to_pred))


def main():
    args = parse_args()

    # Load config
    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    # Work directory
    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])

    # ---------- Test Pipeline Corrections ----------
    crop_size = (256, 256)
    if 'test_dataloader' in cfg:
        pipeline = cfg.test_dataloader.dataset.pipeline
        for trans in pipeline:
            if trans['type'] == 'Resize':
                trans['keep_ratio'] = False
                trans['scale'] = crop_size
                print(f"Forced test_dataloader Resize to keep_ratio=False, scale={crop_size}")
            if trans['type'] == 'LoadAnnotations':
                trans.pop('reduce_zero_label', None)
                print("Removed 'reduce_zero_label' from LoadAnnotations in test pipeline")
            if trans['type'] == 'PackSegInputs':
                trans['type'] = 'mmseg.PackSegInputs'
                print("Prefixed PackSegInputs with 'mmseg.' to help registry lookup")

    # Build dataset
    test_dataset_cfg = cfg.test_dataloader.dataset
    test_dataset = DATASETS.build(test_dataset_cfg)
    total_samples = len(test_dataset)
    print(f'Test dataset size: {total_samples}')

    # Build model and load weights
    model = MODELS.build(cfg.model)
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()

    # Distribute bootstrap configurations
    seeds = args.seeds[:args.num_bootstraps]
    if len(seeds) < args.num_bootstraps:
        import time
        for _ in range(args.num_bootstraps - len(seeds)):
            seeds.append(int(time.time() * 1000) % 100000)

    all_run_metrics = []

    for run_idx in range(args.num_bootstraps):
        seed = seeds[run_idx]
        print(f"\n--- Bootstrap run {run_idx+1}/{args.num_bootstraps} (seed={seed}) ---")

        # Configuration seeds
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        # Sampling sequence with replacements
        indices = np.random.choice(total_samples, size=total_samples, replace=True).tolist()
        boot_dataset = Subset(test_dataset, indices)

        dataloader = DataLoader(
            boot_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            collate_fn=pseudo_collate,
            pin_memory=False
        )

        all_preds, all_gts = [], []
        with torch.no_grad():
            for batch in dataloader:
                # model.test_step natively unpacks data preprocessor pipelines
                outputs = model.test_step(batch)
                
                # Extract processed inferences and references
                pred = outputs[0].pred_sem_seg.data.squeeze(0).cpu().numpy().astype(np.uint8)
                gt = batch['data_samples'][0].gt_sem_seg.data.squeeze(0).cpu().numpy().astype(np.uint8)
                
                all_preds.append(pred)
                all_gts.append(gt)

        # Parse metrics out for each sample evaluation loop
        metric_list = []
        for p, g in zip(all_preds, all_gts):
            m = compute_per_image_metrics(p, g, num_classes=cfg.model.decode_head.num_classes)
            if m is not None:
                metric_list.append(m)

        avg_metrics = {}
        if metric_list:
            for key in metric_list[0].keys():
                values = [m[key] for m in metric_list if not np.isnan(m[key])]
                avg_metrics[key] = np.mean(values) if values else np.nan

        all_run_metrics.append(avg_metrics)
        print(f"  Run metrics: {avg_metrics}")

        # Cycle garbage clean routines to preserve systems memory bounds
        del dataloader, boot_dataset, all_preds, all_gts, metric_list
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Tabulate structural summary reports
    print("\n+--------------------------+--------------------+--------------------+")
    print("| {:<24} | {:<18} | {:<18} |".format("Metric", "Mean", "Std"))
    print("+--------------------------+--------------------+--------------------+")

    final_mean = {}
    final_std = {}
    if all_run_metrics:
        for key in all_run_metrics[0].keys():
            values = [m[key] for m in all_run_metrics if not np.isnan(m[key])]
            if len(values) == 0:
                final_mean[key] = np.nan
                final_std[key] = np.nan
            else:
                final_mean[key] = np.mean(values)
                final_std[key] = np.std(values, ddof=1) if len(values) > 1 else 0.0
            
            if key == 'HD95':
                print("| {:<24} | {:<18.4f} | {:<18.4f} |".format(
                    key, final_mean[key], final_std[key]))
            else:
                print("| {:<24} | {:<18.4f} | {:<18.4f} |".format(
                    key, final_mean[key] * 100, final_std[key] * 100))
    print("+--------------------------+--------------------+--------------------+")

    os.makedirs(cfg.work_dir, exist_ok=True)
    out_path = osp.join(cfg.work_dir, args.out)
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