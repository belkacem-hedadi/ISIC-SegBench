import argparse
import os
import os.path as osp
import numpy as np
import torch
import mmcv
import gc
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint
from mmcv.utils import DictAction
from mmseg.datasets import build_dataset
from mmseg.models import build_segmentor
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from scipy.spatial.distance import directed_hausdorff
from medpy.metric.binary import hd95 as medpy_hd95
from tqdm import tqdm
import json
from torch.utils.data import Subset, DataLoader
from mmcv.parallel import collate as mmcv_collate
from functools import partial

import DAMamba  # register custom backbone

def compute_metrics(pred_2d, gt_2d, num_classes=2, ignore_index=255):
    """
    Compute Dice, IoU, Accuracy, Precision, Recall, Specificity, and HD95.
    pred_2d and gt_2d are 2D numpy arrays (H, W).
    All metrics (except HD95) are computed on flattened pixels.
    HD95 is computed on the original 2D binary masks.
    """
    # flatten for confusion matrix
    pred = pred_2d.flatten()
    gt = gt_2d.flatten()
    valid = gt != ignore_index
    pred = pred[valid]
    gt = gt[valid]
    if len(gt) == 0:
        return None

    cm = confusion_matrix(gt, pred, labels=range(num_classes))
    iou_per_class = []
    dice_per_class = []
    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        denom_iou = tp + fp + fn
        iou = tp / denom_iou if denom_iou > 0 else 0.0
        denom_dice = 2 * tp + fp + fn
        dice = 2 * tp / denom_dice if denom_dice > 0 else 0.0
        iou_per_class.append(iou)
        dice_per_class.append(dice)
    mIoU = np.mean(iou_per_class)
    mDice = np.mean(dice_per_class)
    acc = np.sum(np.diag(cm)) / np.sum(cm)

    if num_classes == 2:
        tp = cm[1, 1]; fp = cm[0, 1]; fn = cm[1, 0]; tn = cm[0, 0]
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    else:
        precision = precision_score(gt, pred, average='macro', labels=range(num_classes))
        recall = recall_score(gt, pred, average='macro', labels=range(num_classes))
        specificity = 0.0

    # --- HD95 on original 2D masks ---
    if num_classes == 2:
        pred_bin = (pred_2d == 1).astype(np.uint8)
        gt_bin = (gt_2d == 1).astype(np.uint8)
        try:
            hd = medpy_hd95(pred_bin, gt_bin, voxelspacing=None, connectivity=1)
        except Exception:
            # fallback using scipy (slower but works)
            if np.any(pred_bin) and np.any(gt_bin):
                pred_points = np.argwhere(pred_bin)
                gt_points = np.argwhere(gt_bin)
                hd = max(directed_hausdorff(pred_points, gt_points)[0],
                         directed_hausdorff(gt_points, pred_points)[0])
            else:
                hd = np.nan
    else:
        hd = np.nan

    return {
        'mDice': mDice,
        'mIoU': mIoU,
        'Accuracy': acc,
        'Precision': precision,
        'Recall': recall,
        'Specificity': specificity,
        'HD95': hd
    }

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('--num-bootstraps', type=int, default=5)
    parser.add_argument('--out', default='bootstrap_metrics.json')
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 123, 456, 789, 2024])
    parser.add_argument('--options', nargs='+', action=DictAction)
    return parser.parse_args()

def main():
    args = parse_args()
    cfg = mmcv.Config.fromfile(args.config)
    if args.options is not None:
        cfg.merge_from_dict(args.options)

    cfg.model.pretrained = None
    cfg.data.test.test_mode = True

    test_dataset = build_dataset(cfg.data.test)
    total_samples = len(test_dataset)
    print(f'Test dataset size: {total_samples}')

    cfg.model.train_cfg = None
    model = build_segmentor(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    model.CLASSES = checkpoint['meta'].get('CLASSES', test_dataset.CLASSES)
    model.PALETTE = checkpoint['meta'].get('PALETTE', test_dataset.PALETTE)
    model = MMDataParallel(model, device_ids=[0])
    model.eval()

    print("Preloading ground truth maps...")
    gt_seg_maps_list = list(test_dataset.get_gt_seg_maps())

    all_metrics = []

    for i in range(args.num_bootstraps):
        seed = args.seeds[i] if i < len(args.seeds) else np.random.randint(0, 10000)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        print(f"\n--- Bootstrap {i+1}/{args.num_bootstraps} (seed={seed}) ---")

        indices = np.random.choice(total_samples, size=total_samples, replace=True)
        bootstrap_dataset = Subset(test_dataset, indices)

        data_loader = DataLoader(
            bootstrap_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=1,  
            pin_memory=False,
            collate_fn=partial(mmcv_collate, samples_per_gpu=1)
        )

        # ---- MEMORY EFFICIENT EVALUATION ----
        metric_list = []
        
        with torch.no_grad():
            for idx, data in enumerate(tqdm(data_loader, desc=f"Inferring Bootstrap {i+1}")):
                # Run forward pass
                result = model(return_loss=False, **data)
                pred_2d = result[0]  # Get the 2D prediction map
                
                # Get corresponding GT based on bootstrap index
                gt_2d = gt_seg_maps_list[indices[idx]]
                
                # Compute metrics immediately and discard the arrays to save RAM
                metrics = compute_metrics(pred_2d, gt_2d, num_classes=cfg.model.decode_head.num_classes)
                if metrics is not None:
                    metric_list.append(metrics)
                
                # Free memory from this iteration
                del data, result, pred_2d, gt_2d
        # -------------------------------------

        avg_metrics = {}
        if metric_list:
            for key in metric_list[0].keys():
                values = [m[key] for m in metric_list if not np.isnan(m[key])]
                avg_metrics[key] = np.mean(values) if values else np.nan

        all_metrics.append(avg_metrics)
        print(f"Completed. mIoU: {avg_metrics.get('mIoU', 'N/A'):.4f}, "
              f"mDice: {avg_metrics.get('mDice', 'N/A'):.4f}, "
              f"HD95: {avg_metrics.get('HD95', 'N/A'):.2f}")

        # clean up
        del data_loader, bootstrap_dataset, metric_list
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Final mean & std
    print("\n+--------------------------+--------------------+--------------------+")
    print("| {:<24} | {:<18} | {:<18} |".format("Metric", "Mean", "Std"))
    print("+--------------------------+--------------------+--------------------+")

    final_mean = {}
    final_std = {}
    if all_metrics:
        for key in all_metrics[0].keys():
            values = [m[key] for m in all_metrics if not np.isnan(m[key])]
            final_mean[key] = np.mean(values)
            final_std[key] = np.std(values, ddof=1) if len(values) > 1 else 0.0
            if key == 'HD95':
                print("| {:<24} | {:<18.4f} | {:<18.4f} |".format(
                    key, final_mean[key], final_std[key]))
            else:
                print("| {:<24} | {:<18.4f} | {:<18.4f} |".format(
                    key, final_mean[key] * 100, final_std[key] * 100))
    print("+--------------------------+--------------------+--------------------+")

    if args.out:
        with open(args.out, 'w') as f:
            json.dump({
                'mean': final_mean,
                'std': final_std,
                'bootstraps': all_metrics
            }, f, indent=2)
        print(f"\nResults saved to {args.out}")

if __name__ == '__main__':
    main()