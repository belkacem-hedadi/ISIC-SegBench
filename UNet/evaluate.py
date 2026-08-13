import random
import torch
from torch.utils.data import DataLoader, Subset
import numpy as np

from config import DEVICE, BATCH_SIZE
from metrics import dice_coeff, mIoU, calculate_hd95, compute_per_image_metrics


# Comprehensive evaluation function
def evaluate_model(model, test_loader):
    model.eval()
    test_dice, test_iou, test_hd95 = 0.0, 0.0, 0.0
    hd95_valid_count = 0
    all_images, all_masks, all_preds = [], [], []
    
    with torch.no_grad():
        for images, masks in test_loader:
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            outputs = model(images)
            
            # Save samples for visualization
            if len(all_images) < 15:
                all_images.append(images.cpu())
                all_masks.append(masks.cpu())
                all_preds.append(outputs.cpu())
            
            # Calculate metrics per image
            for i in range(outputs.shape[0]):
                test_dice += dice_coeff(outputs[i], masks[i]).item()
                test_iou += mIoU(outputs[i], masks[i]).item()
                
                # Calculate HD95
                pred_np = outputs[i].squeeze().cpu().numpy()
                target_np = masks[i].squeeze().cpu().numpy()
                hd95_val = calculate_hd95(pred_np, target_np)
                if not np.isnan(hd95_val):
                    test_hd95 += hd95_val
                    hd95_valid_count += 1
    
    avg_dice = test_dice / len(test_loader.dataset)
    avg_iou = test_iou / len(test_loader.dataset)
    avg_hd95 = test_hd95 / hd95_valid_count if hd95_valid_count > 0 else np.nan
    
    # Concatenate saved samples
    sample_images = torch.cat(all_images)[:15]
    sample_masks = torch.cat(all_masks)[:15]
    sample_preds = torch.cat(all_preds)[:15]
    
    return avg_dice, avg_iou, avg_hd95, sample_images, sample_masks, sample_preds


def evaluate_all_metrics(model, loader):
    """
    Evaluate model on a DataLoader and return average of all metrics (Dice, IoU, HD95, Accuracy, Precision, Recall, Specificity)
    Also returns the arrays for std computation if needed.
    """
    model.eval()
    metrics_list = []
    hd95_list = []
    
    with torch.no_grad():
        for images, masks in loader:
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            outputs = model(images)
            
            for i in range(outputs.shape[0]):
                # Basic metrics
                m = compute_per_image_metrics(outputs[i], masks[i])
                metrics_list.append(m)
                
                # HD95
                pred_np = outputs[i].squeeze().cpu().numpy()
                target_np = masks[i].squeeze().cpu().numpy()
                hd = calculate_hd95(pred_np, target_np)
                hd95_list.append(hd)
    
    # Aggregate
    n = len(metrics_list)
    avg_metrics = {}
    for key in metrics_list[0].keys():
        vals = [m[key] for m in metrics_list]
        avg_metrics[key] = np.mean(vals)
        avg_metrics[key + '_std'] = np.std(vals, ddof=1)  # sample std
    
    # HD95: mean and std (ignoring NaN)
    valid_hd95 = [h for h in hd95_list if not np.isnan(h)]
    if valid_hd95:
        avg_metrics['hd95'] = np.mean(valid_hd95)
        avg_metrics['hd95_std'] = np.std(valid_hd95, ddof=1)
    else:
        avg_metrics['hd95'] = np.nan
        avg_metrics['hd95_std'] = np.nan
    
    return avg_metrics


def bootstrap_evaluate_all_metrics(model, dataset, num_runs=5, seeds=[42, 123, 456, 789, 2024], batch_size=BATCH_SIZE):
    """
    Perform bootstrap resampling and compute all metrics with mean ± std.
    Returns a dictionary with keys: metric_name -> (mean, std)
    """
    device = DEVICE
    model.eval()
    
    # Store per-run averaged metrics
    run_metrics = []  # each element is a dict with all metrics (averaged over bootstrap sample)
    run_hd95 = []     # store HD95 separately (per run average)
    
    for run_idx, seed in enumerate(seeds[:num_runs]):
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        
        n = len(dataset)
        indices = np.random.choice(n, size=n, replace=True)
        subset = Subset(dataset, indices)
        loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
        
        # Accumulate metrics for this bootstrap run
        per_img_metrics = []
        hd95_vals = []
        
        with torch.no_grad():
            for images, masks in loader:
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)
                for i in range(outputs.shape[0]):
                    m = compute_per_image_metrics(outputs[i], masks[i])
                    per_img_metrics.append(m)
                    
                    pred_np = outputs[i].squeeze().cpu().numpy()
                    target_np = masks[i].squeeze().cpu().numpy()
                    hd = calculate_hd95(pred_np, target_np)
                    hd95_vals.append(hd)
        
        # Average over this bootstrap sample
        avg_run = {}
        for key in per_img_metrics[0].keys():
            vals = [m[key] for m in per_img_metrics]
            avg_run[key] = np.mean(vals)
        
        # HD95 average (ignoring NaN)
        valid = [h for h in hd95_vals if not np.isnan(h)]
        avg_run['hd95'] = np.mean(valid) if valid else np.nan
        
        run_metrics.append(avg_run)
        run_hd95.append(avg_run['hd95'])
        print(f"Bootstrap run {run_idx+1} (seed={seed}): "
              f"Dice={avg_run['dice']:.4f}, IoU={avg_run['iou']:.4f}, "
              f"Acc={avg_run['accuracy']:.4f}, Prec={avg_run['precision']:.4f}, "
              f"Rec={avg_run['recall']:.4f}, Spec={avg_run['specificity']:.4f}, "
              f"HD95={avg_run['hd95']:.2f}")
    
    # Compute mean and std across bootstrap runs
    results = {}
    for key in run_metrics[0].keys():
        vals = [run[key] for run in run_metrics]
        if key == 'hd95':
            # handle possible NaN values across runs
            valid_vals = [v for v in vals if not np.isnan(v)]
            if valid_vals:
                results[key] = (np.mean(valid_vals), np.std(valid_vals, ddof=1))
            else:
                results[key] = (np.nan, np.nan)
        else:
            results[key] = (np.mean(vals), np.std(vals, ddof=1))
    
    return results

