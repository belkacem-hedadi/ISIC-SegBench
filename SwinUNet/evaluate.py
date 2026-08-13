import time
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

from config import DEVICE, BATCH_SIZE
from metrics import dice_coeff, mIoU, calculate_hd95, compute_accuracy_precision_recall_specificity


# ------------------------------------------------------------------
# UPDATED: Comprehensive evaluation function with all metrics
# ------------------------------------------------------------------
def evaluate_model_with_metrics(model, dataset, dataset_name="test"):
    model.eval()
    loader = DataLoader(dataset, batch_size=BATCH_SIZE)
    
    # Store per-image scores
    dice_scores = []
    iou_scores = []
    hd95_scores = []
    accuracy_scores = []
    precision_scores = []
    recall_scores = []
    specificity_scores = []
    
    all_images, all_masks, all_preds = [], [], []
    inference_times = []
    
    with torch.no_grad():
        for images, masks in tqdm(loader, desc=f"Evaluating {dataset_name}"):
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            
            # Measure inference time
            start_time = time.time()
            outputs = model(images)
            inference_times.append((time.time() - start_time) / images.shape[0])
            
            # Save samples for visualization
            if len(all_images) < 15:
                all_images.append(images.cpu())
                all_masks.append(masks.cpu())
                all_preds.append(outputs.cpu())
            
            # Calculate metrics per image
            for i in range(outputs.shape[0]):
                pred = outputs[i]
                target = masks[i]
                
                dice = dice_coeff(pred, target).item()
                iou = mIoU(pred, target).item()
                hd95 = calculate_hd95(pred, target)
                
                # New metrics
                acc, prec, rec, spec = compute_accuracy_precision_recall_specificity(pred, target)
                
                dice_scores.append(dice)
                iou_scores.append(iou)
                hd95_scores.append(hd95)
                accuracy_scores.append(acc)
                precision_scores.append(prec)
                recall_scores.append(rec)
                specificity_scores.append(spec)
    
    # Calculate averages and stds
    avg_dice = np.mean(dice_scores)
    avg_iou = np.mean(iou_scores)
    avg_hd95 = np.mean(hd95_scores)
    avg_acc = np.mean(accuracy_scores)
    avg_prec = np.mean(precision_scores)
    avg_rec = np.mean(recall_scores)
    avg_spec = np.mean(specificity_scores)
    
    std_dice = np.std(dice_scores)
    std_iou = np.std(iou_scores)
    std_hd95 = np.std(hd95_scores)
    std_acc = np.std(accuracy_scores)
    std_prec = np.std(precision_scores)
    std_rec = np.std(recall_scores)
    std_spec = np.std(specificity_scores)
    
    avg_inference_time = np.mean(inference_times) * 1000
    
    # Concatenate saved samples
    sample_images = torch.cat(all_images)[:15] if all_images else []
    sample_masks = torch.cat(all_masks)[:15] if all_masks else []
    sample_preds = torch.cat(all_preds)[:15] if all_preds else []
    
    metrics_dict = {
        'Dataset': dataset_name,
        'Dice': f"{avg_dice:.4f} ± {std_dice:.4f}",
        'mIoU': f"{avg_iou:.4f} ± {std_iou:.4f}",
        'HD95': f"{avg_hd95:.2f} ± {std_hd95:.2f}",
        'Accuracy': f"{avg_acc:.4f} ± {std_acc:.4f}",
        'Precision': f"{avg_prec:.4f} ± {std_prec:.4f}",
        'Recall': f"{avg_rec:.4f} ± {std_rec:.4f}",
        'Specificity': f"{avg_spec:.4f} ± {std_spec:.4f}",
        'Inference Time (ms)': f"{avg_inference_time:.2f}",
        'Samples': len(dice_scores)
    }
    
    return (avg_dice, avg_iou, avg_hd95, avg_acc, avg_prec, avg_rec, avg_spec,
            sample_images, sample_masks, sample_preds, metrics_dict)

# ------------------------------------------------------------------
# UPDATED: Bootstrap evaluation function (now returns all metrics)
# ------------------------------------------------------------------
def evaluate_bootstrap(model, dataset, batch_size=BATCH_SIZE, device=DEVICE):
    """
    Evaluate model on a given dataset (subset) and return mean of all metrics.
    Returns tuple: (dice, iou, hd95, accuracy, precision, recall, specificity)
    """
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    dice_scores = []
    iou_scores = []
    hd95_scores = []
    accuracy_scores = []
    precision_scores = []
    recall_scores = []
    specificity_scores = []
    
    with torch.no_grad():
        for images, masks in tqdm(loader, desc="Bootstrap eval", leave=False):
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            for i in range(outputs.shape[0]):
                pred = outputs[i]
                target = masks[i]
                dice = dice_coeff(pred, target).item()
                iou = mIoU(pred, target).item()
                hd95 = calculate_hd95(pred, target)
                acc, prec, rec, spec = compute_accuracy_precision_recall_specificity(pred, target)
                
                dice_scores.append(dice)
                iou_scores.append(iou)
                hd95_scores.append(hd95)
                accuracy_scores.append(acc)
                precision_scores.append(prec)
                recall_scores.append(rec)
                specificity_scores.append(spec)
    
    return (np.mean(dice_scores), np.mean(iou_scores), np.mean(hd95_scores),
            np.mean(accuracy_scores), np.mean(precision_scores),
            np.mean(recall_scores), np.mean(specificity_scores))
