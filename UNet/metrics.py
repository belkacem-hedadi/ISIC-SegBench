import torch
import numpy as np
from medpy.metric.binary import hd95 as medpy_hd95
from scipy.ndimage import distance_transform_edt, binary_erosion


# Metrics
def dice_coeff(pred, target):
    smooth = 1e-5
    pred = (pred > 0.5).float()
    intersection = (pred * target).sum()
    return (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)

def mIoU(pred, target):
    pred = (pred > 0.5).float()
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection + 1e-5) / (union + 1e-5)

def calculate_hd95(pred, target):
    """
    Calculate 95% Hausdorff Distance.
    pred and target are expected to be binary numpy arrays.
    """
    # Safely handle tensors if passed directly
    if torch.is_tensor(pred):
        pred = pred.cpu().numpy()
    if torch.is_tensor(target):
        target = target.cpu().numpy()

    # Ensure inputs are binary numpy arrays
    pred_bin = (pred > 0.5).astype(np.uint8)
    target_bin = (target > 0.5).astype(np.uint8)
    
    sum_pred = np.sum(pred_bin)
    sum_target = np.sum(target_bin)
    
    # Perfect True Negative
    if sum_pred == 0 and sum_target == 0:
        return 0.0
        
    # If one mask is empty, return the maximum possible distance (image diagonal)
    if sum_pred == 0 or sum_target == 0:
        h, w = pred_bin.shape[-2], pred_bin.shape[-1]
        return float(np.sqrt(h**2 + w**2))
    
    try:
        # Calculate HD95 using medpy
        hd = medpy_hd95(pred_bin, target_bin)
        return float(hd)
    except Exception as e:
        print(f"HD95 calculation warning: {e}. Falling back to SciPy distance transform.")
        # Fallback SciPy logic strictly using 1-pixel outer contours
        pred_bool = pred_bin.astype(bool)
        target_bool = target_bin.astype(bool)
        
        pred_edge = pred_bool ^ binary_erosion(pred_bool)
        target_edge = target_bool ^ binary_erosion(target_bool)
        
        if not np.any(pred_edge): pred_edge = pred_bool
        if not np.any(target_edge): target_edge = target_bool
        
        dt_target = distance_transform_edt(~target_edge)
        dist_pred_to_target = dt_target[pred_edge]
        
        dt_pred = distance_transform_edt(~pred_edge)
        dist_target_to_pred = dt_pred[target_edge]
        
        return float(max(np.percentile(dist_pred_to_target, 95), np.percentile(dist_target_to_pred, 95)))


def compute_per_image_metrics(pred, target):
    """
    Compute Dice, IoU, Accuracy, Precision, Recall, Specificity for a single image.
    pred and target are tensors or numpy arrays (binary or probabilities).
    Returns dict with metrics.
    """
    # Convert to numpy and binarize
    if torch.is_tensor(pred):
        pred = pred.cpu().numpy()
    if torch.is_tensor(target):
        target = target.cpu().numpy()
    
    # Ensure binary
    pred_bin = (pred > 0.5).astype(np.uint8)
    target_bin = (target > 0.5).astype(np.uint8)
    
    # Flatten
    pred_flat = pred_bin.flatten()
    target_flat = target_bin.flatten()
    
    # Confusion matrix values
    TP = np.sum((pred_flat == 1) & (target_flat == 1))
    FP = np.sum((pred_flat == 1) & (target_flat == 0))
    FN = np.sum((pred_flat == 0) & (target_flat == 1))
    TN = np.sum((pred_flat == 0) & (target_flat == 0))
    
    # Compute metrics with smoothing to avoid division by zero
    smooth = 1e-7
    dice = (2.0 * TP + smooth) / (2.0 * TP + FP + FN + smooth)
    iou = (TP + smooth) / (TP + FP + FN + smooth)
    accuracy = (TP + TN + smooth) / (TP + TN + FP + FN + smooth)
    precision = (TP + smooth) / (TP + FP + smooth)
    recall = (TP + smooth) / (TP + FN + smooth)  # sensitivity
    specificity = (TN + smooth) / (TN + FP + smooth)
    
    # HD95 (requires 2D arrays; we compute separately)
    # We'll compute HD95 outside this function because it's more expensive and needs 2D.
    return {
        'dice': dice,
        'iou': iou,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'specificity': specificity
    }