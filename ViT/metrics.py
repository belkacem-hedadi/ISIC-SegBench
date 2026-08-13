import numpy as np
import scipy.ndimage


# Metrics
def calculate_metrics(pred, target):
    pred_bin = (pred > 0.5).float()
    
    # Dice coefficient
    intersection = (pred_bin * target).sum()
    dice = (2. * intersection) / (pred_bin.sum() + target.sum() + 1e-8)
    
    # IoU
    union = pred_bin.sum() + target.sum() - intersection
    iou = intersection / (union + 1e-8)
    
    return dice.item(), iou.item()

def compute_hd95(pred, target):
    """
    Compute 95th percentile Hausdorff Distance between two binary masks.
    pred and target are torch tensors of shape (1, H, W) or (H, W).
    Returns a float, or inf if one mask is empty.
    """
    # Convert to numpy boolean arrays
    pred_np = pred.squeeze().cpu().numpy().astype(bool)
    target_np = target.squeeze().cpu().numpy().astype(bool)
    
    sum_pred = np.sum(pred_np)
    sum_target = np.sum(target_np)
    
    if sum_pred == 0 and sum_target == 0:
        return 0.0

    # If either mask is empty, return a large number (or infinity) - we'll handle later
    if sum_pred == 0 or sum_target == 0:
        h, w = pred_np.shape[-2], pred_np.shape[-1]
        return float(np.sqrt(h**2 + w**2))

    pred_edge = pred_np ^ scipy.ndimage.binary_erosion(pred_np)
    target_edge = target_np ^ scipy.ndimage.binary_erosion(target_np)
    
    if not np.any(pred_edge): pred_edge = pred_np
    if not np.any(target_edge): target_edge = target_np
    
    # Distance transform from each pixel to the nearest foreground of the other mask
    # distance to target for each pred pixel
    dist_to_target = scipy.ndimage.distance_transform_edt(~target_edge)
    hd_AB = np.percentile(dist_to_target[pred_edge], 95)  # 95th percentile of distances from pred->target
    
    # distance to pred for each target pixel
    dist_to_pred = scipy.ndimage.distance_transform_edt(~pred_edge)
    hd_BA = np.percentile(dist_to_pred[target_edge], 95)  # 95th percentile of distances from target->pred
    
    return float(max(hd_AB, hd_BA))

def compute_additional_metrics(pred, target):
    """
    Compute Accuracy, Precision, Recall, Specificity.
    pred and target are torch tensors of shape (1, H, W) or (H, W).
    Returns a tuple (accuracy, precision, recall, specificity) as floats.
    """
    pred_bin = (pred > 0.5).float()
    target_bin = target.float()
    TP = (pred_bin * target_bin).sum()
    FP = (pred_bin * (1 - target_bin)).sum()
    FN = ((1 - pred_bin) * target_bin).sum()
    TN = ((1 - pred_bin) * (1 - target_bin)).sum()
    
    # Avoid division by zero
    eps = 1e-8
    accuracy = (TP + TN) / (TP + TN + FP + FN + eps)
    precision = TP / (TP + FP + eps)
    recall = TP / (TP + FN + eps)
    specificity = TN / (TN + FP + eps)
    
    return accuracy.item(), precision.item(), recall.item(), specificity.item()