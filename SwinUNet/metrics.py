import numpy as np
import scipy.ndimage  # for fast distance transform

from config import IMAGE_SIZE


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

# ------------------------------------------------------------------
# FAST HD95 IMPLEMENTATION using distance transform (O(N) per mask)
# ------------------------------------------------------------------
def calculate_hd95(pred_mask, gt_mask):
    """
    Calculate HD95 (Hausdorff Distance 95th percentile) efficiently.
    Uses scipy.ndimage.distance_transform_edt to avoid O(n²) pairwise loops.
    """
    # Convert to numpy arrays and threshold to binary
    pred_np = (pred_mask.squeeze().cpu().numpy() > 0.5).astype(np.uint8)
    gt_np = (gt_mask.squeeze().cpu().numpy() > 0.5).astype(np.uint8)
    
    # If both masks are empty, return 0
    if pred_np.sum() == 0 and gt_np.sum() == 0:
        return 0.0
    
    # If one mask is empty, return the maximum possible distance
    if pred_np.sum() == 0 or gt_np.sum() == 0:
        return float(np.sqrt(IMAGE_SIZE**2 + IMAGE_SIZE**2))
    
    pred_bool = pred_np.astype(bool)
    gt_bool = gt_np.astype(bool)
    
    pred_edge = pred_bool ^ scipy.ndimage.binary_erosion(pred_bool)
    gt_edge = gt_bool ^ scipy.ndimage.binary_erosion(gt_bool)
    
    if not np.any(pred_edge): pred_edge = pred_bool
    if not np.any(gt_edge): gt_edge = gt_bool
    
    # Compute distance transforms (Euclidean distance to nearest foreground pixel)
    # For each pixel in pred, distance to nearest GT foreground
    dist_to_gt = scipy.ndimage.distance_transform_edt(~gt_edge)
    # For each pixel in GT, distance to nearest pred foreground
    dist_to_pred = scipy.ndimage.distance_transform_edt(~pred_edge)
    
    # Extract distances only at the foreground pixels of the opposite mask
    hd_ab = np.percentile(dist_to_gt[pred_edge], 95)  # pred -> gt
    hd_ba = np.percentile(dist_to_pred[gt_edge], 95)  # gt -> pred
    
    # HD95 is the maximum of the two directed distances
    return float(max(hd_ab, hd_ba))

# ---------- NEW METRICS: Accuracy, Precision, Recall, Specificity ----------
def compute_accuracy_precision_recall_specificity(pred, target, threshold=0.5, eps=1e-7):
    """
    Compute per-image classification metrics from binary masks.
    Returns: accuracy, precision, recall, specificity
    """
    pred_bin = (pred > threshold).float().view(-1)
    target_bin = target.view(-1)
    
    TP = (pred_bin * target_bin).sum()
    FP = (pred_bin * (1 - target_bin)).sum()
    FN = ((1 - pred_bin) * target_bin).sum()
    TN = ((1 - pred_bin) * (1 - target_bin)).sum()
    
    accuracy = (TP + TN) / (TP + TN + FP + FN + eps)
    precision = TP / (TP + FP + eps)
    recall = TP / (TP + FN + eps)           # sensitivity
    specificity = TN / (TN + FP + eps)      # true negative rate
    
    return accuracy.item(), precision.item(), recall.item(), specificity.item()