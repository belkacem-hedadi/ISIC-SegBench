import numpy as np
from scipy.ndimage import distance_transform_edt, binary_erosion

try:
    import medpy.metric.binary as mpb
    HAS_MEDPY = True
except ImportError:
    HAS_MEDPY = False
    print("⚠ Warning: medpy not installed. HD95 will not be computed.")
    print("  Install with: pip install medpy")


def dice_coeff(pred, target, smooth=1e-5):
    pred = (pred > 0.5).float()
    intersection = (pred * target).sum()
    return (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)


def mIoU(pred, target):
    pred = (pred > 0.5).float()
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection + 1e-5) / (union + 1e-5)



def compute_accuracy(pred, target):
    """Pixel-wise accuracy."""
    pred_bin = pred > 0.5
    correct = (pred_bin == target.bool()).sum().float()
    total = target.numel()
    return (correct / total).item()


def compute_precision(pred, target):
    """Precision = TP / (TP + FP)"""
    pred_bin = pred > 0.5
    tp = (pred_bin & target.bool()).sum().float()
    fp = (pred_bin & ~target.bool()).sum().float()
    if tp + fp == 0:
        return 0.0
    return (tp / (tp + fp)).item()


def compute_recall(pred, target):
    """Recall = TP / (TP + FN)"""
    pred_bin = pred > 0.5
    tp = (pred_bin & target.bool()).sum().float()
    fn = (~pred_bin & target.bool()).sum().float()
    if tp + fn == 0:
        return 0.0
    return (tp / (tp + fn)).item()


def compute_specificity(pred, target):
    """Specificity = TN / (TN + FP)"""
    pred_bin = pred > 0.5
    tn = (~pred_bin & ~target.bool()).sum().float()
    fp = (pred_bin & ~target.bool()).sum().float()
    if tn + fp == 0:
        return 0.0
    return (tn / (tn + fp)).item()




def compute_hd95(pred, target, voxelspacing=None):
    """Compute 95% Hausdorff Distance using medpy if available."""
    # Convert to binary numpy arrays
    if hasattr(pred, 'cpu'):
        pred_np = (pred > 0.5).cpu().numpy().astype(np.bool_)
        target_np = (target > 0.5).cpu().numpy().astype(np.bool_)
    else:
        pred_np = (pred > 0.5).astype(np.bool_)
        target_np = (target > 0.5).astype(np.bool_)
        
    # Ensure non-empty
    sum_pred = np.sum(pred_np)
    sum_target = np.sum(target_np)
    
    if sum_pred == 0 and sum_target == 0:
        return 0.0
        
    if sum_pred == 0 or sum_target == 0:
        h, w = pred_np.shape[-2], pred_np.shape[-1]
        return float(np.sqrt(h**2 + w**2))

    if not HAS_MEDPY:
        pred_edge = pred_np ^ binary_erosion(pred_np)
        target_edge = target_np ^ binary_erosion(target_np)
        if not np.any(pred_edge): pred_edge = pred_np
        if not np.any(target_edge): target_edge = target_np
        spacing = voxelspacing if voxelspacing is not None else (1, 1)
        dt_target = distance_transform_edt(~target_edge, sampling=spacing)
        dist_pred_to_target = dt_target[pred_edge]
        dt_pred = distance_transform_edt(~pred_edge, sampling=spacing)
        dist_target_to_pred = dt_pred[target_edge]
        hd95_pred_to_target = np.percentile(dist_pred_to_target, 95)
        hd95_target_to_pred = np.percentile(dist_target_to_pred, 95)
        return float(max(hd95_pred_to_target, hd95_target_to_pred))

    try:
        return mpb.hd95(pred_np, target_np, voxelspacing=voxelspacing)
    except Exception as e:
        print(f"Warning: HD95 computation failed: {e}")
        pred_edge = pred_np ^ binary_erosion(pred_np)
        target_edge = target_np ^ binary_erosion(target_np)
        if not np.any(pred_edge): pred_edge = pred_np
        if not np.any(target_edge): target_edge = target_np
        spacing = voxelspacing if voxelspacing is not None else (1, 1)
        dt_target = distance_transform_edt(~target_edge, sampling=spacing)
        dist_pred_to_target = dt_target[pred_edge]
        dt_pred = distance_transform_edt(~pred_edge, sampling=spacing)
        dist_target_to_pred = dt_pred[target_edge]
        return float(max(np.percentile(dist_pred_to_target, 95), np.percentile(dist_target_to_pred, 95)))