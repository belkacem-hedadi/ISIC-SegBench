import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, binary_erosion

try:
    from medpy.metric.binary import hd95 as medpy_hd95
    HAS_MEDPY = True
except ImportError:
    HAS_MEDPY = False


def accuracy(pred, target):
    pred_bin = (pred > 0.5).float()
    correct = (pred_bin == target).float().sum()
    return correct / pred.numel()

def precision(pred, target):
    pred_bin = (pred > 0.5).float()
    tp = (pred_bin * target).sum()
    fp = (pred_bin * (1 - target)).sum()
    return tp / (tp + fp + 1e-8)

def recall(pred, target):
    pred_bin = (pred > 0.5).float()
    tp = (pred_bin * target).sum()
    fn = ((1 - pred_bin) * target).sum()
    return tp / (tp + fn + 1e-8)

def specificity(pred, target):
    pred_bin = (pred > 0.5).float()
    tn = ((1 - pred_bin) * (1 - target)).sum()
    fp = (pred_bin * (1 - target)).sum()
    return tn / (tn + fp + 1e-8)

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
    # Handle PyTorch tensors safely if passed directly
    if torch.is_tensor(pred):
        pred = pred.cpu().numpy()
    if torch.is_tensor(target):
        target = target.cpu().numpy()

    # Ensure inputs are binary numpy arrays
    pred_bin = (pred > 0.5).astype(np.uint8)
    target_bin = (target > 0.5).astype(np.uint8)
    
    sum_pred = np.sum(pred_bin)
    sum_target = np.sum(target_bin)

    # True Negative case
    if sum_pred == 0 and sum_target == 0:
        return 0.0

    # Complete miss penalty (diagonal of image)
    if sum_pred == 0 or sum_target == 0:
        h, w = pred_bin.shape[-2], pred_bin.shape[-1]
        return float(np.sqrt(h**2 + w**2))

    if HAS_MEDPY:
        try:
            # Calculate HD95 using medpy
            hd = medpy_hd95(pred_bin, target_bin)
            return float(hd)
        except Exception as e:
            print(f"HD95 calculation warning: {e}")

    # Fallback computation on 1-pixel outer boundaries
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