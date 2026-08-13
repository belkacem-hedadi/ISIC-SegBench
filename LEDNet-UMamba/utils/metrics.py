"""Segmentation evaluation metrics: Dice, mIoU, HD95, accuracy, precision, recall, specificity."""
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, jaccard_score
from scipy import ndimage

def compute_metrics(pred, true):
    """
    pred, true: numpy arrays of shape (N, H, W) with values 0/1.
    Returns dict with: Dice, mIoU, HD95, Accuracy, Precision, Recall, Specificity.
    """
    pred_flat = pred.flatten()
    true_flat = true.flatten()

    # Dice
    intersection = np.sum(pred_flat * true_flat)
    dice = (2. * intersection) / (np.sum(pred_flat) + np.sum(true_flat) + 1e-7)

    # mIoU (Jaccard)
    iou = jaccard_score(true_flat, pred_flat, average='binary', zero_division=0)

    # HD95: per-image 95th percentile Hausdorff distance
    hd95_list = []
    for i in range(pred.shape[0]):
        p = (pred[i] > 0.5).astype(np.uint8)
        t = (true[i] > 0.5).astype(np.uint8)
        
        sum_p = np.sum(p)
        sum_t = np.sum(t)
        
        if sum_p == 0 and sum_t == 0:
            hd95_list.append(0.0)
        elif sum_p == 0 or sum_t == 0:
            hd95_list.append(float(np.sqrt(p.shape[0]**2 + p.shape[1]**2)))
        else:
            p_border = p ^ ndimage.binary_erosion(p)
            t_border = t ^ ndimage.binary_erosion(t)
            
            dist_t = ndimage.distance_transform_edt(1 - t_border)
            dist_p = ndimage.distance_transform_edt(1 - p_border)
            
            d_p_to_t = dist_t[p_border == 1]
            d_t_to_p = dist_p[t_border == 1]
            
            p95_p_to_t = np.percentile(d_p_to_t, 95)
            p95_t_to_p = np.percentile(d_t_to_p, 95)
            
            hd = float(max(p95_p_to_t, p95_t_to_p))
            hd95_list.append(hd)
            
    hd95 = np.mean(hd95_list) if hd95_list else 0.0

    # Accuracy
    acc = accuracy_score(true_flat, pred_flat)

    # Precision, Recall
    prec = precision_score(true_flat, pred_flat, zero_division=0)
    rec = recall_score(true_flat, pred_flat, zero_division=0)

    # Specificity = TN / (TN + FP)
    tn = np.sum((true_flat == 0) & (pred_flat == 0))
    fp = np.sum((true_flat == 0) & (pred_flat == 1))
    specificity = tn / (tn + fp + 1e-7)

    return {
        'Dice': dice,
        'mIoU': iou,
        'HD95': hd95,
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'Specificity': specificity
    }