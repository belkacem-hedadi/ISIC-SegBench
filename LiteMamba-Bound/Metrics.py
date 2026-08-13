import torch
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_erosion

def dice(y_true, y_pred, smooth=1e-4):
    y_pred = torch.argmax(y_pred, dim=1, keepdim=True)
    intersection = torch.sum(y_true * y_pred, dim=[1, 2, 3])
    cardinality = torch.sum(y_true + y_pred, dim=[1, 2, 3])
    return torch.mean((2. * intersection + smooth) / (cardinality + smooth), dim=0)

def jaccard(y_true, y_pred, smooth=1e-4):
    y_pred = torch.argmax(y_pred, dim=1, keepdim=True)
    intersection = torch.sum(y_true * y_pred, dim=[1, 2, 3])
    union = torch.sum(y_true + y_pred, dim=[1, 2, 3]) - intersection
    return torch.mean((intersection + smooth) / (union + smooth), dim=0)

def precision(y_true, y_pred, smooth=1e-4):
    y_pred = torch.argmax(y_pred, dim=1, keepdim=True)
    TP = torch.sum(y_true * y_pred, dim=[1, 2, 3])
    FP = torch.sum((1 - y_true) * y_pred, dim=[1, 2, 3])
    return torch.mean((TP + smooth) / (TP + FP + smooth), dim=0)

def recall(y_true, y_pred, smooth=1e-4):
    y_pred = torch.argmax(y_pred, dim=1, keepdim=True)
    TP = torch.sum(y_true * y_pred, dim=[1, 2, 3])
    FN = torch.sum(y_true * (1 - y_pred), dim=[1, 2, 3])
    return torch.mean((TP + smooth) / (TP + FN + smooth), dim=0)

def accuracy(y_true, y_pred, smooth=1e-4):
    y_pred = torch.argmax(y_pred, dim=1, keepdim=True)
    TP = torch.sum(y_true * y_pred, dim=[1, 2, 3])
    TN = torch.sum((1 - y_true) * (1 - y_pred), dim=[1, 2, 3])
    FP = torch.sum((1 - y_true) * y_pred, dim=[1, 2, 3])
    FN = torch.sum(y_true * (1 - y_pred), dim=[1, 2, 3])
    return torch.mean((TP + TN + smooth) / (TP + TN + FP + FN + smooth), dim=0)

def specificity(y_true, y_pred, smooth=1e-4):
    y_pred = torch.argmax(y_pred, dim=1, keepdim=True)
    TN = torch.sum((1 - y_true) * (1 - y_pred), dim=[1, 2, 3])
    FP = torch.sum((1 - y_true) * y_pred, dim=[1, 2, 3])
    return torch.mean((TN + smooth) / (TN + FP + smooth), dim=0)

def hausdorff95(y_true, y_pred, spacing=(1, 1)):
    """
    Compute the 95th percentile Surface Hausdorff distance between two binary masks.
    
    Args:
        y_true: (B, 1, H, W) tensor of ground truth (0/1)
        y_pred: (B, C, H, W) logits/probabilities, argmaxed to get binary prediction
    Returns:
        float: scalar average HD95 over the batch.
    """
    # 1. Argmax prediction and safely detach tensors to numpy
    if y_pred.shape[1] > 1:
        y_pred = torch.argmax(y_pred, dim=1, keepdim=True)
    else:
        y_pred = (y_pred > 0.5).long()

    y_true_np = y_true.detach().cpu().numpy().astype(np.uint8)
    y_pred_np = y_pred.detach().cpu().numpy().astype(np.uint8)
    
    hd95_list = []
    
    for i in range(y_true_np.shape[0]):
        gt = y_true_np[i, 0]
        pred = y_pred_np[i, 0]
        
        sum_gt = np.sum(gt)
        sum_pred = np.sum(pred)
        h, w = gt.shape
        max_dist = float(np.sqrt(h**2 + w**2))

        # 2. Correct Edge-Case Logic
        if sum_pred == 0 and sum_gt == 0:
            hd95_list.append(0.0)
            continue
        if sum_pred == 0 or sum_gt == 0:
            hd95_list.append(max_dist)
            continue

        # 3. Extract 1-pixel outer boundary contours
        gt_border = gt ^ binary_erosion(gt)
        pred_border = pred ^ binary_erosion(pred)

        # Safeguard if erosion wipes out very small single-pixel lesions
        if not np.any(gt_border): gt_border = gt
        if not np.any(pred_border): pred_border = pred

        # 4. Compute Euclidean distance transforms from contours
        dist_gt = distance_transform_edt(1 - gt_border, sampling=spacing)
        dist_pred = distance_transform_edt(1 - pred_border, sampling=spacing)

        # 5. Extract directed distances strictly along the boundary edges
        d_pred_to_gt = dist_gt[pred_border == 1]
        d_gt_to_pred = dist_pred[gt_border == 1]

        # 6. Calculate 95th percentile
        p95_pred_to_gt = np.percentile(d_pred_to_gt, 95)
        p95_gt_to_pred = np.percentile(d_gt_to_pred, 95)

        hd95_list.append(float(max(p95_pred_to_gt, p95_gt_to_pred)))

    return float(np.mean(hd95_list)) if hd95_list else 0.0