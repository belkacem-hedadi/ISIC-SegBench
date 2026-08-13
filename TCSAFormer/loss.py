import torch.nn as nn
import torch
import torch.nn.functional as F
import numpy as np


class DiceLoss_binary(nn.Module):
    def __init__(self, weight=None, size_average=True):
        super(DiceLoss_binary, self).__init__()

    def forward(self, inputs, targets, smooth=1):
        inputs = torch.sigmoid(inputs)
        inputs_flat = inputs.view(inputs.size(0), -1)
        targets_flat = targets.view(targets.size(0), -1)
        intersection = (inputs_flat * targets_flat).sum()
        dice = (2. * intersection + smooth) / (inputs_flat.sum() + targets_flat.sum() + smooth)
        return 1 - dice


class DiceLoss_multi(nn.Module):
    def __init__(self, weight=None, size_average=True):
        super(DiceLoss_multi, self).__init__()

    def forward(self, inputs, targets, smooth=1, num_classes=3):
        # inputs: raw model output, shape (N, num_classes, H, W)
        inputs = torch.sigmoid(inputs)

        # targets arrive as (N, H, W) with a class index per pixel; convert to one-hot
        targets_one_hot = F.one_hot(targets.long(), num_classes=num_classes)  # (N, H, W, num_classes)
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()  # (N, num_classes, H, W)

        dice_loss = 0.0

        for class_index in range(num_classes):
            input_class = inputs[:, class_index, :, :]
            target_class = targets_one_hot[:, class_index, :, :]

            input_class_flat = input_class.view(input_class.size(0), -1)
            target_class_flat = target_class.view(target_class.size(0), -1)

            intersection = (input_class_flat * target_class_flat).sum()
            dice_score = (2. * intersection + smooth) / (input_class_flat.sum() + target_class_flat.sum() + smooth)

            dice_loss += (1 - dice_score)

        dice_loss /= num_classes

        return dice_loss


class IoU_binary(nn.Module):
    def __init__(self, weight=None, size_average=True):
        super(IoU_binary, self).__init__()

    def forward(self, inputs, targets, smooth=1):
        inputs = torch.sigmoid(inputs)

        inputs_flat = inputs.view(inputs.size(0), -1)
        targets_flat = targets.view(targets.size(0), -1)
        intersection = (inputs_flat * targets_flat).sum()
        total = (inputs_flat + targets_flat).sum()
        union = total - intersection

        IoU = (intersection + smooth) / (union + smooth)

        return IoU


class DiceLoss_multiple(nn.Module):
    def __init__(self, weight=None, size_average=True):
        super(DiceLoss_multiple, self).__init__()
        self.sfx = nn.Softmax(dim=1)

    def binary_dice(self, inputs, targets, smooth=1):
        inputs_flat = inputs.view(inputs.size(0), -1)
        targets_flat = targets.view(targets.size(0), -1)
        intersection = (inputs_flat * targets_flat).sum()
        dice = (2. * intersection + smooth) / (inputs_flat.sum() + targets_flat.sum() + smooth)

        return 1 - dice

    def forward(self, ipts, gt):
        ipts = self.sfx(ipts)
        c = ipts.shape[1]
        sum_loss = 0
        for i in range(c):
            tmp_inputs = ipts[:, i]
            tmp_gt = gt[:, i]
            tmp_loss = self.binary_dice(tmp_inputs, tmp_gt)
            sum_loss += tmp_loss
        return sum_loss / c


class IoU_multiple(nn.Module):
    """Multi-class IoU via a confusion matrix. Not used by the ISIC binary-segmentation
    workflow (train.py only ever builds DiceLoss_binary / IoU_binary), so the
    confusion-matrix dependency is only imported here, lazily, if this class is
    actually instantiated - the original module-level import of
    pytorch_lightning.metrics.ConfusionMatrix ran on every import of this file, and
    that API was removed from pytorch_lightning years ago, so it broke `from loss import *`
    for everyone regardless of which loss they used.
    """
    def __init__(self, weight=None, size_average=True):
        super(IoU_multiple, self).__init__()
        self.sfx = nn.Softmax(dim=1)
        from torchmetrics import ConfusionMatrix
        self.cfs = ConfusionMatrix(task='multiclass', num_classes=3)

    def forward(self, inputs, targets, smooth=1):
        inputs = self.sfx(inputs)
        c = inputs.shape[1]
        inputs = torch.max(inputs, 1).indices.cpu()
        targets = torch.max(targets, 1).indices.cpu()
        cfsmat = self.cfs(inputs, targets).numpy()

        sum_iou = 0
        for i in range(c):
            tp = cfsmat[i, i]
            fp = np.sum(cfsmat[0:3, i]) - tp
            fn = np.sum(cfsmat[i, 0:3]) - tp

            tmp_iou = tp / (fp + fn + tp)
            sum_iou += tmp_iou

        return sum_iou / c
