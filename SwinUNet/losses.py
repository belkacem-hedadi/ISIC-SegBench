import torch.nn as nn


# Hybrid loss (Dice + BCE) with class weighting
class HybridLoss(nn.Module):
    def __init__(self, pos_weight=2.0):
        super().__init__()
        self.bce = nn.BCELoss()
        self.pos_weight = pos_weight
        
    def forward(self, pred, target):
        bce_loss = self.bce(pred, target)
        
        smooth = 1e-5
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        intersection = (pred_flat * target_flat).sum()
        denominator = (pred_flat.sum() + target_flat.sum())
        dice_loss = 1 - (2. * intersection + smooth) / (denominator + smooth)
        
        return bce_loss + self.pos_weight * dice_loss
