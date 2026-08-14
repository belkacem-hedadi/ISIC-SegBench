import torch
from model import ScaleFusionNet
from data_preparation import get_loaders
import numpy as np
import os
import argparse
from scipy.ndimage import distance_transform_edt, binary_erosion

# --------------------------
# Metrics 
# --------------------------
def dice_score(pred, target, smooth=1e-6):
    pred = (pred > 0.5).float()
    target = (target > 0.5).float()
    intersection = (pred * target).sum()
    return (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)

def iou_score(pred, target, smooth=1e-6):
    pred = (pred > 0.5).float()
    target = (target > 0.5).float()
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection + smooth) / (union + smooth)

def hausdorff95(pred, target, spacing=(1,1)):
    """
    Compute 95th percentile Surface Hausdorff distance between two binary masks.
    """
    pred_mask = (pred > 0.5).cpu().numpy().astype(bool)
    target_mask = (target > 0.5).cpu().numpy().astype(bool)
    
    sum_pred = np.sum(pred_mask)
    sum_target = np.sum(target_mask)
    
    # 1. Correct Edge Cases
    if sum_pred == 0 and sum_target == 0:
        return 0.0  # Perfect True Negative
    if sum_pred == 0 or sum_target == 0:
        return float(np.sqrt(pred_mask.shape[0]**2 + pred_mask.shape[1]**2))  # Total miss penalty

    # 2. Extract 1-pixel outer boundaries
    pred_edge = pred_mask ^ binary_erosion(pred_mask)
    target_edge = target_mask ^ binary_erosion(target_mask)

    if not np.any(pred_edge): pred_edge = pred_mask
    if not np.any(target_edge): target_edge = target_mask

    # 3. Distance transforms strictly along the boundary edges
    dt_target = distance_transform_edt(~target_edge, sampling=spacing)
    dist_pred_to_target = dt_target[pred_edge]

    dt_pred = distance_transform_edt(~pred_edge, sampling=spacing)
    dist_target_to_pred = dt_pred[target_edge]

    hd95_pred_to_target = np.percentile(dist_pred_to_target, 95)
    hd95_target_to_pred = np.percentile(dist_target_to_pred, 95)

    return float(max(hd95_pred_to_target, hd95_target_to_pred))

def accuracy(pred, target):
    pred = (pred > 0.5).float()
    target = (target > 0.5).float()
    correct = (pred == target).float().sum()
    total = pred.numel()
    return correct / total

def precision(pred, target, smooth=1e-6):
    pred = (pred > 0.5).float()
    target = (target > 0.5).float()
    tp = (pred * target).sum()
    fp = (pred * (1 - target)).sum()
    return (tp + smooth) / (tp + fp + smooth)

def recall(pred, target, smooth=1e-6):
    pred = (pred > 0.5).float()
    target = (target > 0.5).float()
    tp = (pred * target).sum()
    fn = ((1 - pred) * target).sum()
    return (tp + smooth) / (tp + fn + smooth)

def specificity(pred, target, smooth=1e-6):
    pred = (pred > 0.5).float()
    target = (target > 0.5).float()
    tn = ((1 - pred) * (1 - target)).sum()
    fp = (pred * (1 - target)).sum()
    return (tn + smooth) / (tn + fp + smooth)

def compute_metrics(pred, target):
    """
    pred, target: tensors of shape (B, 1, H, W) with values in [0,1]
    Returns dict of metrics (averaged over batch)
    """
    batch_size = pred.size(0)
    metrics = {
        'dice': 0.0,
        'iou': 0.0,
        'hd95': 0.0,
        'acc': 0.0,
        'prec': 0.0,
        'rec': 0.0,
        'spec': 0.0
    }
    for i in range(batch_size):
        p = pred[i, 0]  # (H, W)
        t = target[i, 0]
        metrics['dice'] += dice_score(p, t).item()
        metrics['iou'] += iou_score(p, t).item()
        metrics['hd95'] += hausdorff95(p, t)
        metrics['acc'] += accuracy(p, t).item()
        metrics['prec'] += precision(p, t).item()
        metrics['rec'] += recall(p, t).item()
        metrics['spec'] += specificity(p, t).item()
    for k in metrics:
        metrics[k] /= batch_size
    return metrics

def evaluate_metrics(model, loader, device):
    """Compute metrics over a DataLoader."""
    model.eval()
    metrics_accum = {
        'dice': 0.0, 'iou': 0.0, 'hd95': 0.0,
        'acc': 0.0, 'prec': 0.0, 'rec': 0.0, 'spec': 0.0
    }
    count = 0
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)
            outputs = torch.sigmoid(model(images))  # logits to probabilities
            batch_metrics = compute_metrics(outputs, masks)
            for k in metrics_accum:
                metrics_accum[k] += batch_metrics[k] * images.size(0)
            count += images.size(0)
    for k in metrics_accum:
        metrics_accum[k] /= count
    return metrics_accum

# ------------------
# Loss definition 
# ------------------
try:
    from losses import DiceBCELoss
except ImportError:
    # Define a Dice + BCE loss if the module is missing
    class DiceBCELoss(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bce = torch.nn.BCEWithLogitsLoss()  # expects logits
        def forward(self, pred, target):
            # pred: logits, target: [0,1]
            bce = self.bce(pred, target)
            # Dice loss: 1 - Dice
            prob = torch.sigmoid(pred)
            smooth = 1e-6
            intersection = (prob * target).sum()
            dice = (2. * intersection + smooth) / (prob.sum() + target.sum() + smooth)
            dice_loss = 1 - dice
            return bce + dice_loss

# --------------------------
# Training and Bootstrap
# --------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--year', type=int, choices=[2016, 2017, 2018], required=True,
                        help='ISIC dataset year')
    parser.add_argument('--root', type=str, default='./ISIC2018', help='Dataset root directory')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size (fixed to 8)')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs (fixed to 100)')
    args = parser.parse_args()

    # Enforce batch size and epochs
    BATCH_SIZE = 8
    NUM_EPOCHS = 100
    if args.batch_size != BATCH_SIZE:
        print(f"Warning: batch size overridden to {BATCH_SIZE} (required)")
    if args.epochs != NUM_EPOCHS:
        print(f"Warning: epochs overridden to {NUM_EPOCHS} (required)")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ScaleFusionNet().to(device)

    # Load data
    train_loader, val_loader, test_loader = get_loaders(args.root, args.year, batch_size=BATCH_SIZE)

    # Optimizer and loss
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = DiceBCELoss()

    # Output directory
    output_dir = f'work_dirs/model_isic{args.year}'
    os.makedirs(output_dir, exist_ok=True)
    best_val_dice = 0.0          # track best Dice (higher is better)
    best_model_path = os.path.join(output_dir, 'best_model.pth')

    # Training loop
    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_loss = 0.0
        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device)
            outputs = model(images)
            loss = criterion(outputs, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_train_loss = epoch_loss / len(train_loader)

        # Validation loss
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device)
                masks = masks.to(device)
                outputs = model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item()
        val_loss /= len(val_loader)

        # Compute validation metrics
        val_metrics = evaluate_metrics(model, val_loader, device)
        val_dice = val_metrics['dice']

        # Print epoch summary
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
        print(f"  Train Loss: {avg_train_loss:.4f}")
        print(f"  Val Loss:   {val_loss:.4f}")
        print(f"  Val Metrics: Dice={val_metrics['dice']:.4f}, mIoU={val_metrics['iou']:.4f}, "
              f"HD95={val_metrics['hd95']:.2f}, Acc={val_metrics['acc']:.4f}, "
              f"Prec={val_metrics['prec']:.4f}, Rec={val_metrics['rec']:.4f}, Spec={val_metrics['spec']:.4f}")

        # --- Save best model based on highest validation Dice ---
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(model.state_dict(), best_model_path)
            print(f"  *** Best model saved (val Dice: {best_val_dice:.4f}) ***")

    # Load best model for final test
    print("\nLoading best model for final evaluation...")
    model.load_state_dict(torch.load(best_model_path))
    model.eval()

    # --------------------------
    # Bootstrap Inference Evaluation
    # --------------------------
    print("\nStarting Bootstrap Inference...")
    bootstrap_seeds = [42, 123, 456, 789, 2024]
    test_size = len(test_loader.dataset)
    all_results = []  # list of dicts for each seed

    for seed in bootstrap_seeds:
        np.random.seed(seed)
        indices = np.random.choice(test_size, size=test_size, replace=True)
        bootstrap_dataset = Subset(test_loader.dataset, indices)
        bootstrap_loader = DataLoader(bootstrap_dataset, batch_size=BATCH_SIZE, shuffle=False)

        metrics_accum = {
            'dice': 0.0, 'iou': 0.0, 'hd95': 0.0,
            'acc': 0.0, 'prec': 0.0, 'rec': 0.0, 'spec': 0.0
        }
        count = 0
        with torch.no_grad():
            for images, masks in bootstrap_loader:
                images = images.to(device)
                masks = masks.to(device)
                outputs = torch.sigmoid(model(images))
                batch_metrics = compute_metrics(outputs, masks)
                for k in metrics_accum:
                    metrics_accum[k] += batch_metrics[k] * images.size(0)
                count += images.size(0)
        for k in metrics_accum:
            metrics_accum[k] /= count
        all_results.append(metrics_accum)
        print(f"  Bootstrap seed {seed} completed.")

    # Compute mean and std (ddof=1)
    metric_names = ['dice', 'iou', 'hd95', 'acc', 'prec', 'rec', 'spec']
    means = {}
    stds = {}
    for m in metric_names:
        values = [res[m] for res in all_results]
        means[m] = np.mean(values)
        stds[m] = np.std(values, ddof=1)

    # Save individual and aggregated results
    with open(os.path.join(output_dir, 'mean_std_metrics.txt'), 'w') as f:
        f.write("Bootstrap Inference Results\n")
        f.write("===========================\n\n")
        f.write(f"Number of bootstrap runs: {len(bootstrap_seeds)}\n")
        f.write(f"Seeds: {bootstrap_seeds}\n")
        f.write(f"Bootstrap sample size: {test_size}\n\n")
        f.write("Individual Bootstrap Results\n")
        f.write("============================\n\n")
        for i, seed in enumerate(bootstrap_seeds):
            f.write(f"Seed {seed}:\n")
            f.write(f"Dice: {all_results[i]['dice']:.6f}\n")
            f.write(f"mIoU: {all_results[i]['iou']:.6f}\n")
            f.write(f"HD95: {all_results[i]['hd95']:.6f}\n")
            f.write(f"Accuracy: {all_results[i]['acc']:.6f}\n")
            f.write(f"Precision: {all_results[i]['prec']:.6f}\n")
            f.write(f"Recall: {all_results[i]['rec']:.6f}\n")
            f.write(f"Specificity: {all_results[i]['spec']:.6f}\n\n")

        f.write("Final Mean ± Sample Standard Deviation\n")
        f.write("======================================\n\n")
        f.write(f"Dice:        {means['dice']:.6f} ± {stds['dice']:.6f}\n")
        f.write(f"mIoU:        {means['iou']:.6f} ± {stds['iou']:.6f}\n")
        f.write(f"HD95:        {means['hd95']:.6f} ± {stds['hd95']:.6f}\n")
        f.write(f"Accuracy:    {means['acc']:.6f} ± {stds['acc']:.6f}\n")
        f.write(f"Precision:   {means['prec']:.6f} ± {stds['prec']:.6f}\n")
        f.write(f"Recall:      {means['rec']:.6f} ± {stds['rec']:.6f}\n")
        f.write(f"Specificity: {means['spec']:.6f} ± {stds['spec']:.6f}\n")

    # Print to console
    print("\n" + "="*50)
    print("FINAL BOOTSTRAP TEST RESULTS")
    print("="*50)
    print(f"Dice        : {means['dice']:.6f} ± {stds['dice']:.6f}")
    print(f"mIoU        : {means['iou']:.6f} ± {stds['iou']:.6f}")
    print(f"HD95        : {means['hd95']:.6f} ± {stds['hd95']:.6f}")
    print(f"Accuracy    : {means['acc']:.6f} ± {stds['acc']:.6f}")
    print(f"Precision   : {means['prec']:.6f} ± {stds['prec']:.6f}")
    print(f"Recall      : {means['rec']:.6f} ± {stds['rec']:.6f}")
    print(f"Specificity : {means['spec']:.6f} ± {stds['spec']:.6f}")
    print(f"\nSeeds: {bootstrap_seeds}")
    print(f"Bootstrap runs: {len(bootstrap_seeds)}")
    print(f"Bootstrap sample size: {test_size}")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()