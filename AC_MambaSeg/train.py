import os
import torch
import pytorch_lightning as pl
from metrics import iou_score, dice_score, dice_tversky_loss
from torch.utils.data import DataLoader, Subset
from models.AC_MambaSeg import AC_MambaSeg
import argparse
import numpy as np
import random
from scipy.spatial import cKDTree

from isic_dataset_isic2016 import ISIC2016Dataset
from isic_dataset_isic2017 import ISIC2017Dataset
from isic_dataset_isic2018 import ISIC2018Dataset

DATASETS = {
    "isic2016": ISIC2016Dataset,
    "isic2017": ISIC2017Dataset,
    "isic2018": ISIC2018Dataset,
}

# Lightning module
class Segmentor(pl.LightningModule):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)

    def _step(self, batch):
        image, y_true = batch
        y_pred = self.model(image)
        loss = dice_tversky_loss(y_pred, y_true)
        dice = dice_score(y_pred, y_true)
        iou = iou_score(y_pred, y_true)
        return loss, dice, iou

    def training_step(self, batch, batch_idx):
        loss, dice, iou = self._step(batch)
        metrics = {"loss": loss, "train_dice": dice, "train_iou": iou}
        self.log_dict(metrics, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, dice, iou = self._step(batch)
        metrics = {"val_loss":loss, "val_dice": dice, "val_iou": iou}
        self.log_dict(metrics, prog_bar=True)
        return metrics

    def test_step(self, batch, batch_idx):
        loss, dice, iou = self._step(batch)
        metrics = {"loss":loss, "test_dice": dice, "test_iou": iou}
        self.log_dict(metrics, prog_bar=True)
        return metrics

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max",
                                                         factor = 0.5, patience=5, verbose =True)
        lr_schedulers = {"scheduler": scheduler, "monitor": "val_dice"}
        return [optimizer], lr_schedulers


def hausdorff95(pred_mask, gt_mask):
    pred_points = np.argwhere(pred_mask > 0.5)
    gt_points = np.argwhere(gt_mask > 0.5)
    
    if len(pred_points) == 0 and len(gt_points) == 0:
        return 0.0 
    elif len(pred_points) == 0 or len(gt_points) == 0:
        return float(np.sqrt(pred_mask.shape[0]**2 + pred_mask.shape[1]**2))
        
    tree_pred = cKDTree(pred_points)
    tree_gt = cKDTree(gt_points)
    
    d_pred_to_gt, _ = tree_gt.query(pred_points)
    d_gt_to_pred, _ = tree_pred.query(gt_points)
    
    hd95_1 = np.percentile(d_pred_to_gt, 95)
    hd95_2 = np.percentile(d_gt_to_pred, 95)
    
    return float(max(hd95_1, hd95_2))


def compute_per_image_metrics(pred_logit, mask):
    """Compute all metrics for a single image.
    pred_logit: tensor (1, H, W) logits
    mask: tensor (1, H, W) binary ground truth
    Returns dict of scalar metrics."""
    # Convert to numpy
    pred_logit_np = pred_logit.squeeze().cpu().numpy()
    mask_np = mask.squeeze().cpu().numpy()
    # Sigmoid and threshold
    pred_prob = 1 / (1 + np.exp(-pred_logit_np))
    pred_bin = (pred_prob > 0.5).astype(np.uint8)
    mask_bin = (mask_np > 0.5).astype(np.uint8)
    
    # Flatten for confusion matrix
    pred_flat = pred_bin.flatten()
    mask_flat = mask_bin.flatten()
    
    TP = np.sum((pred_flat == 1) & (mask_flat == 1))
    FP = np.sum((pred_flat == 1) & (mask_flat == 0))
    TN = np.sum((pred_flat == 0) & (mask_flat == 0))
    FN = np.sum((pred_flat == 0) & (mask_flat == 1))
    
    epsilon = 1e-7
    dice = (2*TP + epsilon) / (2*TP + FP + FN + epsilon)
    iou = (TP + epsilon) / (TP + FP + FN + epsilon)
    acc = (TP + TN + epsilon) / (TP + TN + FP + FN + epsilon)
    prec = (TP + epsilon) / (TP + FP + epsilon)
    rec = (TP + epsilon) / (TP + FN + epsilon)
    spec = (TN + epsilon) / (TN + FP + epsilon)
    hd = hausdorff95(pred_bin, mask_bin)
    
    return {
        'dice': dice,
        'iou': iou,
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'specificity': spec,
        'hd95': hd
    }


def bootstrap_evaluation(model, test_dataset, device, seeds=[42, 123, 456, 789, 2024]):
    """Perform bootstrap inference on the test set with given seeds.
    Returns a dict with metric names as keys, each containing a list of values across runs."""
    results = {metric: [] for metric in ['dice', 'iou', 'accuracy', 'precision', 'recall', 'specificity', 'hd95']}
    
    for seed in seeds:
        # Set seeds for reproducibility
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        
        # Bootstrap sample: same number of images with replacement
        n_samples = len(test_dataset)
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        subset = Subset(test_dataset, indices)
        loader = DataLoader(subset, batch_size=1, shuffle=False, num_workers=0)  # single-thread for deterministic
        
        model.eval()
        all_metrics = {metric: [] for metric in results.keys()}
        
        with torch.no_grad():
            for images, masks in loader:
                images = images.to(device)
                masks = masks.to(device)
                pred_logits = model(images)
                # Compute metrics for this image
                metrics_img = compute_per_image_metrics(pred_logits[0], masks[0])
                for k, v in metrics_img.items():
                    all_metrics[k].append(v)
        
        # Average over images for this bootstrap run
        avg_metrics = {k: np.mean(v) for k, v in all_metrics.items()}
        for k, v in avg_metrics.items():
            results[k].append(v)
    
    # Compute mean and std over runs
    final = {}
    for k, values in results.items():
        final[k] = {'mean': np.mean(values), 'std': np.std(values, ddof=1)}  # sample std
    return final


def main(args):
    dataset_cls = DATASETS[args.dataset]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AC_MambaSeg().to(device)
    
    # Dataset & Data Loader
    train_dataset = dataset_cls(root_dir=args.data_path, split='train')
    val_dataset = dataset_cls(root_dir=args.data_path, split='val')
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, pin_memory=True, shuffle=True, num_workers=args.num_workers, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=1, num_workers=args.num_workers)

    # Training config
    os.makedirs(args.weight_path, exist_ok = True)
    check_point = pl.callbacks.model_checkpoint.ModelCheckpoint(args.weight_path, filename="ckpt{val_dice:0.4f}",
                                                                monitor="val_dice", mode = "max", save_top_k =1,
                                                                verbose=True, save_weights_only=True,
                                                                auto_insert_metric_name=False,)
    progress_bar = pl.callbacks.TQDMProgressBar()
    
    PARAMS = {
        "benchmark": True, 
        "enable_progress_bar" : True,
        "logger":True,
        "callbacks" : [check_point, progress_bar],
        "log_every_n_steps" : 1, 
        "num_sanity_val_steps": 0, 
        "max_epochs": args.epochs,
        "accelerator": "auto",
        "devices": 1 if torch.cuda.is_available() else None,
        "precision": 16 if torch.cuda.is_available() else 32,
    }
    
    trainer = pl.Trainer(**PARAMS)
    segmentor = Segmentor(model=model)

    # Training
    trainer.fit(segmentor, train_loader, val_loader)

    # Bootstrap Inference
    print("\nTraining completed. Starting bootstrap inference on test set...")
    
    # Load the best model from checkpoint
    best_model_path = check_point.best_model_path
    if best_model_path is None or not os.path.exists(best_model_path):
        print("Warning: Best model not found. Using current model weights.")
        best_model = model
    else:
        print(f"Loading best model from: {best_model_path}")
        best_model = AC_MambaSeg()
        checkpoint = torch.load(best_model_path, map_location=device)
        # Handle Lightning checkpoint format
        if 'state_dict' in checkpoint:
            state_dict = {}
            for k, v in checkpoint['state_dict'].items():
                if k.startswith('model.'):
                    state_dict[k[6:]] = v
                else:
                    state_dict[k] = v
            best_model.load_state_dict(state_dict)
        else:
            best_model.load_state_dict(checkpoint)
        best_model.to(device)
        best_model.eval()
    
    # Create test dataset
    test_dataset = dataset_cls(root_dir=args.data_path, split='test', transform=False)
    print(f"Test set size: {len(test_dataset)}")
    
    seeds = [42, 123, 456, 789, 2024]
    print(f"Running bootstrap with seeds: {seeds}")
    
    bootstrap_results = bootstrap_evaluation(best_model, test_dataset, device, seeds=seeds)
    
    # Print and save results
    print("\n=== Bootstrap Results (Mean ± Std over 5 runs) ===")
    output_lines = []
    for metric, stats in bootstrap_results.items():
        line = f"{metric}: {stats['mean']:.4f} ± {stats['std']:.4f}"
        print(line)
        output_lines.append(line)
    
    # Save to file
    output_file = args.output_metrics
    with open(output_file, 'w') as f:
        f.write("Bootstrap inference results (5 runs, seeds: " + str(seeds) + ")\n")
        f.write("Mean ± Sample Standard Deviation\n\n")
        for line in output_lines:
            f.write(line + "\n")
    print(f"\nResults saved to: {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True, choices=sorted(DATASETS.keys()), help='Which ISIC dataset to train on')
    parser.add_argument('--data_path', type=str, default=None, help='Path to dataset root (default: ./<dataset>, e.g. ./isic2016)')
    parser.add_argument('--weight_path', type=str, default=None, help='Path to save weights (default: ./weights_<dataset>)')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--num_workers', type=int, default=8, help='Number of workers')
    parser.add_argument('--output_metrics', type=str, default=None, help='Path to save final metrics (default: ./mean_std_metrics_<dataset>.txt)')
    
    args = parser.parse_args()
    if args.data_path is None:
        args.data_path = f'./{args.dataset}'
    if args.weight_path is None:
        args.weight_path = f'./weights_{args.dataset}'
    if args.output_metrics is None:
        args.output_metrics = f'./mean_std_metrics_{args.dataset}.txt'

    main(args)
