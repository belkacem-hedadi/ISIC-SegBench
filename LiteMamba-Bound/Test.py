import torch
import pytorch_lightning as pl
import numpy as np
from torch.utils.data import DataLoader, Dataset
from DataLoader import *
from Metrics import *
from NAC_Loss import *
from Model.LiteMamba_Bound import litemamba_bound
import os

# ============ CONFIGURATION ============
YEAR = '2018'                
DATA_ROOT = '/mnt/c/Users/Utilisateur/Desktop/ISIC_2018'
WORK_DIR = './work_dirs'      
# The best checkpoint filename will be something like "ckpt0.8954_wo_all.ckpt"
# You need to replace the placeholder below with the actual filename.
CHECKPOINT_PATH = os.path.join(WORK_DIR, f'isic{YEAR}', 'ckpt0.9038_wo_all.ckpt')  # <-- CHANGE THIS
# =======================================

# Lightning module 
class Segmentor(pl.LightningModule):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)

    def test_step(self, batch, batch_idx):
        image, y_true = batch
        y_pred = self.model(image)
        loss = NAC_LossS(self.device)(y_true, y_pred)
        dice_score = dice(y_true, y_pred)
        iou_score = jaccard(y_true, y_pred)
        precision_score = precision(y_true, y_pred)
        recall_score = recall(y_true, y_pred)
        metrics = {
            "Test Dice": dice_score,
            "Test IoU": iou_score,
            "Test Precision": precision_score,
            "Test Recall": recall_score,
            "Test Loss": loss
        }
        self.log_dict(metrics, prog_bar=True)
        return metrics

def bootstrap_evaluation(model, test_dataset, seeds, device, output_dir):
    """
    Perform bootstrap inference on test dataset.
    model: trained model (already loaded with best checkpoint)
    test_dataset: ISICDataset with split='test'
    seeds: list of random seeds for bootstrap sampling
    device: cuda/cpu
    output_dir: directory to save results
    Returns: dict with individual results and mean_std
    """
    model.eval()
    results = {}
    all_metrics = {metric: [] for metric in ['Dice', 'IoU', 'HD95', 'Accuracy', 'Precision', 'Recall', 'Specificity']}

    for seed in seeds:
        print(f"\n--- Bootstrap seed {seed} ---")
        rng = np.random.default_rng(seed)
        n_samples = len(test_dataset)
        indices = rng.choice(n_samples, size=n_samples, replace=True)
        # Custom Dataset wrapper that returns items by index
        class BootstrapDataset(Dataset):
            def __init__(self, dataset, indices):
                self.dataset = dataset
                self.indices = indices
            def __len__(self):
                return len(self.indices)
            def __getitem__(self, idx):
                return self.dataset[self.indices[idx]]

        boot_dataset = BootstrapDataset(test_dataset, indices)
        boot_loader = DataLoader(boot_dataset, batch_size=1, num_workers=4, shuffle=False)

        # Collect predictions and ground truths
        preds = []
        gts = []
        with torch.no_grad():
            for image, y_true in boot_loader:
                image = image.to(device)
                y_pred = model(image)
                preds.append(y_pred.cpu())
                gts.append(y_true.cpu())

        # Concatenate all predictions and ground truths
        y_pred = torch.cat(preds, dim=0)   # (N, C, H, W)
        y_true = torch.cat(gts, dim=0)     # (N, 1, H, W)

        # Compute metrics using existing functions
        dice_val = dice(y_true, y_pred).item()
        iou_val = jaccard(y_true, y_pred).item()
        acc_val = accuracy(y_true, y_pred).item()
        prec_val = precision(y_true, y_pred).item()
        rec_val = recall(y_true, y_pred).item()
        spec_val = specificity(y_true, y_pred).item()
        hd95_val = hausdorff95(y_true, y_pred)

        results[seed] = {
            'Dice': dice_val,
            'IoU': iou_val,
            'HD95': hd95_val,
            'Accuracy': acc_val,
            'Precision': prec_val,
            'Recall': rec_val,
            'Specificity': spec_val
        }
        all_metrics['Dice'].append(dice_val)
        all_metrics['IoU'].append(iou_val)
        all_metrics['HD95'].append(hd95_val)
        all_metrics['Accuracy'].append(acc_val)
        all_metrics['Precision'].append(prec_val)
        all_metrics['Recall'].append(rec_val)
        all_metrics['Specificity'].append(spec_val)

    # Compute mean and sample std (ddof=1)
    mean_std = {}
    for metric, values in all_metrics.items():
        mean_val = np.mean(values)
        std_val = np.std(values, ddof=1)
        mean_std[metric] = (mean_val, std_val)

    # Save individual results and mean_std to file
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'mean_std_metrics.txt'), 'w') as f:
        f.write("Bootstrap Inference Results\n")
        f.write("===========================\n\n")
        f.write(f"Number of bootstrap runs: {len(seeds)}\n")
        f.write(f"Seeds: {seeds}\n")
        f.write(f"Bootstrap sample size: {len(test_dataset)}\n\n")
        f.write("Individual Bootstrap Results\n")
        f.write("============================\n\n")
        for seed, res in results.items():
            f.write(f"Seed {seed}:\n")
            for metric, val in res.items():
                f.write(f"{metric}: {val:.6f}\n")
            f.write("\n")
        f.write("Final Mean ± Sample Standard Deviation\n")
        f.write("======================================\n\n")
        for metric, (mean_val, std_val) in mean_std.items():
            f.write(f"{metric:<12}: {mean_val:.6f} ± {std_val:.6f}\n")

    # Also print to console
    print("\n" + "="*50)
    print("FINAL BOOTSTRAP TEST RESULTS")
    print("="*50)
    print(f"{'Metric':<12} {'Mean ± Std':>20}")
    print("-"*50)
    for metric, (mean_val, std_val) in mean_std.items():
        print(f"{metric:<12} {mean_val:.6f} ± {std_val:.6f}")
    print("-"*50)
    print(f"Seeds: {seeds}")
    print(f"Bootstrap runs: {len(seeds)}")
    print(f"Bootstrap sample size: {len(test_dataset)}")
    print("="*50)

    return results, mean_std

# Main execution
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Load model with best checkpoint
    model = litemamba_bound().to(device)
    # Load checkpoint (using the Lightning module)
    segmentor = Segmentor.load_from_checkpoint(CHECKPOINT_PATH, model=model, map_location=device)
    model = segmentor.model.to(device)
    model.eval()

    # Test dataset
    test_dataset = ISICDataset(DATA_ROOT, YEAR, split='test', transform=False)

    # Bootstrap seeds
    BOOTSTRAP_SEEDS = [42, 123, 456, 789, 2024]

    # Output directory for results
    output_dir = os.path.join(WORK_DIR, f'isic{YEAR}', 'bootstrap_results')
    os.makedirs(output_dir, exist_ok=True)

    # Run bootstrap evaluation
    bootstrap_evaluation(model, test_dataset, BOOTSTRAP_SEEDS, device, output_dir)