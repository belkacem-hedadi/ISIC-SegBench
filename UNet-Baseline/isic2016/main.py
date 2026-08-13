import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # shared architecture modules

import warnings
import random
import torch
import numpy as np

from config import DEVICE, OUTPUT_DIR, VIS_DIR, MODELS_DIR
from train import train_model
from evaluate import bootstrap_evaluation

# Suppress warnings
warnings.filterwarnings("ignore")
print(f"Using device: {DEVICE}")

# Create directories for outputs
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(VIS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


# ---- MAIN: Train once, then bootstrap inference ----
if __name__ == "__main__":
    print("="*60)
    print("Starting Original U-Net training on ISIC 2016 dataset...")
    print("Using official training and test sets. Validation split from training (80/20).")
    print("Training will be performed ONCE with seed=42.")
    print("Then bootstrap evaluation with 5 seeds (inference only).")
    print("="*60)
    
    # Set fixed seed for training reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    
    # Train the model once
    model, history, test_loader = train_model()
    
    # Load the best model from training
    try:
        checkpoint = torch.load(f"{MODELS_DIR}/best_unet.pth")
        model.load_state_dict(checkpoint['model_state_dict'])
        print("Loaded best model for bootstrap evaluation.")
    except:
        print("Warning: Could not load best model, using current model for evaluation.")
    
    # Get model complexity from history
    params_m = history.get('params_m', 0)
    flops_g = history.get('flops_g', 0)
    macs_g = history.get('macs_g', 0)
    
    # ---- Bootstrap evaluation with 5 seeds ----
    print("\n--- Bootstrap evaluation (inference only) with 5 seeds ---")
    seed_list = [42, 123, 456, 789, 2024]
    results = bootstrap_evaluation(model, test_loader.dataset, seed_list)
    
    # Extract means and stds
    dice_mean, dice_std = results['dice']
    iou_mean, iou_std = results['iou']
    hd95_mean, hd95_std = results['hd95']
    acc_mean, acc_std = results['accuracy']
    prec_mean, prec_std = results['precision']
    recall_mean, recall_std = results['recall']
    spec_mean, spec_std = results['specificity']
    
    print("\n" + "="*60)
    print("FINAL BOOTSTRAP RESULTS (mean ± std over 5 seeds)")
    print("="*60)
    print(f"  Dice Coefficient: {dice_mean:.4f} ± {dice_std:.4f}")
    print(f"  mIoU:             {iou_mean:.4f} ± {iou_std:.4f}")
    if not np.isnan(hd95_mean):
        print(f"  HD95:             {hd95_mean:.2f} ± {hd95_std:.2f}")
    else:
        print("  HD95: N/A")
    print(f"  Accuracy:         {acc_mean:.4f} ± {acc_std:.4f}")
    print(f"  Precision:        {prec_mean:.4f} ± {prec_std:.4f}")
    print(f"  Recall:           {recall_mean:.4f} ± {recall_std:.4f}")
    print(f"  Specificity:      {spec_mean:.4f} ± {spec_std:.4f}")
    print(f"  Params (M):       {params_m:.2f}")
    print(f"  FLOPs (G):        {flops_g:.2f}")
    print(f"  MACs (G):         {macs_g:.2f}")
    print("="*60)
    
    # Save bootstrap summary
    with open(f"{OUTPUT_DIR}/bootstrap_metrics.txt", "w") as f:
        f.write("="*60 + "\n")
        f.write("BOOTSTRAP RESULTS (inference only, 5 seeds)\n")
        f.write("="*60 + "\n")
        f.write(f"Dice: {dice_mean:.4f} ± {dice_std:.4f}\n")
        f.write(f"mIoU: {iou_mean:.4f} ± {iou_std:.4f}\n")
        if not np.isnan(hd95_mean):
            f.write(f"HD95: {hd95_mean:.2f} ± {hd95_std:.2f}\n")
        else:
            f.write("HD95: N/A\n")
        f.write(f"Accuracy: {acc_mean:.4f} ± {acc_std:.4f}\n")
        f.write(f"Precision: {prec_mean:.4f} ± {prec_std:.4f}\n")
        f.write(f"Recall: {recall_mean:.4f} ± {recall_std:.4f}\n")
        f.write(f"Specificity: {spec_mean:.4f} ± {spec_std:.4f}\n")
        f.write(f"Params (M): {params_m:.2f}\n")
        f.write(f"FLOPs (G): {flops_g:.2f}\n")
        f.write(f"MACs (G): {macs_g:.2f}\n")
        f.write("\nPer-seed values:\n")
        for seed, d, iou, hd, acc, prec, recall, spec in results['per_seed']:
            f.write(f"  Seed {seed}: Dice={d:.4f}, IoU={iou:.4f}, HD95={hd:.2f}, "
                    f"Acc={acc:.4f}, Prec={prec:.4f}, Recall={recall:.4f}, Spec={spec:.4f}\n")
        f.write("="*60 + "\n")
    
    print(f"\nBootstrap summary saved to: {OUTPUT_DIR}/bootstrap_metrics.txt")
    print(f"All training outputs (model, plots) are in the '{OUTPUT_DIR}' directory.")
