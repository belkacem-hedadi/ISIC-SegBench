"""
SwinNet for ISIC2016 Skin Lesion Segmentation - Auto-detect folder structure
Adapted from: https://github.com/liuzywen/SwinNet
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # shared architecture modules

import torch

from config import DATA_ROOT, DEVICE, BATCH_SIZE, SAVE_PATH, MODELS_DIR, RESULTS_DIR, PRETRAINED_PATH
from dataset import prepare_data_splits
from model import SwinNet
from utils import calculate_model_complexity
from train import train_model
from evaluate import bootstrap_evaluation

# Create directories
os.makedirs(SAVE_PATH, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

print(f"Using device: {DEVICE}")
print(f"Data root: {DATA_ROOT}")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == '__main__':
    print("="*70)
    print("SwinNet - ISIC2016 Skin Lesion Segmentation")
    print("Using Official ISIC2016 Splits (Train/Test) + custom validation split")
    print("="*70)
    
    # Load data splits with auto-detection
    train_dataset, val_dataset, test_dataset = prepare_data_splits()
    
    if train_dataset is None or val_dataset is None:
        print("\n✗ ERROR: Could not load training or validation datasets!")
        print("Please check your ISIC2016 folder structure.")
        exit(1)
    
    print("\n" + "="*70)
    print("Dataset Statistics:")
    print("="*70)
    print(f"Training set: {len(train_dataset)} samples")
    print(f"Validation set: {len(val_dataset)} samples")
    if test_dataset:
        print(f"Test set: {len(test_dataset)} samples")
    else:
        print("Test set: Not found (will skip test evaluation)")
    
    # Build model
    print("\n" + "="*70)
    print("Building SwinNet model...")
    print("="*70)
    model = SwinNet()
    
    # Load pretrained weights if available
    if os.path.exists(PRETRAINED_PATH):
        try:
            model.load_pre(PRETRAINED_PATH)
            print(f"✓ Loaded pretrained Swin Transformer weights from {PRETRAINED_PATH}")
        except Exception as e:
            print(f"⚠ Warning: Could not load pretrained weights: {e}")
            print("  Training from scratch...")
    else:
        print(f"⚠ Warning: Pretrained weights not found at {PRETRAINED_PATH}")
        print("  Training from scratch...")
    
    model = model.to(DEVICE)
    
    # Calculate and display model complexity
    print()
    params_m, flops_g, macs_g = calculate_model_complexity(model)
    
    # Train model
    model, history, best_dice, best_epoch = train_model(model, train_dataset, val_dataset, test_dataset)
    
    # Load best model for final evaluation
    print("\n" + "="*70)
    print("Loading best model for final evaluation...")
    print("="*70)
    checkpoint = torch.load(os.path.join(MODELS_DIR, 'best_swinnet.pth'))
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✓ Loaded best model from epoch {checkpoint['epoch']}")
    print(f"  Best validation Dice: {checkpoint['dice']:.4f}")
    print(f"  Best validation IoU: {checkpoint['iou']:.4f}")
    
    # Bootstrap evaluation on test set if available
    if test_dataset:
        print("\n" + "="*70)
        print("BOOTSTRAP EVALUATION ON TEST SET")
        print("="*70)
        
        # Run bootstrapped inference with 5 seeds
        seeds = [42, 123, 456, 789, 2024]
        (mean_dice, std_dice, mean_iou, std_iou, mean_hd95, std_hd95,
         mean_acc, std_acc, mean_prec, std_prec, mean_rec, std_rec,
         mean_spec, std_spec,
         all_dice, all_iou, all_hd95, all_accuracy, all_precision, all_recall, all_specificity) = \
            bootstrap_evaluation(model, test_dataset, seeds=seeds, batch_size=BATCH_SIZE, device=DEVICE)
        
        # Print final aggregated results
        print("\n" + "="*70)
        print("FINAL BOOTSTRAP RESULTS (Mean ± Std over 5 bootstraps)")
        print("="*70)
        print(f"Dice Coefficient: {mean_dice:.4f} ± {std_dice:.4f}")
        print(f"mIoU:            {mean_iou:.4f} ± {std_iou:.4f}")
        if mean_hd95 is not None:
            print(f"HD95:            {mean_hd95:.4f} ± {std_hd95:.4f}")
        else:
            print("HD95:            N/A (medpy not installed or computation failed)")
        print(f"Accuracy:        {mean_acc:.4f} ± {std_acc:.4f}")
        print(f"Precision:       {mean_prec:.4f} ± {std_prec:.4f}")
        print(f"Recall:          {mean_rec:.4f} ± {std_rec:.4f}")
        print(f"Specificity:     {mean_spec:.4f} ± {std_spec:.4f}")
        print("="*70)
        
        # Save results to file
        with open(os.path.join(RESULTS_DIR, 'mean_std_metrics.txt'), 'w') as f:
            f.write("="*50 + "\n")
            f.write("SwinNet - ISIC2016 Bootstrap Metrics (Mean ± Std)\n")
            f.write("="*50 + "\n")
            f.write(f"Seeds used: {seeds}\n")
            f.write(f"Number of bootstrap samples: {len(seeds)}\n")
            f.write(f"Test set size: {len(test_dataset)}\n")
            f.write("\n")
            f.write("="*50 + "\n")
            f.write("PERFORMANCE METRICS (Mean ± Sample Std)\n")
            f.write("="*50 + "\n")
            f.write(f"Dice Coefficient: {mean_dice:.4f} ± {std_dice:.4f}\n")
            f.write(f"mIoU:            {mean_iou:.4f} ± {std_iou:.4f}\n")
            if mean_hd95 is not None:
                f.write(f"HD95:            {mean_hd95:.4f} ± {std_hd95:.4f}\n")
            else:
                f.write("HD95:            N/A (medpy not installed or computation failed)\n")
            f.write(f"Accuracy:        {mean_acc:.4f} ± {std_acc:.4f}\n")
            f.write(f"Precision:       {mean_prec:.4f} ± {std_prec:.4f}\n")
            f.write(f"Recall:          {mean_rec:.4f} ± {std_rec:.4f}\n")
            f.write(f"Specificity:     {mean_spec:.4f} ± {std_spec:.4f}\n")
            f.write("\n")
            f.write("Individual bootstrap results:\n")
            for i, seed in enumerate(seeds):
                f.write(f"  Seed {seed}: Dice={all_dice[i]:.4f}, IoU={all_iou[i]:.4f}, ")
                if all_hd95[i] is not None:
                    f.write(f"HD95={all_hd95[i]:.4f}, ")
                else:
                    f.write("HD95=N/A, ")
                f.write(f"Acc={all_accuracy[i]:.4f}, Prec={all_precision[i]:.4f}, "
                        f"Rec={all_recall[i]:.4f}, Spec={all_specificity[i]:.4f}\n")
        
        print(f"\n✓ Bootstrap metrics saved to {os.path.join(RESULTS_DIR, 'mean_std_metrics.txt')}")
    else:
        print("\n⚠ Test set not available, skipping bootstrap evaluation.")
    
    print(f"\n✓ Best model saved to {os.path.join(MODELS_DIR, 'best_swinnet.pth')}")
    print("\n" + "="*70)
    print("Training and bootstrap evaluation complete!")
    print("="*70)
