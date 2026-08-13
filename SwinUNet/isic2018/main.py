import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # shared architecture modules

import warnings
import random
import torch
from torch.utils.data import Subset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import DEVICE, BATCH_SIZE, OUTPUT_DIR, VIS_DIR, MODELS_DIR, RESULTS_DIR
from dataset import prepare_original_splits
from train import train_model
from evaluate import evaluate_model_with_metrics, evaluate_bootstrap

# Suppress warnings
warnings.filterwarnings("ignore")

print(f"Using device: {DEVICE}")
print(f"Baseline: Training from scratch (No pretrained weights)")

# Create directories for outputs
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(VIS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ------------------------------------------------------------------
# Main execution
# ------------------------------------------------------------------
if __name__ == "__main__":
    print("="*70)
    print("BASELINE Swin Transformer UNet - ISIC2018 Segmentation")
    print("Using ORIGINAL ISIC2018 Splits (Train/Val/Test)")
    print("="*70)
    
    # Load original splits
    train_dataset, val_dataset, test_dataset = prepare_original_splits()
    
    print("\n" + "="*70)
    print("Dataset Statistics:")
    print("="*70)
    print(f"Training set: {len(train_dataset)} samples")
    print(f"Validation set: {len(val_dataset)} samples")
    print(f"Test set: {len(test_dataset)} samples")
    
    print("\n" + "="*70)
    print("Training Baseline Model (from scratch)...")
    print("="*70)
    
    # Train model
    model, history, params_m, flops_g, macs_g = train_model(train_dataset, val_dataset)
    
    # Load best model
    checkpoint = torch.load(f"{MODELS_DIR}/best_swin_baseline.pth")
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"\nLoaded best model from epoch {checkpoint['epoch']+1}")
    print(f"Best validation Dice during training: {checkpoint['dice']:.4f}")
    print(f"Best validation IoU during training: {checkpoint['iou']:.4f}")
    
    print("\n" + "="*70)
    print("Comprehensive Evaluation on ORIGINAL SPLITS (full datasets)")
    print("="*70)
    
    # Evaluate on all three original splits
    splits = [
        ("train", train_dataset),
        ("val", val_dataset),
        ("test", test_dataset)
    ]
    
    all_metrics = []
    summary_results = []
    
    for split_name, dataset in splits:
        print(f"\nEvaluating on {split_name.upper()} set...")
        (dice, iou, hd95, acc, prec, rec, spec,
         images, masks, preds, metrics_dict) = evaluate_model_with_metrics(
            model, dataset, split_name
        )
        
        all_metrics.append(metrics_dict)
        
        # Store results for summary
        summary_results.append({
            'Split': split_name.upper(),
            'Dice': dice,
            'mIoU': iou,
            'HD95': hd95,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'Specificity': spec,
            'Samples': len(dataset)
        })
        
        print(f"  Dice: {dice:.4f}")
        print(f"  mIoU: {iou:.4f}")
        print(f"  HD95: {hd95:.2f}")
        print(f"  Accuracy: {acc:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall: {rec:.4f}")
        print(f"  Specificity: {spec:.4f}")
    
    # ------------------------------------------------------------------
    # Bootstrap inference on the test set with 5 different seeds
    # ------------------------------------------------------------------
    print("\n" + "="*70)
    print("BOOTSTRAP INFERENCE ON TEST SET (5 seeds)")
    print("="*70)
    
    seeds = [42, 123, 456, 789, 2024]
    bootstrap_results = []  # list of dicts with all metrics for each seed
    
    for seed in seeds:
        print(f"\nRunning bootstrap with seed {seed} ...")
        # Set all random seeds for reproducibility
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        
        # Generate bootstrap indices (sample with replacement)
        n = len(test_dataset)
        indices = np.random.choice(n, size=n, replace=True)
        bootstrap_subset = Subset(test_dataset, indices)
        
        # Evaluate on this bootstrap sample
        (dice_mean, iou_mean, hd95_mean,
         acc_mean, prec_mean, rec_mean, spec_mean) = evaluate_bootstrap(model, bootstrap_subset)
        
        bootstrap_results.append({
            'seed': seed,
            'dice': dice_mean,
            'iou': iou_mean,
            'hd95': hd95_mean,
            'accuracy': acc_mean,
            'precision': prec_mean,
            'recall': rec_mean,
            'specificity': spec_mean
        })
        print(f"  Seed {seed}: Dice={dice_mean:.4f}, mIoU={iou_mean:.4f}, HD95={hd95_mean:.2f}, "
              f"Acc={acc_mean:.4f}, Prec={prec_mean:.4f}, Rec={rec_mean:.4f}, Spec={spec_mean:.4f}")
    
    # Aggregate results: mean and sample std (ddof=1) for each metric
    dice_values = [r['dice'] for r in bootstrap_results]
    iou_values = [r['iou'] for r in bootstrap_results]
    hd95_values = [r['hd95'] for r in bootstrap_results]
    acc_values = [r['accuracy'] for r in bootstrap_results]
    prec_values = [r['precision'] for r in bootstrap_results]
    rec_values = [r['recall'] for r in bootstrap_results]
    spec_values = [r['specificity'] for r in bootstrap_results]
    
    mean_dice = np.mean(dice_values)
    std_dice = np.std(dice_values, ddof=1)
    mean_iou = np.mean(iou_values)
    std_iou = np.std(iou_values, ddof=1)
    mean_hd95 = np.mean(hd95_values)
    std_hd95 = np.std(hd95_values, ddof=1)
    mean_acc = np.mean(acc_values)
    std_acc = np.std(acc_values, ddof=1)
    mean_prec = np.mean(prec_values)
    std_prec = np.std(prec_values, ddof=1)
    mean_rec = np.mean(rec_values)
    std_rec = np.std(rec_values, ddof=1)
    mean_spec = np.mean(spec_values)
    std_spec = np.std(spec_values, ddof=1)
    
    print("\n" + "-"*50)
    print("BOOTSTRAP FINAL RESULTS (Mean ± Std across 5 seeds):")
    print(f"  Dice:        {mean_dice:.4f} ± {std_dice:.4f}")
    print(f"  mIoU:        {mean_iou:.4f} ± {std_iou:.4f}")
    print(f"  HD95:        {mean_hd95:.2f} ± {std_hd95:.2f}")
    print(f"  Accuracy:    {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"  Precision:   {mean_prec:.4f} ± {std_prec:.4f}")
    print(f"  Recall:      {mean_rec:.4f} ± {std_rec:.4f}")
    print(f"  Specificity: {mean_spec:.4f} ± {std_spec:.4f}")
    print("-"*50)
    
    # Save bootstrap results to file (including all metrics)
    with open(f'{RESULTS_DIR}/mean_std_metrics.txt', 'w') as f:
        f.write("="*60 + "\n")
        f.write("BOOTSTRAP INFERENCE RESULTS (Test Set)\n")
        f.write(f"Number of bootstrap resamples: {len(seeds)}\n")
        f.write(f"Seeds used: {seeds}\n")
        f.write("="*60 + "\n\n")
        f.write("Per-seed results:\n")
        for r in bootstrap_results:
            f.write(f"Seed {r['seed']}: Dice={r['dice']:.4f}, mIoU={r['iou']:.4f}, HD95={r['hd95']:.2f}, "
                    f"Acc={r['accuracy']:.4f}, Prec={r['precision']:.4f}, Rec={r['recall']:.4f}, Spec={r['specificity']:.4f}\n")
        f.write("\n" + "-"*60 + "\n")
        f.write("FINAL METRICS (Mean ± Sample Std):\n")
        f.write(f"  Dice:        {mean_dice:.4f} ± {std_dice:.4f}\n")
        f.write(f"  mIoU:        {mean_iou:.4f} ± {std_iou:.4f}\n")
        f.write(f"  HD95:        {mean_hd95:.2f} ± {std_hd95:.2f}\n")
        f.write(f"  Accuracy:    {mean_acc:.4f} ± {std_acc:.4f}\n")
        f.write(f"  Precision:   {mean_prec:.4f} ± {std_prec:.4f}\n")
        f.write(f"  Recall:      {mean_rec:.4f} ± {std_rec:.4f}\n")
        f.write(f"  Specificity: {mean_spec:.4f} ± {std_spec:.4f}\n")
        f.write("-"*60 + "\n")
    
    # Save per-seed results as CSV
    df_bootstrap = pd.DataFrame(bootstrap_results)
    df_bootstrap.to_csv(f'{RESULTS_DIR}/bootstrap_results.csv', index=False)
    
    # Save aggregated metrics as CSV
    summary_bootstrap = pd.DataFrame([
        {'Metric': 'Dice', 'Mean': mean_dice, 'Std': std_dice},
        {'Metric': 'mIoU', 'Mean': mean_iou, 'Std': std_iou},
        {'Metric': 'HD95', 'Mean': mean_hd95, 'Std': std_hd95},
        {'Metric': 'Accuracy', 'Mean': mean_acc, 'Std': std_acc},
        {'Metric': 'Precision', 'Mean': mean_prec, 'Std': std_prec},
        {'Metric': 'Recall', 'Mean': mean_rec, 'Std': std_rec},
        {'Metric': 'Specificity', 'Mean': mean_spec, 'Std': std_spec}
    ])
    summary_bootstrap.to_csv(f'{RESULTS_DIR}/bootstrap_mean_std.csv', index=False)
    
    # ------------------------------------------------------------------
    # Continue with existing summary plots
    # ------------------------------------------------------------------
    
    # Create final summary visualization
    plt.figure(figsize=(20, 10))
    
    # Plot 1: Model Complexity
    plt.subplot(2, 4, 1)
    complexity_metrics = ['Params (M)', 'FLOPs (G)', 'MACs (G)']
    complexity_values = [params_m, flops_g, macs_g]
    
    bars = plt.bar(complexity_metrics, complexity_values, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    plt.title('Model Complexity', fontsize=14, fontweight='bold')
    plt.ylabel('Value', fontsize=12)
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)
    
    # Add value labels
    for bar, val in zip(bars, complexity_values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{val:.2f}", ha='center', va='bottom', fontsize=11)
    
    # Plot 2-4: Metrics for each split (only Dice and mIoU, as before)
    colors = {'TRAIN': '#1f77b4', 'VAL': '#ff7f0e', 'TEST': '#2ca02c'}
    
    for idx, (split_name, color) in enumerate(colors.items()):
        split_results = next((r for r in summary_results if r['Split'] == split_name), None)
        if not split_results:
            continue
            
        plt.subplot(2, 4, idx + 2)
        
        metrics = ['Dice', 'mIoU']
        values = [split_results['Dice'], split_results['mIoU']]
        
        bars = plt.bar(metrics, values, color=color)
        plt.title(f'{split_name} Set', fontsize=14, fontweight='bold')
        plt.ylim(0, 1.0)
        plt.grid(True, axis='y', linestyle='--', alpha=0.7)
        
        for bar, val in zip(bars, values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f"{val:.4f}", ha='center', va='bottom', fontsize=11)
    
    # Plot 5: HD95 comparison
    plt.subplot(2, 4, 5)
    splits = [result['Split'] for result in summary_results]
    hd95_values = [result['HD95'] for result in summary_results]
    
    bars = plt.bar(splits, hd95_values, color=[colors[s] for s in splits])
    plt.title('HD95 Comparison (Lower is Better)', fontsize=14, fontweight='bold')
    plt.ylabel('HD95 (pixels)', fontsize=12)
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)
    
    for bar, val in zip(bars, hd95_values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{val:.1f}", ha='center', fontsize=11)
    
    # Plot 6: Training Loss
    plt.subplot(2, 4, 6)
    plt.plot(history['epoch_train_loss'], 'b-', linewidth=2)
    plt.title('Training Loss', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Plot 7: Validation Metrics
    plt.subplot(2, 4, 7)
    plt.plot(history['val_dice'], 'g-', linewidth=2, label='Dice')
    plt.plot(history['val_iou'], 'r-', linewidth=2, label='mIoU')
    plt.title('Validation Metrics', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Score', fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Plot 8: Summary Table (include bootstrap results with all new metrics)
    plt.subplot(2, 4, 8)
    plt.axis('off')
    
    # Create table data with additional metrics
    table_data = []
    # For each split, include Dice, mIoU, HD95, Accuracy, Precision, Recall, Specificity
    # To keep the table compact, we'll show only Dice, mIoU, HD95, and Accuracy, but we can show all.
    # I'll include all metrics but with a smaller font.
    for result in summary_results:
        table_data.append([
            result['Split'],
            f"{result['Dice']:.4f}",
            f"{result['mIoU']:.4f}",
            f"{result['HD95']:.1f}",
            f"{result['Accuracy']:.4f}",
            f"{result['Precision']:.4f}",
            f"{result['Recall']:.4f}",
            f"{result['Specificity']:.4f}"
        ])
    # Add bootstrap row
    table_data.append([
        "Bootstrap",
        f"{mean_dice:.4f} ± {std_dice:.4f}",
        f"{mean_iou:.4f} ± {std_iou:.4f}",
        f"{mean_hd95:.1f} ± {std_hd95:.1f}",
        f"{mean_acc:.4f} ± {std_acc:.4f}",
        f"{mean_prec:.4f} ± {std_prec:.4f}",
        f"{mean_rec:.4f} ± {std_rec:.4f}",
        f"{mean_spec:.4f} ± {std_spec:.4f}"
    ])
    # Add model complexity row
    table_data.append(["Complexity", f"{params_m:.2f}M", f"{flops_g:.2f}G", f"{macs_g:.2f}G", "", "", "", ""])
    
    # Create table
    col_labels = ['Split', 'Dice', 'mIoU', 'HD95', 'Acc', 'Prec', 'Rec', 'Spec']
    table = plt.table(cellText=table_data,
                     colLabels=col_labels,
                     cellLoc='center',
                     loc='center',
                     colWidths=[0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08])
    
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 2)
    
    plt.title('Results Summary (Bootstrap = Mean ± Std over 5 seeds)', fontsize=10, fontweight='bold', pad=20)
    
    plt.suptitle('Baseline Swin Transformer UNet - ISIC2018 (Original Splits)', 
                 fontsize=18, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/comprehensive_summary.png', 
                dpi=150, bbox_inches='tight')
    plt.close()
    
    # Print final summary
    print("\n" + "="*70)
    print("FINAL RESULTS SUMMARY")
    print("="*70)
    print(f"\nModel Complexity:")
    print(f"  Parameters: {params_m:.2f} M")
    print(f"  FLOPs: {flops_g:.2f} G")
    print(f"  MACs: {macs_g:.2f} G")
    
    print("\nPerformance on ORIGINAL ISIC2018 Splits (full datasets):")
    for result in summary_results:
        print(f"\n{result['Split']} Set ({result['Samples']} samples):")
        print(f"  Dice:         {result['Dice']:.4f}")
        print(f"  mIoU:         {result['mIoU']:.4f}")
        print(f"  HD95:         {result['HD95']:.2f}")
        print(f"  Accuracy:     {result['Accuracy']:.4f}")
        print(f"  Precision:    {result['Precision']:.4f}")
        print(f"  Recall:       {result['Recall']:.4f}")
        print(f"  Specificity:  {result['Specificity']:.4f}")
    
    print("\n" + "-"*70)
    print("BOOTSTRAP TEST RESULTS (Mean ± Std across 5 seeds):")
    print(f"  Dice:        {mean_dice:.4f} ± {std_dice:.4f}")
    print(f"  mIoU:        {mean_iou:.4f} ± {std_iou:.4f}")
    print(f"  HD95:        {mean_hd95:.2f} ± {std_hd95:.2f}")
    print(f"  Accuracy:    {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"  Precision:   {mean_prec:.4f} ± {std_prec:.4f}")
    print(f"  Recall:      {mean_rec:.4f} ± {std_rec:.4f}")
    print(f"  Specificity: {mean_spec:.4f} ± {std_spec:.4f}")
    print("-"*70)
    
    print(f"\n{'='*70}")
    print("Training and evaluation complete!")
    print(f"Results saved in '{OUTPUT_DIR}' directory")
    print(f"{'='*70}")
