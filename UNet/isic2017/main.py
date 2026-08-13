import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # shared architecture modules

import warnings
import torch
import numpy as np
import matplotlib.pyplot as plt

from config import DEVICE, BATCH_SIZE, OUTPUT_DIR, VIS_DIR, MODELS_DIR
from train import train_model
from evaluate import evaluate_model, evaluate_all_metrics, bootstrap_evaluate_all_metrics

# Suppress warnings
warnings.filterwarnings("ignore")

print(f"Using device: {DEVICE}")

# Create directories for outputs
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(VIS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


# Run training and evaluation
if __name__ == "__main__":
    print("="*60)
    print("Starting Pre-trained U-Net training on ISIC 2017 dataset...")
    print("Using three splits: Training, Validation, Test")
    print("="*60)
    
    # First install required packages if needed
    try:
        import segmentation_models_pytorch
    except ImportError:
        print("\nInstalling required packages...")
        import subprocess
        subprocess.check_call(["pip", "install", "segmentation-models-pytorch"])
        import segmentation_models_pytorch
        print("✓ Installed segmentation-models-pytorch")
    
    # Train model (once)
    model, history, test_loader, params_m, flops_g, macs_g = train_model()
    
    # Load best model
    checkpoint = torch.load(f"{MODELS_DIR}/best_pretrained_unet.pth")
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # ----- Final evaluation -----
    dice, iou, hd95, images, masks, preds = evaluate_model(model, test_loader)
    
    print("\n" + "="*60)
    print("Pre-trained U-Net Final Test Results (single pass):")
    print("="*60)
    print(f"  Dice Coefficient: {dice:.4f}")
    print(f"  mIoU: {iou:.4f}")
    print(f"  HD95: {hd95:.2f}" if not np.isnan(hd95) else "  HD95: N/A (empty masks)")
    print(f"  Params: {params_m:.2f}M")
    print(f"  FLOPs: {flops_g:.2f}G")
    print(f"  MACs: {macs_g:.2f}G")
    print("="*60)
    
    # Save single-pass metrics
    with open(f"{OUTPUT_DIR}/final_metrics.txt", "w") as f:
        f.write("="*50 + "\n")
        f.write("Pre-trained U-Net Final Test Results (single pass)\n")
        f.write("="*50 + "\n")
        f.write(f"Dice Coefficient: {dice:.4f}\n")
        f.write(f"mIoU: {iou:.4f}\n")
        f.write(f"HD95: {hd95:.2f}\n" if not np.isnan(hd95) else "HD95: N/A\n")
        f.write(f"Params: {params_m:.2f}M\n")
        f.write(f"FLOPs: {flops_g:.2f}G\n")
        f.write(f"MACs: {macs_g:.2f}G\n")
        f.write("="*50 + "\n")
    
    # Final visualization - 5x3 grid
    plt.figure(figsize=(15, 25))
    for i in range(15):
        img = images[i].permute(1, 2, 0).numpy()
        gt_mask = masks[i].squeeze().numpy()
        pred_mask = preds[i].squeeze().numpy() > 0.5
        
        plt.subplot(15, 3, i*3+1)
        plt.imshow(img)
        plt.title(f'Sample {i+1}')
        plt.axis('off')
        
        plt.subplot(15, 3, i*3+2)
        plt.imshow(gt_mask, cmap='gray')
        plt.title('Ground Truth')
        plt.axis('off')
        
        plt.subplot(15, 3, i*3+3)
        plt.imshow(pred_mask, cmap='gray')
        plt.title('Prediction')
        plt.axis('off')
    
    plt.suptitle('Pre-trained U-Net Final Predictions on Test Set', fontsize=20)
    plt.tight_layout()
    plt.savefig(f'{VIS_DIR}/final_test_predictions.png')
    plt.show()
    
    # ----- NEW: Single-pass evaluation of all metrics -----
    print("\n" + "="*60)
    print("Single-pass evaluation of all metrics on full test set")
    print("="*60)
    test_dataset = test_loader.dataset
    # We need a DataLoader with batch_size=1? Actually evaluate_all_metrics can handle batch_size.
    # We'll use the existing test_loader (batch_size 16) but the function works with any batch size.
    all_metrics = evaluate_all_metrics(model, test_loader)
    print("All metrics (mean ± std across images):")
    for key in sorted(all_metrics.keys()):
        if key.endswith('_std'):
            continue
        std_key = key + '_std'
        if std_key in all_metrics:
            print(f"  {key}: {all_metrics[key]:.4f} ± {all_metrics[std_key]:.4f}")
        else:
            print(f"  {key}: {all_metrics[key]:.4f}")
    
    # Save to file
    with open(f"{OUTPUT_DIR}/all_metrics_single_pass.txt", "w") as f:
        f.write("="*50 + "\n")
        f.write("All metrics on test set (single pass) - mean ± std over images\n")
        f.write("="*50 + "\n")
        for key in sorted(all_metrics.keys()):
            if key.endswith('_std'):
                continue
            std_key = key + '_std'
            if std_key in all_metrics:
                f.write(f"{key}: {all_metrics[key]:.4f} ± {all_metrics[std_key]:.4f}\n")
            else:
                f.write(f"{key}: {all_metrics[key]:.4f}\n")
        f.write("="*50 + "\n")
    
    # ----- NEW: Bootstrap evaluation of all metrics (5 seeds) -----
    print("\n" + "="*60)
    print("Bootstrap inference variance checking (5 runs) - all metrics")
    print("="*60)
    bootstrap_results = bootstrap_evaluate_all_metrics(
        model, test_dataset, num_runs=5, seeds=[42, 123, 456, 789, 2024], batch_size=BATCH_SIZE
    )
    
    # Save mean ± std for all metrics
    with open(f"{OUTPUT_DIR}/mean_std_all_metrics.txt", "w") as f:
        f.write("="*50 + "\n")
        f.write("Bootstrap Mean ± Std across 5 inference runs\n")
        f.write("="*50 + "\n")
        for metric, (mean, std) in bootstrap_results.items():
            if not np.isnan(mean):
                f.write(f"{metric}: {mean:.4f} ± {std:.4f}\n")
            else:
                f.write(f"{metric}: N/A\n")
        f.write("="*50 + "\n")
    
    print("\nBootstrap results (all metrics) saved to mean_std_all_metrics.txt")
    for metric, (mean, std) in bootstrap_results.items():
        if not np.isnan(mean):
            print(f"  {metric}: {mean:.4f} ± {std:.4f}")
        else:
            print(f"  {metric}: N/A")
    print("="*60)
    
    print("\nTraining complete!")
    print(f"All results saved in '{OUTPUT_DIR}' directory")
    print(f"Best model: {MODELS_DIR}/best_pretrained_unet.pth")
    print(f"Single-pass metrics (Dice, IoU, HD95): {OUTPUT_DIR}/final_metrics.txt")
    print(f"All metrics single-pass: {OUTPUT_DIR}/all_metrics_single_pass.txt")
    print(f"Bootstrap mean±std all metrics: {OUTPUT_DIR}/mean_std_all_metrics.txt")
