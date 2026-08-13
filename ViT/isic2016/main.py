# Environment configuration
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # shared architecture modules

import warnings
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

from config import DEVICE, BATCH_SIZE, VIS_DIR, MODELS_DIR
from train import train_model
from evaluate import bootstrap_evaluation
from metrics import calculate_metrics, compute_hd95, compute_additional_metrics
from utils import generate_test_predictions

warnings.filterwarnings("ignore")

print("=" * 70)
print(f"Using device: {DEVICE}")
print(f"PyTorch version: {torch.__version__}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA version: {torch.version.cuda}")
print("=" * 70)

os.makedirs(VIS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Main execution
if __name__ == "__main__":
    try:
        # Check for timm
        try:
            import timm
            print("✓ timm library loaded")
        except ImportError:
            print("Installing timm library...")
            import subprocess
            subprocess.check_call([sys.executable, "-m", "pip", "install", "timm"])
            import timm
        
        # Clear GPU memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Train model
        model, history, test_loader, test_dataset, validation_dataset = train_model()
        
        # Load best model
        checkpoint = torch.load(f"{MODELS_DIR}/best_model.pth", map_location=DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        # --------------------------------------------------------------
        # Bootstrap evaluation on TEST set (with masks if available)
        # --------------------------------------------------------------
        seeds = [42, 123, 456, 789, 2024]
        print("\n" + "="*70)
        print("BOOTSTRAP EVALUATION (5 seeds) ON TEST SET")
        print("="*70)
        
        # Check if test set actually has masks (by checking first item's mask)
        has_test_masks = False
        if len(test_dataset) > 0:
            _, mask, _ = test_dataset[0]
            if mask is not None and mask.sum() > 0:
                has_test_masks = True
        
        if has_test_masks:
            bootstrap_results = bootstrap_evaluation(
                model=model,
                dataset=test_dataset,
                seeds=seeds,
                batch_size=BATCH_SIZE,
                device=DEVICE
            )
        else:
            print("Test set does not have ground truth masks. Skipping bootstrap evaluation.")
            bootstrap_results = None
        
        # Also compute metrics on the full test set for reference
        print("\n" + "="*70)
        print("FULL TEST SET METRICS (for reference)")
        print("="*70)
        if has_test_masks:
            test_loader_full = DataLoader(
                test_dataset,
                batch_size=BATCH_SIZE,
                shuffle=False,
                num_workers=0,
                pin_memory=torch.cuda.is_available()
            )
            test_dice = 0.0
            test_iou = 0.0
            test_hd95 = 0.0
            test_acc = 0.0
            test_prec = 0.0
            test_rec = 0.0
            test_spec = 0.0
            valid_samples = 0
            with torch.no_grad():
                for images, masks, _ in tqdm(test_loader_full, desc="Full test"):
                    if masks is None:
                        continue
                    images, masks = images.to(DEVICE), masks.to(DEVICE)
                    outputs = model(images)
                    for i in range(images.size(0)):
                        pred = outputs[i]
                        target = masks[i]
                        hd95 = compute_hd95(pred, target)
                        if np.isinf(hd95):
                            continue
                        dice, iou = calculate_metrics(pred.unsqueeze(0), target.unsqueeze(0))
                        acc, prec, rec, spec = compute_additional_metrics(pred.unsqueeze(0), target.unsqueeze(0))
                        test_dice += dice
                        test_iou += iou
                        test_hd95 += hd95
                        test_acc += acc
                        test_prec += prec
                        test_rec += rec
                        test_spec += spec
                        valid_samples += 1
            if valid_samples > 0:
                full_test_dice = test_dice / valid_samples
                full_test_iou = test_iou / valid_samples
                full_test_hd95 = test_hd95 / valid_samples
                full_test_acc = test_acc / valid_samples
                full_test_prec = test_prec / valid_samples
                full_test_rec = test_rec / valid_samples
                full_test_spec = test_spec / valid_samples
                print(f"Full test: Dice={full_test_dice:.4f}, IoU={full_test_iou:.4f}, HD95={full_test_hd95:.4f}, "
                      f"Acc={full_test_acc:.4f}, Prec={full_test_prec:.4f}, Rec={full_test_rec:.4f}, Spec={full_test_spec:.4f}")
            else:
                full_test_dice = full_test_iou = full_test_hd95 = 0.0
                full_test_acc = full_test_prec = full_test_rec = full_test_spec = 0.0
        else:
            print("No test masks available.")
            full_test_dice = full_test_iou = full_test_hd95 = 0.0
            full_test_acc = full_test_prec = full_test_rec = full_test_spec = 0.0
        
        # (Optional) Compute validation metrics for reference as well
        print("\n" + "="*70)
        print("FULL VALIDATION SET METRICS (for reference)")
        print("="*70)
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            pin_memory=torch.cuda.is_available()
        )
        val_dice = 0.0
        val_iou = 0.0
        val_hd95 = 0.0
        val_acc = 0.0
        val_prec = 0.0
        val_rec = 0.0
        val_spec = 0.0
        valid_samples_val = 0
        with torch.no_grad():
            for images, masks, _ in tqdm(validation_loader, desc="Full validation"):
                if masks is None:
                    continue
                images, masks = images.to(DEVICE), masks.to(DEVICE)
                outputs = model(images)
                for i in range(images.size(0)):
                    pred = outputs[i]
                    target = masks[i]
                    hd95 = compute_hd95(pred, target)
                    if np.isinf(hd95):
                        continue
                    dice, iou = calculate_metrics(pred.unsqueeze(0), target.unsqueeze(0))
                    acc, prec, rec, spec = compute_additional_metrics(pred.unsqueeze(0), target.unsqueeze(0))
                    val_dice += dice
                    val_iou += iou
                    val_hd95 += hd95
                    val_acc += acc
                    val_prec += prec
                    val_rec += rec
                    val_spec += spec
                    valid_samples_val += 1
        if valid_samples_val > 0:
            full_val_dice = val_dice / valid_samples_val
            full_val_iou = val_iou / valid_samples_val
            full_val_hd95 = val_hd95 / valid_samples_val
            full_val_acc = val_acc / valid_samples_val
            full_val_prec = val_prec / valid_samples_val
            full_val_rec = val_rec / valid_samples_val
            full_val_spec = val_spec / valid_samples_val
            print(f"Full validation: Dice={full_val_dice:.4f}, IoU={full_val_iou:.4f}, HD95={full_val_hd95:.4f}, "
                  f"Acc={full_val_acc:.4f}, Prec={full_val_prec:.4f}, Rec={full_val_rec:.4f}, Spec={full_val_spec:.4f}")
        else:
            full_val_dice = full_val_iou = full_val_hd95 = 0.0
            full_val_acc = full_val_prec = full_val_rec = full_val_spec = 0.0
        
        # Write final metrics to file
        with open("mean_std_metrics_isic2016.txt", "w") as f:
            f.write("="*70 + "\n")
            f.write("FINAL METRICS (Mean ± Std Dev from 5 bootstrap runs on TEST set)\n")
            f.write("="*70 + "\n")
            if bootstrap_results is not None:
                f.write(f"Dice:         {bootstrap_results['dice'][0]:.4f} ± {bootstrap_results['dice'][1]:.4f}\n")
                f.write(f"IoU:          {bootstrap_results['iou'][0]:.4f} ± {bootstrap_results['iou'][1]:.4f}\n")
                f.write(f"HD95:         {bootstrap_results['hd95'][0]:.4f} ± {bootstrap_results['hd95'][1]:.4f}\n")
                f.write(f"Accuracy:     {bootstrap_results['accuracy'][0]:.4f} ± {bootstrap_results['accuracy'][1]:.4f}\n")
                f.write(f"Precision:    {bootstrap_results['precision'][0]:.4f} ± {bootstrap_results['precision'][1]:.4f}\n")
                f.write(f"Recall:       {bootstrap_results['recall'][0]:.4f} ± {bootstrap_results['recall'][1]:.4f}\n")
                f.write(f"Specificity:  {bootstrap_results['specificity'][0]:.4f} ± {bootstrap_results['specificity'][1]:.4f}\n")
            else:
                f.write("Bootstrap on test set skipped (no masks).\n")
            f.write("\n" + "-"*70 + "\n")
            f.write("Full test set metrics (for reference):\n")
            f.write(f"Dice: {full_test_dice:.4f}\n")
            f.write(f"IoU:  {full_test_iou:.4f}\n")
            f.write(f"HD95: {full_test_hd95:.4f}\n")
            f.write(f"Accuracy: {full_test_acc:.4f}\n")
            f.write(f"Precision: {full_test_prec:.4f}\n")
            f.write(f"Recall: {full_test_rec:.4f}\n")
            f.write(f"Specificity: {full_test_spec:.4f}\n")
            f.write("\n" + "-"*70 + "\n")
            f.write("Full validation set metrics (for reference):\n")
            f.write(f"Dice: {full_val_dice:.4f}\n")
            f.write(f"IoU:  {full_val_iou:.4f}\n")
            f.write(f"HD95: {full_val_hd95:.4f}\n")
            f.write(f"Accuracy: {full_val_acc:.4f}\n")
            f.write(f"Precision: {full_val_prec:.4f}\n")
            f.write(f"Recall: {full_val_rec:.4f}\n")
            f.write(f"Specificity: {full_val_spec:.4f}\n")
            f.write("="*70 + "\n")
        
        # Generate test predictions (binary masks) on the test images
        generate_test_predictions(model, test_loader)
        
        print("\n✓ Training completed successfully!")
        print("✓ Model saved in 'saved_models_isic2016/best_model.pth'")
        print("✓ Visualizations saved in 'training_visualizations_isic2016/'")
        print("✓ Bootstrap metrics (on test) saved in 'mean_std_metrics_isic2016.txt'")
        print("✓ Test predictions saved in 'test_predictions_isic2016/'")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
