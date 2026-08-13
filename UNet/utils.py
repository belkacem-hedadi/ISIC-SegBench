import torch
import numpy as np
import matplotlib.pyplot as plt
from thop import profile

from config import DEVICE, IMAGE_SIZE, VIS_DIR


# Calculate Model Complexity
def calculate_model_complexity(model, input_size=(1, 3, 224, 224)):
    """Calculate Params, FLOPs, and MACs for the model"""
    dummy_input = torch.randn(input_size).to(DEVICE)
    
    try:
        # Calculate FLOPs and parameters
        flops, params = profile(model, inputs=(dummy_input,), verbose=False)
        
        # FLOPs to GFLOPs, Params to Millions
        flops_g = flops / 1e9
        params_m = params / 1e6
        
        # MACs are approximately FLOPs/2 for inference
        macs_g = flops_g / 2
        
        return params_m, flops_g, macs_g
    except Exception as e:
        print(f"Could not calculate model complexity: {e}")
        return 0.0, 0.0, 0.0


# Visualization function
def visualize_sample(epoch, images, masks, predictions, num_samples=3, prefix="train"):
    fig, axs = plt.subplots(num_samples, 3, figsize=(15, 5*num_samples))
    
    for i in range(num_samples):
        # Original image
        img = images[i].cpu().permute(1, 2, 0).numpy()
        img = np.clip(img, 0, 1)
        
        # Ground truth mask
        gt_mask = masks[i].squeeze().cpu().numpy()
        
        # Prediction
        pred_mask = predictions[i].squeeze().cpu().numpy() > 0.5
        
        # Plot
        axs[i, 0].imshow(img)
        axs[i, 0].set_title(f'Sample {i+1}: Input')
        axs[i, 0].axis('off')
        
        axs[i, 1].imshow(gt_mask, cmap='gray')
        axs[i, 1].set_title('Ground Truth')
        axs[i, 1].axis('off')
        
        axs[i, 2].imshow(pred_mask, cmap='gray')
        axs[i, 2].set_title('Prediction')
        axs[i, 2].axis('off')
    
    plt.suptitle(f'Epoch {epoch+1} {prefix.capitalize()} Predictions', fontsize=16)
    plt.tight_layout()
    plt.savefig(f'{VIS_DIR}/epoch_{epoch+1}_{prefix}_predictions.png')
    plt.close()


# Function to plot loss history
def plot_loss_history(history, current_epoch, params_m, flops_g, macs_g):
    plt.figure(figsize=(18, 12))
    
    # Epoch-level training loss
    plt.subplot(2, 2, 1)
    plt.plot(history['epoch_train_loss'], 'b-o', linewidth=2)
    plt.title('Training Loss (Per Epoch)', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Validation metrics
    plt.subplot(2, 2, 2)
    plt.plot(history['val_dice'], 'g-o', linewidth=2, label='Validation Dice')
    plt.plot(history['val_iou'], 'r-o', linewidth=2, label='Validation mIoU')
    if history['test_dice']:
        test_epochs = [10*(i+1) for i in range(len(history['test_dice']))]
        plt.plot(test_epochs, history['test_dice'], 'g^', markersize=10, label='Test Dice')
        plt.plot(test_epochs, history['test_iou'], 'r^', markersize=10, label='Test mIoU')
    plt.title('Dice Coefficient & mIoU', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Score', fontsize=12)
    plt.ylim(0.7, 0.95)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # HD95 plot
    plt.subplot(2, 2, 3)
    if any(not np.isnan(h) for h in history['val_hd95']):
        valid_val_hd95 = [h for h in history['val_hd95'] if not np.isnan(h)]
        valid_epochs = [i for i, h in enumerate(history['val_hd95']) if not np.isnan(h)]
        plt.plot(valid_epochs, valid_val_hd95, 'b-o', linewidth=2, label='Validation HD95')
    
    if history['test_hd95']:
        test_epochs = [10*(i+1) for i in range(len(history['test_hd95']))]
        valid_test_hd95 = [h for h in history['test_hd95'] if not np.isnan(h)]
        valid_test_epochs = [test_epochs[i] for i, h in enumerate(history['test_hd95']) if not np.isnan(h)]
        if valid_test_hd95:
            plt.plot(valid_test_epochs, valid_test_hd95, 'b^', markersize=10, label='Test HD95')
    
    plt.title('HD95 (Lower is Better)', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('HD95 (pixels)', fontsize=12)
    if any([not np.isnan(h) for h in history['val_hd95']]) or any([not np.isnan(h) for h in history['test_hd95']]):
        plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Model info
    plt.subplot(2, 2, 4)
    plt.text(0.1, 0.8, 'Model: Pre-trained U-Net', fontsize=14, fontweight='bold')
    plt.text(0.1, 0.7, f'Encoder: EfficientNet-B0', fontsize=12)
    plt.text(0.1, 0.6, f'Params: {params_m:.2f}M', fontsize=12)
    plt.text(0.1, 0.5, f'FLOPs: {flops_g:.2f}G', fontsize=12)
    plt.text(0.1, 0.4, f'MACs: {macs_g:.2f}G', fontsize=12)
    plt.text(0.1, 0.3, f'Input Size: {IMAGE_SIZE}x{IMAGE_SIZE}', fontsize=12)
    plt.text(0.1, 0.2, f'Epoch: {current_epoch}', fontsize=12)
    plt.axis('off')
    plt.title('Model Specifications', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(f'{VIS_DIR}/loss_history.png')
    plt.close()
