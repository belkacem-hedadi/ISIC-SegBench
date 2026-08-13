import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from PIL import Image

from config import DEVICE, VIS_DIR, TEST_PRED_DIR
from metrics import calculate_metrics


def visualize_predictions(model, dataloader, epoch, split="validation"):
    model.eval()
    with torch.no_grad():
        # Get one batch
        for images, masks, filenames in dataloader:
            # Take first 3 samples that have masks
            valid_indices = [i for i in range(len(masks)) if masks[i] is not None]
            if len(valid_indices) < 3:
                continue
                
            indices = valid_indices[:3]
            images = images[indices].to(DEVICE)
            masks = masks[indices].to(DEVICE)
            outputs = model(images)
            
            # Move to CPU for visualization
            images = images.cpu()
            masks = masks.cpu()
            outputs = outputs.cpu()
            
            # Create figure
            fig, axes = plt.subplots(3, 3, figsize=(12, 12))
            
            for i in range(3):
                # Denormalize image
                img = images[i].permute(1, 2, 0).numpy()
                img = img * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]
                img = np.clip(img, 0, 1)
                
                # Ground truth mask
                gt_mask = masks[i].squeeze().numpy()
                
                # Prediction
                pred_mask = outputs[i].squeeze().numpy() > 0.5
                
                # Plot
                axes[i, 0].imshow(img)
                axes[i, 0].set_title(f'Image {filenames[indices[i]]}')
                axes[i, 0].axis('off')
                
                axes[i, 1].imshow(gt_mask, cmap='gray')
                axes[i, 1].set_title('Ground Truth')
                axes[i, 1].axis('off')
                
                axes[i, 2].imshow(pred_mask, cmap='gray')
                
                # Calculate Dice for this sample
                dice, _ = calculate_metrics(
                    torch.tensor(pred_mask).unsqueeze(0).unsqueeze(0).float(),
                    torch.tensor(gt_mask).unsqueeze(0).unsqueeze(0).float()
                )
                
                axes[i, 2].set_title(f'Prediction (Dice: {dice:.3f})')
                axes[i, 2].axis('off')
            
            plt.suptitle(f'Epoch {epoch+1} - {split.capitalize()} Predictions', fontsize=16)
            plt.tight_layout()
            plt.savefig(f'{VIS_DIR}/epoch_{epoch+1}_{split}_predictions.png', dpi=100)
            plt.close()
            break

def plot_training_history(history, epoch):
    plt.figure(figsize=(15, 10))
    
    # Loss plot
    plt.subplot(2, 2, 1)
    plt.plot(history['train_loss'], 'b-', linewidth=2)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)
    
    # Dice plot
    plt.subplot(2, 2, 2)
    plt.plot(history['val_dice'], 'g-', linewidth=2)
    plt.title('Validation Dice Score')
    plt.xlabel('Epoch')
    plt.ylabel('Dice')
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    
    # IoU plot
    plt.subplot(2, 2, 3)
    plt.plot(history['val_iou'], 'r-', linewidth=2)
    plt.title('Validation IoU Score')
    plt.xlabel('Epoch')
    plt.ylabel('IoU')
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    
    # Learning rate plot
    plt.subplot(2, 2, 4)
    plt.plot(history['learning_rate'], 'm-', linewidth=2)
    plt.title('Learning Rate Schedule')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{VIS_DIR}/training_history.png', dpi=100)
    plt.close()

# Generate predictions for test set
def generate_test_predictions(model, test_loader, output_dir=TEST_PRED_DIR):
    """Generate predictions for test set (no ground truth)"""
    model.eval()
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\nGenerating test predictions in '{output_dir}'...")
    
    with torch.no_grad():
        for images, _, filenames in tqdm(test_loader, desc="Generating predictions"):
            images = images.to(DEVICE)
            outputs = model(images)
            
            # Save predictions
            for i in range(len(filenames)):
                if filenames[i] != "error":
                    # Convert to numpy
                    pred = outputs[i].squeeze().cpu().numpy()
                    pred_binary = (pred > 0.5).astype(np.uint8) * 255
                    
                    # Save as PNG
                    output_path = os.path.join(output_dir, f"pred_{filenames[i].replace('.jpg', '.png')}")
                    Image.fromarray(pred_binary).save(output_path)
    
    print(f"✓ Test predictions saved in '{output_dir}'")
