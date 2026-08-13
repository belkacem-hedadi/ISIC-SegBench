import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np

from tqdm import tqdm

from config import DEVICE, BATCH_SIZE, EPOCHS, LEARNING_RATE, NUM_WORKERS, MODELS_DIR
from dataset import prepare_datasets
from model import UNet
from losses import HybridLoss
from metrics import dice_coeff, mIoU, calculate_hd95
from utils import calculate_model_complexity, visualize_sample, plot_loss_history


# Training function with detailed loss tracking
def train_model():
    # Prepare data
    train_dataset, val_dataset, test_dataset = prepare_datasets()
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=True)
    
    # Initialize model
    model = UNet().to(DEVICE)
    criterion = HybridLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=5, factor=0.5, verbose=True)
    
    # Calculate model complexity (with error handling)
    try:
        params_m, flops_g, macs_g = calculate_model_complexity(model)
        print(f"\nOriginal U-Net Complexity:")
        print(f"  Parameters: {params_m:.2f}M")
        print(f"  FLOPs: {flops_g:.2f}G")
        print(f"  MACs: {macs_g:.2f}G")
    except Exception as e:
        print(f"Warning: Could not calculate model complexity: {e}")
        print("Using approximate values for original U-Net...")
        params_m, flops_g, macs_g = 31.0, 128.0, 64.0  # Approximate values for original U-Net
    
    # Training history
    history = {
        'epoch_train_loss': [],
        'val_dice': [],
        'val_iou': [],
        'val_hd95': [],
        'test_dice': [],
        'test_iou': [],
        'test_hd95': [],
        'params_m': params_m,
        'flops_g': flops_g,
        'macs_g': macs_g
    }
    
    best_dice = 0.0
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0
        
        # Training loop with progress bar
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for images, masks in progress_bar:
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            
            current_loss = loss.item()
            epoch_loss += current_loss
            progress_bar.set_postfix({"loss": f"{current_loss:.4f}"})
        
        # Calculate average epoch loss
        avg_epoch_loss = epoch_loss / len(train_loader)
        history['epoch_train_loss'].append(avg_epoch_loss)
        
        # Validation
        model.eval()
        val_dice, val_iou, val_hd95 = 0.0, 0.0, 0.0
        val_hd95_valid_count = 0
        val_images, val_masks, val_outputs = [], [], []
        
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(DEVICE), masks.to(DEVICE)
                outputs = model(images)
                
                # Save first batch for visualization
                if len(val_images) == 0:
                    val_images = images[:3]
                    val_masks = masks[:3]
                    val_outputs = outputs[:3]
                
                # Calculate metrics per image
                for i in range(outputs.shape[0]):
                    val_dice += dice_coeff(outputs[i], masks[i]).item()
                    val_iou += mIoU(outputs[i], masks[i]).item()
                    
                    # Calculate HD95
                    pred_np = outputs[i].squeeze().cpu().numpy()
                    target_np = masks[i].squeeze().cpu().numpy()
                    hd95_val = calculate_hd95(pred_np, target_np)
                    if not np.isnan(hd95_val):
                        val_hd95 += hd95_val
                        val_hd95_valid_count += 1
        
        avg_dice = val_dice / len(val_dataset)
        avg_iou = val_iou / len(val_dataset)
        avg_hd95 = val_hd95 / val_hd95_valid_count if val_hd95_valid_count > 0 else np.nan
        
        history['val_dice'].append(avg_dice)
        history['val_iou'].append(avg_iou)
        history['val_hd95'].append(avg_hd95)
        
        # Update scheduler
        scheduler.step(avg_dice)
        
        # Test evaluation every 10 epochs
        if (epoch + 1) % 10 == 0:
            test_dice, test_iou, test_hd95 = 0.0, 0.0, 0.0
            test_hd95_valid_count = 0
            test_images, test_masks, test_outputs = [], [], []
            
            with torch.no_grad():
                for images, masks in test_loader:
                    images, masks = images.to(DEVICE), masks.to(DEVICE)
                    outputs = model(images)
                    
                    # Save first batch for visualization
                    if len(test_images) == 0:
                        test_images = images[:3]
                        test_masks = masks[:3]
                        test_outputs = outputs[:3]
                    
                    # Calculate metrics per image
                    for i in range(outputs.shape[0]):
                        test_dice += dice_coeff(outputs[i], masks[i]).item()
                        test_iou += mIoU(outputs[i], masks[i]).item()
                        
                        # Calculate HD95
                        pred_np = outputs[i].squeeze().cpu().numpy()
                        target_np = masks[i].squeeze().cpu().numpy()
                        hd95_val = calculate_hd95(pred_np, target_np)
                        if not np.isnan(hd95_val):
                            test_hd95 += hd95_val
                            test_hd95_valid_count += 1
            
            avg_test_dice = test_dice / len(test_dataset)
            avg_test_iou = test_iou / len(test_dataset)
            avg_test_hd95 = test_hd95 / test_hd95_valid_count if test_hd95_valid_count > 0 else np.nan
            
            history['test_dice'].append(avg_test_dice)
            history['test_iou'].append(avg_test_iou)
            history['test_hd95'].append(avg_test_hd95)
            
            hd95_display = f"{avg_test_hd95:.2f}" if not np.isnan(avg_test_hd95) else "N/A"
            print(f"Test @ Epoch {epoch+1}: Dice: {avg_test_dice:.4f}, mIoU: {avg_test_iou:.4f}, HD95: {hd95_display}")
            
            # Visualize test predictions
            visualize_sample(epoch, test_images, test_masks, test_outputs, prefix="test")
        
        # Save best model
        if avg_dice > best_dice:
            best_dice = avg_dice
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_dice': best_dice,
                'params_m': params_m,
                'flops_g': flops_g,
                'macs_g': macs_g
            }, f"{MODELS_DIR}/best_unet.pth")
            print(f"Saved new best model with Dice: {best_dice:.4f}")
        
        hd95_display = f"{avg_hd95:.2f}" if not np.isnan(avg_hd95) else "N/A"
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_epoch_loss:.4f} | "
              f"Val Dice: {avg_dice:.4f} | Val mIoU: {avg_iou:.4f} | Val HD95: {hd95_display} | "
              f"LR: {optimizer.param_groups[0]['lr']:.2e}")
        
        # Visualize sample predictions every 10 epochs
        if (epoch + 1) % 10 == 0 or epoch == 0:
            visualize_sample(epoch, val_images, val_masks, val_outputs, prefix="val")
        
        # Plot training loss history
        plot_loss_history(history, epoch+1)

    return model, history, test_loader
