import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import DEVICE, BATCH_SIZE, EPOCHS, LEARNING_RATE, MODELS_DIR
from model import SwinUNetBaseline
from losses import HybridLoss
from metrics import dice_coeff, mIoU
from utils import calculate_model_complexity


# Training function
def train_model(train_dataset, val_dataset):
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, num_workers=4)
    
    # Initialize model
    model = SwinUNetBaseline().to(DEVICE)
    
    # Calculate model complexity
    params_m, flops_g, macs_g = calculate_model_complexity(model)
    print(f"\nModel Complexity:")
    print(f"  Parameters: {params_m:.2f} M")
    print(f"  FLOPs: {flops_g:.2f} G")
    print(f"  MACs: {macs_g:.2f} G")
    
    criterion = HybridLoss(pos_weight=2.0)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=5, factor=0.5)
    
    # Training history
    history = {
        'epoch_train_loss': [],
        'val_dice': [],
        'val_iou': []
    }
    
    best_dice = 0.0
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0
        
        # Training loop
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
        val_dice, val_iou = 0.0, 0.0
        
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(DEVICE), masks.to(DEVICE)
                outputs = model(images)
                
                # Calculate metrics per image
                for i in range(outputs.shape[0]):
                    val_dice += dice_coeff(outputs[i], masks[i]).item()
                    val_iou += mIoU(outputs[i], masks[i]).item()
        
        avg_dice = val_dice / len(val_dataset)
        avg_iou = val_iou / len(val_dataset)
        history['val_dice'].append(avg_dice)
        history['val_iou'].append(avg_iou)
        
        # Update scheduler
        scheduler.step(avg_dice)
        
        # Save best model
        if avg_dice > best_dice:
            best_dice = avg_dice
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'dice': best_dice,
                'iou': avg_iou,
            }, f"{MODELS_DIR}/best_swin_baseline.pth")
            print(f"Saved new best model with Dice: {best_dice:.4f}")
        
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_epoch_loss:.4f} | "
              f"Val Dice: {avg_dice:.4f} | Val mIoU: {avg_iou:.4f} | "
              f"LR: {optimizer.param_groups[0]['lr']:.2e}")

    return model, history, params_m, flops_g, macs_g
