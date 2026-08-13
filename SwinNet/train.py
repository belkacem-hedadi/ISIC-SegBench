import os
import torch
import torch.nn as nn
import torch.utils.data as data
from tqdm import tqdm

from config import DEVICE, BATCH_SIZE, EPOCHS, LEARNING_RATE, MODELS_DIR
from utils import clip_gradient, adjust_lr
from metrics import dice_coeff, mIoU


# ============================================================================
# TRAINING FUNCTION
# ============================================================================

def train_model(model, train_dataset, val_dataset, test_dataset):
    train_loader = data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = data.DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), LEARNING_RATE)
    
    best_dice = 0.0
    best_epoch = 0
    history = {'train_loss': [], 'val_dice': [], 'val_iou': []}
    
    print("="*70)
    print("Starting training...")
    print("="*70)
    
    for epoch in range(EPOCHS):
        # Adjust learning rate
        cur_lr = adjust_lr(optimizer, LEARNING_RATE, epoch, decay_rate=0.1, decay_epoch=50)
        
        # Training
        model.train()
        epoch_loss = 0.0
        
        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{EPOCHS}')
        for images, masks in progress_bar:
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            
            optimizer.zero_grad()
            outputs, edge_outputs = model(images)
            
            sal_loss = criterion(outputs, masks)
            edge_loss = criterion(edge_outputs, masks)
            loss = sal_loss + edge_loss
            
            loss.backward()
            clip_gradient(optimizer, 0.5)
            optimizer.step()
            
            current_loss = loss.item()
            epoch_loss += current_loss
            progress_bar.set_postfix(loss=f'{current_loss:.4f}')
        
        avg_epoch_loss = epoch_loss / len(train_loader)
        history['train_loss'].append(avg_epoch_loss)
        
        # Validation
        model.eval()
        val_dice, val_iou = 0.0, 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(DEVICE), masks.to(DEVICE)
                outputs, _ = model(images)
                outputs = torch.sigmoid(outputs)
                
                val_dice += dice_coeff(outputs, masks).item()
                val_iou += mIoU(outputs, masks).item()
        
        avg_dice = val_dice / len(val_loader)
        avg_iou = val_iou / len(val_loader)
        history['val_dice'].append(avg_dice)
        history['val_iou'].append(avg_iou)
        
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_epoch_loss:.4f} | Val Dice: {avg_dice:.4f} | Val mIoU: {avg_iou:.4f} | LR: {cur_lr:.2e}")
        
        # Save best model
        if avg_dice > best_dice:
            best_dice = avg_dice
            best_epoch = epoch + 1
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'dice': best_dice,
                'iou': avg_iou,
            }, os.path.join(MODELS_DIR, 'best_swinnet.pth'))
            print(f"✓ Saved new best model with Dice: {best_dice:.4f}")
        
        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), 
                      os.path.join(MODELS_DIR, f'swinnet_epoch_{epoch+1}.pth'))
    
    print("="*70)
    print(f"Training completed! Best Dice: {best_dice:.4f} at epoch {best_epoch}")
    print("="*70)
    
    return model, history, best_dice, best_epoch
