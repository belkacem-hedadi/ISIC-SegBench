import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import DEVICE, BATCH_SIZE, EPOCHS, LEARNING_RATE, MODELS_DIR
from dataset import prepare_datasets
from model import ViTSegmentation
from losses import DiceBCELoss
from metrics import calculate_metrics
from utils import visualize_predictions, plot_training_history


# Training function
def train_model():
    # Prepare data
    train_dataset, validation_dataset, test_dataset = prepare_datasets()
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True,
        num_workers=4,
        pin_memory=torch.cuda.is_available()
    )
    
    validation_loader = DataLoader(
        validation_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False,
        num_workers=4,
        pin_memory=torch.cuda.is_available()
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False,
        num_workers=4,
        pin_memory=torch.cuda.is_available()
    )
    
    # Initialize model
    model = ViTSegmentation().to(DEVICE)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nMODEL INFORMATION")
    print("="*70)
    print(f"Model parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Percentage trainable: {trainable_params/total_params*100:.1f}%")
    print("="*70)
    
    # Loss and optimizer
    criterion = DiceBCELoss()
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=LEARNING_RATE,
        weight_decay=1e-4,
        betas=(0.9, 0.999)
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=EPOCHS,
        eta_min=LEARNING_RATE * 0.01
    )
    
    # Training history
    history = {
        'train_loss': [],
        'val_dice': [],
        'val_iou': [],
        'learning_rate': []
    }
    
    best_dice = 0.0
    best_model_path = f"{MODELS_DIR}/best_model.pth"
    
    print("\n" + "="*70)
    print("STARTING TRAINING")
    print("="*70)
    
    for epoch in range(EPOCHS):
        # Training phase
        model.train()
        train_loss = 0.0
        
        train_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{EPOCHS} [Train]')
        for batch_idx, (images, masks, _) in enumerate(train_bar):
            # Skip if mask is None (shouldn't happen for training)
            if masks is None:
                continue
                
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_loss += loss.item()
            train_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_train_loss = train_loss / len(train_loader)
        history['train_loss'].append(avg_train_loss)
        
        # Validation phase
        model.eval()
        val_dice = 0.0
        val_iou = 0.0
        valid_batches = 0
        
        with torch.no_grad():
            val_bar = tqdm(validation_loader, desc=f'Epoch {epoch+1}/{EPOCHS} [Val]')
            for images, masks, _ in val_bar:
                if masks is None:
                    continue
                    
                images, masks = images.to(DEVICE), masks.to(DEVICE)
                outputs = model(images)
                
                dice, iou = calculate_metrics(outputs, masks)
                val_dice += dice
                val_iou += iou
                valid_batches += 1
                
                val_bar.set_postfix({'dice': f'{dice:.4f}'})
        
        if valid_batches > 0:
            avg_val_dice = val_dice / valid_batches
            avg_val_iou = val_iou / valid_batches
        else:
            avg_val_dice = avg_val_iou = 0.0
            
        history['val_dice'].append(avg_val_dice)
        history['val_iou'].append(avg_val_iou)
        
        # Update learning rate
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        history['learning_rate'].append(current_lr)
        
        # Save best model
        if avg_val_dice > best_dice:
            best_dice = avg_val_dice
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_dice': best_dice,
                'val_iou': avg_val_iou,
                'history': history
            }, best_model_path)
            print(f"\n  ✓ Saved best model (Dice: {best_dice:.4f})")
        
        # Print epoch summary
        print(f"\n  Epoch {epoch+1:3d}/{EPOCHS} | "
              f"Loss: {avg_train_loss:.4f} | "
              f"Dice: {avg_val_dice:.4f} | "
              f"IoU: {avg_val_iou:.4f} | "
              f"LR: {current_lr:.2e}")
        
        # Visualize every 5 epochs
        if (epoch + 1) % 5 == 0 or epoch == 0:
            visualize_predictions(model, validation_loader, epoch, "validation")
        
        # Plot training history
        plot_training_history(history, epoch)
        
        # Clear memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    return model, history, test_loader, test_dataset, validation_dataset
