"""Train a UMamba model (UMambaBot or UMambaEnc, selected via UMAMBA_VARIANT
below) on an ISIC skin-lesion segmentation dataset and evaluate the best
checkpoint with bootstrap resampling."""
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import numpy as np

from config import *
from datasets import ISIC2016Dataset, ISIC2017Dataset, ISIC2018Dataset
from utils.bootstrap import bootstrap_evaluation
from utils.metrics import compute_metrics

from models.UMambaBot_2d import UMambaBot
from models.UMambaEnc_2d import UMambaEnc

# ----------------------------------------------------------------------
# Helper to instantiate UMamba models (standard 2D nnUNet config)
# ----------------------------------------------------------------------
def create_umamba_model(variant='bot', in_channels=4, out_channels=1):
    """Returns a UMamba model with standard 2D nnUNetv2 hyperparameters."""
    n_stages = 5
    features_per_stage = [48, 96, 192, 384, 768]
    conv_op = nn.Conv2d
    
    
    # Kernel sizes and strides must be tuples for 2D spatial dimensions
    kernel_sizes = [(3, 3)] * n_stages
    strides = [(1, 1), (2, 2), (2, 2), (2, 2), (2, 2)]
    # ------------------
    
    n_conv_per_stage = [2, 2, 2, 2, 2]
    n_conv_per_stage_decoder = [2, 2, 2, 2]

    if variant.lower() == 'bot':
        print("Instantiating UMambaBot (Mamba only at bottleneck)...")
        model = UMambaBot(
            input_channels=in_channels,
            n_stages=n_stages,
            features_per_stage=features_per_stage,
            conv_op=conv_op,
            kernel_sizes=kernel_sizes,
            strides=strides,
            n_conv_per_stage=n_conv_per_stage,
            num_classes=out_channels,
            n_conv_per_stage_decoder=n_conv_per_stage_decoder,
            conv_bias=True,
            norm_op=nn.InstanceNorm2d,
            norm_op_kwargs={'eps': 1e-5, 'affine': True},
            nonlin=nn.LeakyReLU,
            nonlin_kwargs={'inplace': True},
            deep_supervision=False,  
            stem_channels=None
        )
    elif variant.lower() == 'enc':
        print("Instantiating UMambaEnc (Mamba at every encoder stage)...")
        model = UMambaEnc(
            input_size=(256, 256),  
            input_channels=in_channels,
            n_stages=n_stages,
            features_per_stage=features_per_stage,
            conv_op=conv_op,
            kernel_sizes=kernel_sizes,
            strides=strides,
            n_conv_per_stage=n_conv_per_stage,
            num_classes=out_channels,
            n_conv_per_stage_decoder=n_conv_per_stage_decoder,
            conv_bias=True,
            norm_op=nn.InstanceNorm2d,
            norm_op_kwargs={'eps': 1e-5, 'affine': True},
            nonlin=nn.LeakyReLU,
            nonlin_kwargs={'inplace': True},
            deep_supervision=False,  
            stem_channels=None
        )
    else:
        raise ValueError("variant must be 'bot' or 'enc'")
    
    return model

# ----------------------------------------------------------------------
# Choose dataset and variant
# ----------------------------------------------------------------------
DATASET_CHOICE = '2018'   # '2016', '2017', or '2018'
UMAMBA_VARIANT = 'enc'    # 'bot' or 'enc'

if DATASET_CHOICE == '2016':
    DATA_ROOT = ISIC2016_ROOT
    DatasetClass = ISIC2016Dataset
    output_subdir = 'umamba_bot_isic2016' if UMAMBA_VARIANT == 'bot' else 'umamba_enc_isic2016'
elif DATASET_CHOICE == '2017':
    DATA_ROOT = ISIC2017_ROOT
    DatasetClass = ISIC2017Dataset
    output_subdir = 'umamba_bot_isic2017' if UMAMBA_VARIANT == 'bot' else 'umamba_enc_isic2017'
elif DATASET_CHOICE == '2018':
    DATA_ROOT = ISIC2018_ROOT
    DatasetClass = ISIC2018Dataset
    output_subdir = 'umamba_bot_isic2018' if UMAMBA_VARIANT == 'bot' else 'umamba_enc_isic2018'
else:
    raise ValueError("DATASET_CHOICE must be '2016', '2017', or '2018'")

OUTPUT_DIR = os.path.join(OUTPUT_BASE, output_subdir)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------
# Transforms 
# --------------------------------------
image_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

mask_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ToTensor()
])

val_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
val_mask_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

# ------------------------------------------------------
# Load datasets 
# ------------------------------------------------------
train_dataset = DatasetClass(DATA_ROOT, split='train',
                             transform=image_transform,
                             target_transform=mask_transform)
val_dataset = DatasetClass(DATA_ROOT, split='val',
                           transform=val_transform,
                           target_transform=val_mask_transform)
test_dataset = DatasetClass(DATA_ROOT, split='test',
                            transform=val_transform,
                            target_transform=val_mask_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=8, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=8)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=4)

# ----------------------------------------------------------------------
# Initialize Model (UMamba with 4 input channels)
# ----------------------------------------------------------------------
model = create_umamba_model(variant=UMAMBA_VARIANT, in_channels=4, out_channels=1).to(DEVICE)

# Loss and Optimizer
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# -----------------------------------------
# Training Loop 
# -----------------------------------------
best_val_dice = 0.0
best_model_path = os.path.join(OUTPUT_DIR, 'best_checkpoint.pth')

print(f"Starting training for {NUM_EPOCHS} epochs with batch size {BATCH_SIZE}")

for epoch in range(1, NUM_EPOCHS + 1):
    model.train()
    train_loss = 0.0
    train_acc = 0.0
    
    for images, masks in train_loader:
        images, masks = images.to(DEVICE), masks.to(DEVICE)
        optimizer.zero_grad()

        outputs = model(images)       # UMamba returns a single tensor (B, 1, H, W)
        loss = criterion(outputs, masks)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        preds = torch.sigmoid(outputs)
        train_acc += (preds.round() == masks).float().mean().item()

    train_loss /= len(train_loader)
    train_acc /= len(train_loader)

    # Validation
    model.eval()
    val_loss = 0.0
    all_preds = []
    all_masks = []
    
    with torch.no_grad():
        for images, masks in val_loader:
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, masks)
            val_loss += loss.item()
            
            preds = torch.sigmoid(outputs)
            all_preds.append(preds.cpu().numpy())
            all_masks.append(masks.cpu().numpy())

    val_loss /= len(val_loader)
    preds = np.concatenate(all_preds, axis=0).squeeze(1)
    trues = np.concatenate(all_masks, axis=0).squeeze(1)
    
    metrics = compute_metrics((preds > 0.5).astype(np.int8), trues.astype(np.int8))
    val_dice = metrics['Dice']

    print(f"Epoch {epoch:3d}/{NUM_EPOCHS} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f}")
    print(f"  Val Dice: {val_dice:.4f} | mIoU: {metrics['mIoU']:.4f} | HD95: {metrics['HD95']:.4f} | Acc: {metrics['Accuracy']:.4f} | Prec: {metrics['Precision']:.4f} | Rec: {metrics['Recall']:.4f} | Spec: {metrics['Specificity']:.4f}")

    if val_dice > best_val_dice:
        best_val_dice = val_dice
        torch.save(model.state_dict(), best_model_path)
        print(f"  -> Best model saved (epoch {epoch}) with Val Dice: {val_dice:.4f}")

print(f"\nTraining finished. Best val Dice = {best_val_dice:.4f}")

# ---------------------------------------------------
# Bootstrap Evaluation on Test Set 
# ---------------------------------------------------
model.load_state_dict(torch.load(best_model_path))
model.eval()

results = bootstrap_evaluation(
    model, test_loader, BOOTSTRAP_SEEDS, DEVICE, OUTPUT_DIR
)

print("\n" + "="*50)
print("FINAL BOOTSTRAP TEST RESULTS")
print("="*50)
for metric in ['Dice', 'mIoU', 'HD95', 'Accuracy', 'Precision', 'Recall', 'Specificity']:
    mean, std = results[metric]
    print(f"{metric:12s}: {mean:.6f} ± {std:.6f}")
print(f"Seeds: {BOOTSTRAP_SEEDS}")
print("="*50)