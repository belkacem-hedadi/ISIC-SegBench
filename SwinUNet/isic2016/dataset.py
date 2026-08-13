import os
import random
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import numpy as np

from config import DATA_ROOT, IMAGE_SIZE


# Fixed Dataset Class
class ISIC2016Dataset(Dataset):
    def __init__(self, image_paths, mask_paths, augment=False):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.augment = augment
        
        # Base transformations for images
        self.image_transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Base transformations for masks
        self.mask_transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=Image.NEAREST),
            transforms.ToTensor(),
        ])
        
        # Augmentation transforms (geometric only)
        self.geometric_aug = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        ])
        
        # Photometric augmentation (for images only)
        self.photometric_aug = transforms.ColorJitter(
            brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1
        )
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]
        
        # Load image and mask
        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')
        
        # Convert mask values to binary
        mask_np = np.array(mask)
        mask_np = (mask_np > 128).astype(np.uint8) * 255
        mask = Image.fromarray(mask_np)
        # Apply augmentations
        if self.augment:
            seed = torch.randint(0, 1000000, (1,)).item()
            
            torch.manual_seed(seed)
            image = self.geometric_aug(image)
            
            torch.manual_seed(seed)
            mask = self.geometric_aug(mask)
            
            image = self.photometric_aug(image)
        
        # Apply base transformations
        image = self.image_transform(image)
        mask = self.mask_transform(mask)
        
        # Convert mask to binary (0 or 1)
        mask = (mask > 0).float()
        
        return image, mask


# Prepare datasets for ISIC 2016 – no official validation set, split training 80/20
def prepare_isic2016_splits():
    """
    For ISIC 2016:
    - Training: ISBI2016_ISIC_Part1_Training_Data (images)
                ISBI2016_ISIC_Part1_Training_GroundTruth (masks)
    - Test:     ISBI2016_ISIC_Part1_Test_Data (images)
                ISBI2016_ISIC_Part1_Test_GroundTruth (masks)
    - Validation: created by splitting training set 80/20 with seed 42.
    """
    print("Loading ISIC 2016 dataset...")
    
    # Directories for ISIC 2016
    train_image_dir = os.path.join(DATA_ROOT, "ISBI2016_ISIC_Part1_Training_Data")
    train_mask_dir  = os.path.join(DATA_ROOT, "ISBI2016_ISIC_Part1_Training_GroundTruth")
    test_image_dir  = os.path.join(DATA_ROOT, "ISBI2016_ISIC_Part1_Test_Data")
    test_mask_dir   = os.path.join(DATA_ROOT, "ISBI2016_ISIC_Part1_Test_GroundTruth")
    
    # Helper to load image‑mask pairs from a given directory
    def load_pairs(image_dir, mask_dir, mask_patterns):
        pairs = []
        if not os.path.exists(image_dir):
            print(f"Error: {image_dir} does not exist!")
            return pairs
        if not os.path.exists(mask_dir):
            print(f"Error: {mask_dir} does not exist!")
            return pairs
        image_files = sorted([f for f in os.listdir(image_dir)
                              if f.lower().endswith(('.jpg', '.png', '.jpeg')) and not f.startswith(".")])
        for img_file in image_files:
            img_path = os.path.join(image_dir, img_file)
            base = os.path.splitext(img_file)[0]
            
            for pattern in mask_patterns:
                mask_candidate = os.path.join(mask_dir, base + pattern)
                if os.path.exists(mask_candidate):
                    pairs.append((img_path, mask_candidate))
                    break
            else:
                print(f"Warning: No mask found for {img_file}")
        return pairs
    
    # Mask patterns – put '_Segmentation.png' first (ISIC 2016 specific)
    mask_patterns = ["_Segmentation.png", "_segmentation.png", ".png", "_mask.png"]
    
    # Load training pairs
    train_pairs = load_pairs(train_image_dir, train_mask_dir, mask_patterns)
    print(f"Found {len(train_pairs)} training image-mask pairs.")
    
    # Load test pairs
    test_pairs = load_pairs(test_image_dir, test_mask_dir, mask_patterns)
    print(f"Found {len(test_pairs)} test image-mask pairs.")
    
    if len(train_pairs) == 0:
        raise RuntimeError("No training pairs found. Check DATA_ROOT and directory names.")
    
    # Split training into train and validation (80/20) with fixed seed
    random.seed(42)
    indices = list(range(len(train_pairs)))
    random.shuffle(indices)
    split = int(0.8 * len(train_pairs))
    train_indices = indices[:split]
    val_indices = indices[split:]
    
    train_image_paths = [train_pairs[i][0] for i in train_indices]
    train_mask_paths  = [train_pairs[i][1] for i in train_indices]
    val_image_paths   = [train_pairs[i][0] for i in val_indices]
    val_mask_paths    = [train_pairs[i][1] for i in val_indices]
    
    # Create datasets
    train_dataset = ISIC2016Dataset(train_image_paths, train_mask_paths, augment=True)
    val_dataset   = ISIC2016Dataset(val_image_paths,   val_mask_paths,   augment=False)
    test_dataset  = ISIC2016Dataset([p[0] for p in test_pairs], [p[1] for p in test_pairs], augment=False)
    
    print(f"Training set:   {len(train_dataset)} samples")
    print(f"Validation set: {len(val_dataset)} samples")
    print(f"Test set:       {len(test_dataset)} samples")
    
    return train_dataset, val_dataset, test_dataset
