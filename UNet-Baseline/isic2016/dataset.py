import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

from config import DATA_ROOT, IMAGE_SIZE


# Dataset Class for ISIC 2016
class ISIC2016Dataset(Dataset):
    def __init__(self, image_paths, mask_paths, transform=None, augment=False):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        self.augment = augment
        
        # Augmentation transforms
        self.augmentation = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1))
        ])
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]
        
        # Load image and mask
        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')  # Grayscale
        
        # Apply augmentations
        if self.augment:
            # Apply same random seed to image and mask for consistent augmentations
            seed = torch.randint(0, 1000000, (1,)).item()
            
            torch.manual_seed(seed)
            image = self.augmentation(image)
            
            torch.manual_seed(seed)
            mask = self.augmentation(mask)
        
        # Apply base transformations
        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)
        
        # Convert mask to binary (0 or 1)
        mask = (mask > 0.5).float()
        
        return image, mask


# Prepare ISIC 2016 datasets with THREE SPLITS (train, val, test)
def prepare_datasets():
    # Set paths for each split (ISIC2016)
    train_dir = os.path.join(DATA_ROOT, "ISBI2016_ISIC_Part1_Training_Data")
    train_mask_dir = os.path.join(DATA_ROOT, "ISBI2016_ISIC_Part1_Training_GroundTruth")
    
    test_dir = os.path.join(DATA_ROOT, "ISBI2016_ISIC_Part1_Test_Data")
    test_mask_dir = os.path.join(DATA_ROOT, "ISBI2016_ISIC_Part1_Test_GroundTruth")
    # No validation directories; we will split training data later
    
    print("="*60)
    print("Loading datasets from:")
    print(f"  Training images: {train_dir}")
    print(f"  Training masks: {train_mask_dir}")
    print(f"  Test images: {test_dir}")
    print(f"  Test masks: {test_mask_dir}")
    print("="*60)
    
    # Helper function to collect image and mask paths
    def collect_image_mask_pairs(img_dir, mask_dir, set_name):
        if not os.path.exists(img_dir):
            raise FileNotFoundError(f"{set_name} image directory not found: {img_dir}")
        if not os.path.exists(mask_dir):
            print(f"Warning: {set_name} mask directory not found: {mask_dir}")
            # Try to find alternative mask directory
            possible_dirs = [
                mask_dir,
                os.path.join(DATA_ROOT, "ISBI2016_ISIC_Part1_Training_GroundTruth"),
                os.path.join(DATA_ROOT, "ISBI2016_ISIC_Part1_Test_GroundTruth"),
            ]
            for dir_path in possible_dirs:
                if os.path.exists(dir_path):
                    mask_dir = dir_path
                    print(f"  Using alternative mask directory: {mask_dir}")
                    break
        
        # Get all image files
        img_files = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        img_files.sort()
        
        image_paths = []
        mask_paths = []
        
        # For each image, find the corresponding mask
        for img_file in img_files:
            img_path = os.path.join(img_dir, img_file)
            img_name = os.path.splitext(img_file)[0]
            
            # Try different mask naming patterns (ISIC 2016 specific)
            mask_patterns = [
                f"{img_name}_Segmentation.png",   # ISIC2016 official pattern
                f"{img_name}_segmentation.png",
                f"{img_name}.png",
                f"{img_name}_mask.png",
                f"{img_name}_groundtruth.png",
            ]
            
            mask_found = False
            for mask_pattern in mask_patterns:
                mask_path = os.path.join(mask_dir, mask_pattern)
                if os.path.exists(mask_path):
                    image_paths.append(img_path)
                    mask_paths.append(mask_path)
                    mask_found = True
                    break
            
            if not mask_found:
                # Try to find by listing all files and matching name
                try:
                    all_masks = os.listdir(mask_dir)
                    for mask_file in all_masks:
                        if img_name in mask_file:
                            mask_path = os.path.join(mask_dir, mask_file)
                            image_paths.append(img_path)
                            mask_paths.append(mask_path)
                            mask_found = True
                            break
                except:
                    pass
            
            if not mask_found:
                print(f"Warning: No mask found for {img_file} in {mask_dir}")
        
        return image_paths, mask_paths
    
    # Collect paths for training and test
    train_img_paths, train_mask_paths = collect_image_mask_pairs(train_dir, train_mask_dir, "Training")
    test_img_paths, test_mask_paths = collect_image_mask_pairs(test_dir, test_mask_dir, "Test")
    
    # --- Create validation split from training set (80/20) ---
    # Use a fixed random seed for reproducibility
    split_seed = 42
    np.random.seed(split_seed)
    random.seed(split_seed)
    torch.manual_seed(split_seed)
    
    n_train = len(train_img_paths)
    indices = np.random.permutation(n_train)
    split_idx = int(0.8 * n_train)   # 80% training, 20% validation
    
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]
    
    val_img_paths = [train_img_paths[i] for i in val_indices]
    val_mask_paths = [train_mask_paths[i] for i in val_indices]
    # Reassign train paths to the 80% subset
    train_img_paths = [train_img_paths[i] for i in train_indices]
    train_mask_paths = [train_mask_paths[i] for i in train_indices]
    
    print("\n" + "="*60)
    print("Dataset Statistics:")
    print(f"  Training set: {len(train_img_paths)} images")
    print(f"  Validation set: {len(val_img_paths)} images (from training split)")
    print(f"  Test set: {len(test_img_paths)} images")
    
    if len(train_img_paths) == 0:
        raise ValueError("No training images found!")
    if len(val_img_paths) == 0:
        print("Warning: No validation images created!")
    if len(test_img_paths) == 0:
        print("Warning: No test images found!")
    
    # Show sample pairs
    if len(train_img_paths) > 0:
        print(f"\nSample training pair:")
        print(f"  Image: {os.path.basename(train_img_paths[0])}")
        print(f"  Mask: {os.path.basename(train_mask_paths[0])}")
    print("="*60 + "\n")
    
    # Transformations
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor()
    ])
    
    # Create datasets using ISIC2016Dataset
    train_dataset = ISIC2016Dataset(train_img_paths, train_mask_paths, transform, augment=True)
    val_dataset = ISIC2016Dataset(val_img_paths, val_mask_paths, transform, augment=False)
    test_dataset = ISIC2016Dataset(test_img_paths, test_mask_paths, transform, augment=False)
    
    return train_dataset, val_dataset, test_dataset
