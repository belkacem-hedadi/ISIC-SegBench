import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

from config import DATA_ROOT, IMAGE_SIZE


# Dataset Class for ISIC 2018
class ISIC2018Dataset(Dataset):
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


# Prepare ISIC 2018 datasets with three splits
def prepare_datasets():
    # Set paths for each split (as per your structure)
    train_dir = os.path.join(DATA_ROOT, "ISIC2018_Task1-2_Training_Input")
    train_mask_dir = os.path.join(DATA_ROOT, "ISIC2018_Task1_Training_GroundTruth")
    
    validation_dir = os.path.join(DATA_ROOT, "ISIC2018_Task1-2_Validation_Input")
    validation_mask_dir = os.path.join(DATA_ROOT, "ISIC2018_Task1_Validation_GroundTruth")
    
    test_dir = os.path.join(DATA_ROOT, "ISIC2018_Task1-2_Test_Input")
    
    # Try to find test mask directory (common patterns)
    possible_test_mask_dirs = [
        os.path.join(DATA_ROOT, "ISIC2018_Task1_Test_GroundTruth"),
        os.path.join(DATA_ROOT, "ISIC2018_Task1-2_Test_GroundTruth"),
        validation_mask_dir,  # Fallback to validation if test not available
    ]
    
    test_mask_dir = None
    for dir_path in possible_test_mask_dirs:
        if os.path.exists(dir_path):
            test_mask_dir = dir_path
            break
    
    if test_mask_dir is None:
        print("Warning: Test mask directory not found! Using validation masks for testing.")
        test_mask_dir = validation_mask_dir
    
    print(f"Using test mask directory: {test_mask_dir}")
    
    # Collect paths for each split
    splits = [
        ('training', train_dir, train_mask_dir),
        ('validation', validation_dir, validation_mask_dir),
        ('test', test_dir, test_mask_dir)
    ]
    
    datasets = {}
    
    for split_name, image_dir, mask_dir in splits:
        # Collect image paths
        image_paths = []
        for f in os.listdir(image_dir):
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif')):
                image_paths.append(os.path.join(image_dir, f))
        
        image_paths = sorted(image_paths)
        
        # Find corresponding mask files
        mask_paths = []
        valid_image_paths = []
        
        for img_path in image_paths:
            img_name = os.path.basename(img_path)
            img_base = os.path.splitext(img_name)[0]
            
            # Try different mask naming patterns
            possible_mask_patterns = [
                f"{img_base}_segmentation.png",
                f"{img_base}_segmentation.jpg",
                f"{img_base}.png",
                f"{img_base}.jpg",
                f"{img_base}_mask.png",
                f"{img_base}_mask.jpg",
            ]
            
            mask_found = False
            for mask_pattern in possible_mask_patterns:
                mask_path = os.path.join(mask_dir, mask_pattern)
                if os.path.exists(mask_path):
                    mask_paths.append(mask_path)
                    valid_image_paths.append(img_path)
                    mask_found = True
                    break
            
            if not mask_found:
                print(f"Warning: No mask found for {img_name} in {mask_dir}")
        
        # Use only valid pairs
        image_paths = valid_image_paths
        
        # Print dataset statistics
        print(f"\n{split_name.capitalize()} set:")
        print(f"  Images: {len(image_paths)}")
        print(f"  Masks: {len(mask_paths)}")
        
        if len(image_paths) > 0:
            print(f"  First image: {os.path.basename(image_paths[0])}")
            print(f"  First mask: {os.path.basename(mask_paths[0])}")
        
        # Transformations
        transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor()
        ])
        
        # Create dataset (augment only the training set)
        augment = (split_name == 'training')
        datasets[split_name] = ISIC2018Dataset(image_paths, mask_paths, transform, augment=augment)
    
    return datasets['training'], datasets['validation'], datasets['test']
