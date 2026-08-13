import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import numpy as np

from config import DATA_ROOT, IMAGE_SIZE


# Fixed Dataset Class
class ISIC2017Dataset(Dataset):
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
        
        # Convert ISIC2017 mask values to binary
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


# Prepare datasets using ORIGINAL ISIC2017 SPLITS
def prepare_original_splits():
    """
    Use the original ISIC2017 splits:
    - Training set: ISIC-2017_Training_Data (images) + ISIC-2017_Training_Part1_GroundTruth (masks)
    - Validation set: ISIC-2017_Validation_Data + ISIC-2017_Validation_Part1_GroundTruth
    - Test set: ISIC-2017_Test_v2_Data + ISIC-2017_Test_v2_Part1_GroundTruth
    """
    print("Loading ORIGINAL ISIC2017 splits...")
    
    splits_info = {
        'train': {
            'image_dir': os.path.join(DATA_ROOT, "ISIC-2017_Training_Data"),
            'mask_dir': os.path.join(DATA_ROOT, "ISIC-2017_Training_Part1_GroundTruth"),
        },
        'val': {
            'image_dir': os.path.join(DATA_ROOT, "ISIC-2017_Validation_Data"),
            'mask_dir': os.path.join(DATA_ROOT, "ISIC-2017_Validation_Part1_GroundTruth"),
        },
        'test': {
            'image_dir': os.path.join(DATA_ROOT, "ISIC-2017_Test_v2_Data"),
            'mask_dir': os.path.join(DATA_ROOT, "ISIC-2017_Test_v2_Part1_GroundTruth"),
        }
    }
    
    datasets = {}
    for split_name, split_info in splits_info.items():
        image_dir = split_info['image_dir']
        mask_dir = split_info['mask_dir']
        
        if not os.path.exists(image_dir):
            print(f"Error: {image_dir} does not exist!")
            continue
            
        if not os.path.exists(mask_dir):
            print(f"Error: {mask_dir} does not exist!")
            continue
        
        # Get all image files
        image_files = []
        for f in os.listdir(image_dir):
            if f.lower().endswith(('.jpg', '.png', '.jpeg')) and not f.startswith("."):
                image_files.append(os.path.join(image_dir, f))
        
        image_files = sorted(image_files)
        
        # Create corresponding mask paths
        mask_files = []
        valid_image_files = []
        for img_path in image_files:
            img_name = os.path.splitext(os.path.basename(img_path))[0]
            
            # Try different mask naming conventions (ensure _segmentation.png is first)
            mask_candidates = [
                os.path.join(mask_dir, f"{img_name}_segmentation.png"),
                os.path.join(mask_dir, f"{img_name}.png"),
                os.path.join(mask_dir, f"{img_name}_mask.png"),
            ]
            
            found = False
            for mask_path in mask_candidates:
                if os.path.exists(mask_path):
                    mask_files.append(mask_path)
                    valid_image_files.append(img_path)
                    found = True
                    break
            
            if not found:
                print(f"Warning: No mask found for {img_name}")
        
        print(f"{split_name.upper()} set: {len(valid_image_files)} images")
        
        if len(valid_image_files) == 0:
            print(f"Error: No valid image-mask pairs found for {split_name} split!")
            continue
        
        # Create dataset - using ISIC2017Dataset
        augment = (split_name == 'train')
        dataset = ISIC2017Dataset(valid_image_files, mask_files, augment=augment)
        datasets[split_name] = dataset
        
        if len(valid_image_files) > 0:
            print(f"  Sample: {os.path.basename(valid_image_files[0])} -> {os.path.basename(mask_files[0])}")
    
    return datasets['train'], datasets['val'], datasets['test']
