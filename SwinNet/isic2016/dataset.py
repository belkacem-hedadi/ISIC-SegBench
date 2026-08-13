import os
import random
import numpy as np
from PIL import Image, ImageEnhance
import torch.utils.data as data
import torchvision.transforms as transforms

from config import DATA_ROOT, IMAGE_SIZE


# ============================================================================
# AUTO-DETECT FOLDER STRUCTURE
# ============================================================================

def find_folders():
    """Auto-detect the correct folder names in ISIC2016 directory."""
    print("="*70)
    print("Auto-detecting folder structure...")
    print("="*70)
    
    if not os.path.exists(DATA_ROOT):
        raise FileNotFoundError(f"Data root does not exist: {DATA_ROOT}")
    
    all_folders = [f for f in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, f))]
    print(f"\nFound {len(all_folders)} folders in {DATA_ROOT}:")
    for folder in sorted(all_folders):
        print(f"  - {folder}")
    
    # CHANGED: First check for ISIC2016 specific folders (no validation set)
    isic2016_train_img = 'ISBI2016_ISIC_Part1_Training_Data'
    isic2016_train_mask = 'ISBI2016_ISIC_Part1_Training_GroundTruth'
    isic2016_test_img = 'ISBI2016_ISIC_Part1_Test_Data'
    isic2016_test_mask = 'ISBI2016_ISIC_Part1_Test_GroundTruth'
    
    if (isic2016_train_img in all_folders and isic2016_train_mask in all_folders and
        isic2016_test_img in all_folders and isic2016_test_mask in all_folders):
        print("\n✓ Detected ISIC2016 folder structure:")
        print(f"  ✓ train_img: {isic2016_train_img}")
        print(f"  ✓ train_mask: {isic2016_train_mask}")
        print(f"  ✓ test_img: {isic2016_test_img}")
        print(f"  ✓ test_mask: {isic2016_test_mask}")
        print("  ⚠ No official validation set – will split training data later.")
        return {
            'train_img': isic2016_train_img,
            'train_mask': isic2016_train_mask,
            'val_img': '',   # empty, will be created from train split
            'val_mask': '',
            'test_img': isic2016_test_img,
            'test_mask': isic2016_test_mask,
        }
    
    # Otherwise, keep original ISIC2018 patterns (for compatibility if needed)
    patterns = [
        # Pattern 1: Official with Task1-2 and Task1
        {
            'train_img': 'ISIC2018_Task1-2_Training_Input',
            'train_mask': 'ISIC2018_Task1_Training_GroundTruth',
            'val_img': 'ISIC2018_Task1-2_Validation_Input',
            'val_mask': 'ISIC2018_Task1_Validation_GroundTruth',
            'test_img': 'ISIC2018_Task1-2_Test_Input',
            'test_mask': 'ISIC2018_Task1_Test_GroundTruth',
        },
        # Pattern 2: Only Task1
        {
            'train_img': 'ISIC2018_Task1_Training_Input',
            'train_mask': 'ISIC2018_Task1_Training_GroundTruth',
            'val_img': 'ISIC2018_Task1_Validation_Input',
            'val_mask': 'ISIC2018_Task1_Validation_GroundTruth',
            'test_img': 'ISIC2018_Task1_Test_Input',
            'test_mask': 'ISIC2018_Task1_Test_GroundTruth',
        },
        # Pattern 3: Without ISIC2018 prefix
        {
            'train_img': 'Training_Input',
            'train_mask': 'Training_GroundTruth',
            'val_img': 'Validation_Input',
            'val_mask': 'Validation_GroundTruth',
            'test_img': 'Test_Input',
            'test_mask': 'Test_GroundTruth',
        },
        # Pattern 4: Simple lowercase
        {
            'train_img': 'train',
            'train_mask': 'train_GT',
            'val_img': 'val',
            'val_mask': 'val_GT',
            'test_img': 'test',
            'test_mask': 'test_GT',
        },
        # Pattern 5: Alternative simple names
        {
            'train_img': 'train_images',
            'train_mask': 'train_masks',
            'val_img': 'val_images',
            'val_mask': 'val_masks',
            'test_img': 'test_images',
            'test_mask': 'test_masks',
        },
    ]
    
    # Try each pattern
    for i, pattern in enumerate(patterns, 1):
        matches = sum(1 for folder in pattern.values() if folder in all_folders)
        if matches >= 4:  # At least train folders must exist
            print(f"\n✓ Detected Pattern {i}:")
            for key, folder in pattern.items():
                exists = "✓" if folder in all_folders else "✗"
                print(f"  {exists} {key}: {folder}")
            return pattern
    
    # If no pattern matched, print error and exit
    print("\n✗ Could not auto-detect folder structure!")
    print("\nPlease ensure your ISIC2016 folder contains:")
    print("  - Training images folder (ISBI2016_ISIC_Part1_Training_Data)")
    print("  - Training masks folder (ISBI2016_ISIC_Part1_Training_GroundTruth)")
    print("  - Test images folder (ISBI2016_ISIC_Part1_Test_Data)")
    print("  - Test masks folder (ISBI2016_ISIC_Part1_Test_GroundTruth)")
    raise ValueError("Could not detect ISIC2016 folder structure")


# ============================================================================
# DATASET
# ============================================================================

def cv_random_flip(img, label):
    if random.randint(0, 1) == 1:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        label = label.transpose(Image.FLIP_LEFT_RIGHT)
    return img, label


def randomCrop(image, label):
    border = 30
    image_width, image_height = image.size
    crop_win_width = np.random.randint(image_width - border, image_width)
    crop_win_height = np.random.randint(image_height - border, image_height)
    random_region = (
        (image_width - crop_win_width) >> 1, (image_height - crop_win_height) >> 1,
        (image_width + crop_win_width) >> 1, (image_height + crop_win_height) >> 1)
    return image.crop(random_region), label.crop(random_region)


def randomRotation(image, label):
    if random.random() > 0.8:
        random_angle = np.random.randint(-15, 15)
        image = image.rotate(random_angle, Image.BICUBIC)
        label = label.rotate(random_angle, Image.BICUBIC)
    return image, label


def colorEnhance(image):
    bright_intensity = random.randint(5, 15) / 10.0
    image = ImageEnhance.Brightness(image).enhance(bright_intensity)
    contrast_intensity = random.randint(5, 15) / 10.0
    image = ImageEnhance.Contrast(image).enhance(contrast_intensity)
    color_intensity = random.randint(0, 20) / 10.0
    image = ImageEnhance.Color(image).enhance(color_intensity)
    sharp_intensity = random.randint(0, 30) / 10.0
    image = ImageEnhance.Sharpness(image).enhance(sharp_intensity)
    return image


def randomPeper(img):
    img = np.array(img)
    noiseNum = int(0.0015 * img.shape[0] * img.shape[1])
    for i in range(noiseNum):
        randX = random.randint(0, img.shape[0] - 1)
        randY = random.randint(0, img.shape[1] - 1)
        img[randX, randY] = 0 if random.randint(0, 1) == 0 else 255
    return Image.fromarray(img)


class ISIC2016Dataset(data.Dataset):
    def __init__(self, image_paths, mask_paths, augment=False):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.augment = augment
        
        self.img_transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        self.gt_transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor()])

    def __getitem__(self, idx):
        image = self.rgb_loader(self.image_paths[idx])
        gt = self.binary_loader(self.mask_paths[idx])

        if self.augment:
            image, gt = cv_random_flip(image, gt)
            image, gt = randomCrop(image, gt)
            image, gt = randomRotation(image, gt)
            image = colorEnhance(image)
            gt = randomPeper(gt)
        
        image = self.img_transform(image)
        gt = self.gt_transform(gt)
        gt = (gt > 0.5).float()

        return image, gt

    def rgb_loader(self, path):
        with open(path, 'rb') as f:
            return Image.open(f).convert('RGB')

    def binary_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f).convert('L')
            mask_np = np.array(img)
            mask_np = (mask_np > 128).astype(np.uint8) * 255
            return Image.fromarray(mask_np)

    def __len__(self):
        return len(self.image_paths)


def prepare_data_splits():
    """Auto-detect and load data splits for ISIC2016."""
    folder_pattern = find_folders()
    
    splits_info = {
        'train': {
            'image_dir': os.path.join(DATA_ROOT, folder_pattern['train_img']),
            'mask_dir': os.path.join(DATA_ROOT, folder_pattern['train_mask']),
        },
        'val': {
            'image_dir': os.path.join(DATA_ROOT, folder_pattern['val_img']) if folder_pattern['val_img'] else '',
            'mask_dir': os.path.join(DATA_ROOT, folder_pattern['val_mask']) if folder_pattern['val_mask'] else '',
        },
        'test': {
            'image_dir': os.path.join(DATA_ROOT, folder_pattern.get('test_img', '')),
            'mask_dir': os.path.join(DATA_ROOT, folder_pattern.get('test_mask', '')),
        }
    }
    
    print("\n" + "="*70)
    print("Loading datasets for ISIC2016...")
    print("="*70)
    
    datasets = {}
    # First load train and test
    for split_name in ['train', 'test']:
        split_info = splits_info[split_name]
        image_dir = split_info['image_dir']
        mask_dir = split_info['mask_dir']
        
        if not os.path.exists(image_dir):
            print(f"⚠ Skipping {split_name}: {image_dir} does not exist")
            continue
        if not os.path.exists(mask_dir):
            print(f"⚠ Skipping {split_name}: {mask_dir} does not exist")
            continue
        
        # Get all image files
        image_files = [os.path.join(image_dir, f) for f in os.listdir(image_dir) 
                      if f.lower().endswith(('.jpg', '.png', '.jpeg')) and not f.startswith('.')]
        image_files = sorted(image_files)
        
        # Create corresponding mask paths
        mask_files = []
        valid_image_files = []
        for img_path in image_files:
            img_name = os.path.splitext(os.path.basename(img_path))[0]
            
            # CHANGED: Added '_Segmentation.png' as first candidate for ISIC2016 masks
            mask_candidates = [
                os.path.join(mask_dir, f"{img_name}_Segmentation.png"),
                os.path.join(mask_dir, f"{img_name}_segmentation.png"),
                os.path.join(mask_dir, f"{img_name}.png"),
                os.path.join(mask_dir, f"{img_name}_mask.png"),
                os.path.join(mask_dir, f"{img_name}.jpg"),
            ]
            
            found = False
            for mask_path in mask_candidates:
                if os.path.exists(mask_path):
                    mask_files.append(mask_path)
                    valid_image_files.append(img_path)
                    found = True
                    break
            
            if not found and len(valid_image_files) < 5:  # Only show first few warnings
                print(f"  ⚠ Warning: No mask found for {img_name}")
        
        if len(valid_image_files) == 0:
            print(f"✗ {split_name.upper()} set: No valid image-mask pairs found!")
            continue
        
        print(f"✓ {split_name.upper()} set: {len(valid_image_files)} images")
        
        # Create dataset (no augmentation for test, augmentation for train later)
        augment = (split_name == 'train')
        # For train, we'll create dataset after splitting; for test, we create directly.
        if split_name == 'test':
            dataset = ISIC2016Dataset(valid_image_files, mask_files, augment=False)
            datasets[split_name] = dataset
        else:
            # Store raw lists for train; we'll split later
            datasets['train_raw'] = (valid_image_files, mask_files)
        
        if len(valid_image_files) > 0:
            print(f"  Sample: {os.path.basename(valid_image_files[0])} → {os.path.basename(mask_files[0])}")
    
    # Now handle validation split from training set
    if 'train_raw' in datasets:
        train_images, train_masks = datasets['train_raw']
        # Fixed seed for reproducibility
        random.seed(42)
        np.random.seed(42)
        indices = list(range(len(train_images)))
        np.random.shuffle(indices)
        split_ratio = 0.8
        split_idx = int(len(indices) * split_ratio)
        train_indices = indices[:split_idx]
        val_indices = indices[split_idx:]
        
        train_images_split = [train_images[i] for i in train_indices]
        train_masks_split = [train_masks[i] for i in train_indices]
        val_images_split = [train_images[i] for i in val_indices]
        val_masks_split = [train_masks[i] for i in val_indices]
        
        print(f"\n✓ Split training set into {len(train_images_split)} training and {len(val_images_split)} validation (seed=42, ratio=0.8)")
        
        train_dataset = ISIC2016Dataset(train_images_split, train_masks_split, augment=True)
        val_dataset = ISIC2016Dataset(val_images_split, val_masks_split, augment=False)
        datasets['train'] = train_dataset
        datasets['val'] = val_dataset
        del datasets['train_raw']
    else:
        train_dataset = None
        val_dataset = None
    
    return datasets.get('train'), datasets.get('val'), datasets.get('test')
