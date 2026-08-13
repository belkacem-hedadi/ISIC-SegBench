import os
import zipfile
import requests
import torch
from torch.utils.data import Dataset, random_split
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

from config import DATA_ROOT, IMAGE_SIZE


# Download ISIC 2018 dataset with official splits (kept but not used for ISIC 2016)
def download_isic2018_with_splits():
    """Download ISIC 2018 dataset with official train/validation/test splits"""
    
    # Create directories
    os.makedirs(DATA_ROOT, exist_ok=True)
    
    # URLs for different splits (official competition splits)
    urls = {
        'train_images': 'https://isic-challenge-data.s3.amazonaws.com/2018/ISIC2018_Task1-2_Training_Input.zip',
        'train_masks': 'https://isic-challenge-data.s3.amazonaws.com/2018/ISIC2018_Task1_Training_GroundTruth.zip',
        'validation_images': 'https://isic-challenge-data.s3.amazonaws.com/2018/ISIC2018_Task1-2_Validation_Input.zip',
        'validation_masks': 'https://isic-challenge-data.s3.amazonaws.com/2018/ISIC2018_Task1_Validation_GroundTruth.zip',
        'test_images': 'https://isic-challenge-data.s3.amazonaws.com/2018/ISIC2018_Task1-2_Test_Input.zip'
        # Note: Test masks are not publicly available (competition) - you need to obtain them separately.
        # If you have them, place them in a folder named ISIC2018_Task1_Test_GroundTruth under DATA_ROOT.
    }
    
    # File paths
    file_paths = {}
    for key, url in urls.items():
        filename = os.path.join(DATA_ROOT, f"{key}.zip")
        file_paths[key] = filename
        
        # Extract directory name from zip
        dir_name = filename.replace('.zip', '').replace('_Input', '').replace('_GroundTruth', '')
        extract_dir = os.path.join(DATA_ROOT, os.path.basename(dir_name))
        
        # Check if already downloaded and extracted
        if os.path.exists(extract_dir) and len(os.listdir(extract_dir)) > 0:
            print(f"✓ {key} already exists")
            continue
            
        # Download if not exists
        print(f"Downloading {key}...")
        try:
            response = requests.get(url, stream=True, timeout=60)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            
            with open(filename, 'wb') as f:
                with tqdm(total=total_size, unit='B', unit_scale=True, desc=key) as pbar:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                        pbar.update(len(chunk))
            
            # Extract
            print(f"Extracting {key}...")
            with zipfile.ZipFile(filename, 'r') as zip_ref:
                zip_ref.extractall(DATA_ROOT)
            
            # Clean up zip file
            os.remove(filename)
            
        except Exception as e:
            print(f"Error downloading {key}: {e}")
            if os.path.exists(filename):
                os.remove(filename)
    
    return True

class ISIC2016Dataset(Dataset):
    def __init__(self, image_dir, mask_dir=None, augment=False):
        """
        Args:
            image_dir: Directory containing images
            mask_dir: Directory containing masks (None for test set)
            augment: Whether to apply data augmentation
        """
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.augment = augment
        
        # Get all image files
        self.image_files = sorted([f for f in os.listdir(image_dir) 
                                  if f.endswith('.jpg') or f.endswith('.png')])
        
        # Get corresponding mask files if available
        self.mask_files = []
        if mask_dir and os.path.exists(mask_dir):
            for img_file in self.image_files:
                # Try different naming conventions
                base_name = os.path.splitext(img_file)[0]
                # "_Segmentation.png" first (ISIC 2016 pattern)
                mask_candidates = [
                    f"{base_name}_Segmentation.png",
                    f"{base_name}_segmentation.png",
                    f"{base_name}.png",
                    f"{base_name}_segmentation.jpg",
                    f"{base_name}.jpg"
                ]
                
                mask_found = False
                for mask_candidate in mask_candidates:
                    mask_path = os.path.join(mask_dir, mask_candidate)
                    if os.path.exists(mask_path):
                        self.mask_files.append(mask_candidate)
                        mask_found = True
                        break
                
                if not mask_found:
                    print(f"Warning: Mask not found for {img_file}")
                    self.mask_files.append(None)
        else:
            self.mask_files = [None] * len(self.image_files)
        
        # Base transforms
        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor()
        ])
        
        # Normalization
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        try:
            # Load image
            img_path = os.path.join(self.image_dir, self.image_files[idx])
            image = Image.open(img_path).convert('RGB')
            
            # Initialize mask as zeros (for test set)
            mask = None
            
            # Load mask if available
            if self.mask_files[idx] is not None:
                mask_path = os.path.join(self.mask_dir, self.mask_files[idx])
                mask = Image.open(mask_path).convert('L')
            else:
                # Create dummy mask for test set
                mask = Image.new('L', image.size, 0)
            
            # Apply transforms
            image = self.transform(image)
            mask = self.transform(mask)
            
            # Data augmentation
            if self.augment and mask is not None:
                # Random horizontal flip
                if torch.rand(1).item() > 0.5:
                    image = torch.flip(image, [2])
                    mask = torch.flip(mask, [2])
                
                # Random vertical flip
                if torch.rand(1).item() > 0.5:
                    image = torch.flip(image, [1])
                    mask = torch.flip(mask, [1])
                
                # Random rotation
                if torch.rand(1).item() > 0.5:
                    angle = torch.randint(-15, 15, (1,)).item()
                    from torchvision.transforms import functional as F
                    image = F.rotate(image, angle)
                    mask = F.rotate(mask, angle)
            
            # Normalize image
            image = self.normalize(image)
            
            # Convert mask to binary
            if mask is not None:
                mask = (mask > 0.5).float()
            
            return image, mask, self.image_files[idx]
            
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Return dummy data
            return torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE), torch.zeros(1, IMAGE_SIZE, IMAGE_SIZE), "error"

# Prepare datasets using ISIC 2016 official splits (no official validation, we create one)
def prepare_datasets():
    """Load datasets using ISIC 2016 official splits (no official validation, we create one)"""
    # Define directories for ISIC 2016
    train_dir = os.path.join(DATA_ROOT, "ISBI2016_ISIC_Part1_Training_Data")
    train_mask_dir = os.path.join(DATA_ROOT, "ISBI2016_ISIC_Part1_Training_GroundTruth")
    
    test_dir = os.path.join(DATA_ROOT, "ISBI2016_ISIC_Part1_Test_Data")
    test_mask_dir = os.path.join(DATA_ROOT, "ISBI2016_ISIC_Part1_Test_GroundTruth")
    
    if not os.path.exists(test_mask_dir):
        print("Warning: Test mask directory not found. Test set will have no masks (dummy masks created).")
        test_mask_dir = None
    
    print("\n" + "="*70)
    print("DATASET INFORMATION (ISIC 2016)")
    print("="*70)
    
    # Create full training dataset
    full_train_dataset = ISIC2016Dataset(train_dir, train_mask_dir, augment=True)
    print(f"Full training set: {len(full_train_dataset)} images")
    
    # Split training set into train (80%) and validation (20%) with fixed seed
    train_size = int(0.8 * len(full_train_dataset))
    val_size = len(full_train_dataset) - train_size
    generator = torch.Generator().manual_seed(42)
    train_dataset, validation_dataset = random_split(
        full_train_dataset, [train_size, val_size], generator=generator
    )
    print(f"Training split: {len(train_dataset)} images")
    print(f"Validation split: {len(validation_dataset)} images")
    
    # Test set
    test_dataset = ISIC2016Dataset(test_dir, mask_dir=test_mask_dir, augment=False)
    print(f"Test set: {len(test_dataset)} images")
    if test_mask_dir is not None:
        print("  (with ground truth masks)")
    else:
        print("  (without ground truth masks)")
    print("="*70)
    
    return train_dataset, validation_dataset, test_dataset
