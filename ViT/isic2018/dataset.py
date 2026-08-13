import os
import zipfile
import requests
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

from config import DATA_ROOT, IMAGE_SIZE


# Download ISIC 2018 dataset with official splits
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

# Dataset Class
class ISIC2018Dataset(Dataset):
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
                mask_candidates = [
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

# Prepare datasets using official splits
def prepare_datasets():
    """Load datasets using official ISIC 2018 splits"""
    # Define directories based on official split structure
    train_dir = os.path.join(DATA_ROOT, "ISIC2018_Task1-2_Training_Input")
    train_mask_dir = os.path.join(DATA_ROOT, "ISIC2018_Task1_Training_GroundTruth")
    
    validation_dir = os.path.join(DATA_ROOT, "ISIC2018_Task1-2_Validation_Input")
    validation_mask_dir = os.path.join(DATA_ROOT, "ISIC2018_Task1_Validation_GroundTruth")
    
    test_dir = os.path.join(DATA_ROOT, "ISIC2018_Task1-2_Test_Input")
    # Test masks: if you have them, place them in this directory
    test_mask_dir = os.path.join(DATA_ROOT, "ISIC2018_Task1_Test_GroundTruth")
    if not os.path.exists(test_mask_dir):
        print("Warning: Test mask directory not found. Test set will have no masks (dummy masks created).")
        test_mask_dir = None
    
    print("\n" + "="*70)
    print("DATASET INFORMATION")
    print("="*70)
    
    # Create datasets
    train_dataset = ISIC2018Dataset(train_dir, train_mask_dir, augment=True)
    print(f"Training set: {len(train_dataset)} images")
    
    validation_dataset = ISIC2018Dataset(validation_dir, validation_mask_dir, augment=False)
    print(f"Validation set: {len(validation_dataset)} images")
    
    test_dataset = ISIC2018Dataset(test_dir, mask_dir=test_mask_dir, augment=False)
    print(f"Test set: {len(test_dataset)} images")
    if test_mask_dir is not None:
        print("  (with ground truth masks)")
    else:
        print("  (without ground truth masks)")
    print("="*70)
    
    return train_dataset, validation_dataset, test_dataset
