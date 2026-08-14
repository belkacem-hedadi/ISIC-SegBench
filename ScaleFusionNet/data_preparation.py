import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
import cv2
import os
from sklearn.model_selection import train_test_split

class ISICDataset(Dataset):
    def __init__(self, root, year, split='train', common_transform=None, img_transform=None, mask_transform=None):
        """
        root: base directory of the dataset (e.g., './ISIC2016')
        year: 2016, 2017, or 2018
        split: 'train', 'val', 'test'
        common_transform: transforms to be applied identically to both image and mask
                         (e.g., Resize, RandomHorizontalFlip, RandomRotation)
        img_transform: additional transforms for image only (e.g., ToTensor, Normalize)
        mask_transform: additional transforms for mask only (e.g., ToTensor)
        """
        self.root = root
        self.year = year
        self.split = split
        self.common_transform = common_transform
        self.img_transform = img_transform
        self.mask_transform = mask_transform

        # Directory mappings for each year and split
        dirs = {
            2016: {
                'train': ('ISBI2016_ISIC_Part1_Training_Data',
                          'ISBI2016_ISIC_Part1_Training_GroundTruth'),
                'test':  ('ISBI2016_ISIC_Part1_Test_Data',
                          'ISBI2016_ISIC_Part1_Test_GroundTruth'),
                # validation is created artificially from train; not predefined
            },
            2017: {
                'train': ('ISIC-2017_Training_Data',
                          'ISIC-2017_Training_Part1_GroundTruth'),
                'val':   ('ISIC-2017_Validation_Data',
                          'ISIC-2017_Validation_Part1_GroundTruth'),
                'test':  ('ISIC-2017_Test_v2_Data',
                          'ISIC-2017_Test_v2_Part1_GroundTruth'),
            },
            2018: {
                'train': ('ISIC2018_Task1-2_Training_Input',
                          'ISIC2018_Task1_Training_GroundTruth'),
                'val':   ('ISIC2018_Task1-2_Validation_Input',
                          'ISIC2018_Task1_Validation_GroundTruth'),
                'test':  ('ISIC2018_Task1-2_Test_Input',
                          'ISIC2018_Task1_Test_GroundTruth'),
            }
        }

        if year not in dirs:
            raise ValueError(f"Year {year} not supported. Choose from 2016, 2017, 2018.")
        if split not in dirs[year]:
            if year == 2016 and split == 'val':
                
                pass
            else:
                raise ValueError(f"Split {split} not available for year {year}.")

        if year == 2016 and split == 'val':
            img_dir_name, mask_dir_name = dirs[2016]['train']
        else:
            img_dir_name, mask_dir_name = dirs[year].get(split, (None, None))
            if img_dir_name is None:
                raise ValueError(f"Invalid split {split} for year {year}")

        self.img_dir = os.path.join(root, img_dir_name)
        self.mask_dir = os.path.join(root, mask_dir_name)

        if not os.path.exists(self.img_dir):
            raise FileNotFoundError(f"Image directory not found: {self.img_dir}")
        if not os.path.exists(self.mask_dir):
            raise FileNotFoundError(f"Mask directory not found: {self.mask_dir}")

        self.images = [f for f in os.listdir(self.img_dir) if f.lower().endswith(('.jpg', '.png'))]

        # Mask filename patterns (order matters: 2016 uses capital S)
        self.mask_patterns = ['_Segmentation.png', '_segmentation.png', '.png', '_mask.png', '_groundtruth.png']

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.img_dir, img_name)

        # Find corresponding mask
        mask_path = None
        base = os.path.splitext(img_name)[0]
        for pattern in self.mask_patterns:
            candidate = os.path.join(self.mask_dir, base + pattern)
            if os.path.exists(candidate):
                mask_path = candidate
                break
        if mask_path is None:
            possible = [f for f in os.listdir(self.mask_dir) if f.startswith(base)]
            if possible:
                mask_path = os.path.join(self.mask_dir, possible[0])
            else:
                raise FileNotFoundError(f"Mask not found for image {img_name}")

        # Read image (RGB) and mask (grayscale)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # Convert to PIL for transforms
        from PIL import Image
        image = Image.fromarray(image)
        mask = Image.fromarray(mask)

        # Apply common transform (e.g., Resize, augmentations) identically to both
        if self.common_transform is not None:
            # Ensure the same random state is used for both
            seed = torch.randint(0, 2**32, (1,)).item()
            torch.manual_seed(seed)
            image = self.common_transform(image)
            torch.manual_seed(seed)   # reset for mask
            mask = self.common_transform(mask)

        # Apply image-only transform (ToTensor + Normalize)
        if self.img_transform is not None:
            image = self.img_transform(image)
        # Apply mask-only transform (ToTensor, no normalisation)
        if self.mask_transform is not None:
            mask = self.mask_transform(mask)

        # Ensure mask is binary (threshold at 0.5)
        mask = (mask > 0.5).float()

        return image, mask


def get_loaders(root, year, batch_size=8):
    """
    Returns train_loader, val_loader, test_loader for the given year.
    For ISIC 2016, validation is created from training set (80/20 split, seed=42).
    """
    # Common transforms: resize to 224x224 and optional augmentations (only for training)
    train_common = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
    ])
    val_common = transforms.Compose([
        transforms.Resize((224, 224)),
    ])

    # Image-specific: ToTensor + ImageNet normalisation
    img_final = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Mask-specific: ToTensor only (no normalisation)
    mask_final = transforms.ToTensor()

    if year == 2016:
        full_train = ISICDataset(root, year, split='train',
                                 common_transform=train_common,
                                 img_transform=img_final,
                                 mask_transform=mask_final)
        indices = list(range(len(full_train)))
        train_idx, val_idx = train_test_split(indices, test_size=0.2, random_state=42, shuffle=True)
        train_dataset = Subset(full_train, train_idx)
        val_dataset = Subset(full_train, val_idx)
        # Test dataset uses val_common (no augmentation)
        test_dataset = ISICDataset(root, year, split='test',
                                   common_transform=val_common,
                                   img_transform=img_final,
                                   mask_transform=mask_final)
    else:
        train_dataset = ISICDataset(root, year, split='train',
                                    common_transform=train_common,
                                    img_transform=img_final,
                                    mask_transform=mask_final)
        val_dataset = ISICDataset(root, year, split='val',
                                  common_transform=val_common,
                                  img_transform=img_final,
                                  mask_transform=mask_final)
        test_dataset = ISICDataset(root, year, split='test',
                                   common_transform=val_common,
                                   img_transform=img_final,
                                   mask_transform=mask_final)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=8)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=8)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    return train_loader, val_loader, test_loader