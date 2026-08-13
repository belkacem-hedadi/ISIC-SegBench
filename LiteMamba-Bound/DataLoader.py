import torch
import numpy as np
from PIL import Image
import os
import glob
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

# Fixed resize size for all images and masks
IMG_SIZE = (256, 256)

class RandomCrop(transforms.RandomResizedCrop):
    def __call__(self, imgs):
        i, j, h, w = self.get_params(imgs[0], self.scale, self.ratio)
        for imgCount in range(len(imgs)):
            imgs[imgCount] = transforms.functional.resized_crop(imgs[imgCount], i, j, h, w, self.size, self.interpolation)
        return imgs

class ISICLoader(Dataset):
    """
    Dataset loader for ISIC 2016, 2017, 2018.
    Automatically detects the year based on folder structure.
    """
    def __init__(self, data_path, year=None, split='train', transform=True, seed=42, **kwargs):
        """
        data_path: root directory of the dataset (e.g., './ISIC2018')
        year: ignored (auto-detected from folder structure)
        split: 'train', 'val', or 'test'
        transform: whether to apply data augmentation (only for training)
        seed: random seed for ISIC 2016 split
        """
        self.data_path = data_path
        self.split = split
        self.transform = transform
        self.seed = seed
        self.images = []
        self.masks = []

        # Detect year by checking existing subdirectories
        self.year = self._detect_year()
        self._load_data()

    def _detect_year(self):
        """Infer ISIC year from folder names."""
        if os.path.exists(os.path.join(self.data_path, 'ISBI2016_ISIC_Part1_Training_Data')):
            return '2016'
        elif os.path.exists(os.path.join(self.data_path, 'ISIC-2017_Training_Data')):
            return '2017'
        elif os.path.exists(os.path.join(self.data_path, 'ISIC2018_Task1-2_Training_Input')):
            return '2018'
        else:
            raise FileNotFoundError(f"Could not detect ISIC year from {self.data_path}. Please ensure the folder structure is correct.")

    def _find_mask(self, img_path, mask_dir, patterns):
        """Find corresponding mask file for a given image."""
        basename = os.path.splitext(os.path.basename(img_path))[0]
        for pattern in patterns:
            mask_path = os.path.join(mask_dir, basename + pattern)
            if os.path.exists(mask_path):
                return mask_path
        possible = glob.glob(os.path.join(mask_dir, basename + '*'))
        if possible:
            return possible[0]
        raise FileNotFoundError(f"Mask for {img_path} not found in {mask_dir}")

    def _load_data(self):
        if self.year == '2016':
            train_img_dir = os.path.join(self.data_path, 'ISBI2016_ISIC_Part1_Training_Data')
            train_mask_dir = os.path.join(self.data_path, 'ISBI2016_ISIC_Part1_Training_GroundTruth')
            test_img_dir = os.path.join(self.data_path, 'ISBI2016_ISIC_Part1_Test_Data')
            test_mask_dir = os.path.join(self.data_path, 'ISBI2016_ISIC_Part1_Test_GroundTruth')
            patterns = ['_Segmentation.png', '_segmentation.png', '.png', '_mask.png', '_groundtruth.png']

            if self.split in ['train', 'val']:
                all_imgs = sorted(glob.glob(os.path.join(train_img_dir, '*.jpg')) +
                                  glob.glob(os.path.join(train_img_dir, '*.png')))
                all_masks = [self._find_mask(img, train_mask_dir, patterns) for img in all_imgs]
                train_imgs, val_imgs, train_masks, val_masks = train_test_split(
                    all_imgs, all_masks, test_size=0.2, random_state=self.seed, shuffle=True)
                if self.split == 'train':
                    self.images = train_imgs
                    self.masks = train_masks
                else:
                    self.images = val_imgs
                    self.masks = val_masks
            else:  # test
                self.images = sorted(glob.glob(os.path.join(test_img_dir, '*.jpg')) +
                                     glob.glob(os.path.join(test_img_dir, '*.png')))
                self.masks = [self._find_mask(img, test_mask_dir, patterns) for img in self.images]

        elif self.year == '2017':
            train_img_dir = os.path.join(self.data_path, 'ISIC-2017_Training_Data')
            train_mask_dir = os.path.join(self.data_path, 'ISIC-2017_Training_Part1_GroundTruth')
            val_img_dir = os.path.join(self.data_path, 'ISIC-2017_Validation_Data')
            val_mask_dir = os.path.join(self.data_path, 'ISIC-2017_Validation_Part1_GroundTruth')
            test_img_dir = os.path.join(self.data_path, 'ISIC-2017_Test_v2_Data')
            test_mask_dir = os.path.join(self.data_path, 'ISIC-2017_Test_v2_Part1_GroundTruth')
            patterns = ['_segmentation.png', '_Segmentation.png', '.png', '_mask.png', '_groundtruth.png']

            if self.split == 'train':
                img_dir, mask_dir = train_img_dir, train_mask_dir
            elif self.split == 'val':
                img_dir, mask_dir = val_img_dir, val_mask_dir
            else:
                img_dir, mask_dir = test_img_dir, test_mask_dir

            self.images = sorted(glob.glob(os.path.join(img_dir, '*.jpg')) +
                                 glob.glob(os.path.join(img_dir, '*.png')))
            self.masks = [self._find_mask(img, mask_dir, patterns) for img in self.images]

        elif self.year == '2018':
            train_img_dir = os.path.join(self.data_path, 'ISIC2018_Task1-2_Training_Input')
            train_mask_dir = os.path.join(self.data_path, 'ISIC2018_Task1_Training_GroundTruth')
            val_img_dir = os.path.join(self.data_path, 'ISIC2018_Task1-2_Validation_Input')
            val_mask_dir = os.path.join(self.data_path, 'ISIC2018_Task1_Validation_GroundTruth')
            test_img_dir = os.path.join(self.data_path, 'ISIC2018_Task1-2_Test_Input')
            test_mask_dir = os.path.join(self.data_path, 'ISIC2018_Task1_Test_GroundTruth')
            patterns = ['_segmentation.png', '_Segmentation.png', '.png', '_mask.png', '_groundtruth.png']

            if self.split == 'train':
                img_dir, mask_dir = train_img_dir, train_mask_dir
            elif self.split == 'val':
                img_dir, mask_dir = val_img_dir, val_mask_dir
            else:
                img_dir, mask_dir = test_img_dir, test_mask_dir

            self.images = sorted(glob.glob(os.path.join(img_dir, '*.jpg')) +
                                 glob.glob(os.path.join(img_dir, '*.png')))
            self.masks = [self._find_mask(img, mask_dir, patterns) for img in self.images]

        else:
            raise ValueError("Unsupported year. Must be 2016, 2017, or 2018.")

        if not self.images:
            raise FileNotFoundError(f"No images found for {self.year} {self.split} split. Check data_path: {self.data_path}")

    def __len__(self):
        return len(self.images)

    def rotate(self, image, mask, degrees=(-15, 15), p=0.5):
        if torch.rand(1) < p:
            degree = np.random.uniform(*degrees)
            image = image.rotate(degree, Image.NEAREST)
            mask = mask.rotate(degree, Image.NEAREST)
        return image, mask

    def horizontal_flip(self, image, mask, p=0.5):
        if torch.rand(1) < p:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
        return image, mask

    def vertical_flip(self, image, mask, p=0.5):
        if torch.rand(1) < p:
            image = image.transpose(Image.FLIP_TOP_BOTTOM)
            mask = mask.transpose(Image.FLIP_TOP_BOTTOM)
        return image, mask

    def random_resized_crop(self, image, mask, p=0.1):
        if torch.rand(1) < p:
            image, mask = RandomCrop(IMG_SIZE, scale=(0.8, 0.95))([image, mask])
        return image, mask

    def augment(self, image, mask):
        image, mask = self.random_resized_crop(image, mask)
        image, mask = self.rotate(image, mask)
        image, mask = self.horizontal_flip(image, mask)
        image, mask = self.vertical_flip(image, mask)
        return image, mask

    def __getitem__(self, idx):
        img_path = self.images[idx]
        mask_path = self.masks[idx]
        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')

        # Resize to fixed size to ensure consistent tensor shapes
        image = image.resize(IMG_SIZE, Image.BILINEAR)
        mask = mask.resize(IMG_SIZE, Image.NEAREST)

        if self.transform:
            image, mask = self.augment(image, mask)

        image = transforms.ToTensor()(image)
        mask = np.asarray(mask, np.int64)
        # Ensure binary mask (0/1) – threshold if needed
        mask = (mask > 0).astype(np.int64)
        mask = torch.from_numpy(mask[np.newaxis])  # shape (1, H, W)

        return image, mask

# Alias for compatibility with scripts that use ISICDataset
ISICDataset = ISICLoader