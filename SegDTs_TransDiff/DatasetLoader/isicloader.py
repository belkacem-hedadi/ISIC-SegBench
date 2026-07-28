import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import random
import numpy as np
from scipy import ndimage
from scipy.ndimage import zoom


def random_rot_flip(image, label):
    image = np.transpose(image, (1,2,0))
    label = np.transpose(label, (1,2,0))

    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()

    image = np.transpose(image, (2,0,1))
    label = np.transpose(label, (2,0,1))

    return image, label


def random_rotate(image, label):
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=0, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image, label


class RandomGenerator(object):
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample['image'], sample['label']

        if random.random() > 0.5:
            image, label = random_rot_flip(image, label)
        elif random.random() > 0.5:
            image, label = random_rotate(image, label)
        x, y = image.shape
        if x != self.output_size[0] or y != self.output_size[1]:
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=3)
            label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        label = torch.from_numpy(label.astype(np.float32))
        sample = {'image': image, 'label': label.long()}
        return sample


class ISICDataset2018(Dataset):
    def __init__(self, args, data_path, transform=None, mode='Training', plane=False):
        self.data_path = data_path
        self.transform = transform
        self.mode = mode

        # Map mode to folder names
        if mode == 'Training':
            input_folder = 'ISIC2018_Task1-2_Training_Input'
            mask_folder = 'ISIC2018_Task1_Training_GroundTruth'
        elif mode == 'Validation':
            input_folder = 'ISIC2018_Task1-2_Validation_Input'
            mask_folder = 'ISIC2018_Task1_Validation_GroundTruth'
        elif mode == 'Test':
            input_folder = 'ISIC2018_Task1-2_Test_Input'
            mask_folder = 'ISIC2018_Task1_Test_GroundTruth'
        else:
            raise ValueError(f"Unsupported mode: {mode}. Use 'Training', 'Validation', or 'Test'.")

        self.input_dir = os.path.join(data_path, input_folder)
        self.mask_dir = os.path.join(data_path, mask_folder)

        # Gather all .jpg images
        self.image_files = [f for f in os.listdir(self.input_dir) if f.lower().endswith('.jpg')]
        self.image_files.sort()

        # For each image, look for mask with '_segmentation.png' suffix
        self.valid_pairs = []
        for img_file in self.image_files:
            base = os.path.splitext(img_file)[0]                     # e.g. "ISIC_0000000"
            mask_file = base + '_segmentation.png'                   
            mask_path = os.path.join(self.mask_dir, mask_file)
            if os.path.exists(mask_path):
                self.valid_pairs.append((img_file, mask_file))
            else:
                print(f"Warning: mask for {img_file} not found, skipping.")

    def __len__(self):
        return len(self.valid_pairs)

    def __getitem__(self, idx):
        img_file, mask_file = self.valid_pairs[idx]
        img_path = os.path.join(self.input_dir, img_file)
        mask_path = os.path.join(self.mask_dir, mask_file)

        # Load image (RGB) and mask (RGB) – VAE expects 3 channels
        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('RGB')   # Now 3 channels

        if self.transform:
            # Apply same transform to both, preserving random state
            state = torch.get_rng_state()
            image = self.transform(image)
            torch.set_rng_state(state)
            mask = self.transform(mask)

        # For test mode, also return the filename
        if self.mode == 'Test':
            return image, mask, img_file
        else:
            return image, mask


class ISICDataset2016(Dataset):
    """
    Dataset for ISIC 2016 (adapted from ISIC 2018).
    Folder structure expected:
        Training images: ISBI2016_ISIC_Part1_Training_Data
        Training masks:  ISBI2016_ISIC_Part1_Training_GroundTruth
        Test images:     ISBI2016_ISIC_Part1_Test_Data
        Test masks:      ISBI2016_ISIC_Part1_Test_GroundTruth
    Mask filenames: <basename>_Segmentation.png (first try), then fallback to other patterns.
    """
    def __init__(self, args, data_path, transform=None, mode='Training', plane=False):
        self.data_path = data_path
        self.transform = transform
        self.mode = mode

        # Map mode to folder names (ISIC 2016)
        if mode == 'Training':
            input_folder = 'ISBI2016_ISIC_Part1_Training_Data'
            mask_folder = 'ISBI2016_ISIC_Part1_Training_GroundTruth'
        elif mode == 'Validation':
            # No official validation set; this mode is kept for compatibility but not used in the script.
            # We map it to training folders (will not be used).
            input_folder = 'ISBI2016_ISIC_Part1_Training_Data'
            mask_folder = 'ISBI2016_ISIC_Part1_Training_GroundTruth'
        elif mode == 'Test':
            input_folder = 'ISBI2016_ISIC_Part1_Test_Data'
            mask_folder = 'ISBI2016_ISIC_Part1_Test_GroundTruth'
        else:
            raise ValueError(f"Unsupported mode: {mode}. Use 'Training', 'Validation', or 'Test'.")

        self.input_dir = os.path.join(data_path, input_folder)
        self.mask_dir = os.path.join(data_path, mask_folder)

        # Gather all .jpg images
        self.image_files = [f for f in os.listdir(self.input_dir) if f.lower().endswith('.jpg')]
        self.image_files.sort()

        # For each image, look for mask with several possible patterns
        self.valid_pairs = []
        for img_file in self.image_files:
            base = os.path.splitext(img_file)[0]                     # e.g. "ISIC_0000000"
            # Try possible mask suffixes (ISIC 2016 uses _Segmentation.png with capital S)
            possible_suffixes = [
                '_Segmentation.png',
                '_segmentation.png',
                '.png',
                '_mask.png',
                '_groundtruth.png'
            ]
            found = False
            for suffix in possible_suffixes:
                mask_file = base + suffix
                mask_path = os.path.join(self.mask_dir, mask_file)
                if os.path.exists(mask_path):
                    self.valid_pairs.append((img_file, mask_file))
                    found = True
                    break
            if not found:
                print(f"Warning: mask for {img_file} not found, skipping.")

    def __len__(self):
        return len(self.valid_pairs)

    def __getitem__(self, idx):
        img_file, mask_file = self.valid_pairs[idx]
        img_path = os.path.join(self.input_dir, img_file)
        mask_path = os.path.join(self.mask_dir, mask_file)

        # Load image (RGB) and mask (RGB) – VAE expects 3 channels
        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('RGB')   # Now 3 channels

        if self.transform:
            # Apply same transform to both, preserving random state
            state = torch.get_rng_state()
            image = self.transform(image)
            torch.set_rng_state(state)
            mask = self.transform(mask)

        # For test mode, also return the filename
        if self.mode == 'Test':
            return image, mask, img_file
        else:
            return image, mask


class ISICDataset2017(Dataset):
    def __init__(self, args, data_path, transform=None, mode='Training', plane=False):
        self.data_path = data_path
        self.transform = transform
        self.mode = mode

        # Map mode to folder names – UPDATED FOR ISIC 2017
        if mode == 'Training':
            input_folder = 'ISIC-2017_Training_Data'
            mask_folder = 'ISIC-2017_Training_Part1_GroundTruth'
        elif mode == 'Validation':
            input_folder = 'ISIC-2017_Validation_Data'
            mask_folder = 'ISIC-2017_Validation_Part1_GroundTruth'
        elif mode == 'Test':
            input_folder = 'ISIC-2017_Test_v2_Data'
            mask_folder = 'ISIC-2017_Test_v2_Part1_GroundTruth'
        else:
            raise ValueError(f"Unsupported mode: {mode}. Use 'Training', 'Validation', or 'Test'.")

        self.input_dir = os.path.join(data_path, input_folder)
        self.mask_dir = os.path.join(data_path, mask_folder)

        # Gather all .jpg images
        self.image_files = [f for f in os.listdir(self.input_dir) if f.lower().endswith('.jpg')]
        self.image_files.sort()

        # For each image, look for mask with '_segmentation.png' suffix (first priority)
        self.valid_pairs = []
        for img_file in self.image_files:
            base = os.path.splitext(img_file)[0]                     # e.g. "ISIC_0000000"
            mask_file = base + '_segmentation.png'                   
            mask_path = os.path.join(self.mask_dir, mask_file)
            if os.path.exists(mask_path):
                self.valid_pairs.append((img_file, mask_file))
            else:
                print(f"Warning: mask for {img_file} not found, skipping.")

    def __len__(self):
        return len(self.valid_pairs)

    def __getitem__(self, idx):
        img_file, mask_file = self.valid_pairs[idx]
        img_path = os.path.join(self.input_dir, img_file)
        mask_path = os.path.join(self.mask_dir, mask_file)

        # Load image (RGB) and mask (RGB) – VAE expects 3 channels
        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('RGB')   # Now 3 channels

        if self.transform:
            # Apply same transform to both, preserving random state
            state = torch.get_rng_state()
            image = self.transform(image)
            torch.set_rng_state(state)
            mask = self.transform(mask)

        # For test mode, also return the filename
        if self.mode == 'Test':
            return image, mask, img_file
        else:
            return image, mask
ISICDataset = ISICDataset2018  # ISICDataset2018 | ISICDataset2017 | ISICDataset2016
