import os

import torch
from PIL import Image
from torch.utils.data import Dataset


class ISICDataset2018(Dataset):
    def __init__(self, args, data_path, transform=None, mode='Training', plane=False):
        self.data_path = data_path
        self.transform = transform
        self.mode = mode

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

        self.image_files = [f for f in os.listdir(self.input_dir) if f.lower().endswith('.jpg')]
        self.image_files.sort()

        self.valid_pairs = []
        for img_file in self.image_files:
            base = os.path.splitext(img_file)[0]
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

        # The VAE expects 3-channel masks
        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('RGB')

        if self.transform:
            # Apply same transform to both, preserving random state
            state = torch.get_rng_state()
            image = self.transform(image)
            torch.set_rng_state(state)
            mask = self.transform(mask)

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

        if mode == 'Training':
            input_folder = 'ISBI2016_ISIC_Part1_Training_Data'
            mask_folder = 'ISBI2016_ISIC_Part1_Training_GroundTruth'
        elif mode == 'Validation':
            # ISIC 2016 has no validation set, so this reads the training folders.
            # main.py does validate on it: 2016 validation scores are training-set scores.
            input_folder = 'ISBI2016_ISIC_Part1_Training_Data'
            mask_folder = 'ISBI2016_ISIC_Part1_Training_GroundTruth'
        elif mode == 'Test':
            input_folder = 'ISBI2016_ISIC_Part1_Test_Data'
            mask_folder = 'ISBI2016_ISIC_Part1_Test_GroundTruth'
        else:
            raise ValueError(f"Unsupported mode: {mode}. Use 'Training', 'Validation', or 'Test'.")

        self.input_dir = os.path.join(data_path, input_folder)
        self.mask_dir = os.path.join(data_path, mask_folder)

        self.image_files = [f for f in os.listdir(self.input_dir) if f.lower().endswith('.jpg')]
        self.image_files.sort()

        self.valid_pairs = []
        for img_file in self.image_files:
            base = os.path.splitext(img_file)[0]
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

        # The VAE expects 3-channel masks
        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('RGB')

        if self.transform:
            # Apply same transform to both, preserving random state
            state = torch.get_rng_state()
            image = self.transform(image)
            torch.set_rng_state(state)
            mask = self.transform(mask)

        if self.mode == 'Test':
            return image, mask, img_file
        else:
            return image, mask


class ISICDataset2017(Dataset):
    def __init__(self, args, data_path, transform=None, mode='Training', plane=False):
        self.data_path = data_path
        self.transform = transform
        self.mode = mode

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

        self.image_files = [f for f in os.listdir(self.input_dir) if f.lower().endswith('.jpg')]
        self.image_files.sort()

        self.valid_pairs = []
        for img_file in self.image_files:
            base = os.path.splitext(img_file)[0]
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

        # The VAE expects 3-channel masks
        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('RGB')

        if self.transform:
            # Apply same transform to both, preserving random state
            state = torch.get_rng_state()
            image = self.transform(image)
            torch.set_rng_state(state)
            mask = self.transform(mask)

        if self.mode == 'Test':
            return image, mask, img_file
        else:
            return image, mask
