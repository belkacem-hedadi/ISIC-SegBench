import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import random

class ISICDataset(Dataset):
    def __init__(self, args, data_path, transform=None, mode='Training'):
        """
        Dataset loader for ISIC 2018, 2017, and 2016.
        The dataset type is determined by args.data_name.
        - ISIC 2016: no official validation → create 80/20 split from training (seed=42).
        - ISIC 2017: official validation folders are used.
        - ISIC 2018: official validation folders are used.
        """
        self.data_path = data_path
        self.mode = mode
        self.transform = transform
        self.args = args

        # Determine dataset type from args.data_name
        dataset_type = args.data_name if hasattr(args, 'data_name') else 'ISIC_2018'

        # Define folder names for each dataset
        if dataset_type == 'ISIC_2016':
            # ISIC 2016 folder structure
            self.img_dir_train = os.path.join(data_path, 'ISBI2016_ISIC_Part1_Training_Data')
            self.mask_dir_train = os.path.join(data_path, 'ISBI2016_ISIC_Part1_Training_GroundTruth')
            self.img_dir_test = os.path.join(data_path, 'ISBI2016_ISIC_Part1_Test_Data')
            self.mask_dir_test = os.path.join(data_path, 'ISBI2016_ISIC_Part1_Test_GroundTruth')
            self.use_validation_split = True      # create validation from training
            self.seed = 42

        elif dataset_type == 'ISIC_2017':
            # ISIC 2017 official folder names (as per the original dataset)
            self.img_dir_train = os.path.join(data_path, 'ISIC-2017_Training_Data')
            self.mask_dir_train = os.path.join(data_path, 'ISIC-2017_Training_Part1_GroundTruth')
            self.img_dir_val = os.path.join(data_path, 'ISIC-2017_Validation_Data')
            self.mask_dir_val = os.path.join(data_path, 'ISIC-2017_Validation_Part1_GroundTruth')
            self.img_dir_test = os.path.join(data_path, 'ISIC-2017_Test_v2_Data')
            self.mask_dir_test = os.path.join(data_path, 'ISIC-2017_Test_v2_Part1_GroundTruth')
            self.use_validation_split = False     # use official validation folders

        else:
            # Default: ISIC 2018 structure
            self.img_dir_train = os.path.join(data_path, 'ISIC2018_Task1-2_Training_Input')
            self.mask_dir_train = os.path.join(data_path, 'ISIC2018_Task1_Training_GroundTruth')
            self.img_dir_val = os.path.join(data_path, 'ISIC2018_Task1-2_Validation_Input')
            self.mask_dir_val = os.path.join(data_path, 'ISIC2018_Task1_Validation_GroundTruth')
            self.img_dir_test = os.path.join(data_path, 'ISIC2018_Task1-2_Test_Input')
            self.mask_dir_test = os.path.join(data_path, 'ISIC2018_Task1_Test_GroundTruth')
            self.use_validation_split = False

        # Set image and mask directories based on mode
        if mode == 'Training':
            self.img_dir = self.img_dir_train
            self.mask_dir = self.mask_dir_train
        elif mode == 'Validation':
            if self.use_validation_split:
                # Build validation split from training data (ISIC 2016)
                self.img_dir = self.img_dir_train
                self.mask_dir = self.mask_dir_train
            else:
                # Use official validation folders (ISIC 2017 & 2018)
                self.img_dir = self.img_dir_val
                self.mask_dir = self.mask_dir_val
        elif mode == 'Test':
            self.img_dir = self.img_dir_test
            self.mask_dir = self.mask_dir_test
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # Get image list (all supported image extensions)
        self.image_list = [f for f in os.listdir(self.img_dir)
                           if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        self.image_list.sort()

        # For ISIC 2016 only: split training data into train/val if needed
        if self.use_validation_split and mode in ('Training', 'Validation'):
            rng = random.Random(self.seed)
            indices = list(range(len(self.image_list)))
            rng.shuffle(indices)
            split_point = int(0.8 * len(indices))
            if mode == 'Training':
                self.image_list = [self.image_list[i] for i in indices[:split_point]]
            else:  # Validation
                self.image_list = [self.image_list[i] for i in indices[split_point:]]

        # Possible mask suffixes (in order of preference)
        self.mask_suffixes = [
            '_Segmentation.png',   # ISIC 2016 uses capital S
            '_segmentation.png',   # ISIC 2017 & 2018
            '.png',
            '_mask.png',
            '_groundtruth.png'
        ]

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        img_name = self.image_list[idx]
        base_name = os.path.splitext(img_name)[0]

        # Load image
        img_path = os.path.join(self.img_dir, img_name)
        img = Image.open(img_path).convert('RGB')

        # Load mask - try multiple possible suffixes
        mask_path = None
        for suffix in self.mask_suffixes:
            candidate = os.path.join(self.mask_dir, base_name + suffix)
            if os.path.exists(candidate):
                mask_path = candidate
                break

        if mask_path is not None:
            mask = Image.open(mask_path).convert('L')
        else:
            # Fallback: dummy black mask (for test sets without ground truth)
            mask = Image.new('L', img.size, 0)

        if self.transform:
            state = torch.get_rng_state()
            img = self.transform(img)
            torch.set_rng_state(state)
            mask = self.transform(mask)

        return img, mask, img_name