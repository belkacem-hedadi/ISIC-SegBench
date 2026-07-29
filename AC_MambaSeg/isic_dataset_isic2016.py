import os
import numpy as np
import torch
from torchvision import transforms
from torch.utils.data import Dataset
from PIL import Image
import random

class RandomCrop(transforms.RandomResizedCrop):
    def __call__(self, imgs):
        i, j, h, w = self.get_params(imgs[0], self.scale, self.ratio)
        for imgCount in range(len(imgs)):
            imgs[imgCount] = transforms.functional.resized_crop(imgs[imgCount], i, j, h, w, self.size, self.interpolation)
        return imgs

class ISIC2016Dataset(Dataset):
    def __init__(self, root_dir, split='train', transform=True, size=(192, 256)):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform if split == 'train' else False  # augment only for training
        self.size = size

        # ISIC 2016 official folder names
        if split == 'train' or split == 'val':
            input_folder = 'ISBI2016_ISIC_Part1_Training_Data'
            mask_folder = 'ISBI2016_ISIC_Part1_Training_GroundTruth'
        elif split == 'test':
            input_folder = 'ISBI2016_ISIC_Part1_Test_Data'
            mask_folder = 'ISBI2016_ISIC_Part1_Test_GroundTruth'
        else:
            raise ValueError("split must be 'train', 'val', or 'test'")

        self.image_dir = os.path.join(root_dir, input_folder)
        self.mask_dir = os.path.join(root_dir, mask_folder)

        if not os.path.exists(self.image_dir):
            print(f"Warning: {self.image_dir} not found. Please check your dataset path.")

        # Get all image files
        all_files = sorted([f for f in os.listdir(self.image_dir) if f.endswith('.jpg') or f.endswith('.png')])

        # For train/val, split the training set with a fixed seed (80% train, 20% val)
        if split in ['train', 'val']:
            # Shuffle deterministically
            rng = random.Random(42)
            shuffled = all_files[:]
            rng.shuffle(shuffled)
            split_idx = int(0.8 * len(shuffled))
            if split == 'train':
                self.image_files = shuffled[:split_idx]
            else:  # val
                self.image_files = shuffled[split_idx:]
        else:  # test
            self.image_files = all_files

    def __len__(self):
        return len(self.image_files)

    def rotate(self, image, mask, degrees=(-15,15), p=0.5):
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
            image, mask = RandomCrop(self.size, scale=(0.8, 0.95))([image, mask])
        return image, mask

    def augment(self, image, mask):
        image, mask = self.random_resized_crop(image, mask)
        image, mask = self.rotate(image, mask)
        image, mask = self.horizontal_flip(image, mask)
        image, mask = self.vertical_flip(image, mask)
        return image, mask

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)

        base_name = os.path.splitext(img_name)[0]

        # ISIC 2016 uses "_Segmentation.png" (capital S)
        mask_candidates = [
            base_name + '_Segmentation.png',   # primary pattern for ISIC 2016
            base_name + '_segmentation.png',
            base_name + '.png',
            base_name + '_mask.png',
            base_name + '_groundtruth.png'
        ]

        mask_path = None
        for candidate in mask_candidates:
            candidate_path = os.path.join(self.mask_dir, candidate)
            if os.path.exists(candidate_path):
                mask_path = candidate_path
                break

        if mask_path is None:
            raise FileNotFoundError(f"Could not find mask for {img_path}. Tried: {mask_candidates}")

        try:
            image = Image.open(img_path).convert('RGB')
            mask = Image.open(mask_path).convert('L')
        except FileNotFoundError:
            print(f"Error: Could not open {img_path} or {mask_path}")
            raise

        image = image.resize(self.size[::-1], Image.BILINEAR)
        mask = mask.resize(self.size[::-1], Image.NEAREST)

        if self.transform:
            image, mask = self.augment(image, mask)

        image = transforms.ToTensor()(image)
        mask = np.asarray(mask, np.int64)
        if mask.max() > 1:
            mask = mask // 255
        mask = torch.from_numpy(mask[np.newaxis])

        return image, mask