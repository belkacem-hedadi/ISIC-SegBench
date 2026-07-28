import os
import torch
from torch.utils.data import Dataset
import numpy as np
from PIL import Image
import random
from scipy import ndimage

class ISIC2016_loader(Dataset):
    def __init__(self, path_Data, train=True, Test=False, input_size=(256, 256), seed=42, val_ratio=0.2):
        super(ISIC2016_loader, self).__init__()
        self.train = train
        self.Test = Test
        self.input_size = input_size
        self.seed = seed
        self.val_ratio = val_ratio

        if Test:
            # Test set
            image_dir = os.path.join(path_Data, 'ISBI2016_ISIC_Part1_Test_Data')
            mask_dir = os.path.join(path_Data, 'ISBI2016_ISIC_Part1_Test_GroundTruth')
        else:
            # Training set (will be split into train/val)
            image_dir = os.path.join(path_Data, 'ISBI2016_ISIC_Part1_Training_Data')
            mask_dir = os.path.join(path_Data, 'ISBI2016_ISIC_Part1_Training_GroundTruth')

        # Get all image and mask filenames
        self.image_filenames = sorted([f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.png'))])
        self.mask_filenames = sorted([f for f in os.listdir(mask_dir) if f.lower().endswith(('.png', '.jpg'))])

        self.image_paths = [os.path.join(image_dir, f) for f in self.image_filenames]
        self.mask_paths = [os.path.join(mask_dir, f) for f in self.mask_filenames]

        # For non-test, split into train/val
        if not Test:
            total = len(self.image_paths)
            indices = list(range(total))
            random.seed(self.seed)
            random.shuffle(indices)
            split = int(total * (1 - self.val_ratio))
            if self.train:
                self.indices = indices[:split]
            else:
                self.indices = indices[split:]
        else:
            self.indices = list(range(len(self.image_paths)))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        idx = self.indices[index]
        img_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]

        img = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')

        img = img.resize(self.input_size, Image.BILINEAR)
        mask = mask.resize(self.input_size, Image.NEAREST)

        img = np.array(img).astype(np.float32) / 255.0
        mask = np.array(mask).astype(np.float32) / 255.0
        mask = np.expand_dims(mask, axis=2)

        if self.train:
            if random.random() > 0.5:
                img, mask = self.random_rot_flip(img, mask)
            if random.random() > 0.5:
                img, mask = self.random_rotate(img, mask)

        img = torch.from_numpy(img.copy()).permute(2, 0, 1)
        mask = torch.from_numpy(mask.copy()).permute(2, 0, 1)

        return img, mask

    def random_rot_flip(self, image, label):
        k = np.random.randint(0, 4)
        image = np.rot90(image, k)
        label = np.rot90(label, k)
        axis = np.random.randint(0, 2)
        image = np.flip(image, axis=axis).copy()
        label = np.flip(label, axis=axis).copy()
        return image, label

    def random_rotate(self, image, label):
        angle = np.random.randint(20, 80)
        image = ndimage.rotate(image, angle, order=0, reshape=False)
        label = ndimage.rotate(label, angle, order=0, reshape=False)
        return image, label