from torch.utils.data import Dataset, DataLoader

import torch
import numpy as np
import random
import os

from PIL import Image
from einops.layers.torch import Rearrange
from torch.utils.data import Dataset
from torchvision import transforms

# NumPy dilation replacement (no SciPy dependency)
def binary_dilation(mask, iterations=1):
    """NumPy morphological dilation."""
    kernel = np.ones((3,3), dtype=np.uint8)
    dilated = mask.copy()
    for _ in range(iterations):
        dilated = np.pad(dilated, 1) & kernel
    return dilated.astype(mask.dtype)

# Torchvision rotate replacement
def ndimage_rotate(img, angle, order=0, reshape=False):
    """Torchvision rotate (bilinear=2, nearest=0)."""
    img_tensor = torch.tensor(img.transpose(2,0,1)).float()
    rotated = transforms.functional.rotate(img_tensor, -angle, interpolation=0 if order==0 else 1)
    return rotated.numpy().transpose(1,2,0)

# ===== normalize over the dataset
def dataset_normalized(imgs):
    imgs_normalized = np.empty(imgs.shape)
    imgs_std = np.std(imgs)
    imgs_mean = np.mean(imgs)
    imgs_normalized = (imgs-imgs_mean)/imgs_std
    for i in range(imgs.shape[0]):
        imgs_normalized[i] = ((imgs_normalized[i] - np.min(imgs_normalized[i])) /
                              (np.max(imgs_normalized[i])-np.min(imgs_normalized[i])))*255
    return imgs_normalized

## ISIC Dataset class
class isic_loader(Dataset):
    """Dataset class for ISIC2018"""
    def __init__(self, path_Data, train=True, Test=False):
        super(isic_loader, self).__init__()
        self.train = train
        if train:
            self.data = np.load(path_Data+'data_train.npy')
            self.mask = np.load(path_Data+'mask_train.npy')
        elif Test:
            self.data = np.load(path_Data+'data_test.npy')
            self.mask = np.load(path_Data+'mask_test.npy') if os.path.exists(path_Data+'mask_test.npy') else None
        else:
            self.data = np.load(path_Data+'data_val.npy')
            self.mask = np.load(path_Data+'mask_val.npy')

        self.data = dataset_normalized(self.data)

        if self.mask is not None:
            self.mask = np.expand_dims(self.mask, axis=3)
            self.mask = self.mask/255.

    def __getitem__(self, indx):
        img = self.data[indx]
        seg = self.mask[indx] if self.mask is not None else np.zeros((256,256,1))

        if self.train:
            if random.random() > 0.5:
                img, seg = self.random_rot_flip(img, seg)
            if random.random() > 0.5:
                img, seg = self.random_rotate(img, seg)

        seg = torch.tensor(seg.copy())
        img = torch.tensor(img.copy())

        # Normalize to [0,1]
        img = img.permute(2, 0, 1) / 255.0
        seg = seg.permute(2, 0, 1)

        return img, seg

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
        image = ndimage_rotate(image, angle, order=0)
        label = ndimage_rotate(label, angle, order=0)
        return image, label

    def __len__(self):
        return len(self.data)
