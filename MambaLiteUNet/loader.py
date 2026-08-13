from torch.utils.data import Dataset
import torch
import numpy as np
import random
from scipy import ndimage
from utils import *


# ===== normalize over the dataset 
def dataset_normalized(imgs):
    imgs_normalized = np.empty(imgs.shape)
    imgs_std = np.std(imgs)
    imgs_mean = np.mean(imgs)
    imgs_normalized = (imgs-imgs_mean)/imgs_std
    for i in range(imgs.shape[0]):
        imgs_normalized[i] = ((imgs_normalized[i] - np.min(imgs_normalized[i])) / (np.max(imgs_normalized[i])-np.min(imgs_normalized[i])))*255
    return imgs_normalized


class ISICDataset(Dataset):
    """Dataset class for ISIC 2016, 2017, and 2018 datasets.
    
    The dataset expects pre-processed .npy files in the data_path directory:
    - data_train.npy, mask_train.npy
    - data_val.npy, mask_val.npy (for ISIC 2016, this is the 80% validation split)
    - data_test.npy, mask_test.npy
    
    For ISIC 2016, the validation set is created from the training set (80/20 split).
    For ISIC 2017 and 2018, the official validation set is used.
    """
    def __init__(self, path_Data, train=True, Test=False, dataset_name='ISIC2018'):
        super(ISICDataset, self).__init__()
        self.train = train
        self.dataset_name = dataset_name

        # Load dataset
        if train:
            self.data = np.load(path_Data + 'data_train.npy')
            self.mask = np.load(path_Data + 'mask_train.npy')
        else:
            if Test:
                self.data = np.load(path_Data + 'data_test.npy')
                self.mask = np.load(path_Data + 'mask_test.npy')
            else:
                self.data = np.load(path_Data + 'data_val.npy')
                self.mask = np.load(path_Data + 'mask_val.npy')

        # Normalize data and convert masks to binary
        self.data = self.data / 255.0
        self.mask = (self.mask > 0).astype(np.float32)

        # Expand mask dimensions to match model requirements
        self.mask = np.expand_dims(self.mask, axis=3)

        # Debug shapes
        print(f"Dataset: {self.dataset_name}, Data shape: {self.data.shape}, Mask shape: {self.mask.shape}")

    def __getitem__(self, indx):
        img = self.data[indx]
        seg = self.mask[indx]

        # Apply augmentations during training
        if self.train:
            if random.random() > 0.5:
                img, seg = self.random_rot_flip(img, seg)
            if random.random() > 0.5:
                img, seg = self.random_rotate(img, seg)

        # Convert to torch tensors
        img = torch.tensor(img.copy(), dtype=torch.float32).permute(2, 0, 1)  # (C, H, W)
        seg = torch.tensor(seg.copy(), dtype=torch.float32).permute(2, 0, 1)  # (C, H, W)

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
        image = ndimage.rotate(image, angle, order=0, reshape=False)
        label = ndimage.rotate(label, angle, order=0, reshape=False)
        return image, label

    def __len__(self):
        return len(self.data)


# Backward compatibility alias
isic_loader = ISICDataset