from torch.utils.data import Dataset
import numpy as np
import os
import random
from PIL import Image


def clean_mask_base_name(filename_base):
    """Strips common mask suffixes like '_segmentation', '_mask', or '_Segmentation'."""
    if '_segmentation' in filename_base.lower():
        return filename_base.replace('_segmentation', '')
    if '_Segmentation' in filename_base:
        return filename_base.replace('_Segmentation', '')
    if '_mask' in filename_base.lower():
        return filename_base.replace('_mask', '')
    return filename_base


class NPY_datasets(Dataset):
    """
    Dataset class for image segmentation tasks (e.g., ISIC).
    Supports ISIC 2016, 2017, and 2018 with official folder names.
    """
    def __init__(self, path_Data, config, train=True, split=None):
        super(NPY_datasets, self).__init__()
        
        self.train = train
        self.config = config
        self.dataset_name = config.datasets

        if split is not None:
            self.split = split
        else:
            self.split = 'train' if train else 'val'

        # Build file list according to dataset type
        if self.split == 'test':
            if self.dataset_name == 'isic16':
                image_dir = os.path.join(path_Data, 'ISBI2016_ISIC_Part1_Test_Data')
                mask_dir = os.path.join(path_Data, 'ISBI2016_ISIC_Part1_Test_GroundTruth')
            elif self.dataset_name == 'isic17':
                image_dir = os.path.join(path_Data, 'ISIC-2017_Test_v2_Data')
                mask_dir = os.path.join(path_Data, 'ISIC-2017_Test_v2_Part1_GroundTruth')
            elif self.dataset_name == 'isic18':
                image_dir = os.path.join(path_Data, 'ISIC-2018_Test_v2_Data')
                mask_dir = os.path.join(path_Data, 'ISIC-2018_Test_v2_Part1_GroundTruth')
            else:
                image_dir = os.path.join(path_Data, 'test', 'images')
                mask_dir = os.path.join(path_Data, 'test', 'masks')
        elif self.dataset_name == 'isic16':
            # For ISIC 2016, use the training folder for both train and val, then split.
            image_dir = os.path.join(path_Data, 'ISBI2016_ISIC_Part1_Training_Data')
            mask_dir = os.path.join(path_Data, 'ISBI2016_ISIC_Part1_Training_GroundTruth')
        elif self.dataset_name == 'isic17':
            # ISIC 2017 official train/val/test folders
            if self.split == 'train':
                image_dir = os.path.join(path_Data, 'ISIC-2017_Training_Data')
                mask_dir = os.path.join(path_Data, 'ISIC-2017_Training_Part1_GroundTruth')
            elif self.split == 'val':
                image_dir = os.path.join(path_Data, 'ISIC-2017_Validation_Data')
                mask_dir = os.path.join(path_Data, 'ISIC-2017_Validation_Part1_GroundTruth')
            else:
                raise ValueError(f"Unknown split '{self.split}' for isic17")
        elif self.dataset_name == 'isic18':
            # ISIC 2018 official train/val/test folders 
            if self.split == 'train':
                image_dir = os.path.join(path_Data, 'ISIC-2018_Training_Data')
                mask_dir = os.path.join(path_Data, 'ISIC-2018_Training_Part1_GroundTruth')
            elif self.split == 'val':
                image_dir = os.path.join(path_Data, 'ISIC-2018_Validation_Data')
                mask_dir = os.path.join(path_Data, 'ISIC-2018_Validation_Part1_GroundTruth')
            else:
                raise ValueError(f"Unknown split '{self.split}' for isic18")
        else:
            # Default ISIC 2018-style subfolders
            subset = 'train' if train else 'val'
            image_dir = os.path.join(path_Data, subset, 'images')
            mask_dir = os.path.join(path_Data, subset, 'masks')

        image_filenames = sorted([f for f in os.listdir(image_dir) if f.lower().endswith('.jpg')])
        mask_filenames = sorted([f for f in os.listdir(mask_dir) if f.lower().endswith('.png')])

        image_base_names = [os.path.splitext(f)[0] for f in image_filenames]
        mask_base_names = [clean_mask_base_name(os.path.splitext(f)[0]) for f in mask_filenames]

        if len(image_filenames) != len(mask_filenames):
            raise ValueError(f"File count mismatch in split '{self.split}': images={len(image_filenames)}, masks={len(mask_filenames)}")
        if image_base_names != mask_base_names:
            raise ValueError(
                f"File name mismatch in split '{self.split}'. "
                f"Examples: image base='{image_base_names[0]}', mask base='{mask_base_names[0]}'"
            )

        self.data = []
        for i in range(len(image_filenames)):
            img_path = os.path.join(image_dir, image_filenames[i])
            mask_path = os.path.join(mask_dir, mask_filenames[i])
            self.data.append([img_path, mask_path, image_filenames[i]])   # store filename too

        # For ISIC 2016, split training set into 80% train / 20% val
        if self.dataset_name == 'isic16' and self.split != 'test':
            random.seed(42)
            np.random.seed(42)
            indices = list(range(len(self.data)))
            np.random.shuffle(indices)
            split_point = int(len(indices) * 0.8)
            if self.split == 'train':
                indices = indices[:split_point]
            else:
                indices = indices[split_point:]
            self.data = [self.data[i] for i in indices]

        self.transformer = config.train_transformer if train else config.test_transformer

    def __getitem__(self, indx):
        img_path, msk_path, img_name = self.data[indx]   # unpack three items
        img = np.array(Image.open(img_path).convert('RGB'))
        msk = np.expand_dims(np.array(Image.open(msk_path).convert('L')), axis=2) / 255
        img, msk = self.transformer((img, msk))
        return img, msk, img_name   # return filename as third element

    def __len__(self):
        return len(self.data)
