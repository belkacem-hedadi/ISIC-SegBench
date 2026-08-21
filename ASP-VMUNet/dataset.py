"""
Dataset loaders for ISIC 2016 / 2017 / 2018 skin lesion segmentation, plus a
few general-purpose loaders (polyp / GIM / generic NPY / Synapse).
"""
import os
import random

import h5py
import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from scipy.ndimage.interpolation import zoom
from torch.utils.data import Dataset


class Polyp_datasets(Dataset):
    """
    Polyp segmentation dataset loader.

    `test_dataset` should be one of:
        'CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB'
    """
    def __init__(self, path_Data, config, train=True, test_dataset = 'CVC-300'):
        super(Polyp_datasets, self)
        if train:
            images_list = sorted(os.listdir(path_Data+'TrainDataset/images/'))
            masks_list = sorted(os.listdir(path_Data+'TrainDataset/masks/'))
            self.data = []
            for i in range(len(images_list)):
                img_path = path_Data+'TrainDataset/images/' + images_list[i]
                mask_path = path_Data+'TrainDataset/masks/' + masks_list[i]
                self.data.append([img_path, mask_path])
            self.transformer = config.train_transformer
        else:  # for the test split, also specify which named test subset to use
            images_list = sorted(os.listdir(path_Data+'TestDataset/' + test_dataset + '/images/'))
            masks_list = sorted(os.listdir(path_Data+'TestDataset/' + test_dataset + '/masks/'))
            self.data = []
            for i in range(len(images_list)):
                img_path = path_Data+'TestDataset/' + test_dataset + '/images/' + images_list[i]
                mask_path = path_Data+'TestDataset/' + test_dataset + '/masks/' + masks_list[i]
                self.data.append([img_path, mask_path])
            self.transformer = config.test_transformer
        
    def __getitem__(self, index):
        img_path, msk_path = self.data[index]
        img = np.array(Image.open(img_path).convert('RGB'))
        # Note: mask values are scaled to [0, 1] here, not strictly binarized
        msk = np.expand_dims(np.array(Image.open(msk_path).convert('L')), axis=2) / 255
        img, msk = self.transformer((img, msk))
        return img, msk

    def __len__(self):
        return len(self.data)


class Isic_datasets(Dataset):
    """
    Unified ISIC 2016 / 2017 / 2018 dataset loader.

    Which folder layout, matching rule, and split logic is used is decided by
    `config.datasets`:
        'isic2016' -> ISIC 2016 layout
        'isic2017' -> ISIC 2017 layout
        'isic2018' -> ISIC 2018 original folder layout
        anything else (e.g. 'isic_all') -> Pre-split train/val/test folder layout

    ISIC 2016 (config.datasets == 'isic2016'):
        Expects ISBI2016_ISIC_Part1_Training_Data/, ISBI2016_ISIC_Part1_Training_GroundTruth/,
        ISBI2016_ISIC_Part1_Test_Data/, ISBI2016_ISIC_Part1_Test_GroundTruth/ under path_Data.
        A validation split is carved out of the training data with an 80/20 split,
        seeded by `config.seed`. Mask matching uses the suffix `_Segmentation.png` first,
        then `_segmentation.png`, then `.png`, `_mask.png`, `_groundtruth.png`.

    ISIC 2017 (config.datasets == 'isic2017'):
        Expects the official ISIC-2017_Training_Data / _Validation_Data / _Test_v2_Data
        (and matching _GroundTruth) folders under path_Data. Mask filenames are matched to
        image filenames via `{base_name}_segmentation.png`, falling back to `{base_name}.png`,
        `{base_name}_mask.png`, or `{base_name}_groundtruth.png`.

    ISIC 2018 (config.datasets == 'isic2018'):
        Expects the official ISIC2018_Task1-2_Training_Input / _Validation_Input / _Test_Input
        (and matching _GroundTruth) folders under path_Data. Mask filenames use the same 
        matching logic as ISIC 2017.

    Pre-split / other (config.datasets not 'isic2016', 'isic2017', or 'isic2018'):
        Expects pre-split train/images, train/masks, val/images, val/masks,
        test/images, test/masks folders under path_Data.

    Args:
        path_Data: dataset root directory
        config: config object providing `train_transformer`, `test_transformer`, `seed`, `datasets`
        split: 'train', 'val', or 'test'
    """
    def __init__(self, path_Data, config, split='train'):
        super(Isic_datasets, self).__init__()
        self.split = split
        self.config = config
        dataset_name = config.datasets

        if dataset_name == 'isic2016':
            if split == 'train' or split == 'val':
                # ISIC 2016 training folder names
                img_dir = os.path.join(path_Data, 'ISBI2016_ISIC_Part1_Training_Data')
                mask_dir = os.path.join(path_Data, 'ISBI2016_ISIC_Part1_Training_GroundTruth')
                # List all images and masks
                images_list = [f for f in sorted(os.listdir(img_dir)) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                masks_list = sorted(os.listdir(mask_dir))

                # Build data pairs by matching basename with priority suffix
                data_pairs = []
                for img_file in images_list:
                    base_name = os.path.splitext(img_file)[0]
                    # Priority: _Segmentation.png (official ISIC 2016), then _segmentation.png, then .png, _mask.png, _groundtruth.png
                    possible_suffixes = ['_Segmentation.png', '_segmentation.png', '.png', '_mask.png', '_groundtruth.png']
                    found = False
                    for suffix in possible_suffixes:
                        mask_candidate = base_name + suffix
                        if mask_candidate in masks_list:
                            data_pairs.append([os.path.join(img_dir, img_file),
                                               os.path.join(mask_dir, mask_candidate)])
                            found = True
                            break
                    if not found:
                        raise FileNotFoundError(f"Mask for {img_file} not found in {mask_dir}")

                # Shuffle and split using fixed seed from config
                rng = random.Random(config.seed)
                indices = list(range(len(data_pairs)))
                rng.shuffle(indices)
                split_idx = int(0.8 * len(indices))  # 80% train, 20% val
                if split == 'train':
                    self.data = [data_pairs[i] for i in indices[:split_idx]]
                    self.transformer = config.train_transformer
                else:  # val
                    self.data = [data_pairs[i] for i in indices[split_idx:]]
                    self.transformer = config.test_transformer
            elif split == 'test':
                # ISIC 2016 test folder names
                img_dir = os.path.join(path_Data, 'ISBI2016_ISIC_Part1_Test_Data')
                mask_dir = os.path.join(path_Data, 'ISBI2016_ISIC_Part1_Test_GroundTruth')
                images_list = [f for f in sorted(os.listdir(img_dir)) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                masks_list = sorted(os.listdir(mask_dir))
                self.data = []
                for img_file in images_list:
                    base_name = os.path.splitext(img_file)[0]
                    possible_suffixes = ['_Segmentation.png', '_segmentation.png', '.png', '_mask.png', '_groundtruth.png']
                    found = False
                    for suffix in possible_suffixes:
                        mask_candidate = base_name + suffix
                        if mask_candidate in masks_list:
                            self.data.append([os.path.join(img_dir, img_file),
                                              os.path.join(mask_dir, mask_candidate)])
                            found = True
                            break
                    if not found:
                        raise FileNotFoundError(f"Mask for {img_file} not found in {mask_dir}")
                self.transformer = config.test_transformer
            else:
                raise ValueError(f"split must be 'train', 'val', or 'test', got {split}")

        elif dataset_name == 'isic2017':
            # Define folder names for each split
            if split == 'train':
                img_dir = os.path.join(path_Data, 'ISIC-2017_Training_Data')
                mask_dir = os.path.join(path_Data, 'ISIC-2017_Training_Part1_GroundTruth')
                self.transformer = config.train_transformer
            elif split == 'val':
                img_dir = os.path.join(path_Data, 'ISIC-2017_Validation_Data')
                mask_dir = os.path.join(path_Data, 'ISIC-2017_Validation_Part1_GroundTruth')
                self.transformer = config.test_transformer
            elif split == 'test':
                img_dir = os.path.join(path_Data, 'ISIC-2017_Test_v2_Data')
                mask_dir = os.path.join(path_Data, 'ISIC-2017_Test_v2_Part1_GroundTruth')
                self.transformer = config.test_transformer
            else:
                raise ValueError(f"split must be 'train', 'val', or 'test', got {split}")

            # List only image files (ignore metadata CSVs, etc.)
            all_files = sorted(os.listdir(img_dir))
            images_list = [f for f in all_files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            masks_list = sorted(os.listdir(mask_dir))

            self.data = []
            for img_file in images_list:
                base_name = os.path.splitext(img_file)[0]
                # Priority: _segmentation.png, then .png, _mask.png, _groundtruth.png
                possible_suffixes = ['_segmentation.png', '.png', '_mask.png', '_groundtruth.png']
                found = False
                for suffix in possible_suffixes:
                    mask_candidate = base_name + suffix
                    if mask_candidate in masks_list:
                        self.data.append([os.path.join(img_dir, img_file),
                                          os.path.join(mask_dir, mask_candidate)])
                        found = True
                        break
                if not found:
                    raise FileNotFoundError(f"Mask for {img_file} not found in {mask_dir}")

        elif dataset_name == 'isic2018':
            # Define original ISIC 2018 folder names for each split
            if split == 'train':
                img_dir = os.path.join(path_Data, 'ISIC2018_Task1-2_Training_Input')
                mask_dir = os.path.join(path_Data, 'ISIC2018_Task1_Training_GroundTruth')
                self.transformer = config.train_transformer
            elif split == 'val':
                img_dir = os.path.join(path_Data, 'ISIC2018_Task1-2_Validation_Input')
                mask_dir = os.path.join(path_Data, 'ISIC2018_Task1_Validation_GroundTruth')
                self.transformer = config.test_transformer
            elif split == 'test':
                img_dir = os.path.join(path_Data, 'ISIC2018_Task1-2_Test_Input')
                mask_dir = os.path.join(path_Data, 'ISIC2018_Task1_Test_GroundTruth')
                self.transformer = config.test_transformer
            else:
                raise ValueError(f"split must be 'train', 'val', or 'test', got {split}")

            all_files = sorted(os.listdir(img_dir))
            images_list = [f for f in all_files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            masks_list = sorted(os.listdir(mask_dir))

            self.data = []
            for img_file in images_list:
                base_name = os.path.splitext(img_file)[0]
                possible_suffixes = ['_segmentation.png', '.png', '_mask.png', '_groundtruth.png']
                found = False
                for suffix in possible_suffixes:
                    mask_candidate = base_name + suffix
                    if mask_candidate in masks_list:
                        self.data.append([os.path.join(img_dir, img_file),
                                          os.path.join(mask_dir, mask_candidate)])
                        found = True
                        break
                if not found:
                    raise FileNotFoundError(f"Mask for {img_file} not found in {mask_dir}")

        else:
            # Pre‑split folder layout (train/val/test with images/ and masks/)
            if split == 'train':
                img_dir = os.path.join(path_Data, 'train', 'images')
                mask_dir = os.path.join(path_Data, 'train', 'masks')
                self.transformer = config.train_transformer
            elif split == 'val':
                img_dir = os.path.join(path_Data, 'val', 'images')
                mask_dir = os.path.join(path_Data, 'val', 'masks')
                self.transformer = config.test_transformer
            elif split == 'test':
                img_dir = os.path.join(path_Data, 'test', 'images')
                mask_dir = os.path.join(path_Data, 'test', 'masks')
                self.transformer = config.test_transformer
            else:
                raise ValueError(f"split must be 'train', 'val', or 'test', got {split}")

            images_list = sorted(os.listdir(img_dir))
            masks_list = sorted(os.listdir(mask_dir))
            self.data = []
            for i in range(len(images_list)):
                self.data.append([
                    os.path.join(img_dir, images_list[i]),
                    os.path.join(mask_dir, masks_list[i])
                ])

    def __getitem__(self, index):
        img_path, msk_path = self.data[index]
        img = np.array(Image.open(img_path).convert('RGB'))
        msk = np.expand_dims(np.array(Image.open(msk_path).convert('L')), axis=2) / 255
        img, msk = self.transformer((img, msk))
        return img, msk

    def __len__(self):
        return len(self.data)


class GIM_datasets(Dataset):
    """GIM (gastric intestinal metaplasia) endoscopy segmentation dataset loader; expects
    `train/image/`, `train/mask/`, `val/image/`, `val/mask/` subfolders under `path_Data`."""
    def __init__(self, path_Data, config, train=True):
        super(GIM_datasets, self)
        if train:
            images_list = sorted(os.listdir(path_Data+'train/image/'))
            masks_list = sorted(os.listdir(path_Data+'train/mask/'))
            self.data = []
            for i in range(len(images_list)):
                img_path = path_Data+'train/image/' + images_list[i]
                mask_path = path_Data+'train/mask/' + masks_list[i]
                self.data.append([img_path, mask_path])
            self.transformer = config.train_transformer
        else:
            images_list = sorted(os.listdir(path_Data+'val/image/'))
            masks_list = sorted(os.listdir(path_Data+'val/mask/'))
            self.data = []
            for i in range(len(images_list)):
                img_path = path_Data+'val/image/' + images_list[i]
                mask_path = path_Data+'val/mask/' + masks_list[i]
                self.data.append([img_path, mask_path])
            self.transformer = config.test_transformer
        
    def __getitem__(self, index):
        img_path, msk_path = self.data[index]
        img = np.array(Image.open(img_path).convert('RGB'))
        # Note: mask values are scaled to [0, 1] here, not strictly binarized
        msk = np.expand_dims(np.array(Image.open(msk_path).convert('L')), axis=2) / 255
        img, msk = self.transformer((img, msk))
        return img, msk

    def __len__(self):
        return len(self.data)


class NPY_datasets(Dataset):
    """Generic image/mask dataset loader; expects `train/images/`, `train/masks/`,
    `val/images/`, `val/masks/` subfolders under `path_Data`."""
    def __init__(self, path_Data, config, train=True):
        super(NPY_datasets, self)
        if train:
            images_list = sorted(os.listdir(path_Data+'train/images/'))
            masks_list = sorted(os.listdir(path_Data+'train/masks/'))
            self.data = []
            for i in range(len(images_list)):
                img_path = path_Data+'train/images/' + images_list[i]
                mask_path = path_Data+'train/masks/' + masks_list[i]
                self.data.append([img_path, mask_path])
            self.transformer = config.train_transformer
        else:
            images_list = sorted(os.listdir(path_Data+'val/images/'))
            masks_list = sorted(os.listdir(path_Data+'val/masks/'))
            self.data = []
            for i in range(len(images_list)):
                img_path = path_Data+'val/images/' + images_list[i]
                mask_path = path_Data+'val/masks/' + masks_list[i]
                self.data.append([img_path, mask_path])
            self.transformer = config.test_transformer

    def __getitem__(self, index):
        img_path, msk_path = self.data[index]
        img = np.array(Image.open(img_path).convert('RGB'))
        # Note: mask values are scaled to [0, 1] here, not strictly binarized
        msk = np.expand_dims(np.array(Image.open(msk_path).convert('L')), axis=2) / 255
        img, msk = self.transformer((img, msk))
        return img, msk

    def __len__(self):
        return len(self.data)


def random_rot_flip(image, label):
    """Rotate by a random multiple of 90 degrees, then flip along a random axis."""
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    return image, label


def random_rotate(image, label):
    """Rotate by a random angle in [-20, 20) degrees."""
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=0, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image, label


class RandomGenerator(object):
    """Randomly applies rot90+flip or a small rotation, then resizes to `output_size`."""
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
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=3)  # why not 3?
            label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        label = torch.from_numpy(label.astype(np.float32))
        sample = {'image': image, 'label': label.long()}
        return sample


class Synapse_dataset(Dataset):
    """Synapse multi-organ CT dataset loader (.npz slices for train, .npy.h5 volumes otherwise)."""
    def __init__(self, base_dir, list_dir, split, transform=None):
        self.transform = transform  # using transform in torch!
        self.split = split
        self.sample_list = open(os.path.join(list_dir, self.split+'.txt')).readlines()
        self.data_dir = base_dir

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        if self.split == "train":
            slice_name = self.sample_list[idx].strip('\n')
            data_path = os.path.join(self.data_dir, slice_name+'.npz')
            data = np.load(data_path)
            image, label = data['image'], data['label']
        else:
            vol_name = self.sample_list[idx].strip('\n')
            filepath = self.data_dir + "/{}.npy.h5".format(vol_name)
            data = h5py.File(filepath)
            image, label = data['image'][:], data['label'][:]

        sample = {'image': image, 'label': label}
        if self.transform:
            sample = self.transform(sample)
        sample['case_name'] = self.sample_list[idx].strip('\n')
        return sample