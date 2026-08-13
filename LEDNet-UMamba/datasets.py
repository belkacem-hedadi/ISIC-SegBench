"""PyTorch Dataset classes for the ISIC 2016/2017/2018 skin lesion segmentation
datasets. Each class caches a Canny edge map per mask (see Algorithm 1) and
returns a 4-channel RGB+edge tensor alongside the ground-truth mask."""
import os
import torch
import cv2
from torch.utils.data import Dataset
from PIL import Image
from sklearn.model_selection import train_test_split


class ISIC2016Dataset(Dataset):
    """ISIC 2016 dataset. train/val are split 80/20 from the training set; test uses the official test split."""

    def __init__(self, root, split='train', transform=None, target_transform=None):
        self.root = root
        self.split = split
        self.transform = transform
        self.target_transform = target_transform

        if split in ('train', 'val'):
            img_dir = os.path.join(root, 'ISBI2016_ISIC_Part1_Training_Data')
            mask_dir = os.path.join(root, 'ISBI2016_ISIC_Part1_Training_GroundTruth')
            all_images = sorted([f for f in os.listdir(img_dir) if f.endswith('.jpg')])
            train_imgs, val_imgs = train_test_split(all_images, test_size=0.2, random_state=42)
            self.image_files = train_imgs if split == 'train' else val_imgs
        else:  # test
            img_dir = os.path.join(root, 'ISBI2016_ISIC_Part1_Test_Data')
            mask_dir = os.path.join(root, 'ISBI2016_ISIC_Part1_Test_GroundTruth')
            self.image_files = sorted([f for f in os.listdir(img_dir) if f.endswith('.jpg')])

        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.mask_suffix = '_Segmentation.png'
        
        # Precompute and save Canny edges (Algorithm 1)
        self.edge_dir = os.path.join(root, 'edges_2016')
        self._cache_edges()

    def _cache_edges(self):
        os.makedirs(self.edge_dir, exist_ok=True)
        for img_name in self.image_files:
            mask_name = img_name.replace('.jpg', self.mask_suffix)
            mask_path = os.path.join(self.mask_dir, mask_name)
            edge_path = os.path.join(self.edge_dir, img_name.replace('.jpg', '_edge.png'))
            if not os.path.exists(edge_path):
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                _, mask_bin = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
                edge = cv2.Canny(mask_bin, 50, 150)  # Paper's thresholds
                cv2.imwrite(edge_path, edge)

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.img_dir, img_name)
        mask_name = img_name.replace('.jpg', self.mask_suffix)
        mask_path = os.path.join(self.mask_dir, mask_name)
        edge_path = os.path.join(self.edge_dir, img_name.replace('.jpg', '_edge.png'))

        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')
        edge = Image.open(edge_path).convert('L')

        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            mask = self.target_transform(mask)
            edge = self.target_transform(edge)

        # Combine RGB + Edge as 4-channel input
        image_with_edge = torch.cat([image, edge], dim=0)
        return image_with_edge, mask

class ISIC2017Dataset(Dataset):
    """ISIC 2017 dataset, using the official train/val/test splits."""

    def __init__(self, root, split='train', transform=None, target_transform=None):
        self.root = root
        self.split = split
        self.transform = transform
        self.target_transform = target_transform

        if split == 'train':
            img_dir = os.path.join(root, 'ISIC-2017_Training_Data')
            mask_dir = os.path.join(root, 'ISIC-2017_Training_Part1_GroundTruth')
        elif split == 'val':
            img_dir = os.path.join(root, 'ISIC-2017_Validation_Data')
            mask_dir = os.path.join(root, 'ISIC-2017_Validation_Part1_GroundTruth')
        else:  # test
            img_dir = os.path.join(root, 'ISIC-2017_Test_v2_Data')
            mask_dir = os.path.join(root, 'ISIC-2017_Test_v2_Part1_GroundTruth')

        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.image_files = sorted([f for f in os.listdir(img_dir) if f.endswith('.jpg')])
        self.mask_suffix = '_segmentation.png'
        
        self.edge_dir = os.path.join(root, 'edges_2017')
        self._cache_edges()

    def _cache_edges(self):
        os.makedirs(self.edge_dir, exist_ok=True)
        for img_name in self.image_files:
            mask_name = img_name.replace('.jpg', self.mask_suffix)
            mask_path = os.path.join(self.mask_dir, mask_name)
            edge_path = os.path.join(self.edge_dir, img_name.replace('.jpg', '_edge.png'))
            if not os.path.exists(edge_path):
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                _, mask_bin = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
                edge = cv2.Canny(mask_bin, 50, 150)
                cv2.imwrite(edge_path, edge)

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.img_dir, img_name)
        mask_name = img_name.replace('.jpg', self.mask_suffix)
        mask_path = os.path.join(self.mask_dir, mask_name)
        edge_path = os.path.join(self.edge_dir, img_name.replace('.jpg', '_edge.png'))

        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')
        edge = Image.open(edge_path).convert('L')

        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            mask = self.target_transform(mask)
            edge = self.target_transform(edge)

        image_with_edge = torch.cat([image, edge], dim=0)
        return image_with_edge, mask

class ISIC2018Dataset(Dataset):
    """ISIC 2018 (Task 1-2) dataset, using the official train/val/test splits."""

    def __init__(self, root, split='train', transform=None, target_transform=None):
        self.root = root
        self.split = split
        self.transform = transform
        self.target_transform = target_transform

        if split == 'train':
            img_dir = os.path.join(root, 'ISIC2018_Task1-2_Training_Input')
            mask_dir = os.path.join(root, 'ISIC2018_Task1_Training_GroundTruth')
        elif split == 'val':
            img_dir = os.path.join(root, 'ISIC2018_Task1-2_Validation_Input')
            mask_dir = os.path.join(root, 'ISIC2018_Task1_Validation_GroundTruth')
        else:  # test
            img_dir = os.path.join(root, 'ISIC2018_Task1-2_Test_Input')
            mask_dir = os.path.join(root, 'ISIC2018_Task1_Test_GroundTruth')

        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.image_files = sorted([f for f in os.listdir(img_dir) if f.endswith('.jpg')])
        self.mask_suffix = '_segmentation.png'
        
        self.edge_dir = os.path.join(root, 'edges_2018')
        self._cache_edges()

    def _cache_edges(self):
        os.makedirs(self.edge_dir, exist_ok=True)
        for img_name in self.image_files:
            mask_name = img_name.replace('.jpg', self.mask_suffix)
            mask_path = os.path.join(self.mask_dir, mask_name)
            edge_path = os.path.join(self.edge_dir, img_name.replace('.jpg', '_edge.png'))
            if not os.path.exists(edge_path):
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                _, mask_bin = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
                edge = cv2.Canny(mask_bin, 50, 150)
                cv2.imwrite(edge_path, edge)

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.img_dir, img_name)
        mask_name = img_name.replace('.jpg', self.mask_suffix)
        mask_path = os.path.join(self.mask_dir, mask_name)
        edge_path = os.path.join(self.edge_dir, img_name.replace('.jpg', '_edge.png'))

        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')
        edge = Image.open(edge_path).convert('L')

        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            mask = self.target_transform(mask)
            edge = self.target_transform(edge)

        image_with_edge = torch.cat([image, edge], dim=0)
        return image_with_edge, mask