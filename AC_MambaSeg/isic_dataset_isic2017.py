import os
import numpy as np
import torch
from torchvision import transforms
from torch.utils.data import Dataset
from PIL import Image

class RandomCrop(transforms.RandomResizedCrop):
    def __call__(self, imgs):
        i, j, h, w = self.get_params(imgs[0], self.scale, self.ratio)
        for imgCount in range(len(imgs)):
            imgs[imgCount] = transforms.functional.resized_crop(imgs[imgCount], i, j, h, w, self.size, self.interpolation)
        return imgs

class ISIC2017Dataset(Dataset):
    def __init__(self, root_dir, split='train', transform=True, size=(192, 256)):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform if split == 'train' else False
        self.size = size

        # Official ISIC 2017 directory names
        if split == 'train':
            input_folder = 'ISIC-2017_Training_Data'
            mask_folder = 'ISIC-2017_Training_Part1_GroundTruth'
        elif split == 'val':
            input_folder = 'ISIC-2017_Validation_Data'
            mask_folder = 'ISIC-2017_Validation_Part1_GroundTruth'
        elif split == 'test':
            input_folder = 'ISIC-2017_Test_v2_Data'
            mask_folder = 'ISIC-2017_Test_v2_Part1_GroundTruth'
        else:
            raise ValueError("split must be 'train', 'val', or 'test'")

        self.image_dir = os.path.join(root_dir, input_folder)
        self.mask_dir = os.path.join(root_dir, mask_folder)
        
        if not os.path.exists(self.image_dir):
            print(f"Warning: {self.image_dir} not found. Please check your dataset path.")

        # Get all image files
        self.image_files = sorted([f for f in os.listdir(self.image_dir) if f.endswith('.jpg') or f.endswith('.png')])
        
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
        
        # If the base name already ends with _segmentation, don't add it again
        if base_name.endswith('_segmentation'):
            mask_name = base_name + '.png'
        else:
            mask_name = base_name + '_segmentation.png'
            
        mask_path = os.path.join(self.mask_dir, mask_name)

        # Fallback check: if the mask doesn't exist with _segmentation, try without it
        if not os.path.exists(mask_path):
            alt_mask_name = base_name + '.png'
            alt_mask_path = os.path.join(self.mask_dir, alt_mask_name)
            if os.path.exists(alt_mask_path):
                mask_path = alt_mask_path

        try:
            image = Image.open(img_path).convert('RGB')
            mask = Image.open(mask_path).convert('L')
        except FileNotFoundError:
            # Final fallback: print the paths to help debugging
            print(f"Error: Could not find mask for {img_path}")
            print(f"Tried: {mask_path}")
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