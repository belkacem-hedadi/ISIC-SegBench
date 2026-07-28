import torch
from torch.utils.data import Dataset
import numpy as np
import os
from PIL import Image
import random
from scipy import ndimage

class ISIC2017_loader(Dataset):
    def __init__(self, path_Data, train=True, Test=False, input_size=(256, 256)):
        super(ISIC2017_loader, self).__init__()
        self.train = train
        self.input_size = input_size
        
        # Map the train/val/test flags to official ISIC 2017 directories
        if train:
            subset = 'train'
        elif Test:
            subset = 'test'
        else:
            subset = 'val'
            
        if subset == 'train':
            image_dir = os.path.join(path_Data, 'ISIC-2017_Training_Data')
            mask_dir = os.path.join(path_Data, 'ISIC-2017_Training_Part1_GroundTruth')
        elif subset == 'val':
            image_dir = os.path.join(path_Data, 'ISIC-2017_Validation_Data')
            mask_dir = os.path.join(path_Data, 'ISIC-2017_Validation_Part1_GroundTruth')
        elif subset == 'test':
            image_dir = os.path.join(path_Data, 'ISIC-2017_Test_v2_Data')
            mask_dir = os.path.join(path_Data, 'ISIC-2017_Test_v2_Part1_GroundTruth')
        else:
            raise ValueError('Invalid subset')
        
        self.image_filenames = sorted([f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.png'))])
        self.mask_filenames = sorted([f for f in os.listdir(mask_dir) if f.lower().endswith(('.png', '.jpg'))])
        
        self.image_paths = [os.path.join(image_dir, f) for f in self.image_filenames]
        self.mask_paths = [os.path.join(mask_dir, f) for f in self.mask_filenames]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        img_path = self.image_paths[index]
        mask_path = self.mask_paths[index]
        
        img = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')
        
        # Resize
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