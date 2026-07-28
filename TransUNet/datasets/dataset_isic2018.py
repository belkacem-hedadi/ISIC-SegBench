import os
import random
import numpy as np
from scipy import ndimage
from scipy.ndimage import zoom
from torch.utils.data import Dataset
from PIL import Image

def random_rot_flip(image, label):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    return image, label

def random_rotate(image, label):
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=0, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image, label

class ISIC2018_dataset(Dataset):
    def __init__(self, base_dir=None, split='train', transform=None):
        self.transform = transform
        self.split = split
        self.base_dir = base_dir

        if split == 'train':
            self.input_dir = os.path.join(base_dir, "ISIC2018_Task1-2_Training_Input")
            self.gt_dir = os.path.join(base_dir, "ISIC2018_Task1_Training_GroundTruth")
        elif split == 'val':
            self.input_dir = os.path.join(base_dir, "ISIC2018_Task1-2_Validation_Input")
            self.gt_dir = os.path.join(base_dir, "ISIC2018_Task1_Validation_GroundTruth")
        elif split == 'test':
            self.input_dir = os.path.join(base_dir, "ISIC2018_Task1-2_Test_Input")
            self.gt_dir = os.path.join(base_dir, "ISIC2018_Task1_Test_GroundTruth")
        else:
            raise ValueError(f"Invalid split: {split}")
        
        print(f"Looking for data in: {self.input_dir}")
        
        # Get all image files from the input directory
        # Assuming images are in .jpg format
        self.image_files = [f for f in os.listdir(self.input_dir) if f.endswith('.jpg')]
        # Remove file extension to get image IDs
        self.sample_list = [os.path.splitext(f)[0] for f in self.image_files]
        
        print(f"Found {len(self.sample_list)} images in {split} set")

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        slice_name = self.sample_list[idx]
        
        # Load image
        img_path = os.path.join(self.input_dir, slice_name + '.jpg')
        image = Image.open(img_path).convert('RGB')
        image = np.array(image)  # H, W, C
        
        mask_path = os.path.join(self.gt_dir, slice_name + '_segmentation.png') # Adjust extension if needed
        label = Image.open(mask_path).convert('L')  # Grayscale
        label = np.array(label)  # H, W
        
        label = (label > 128).astype(np.uint8)
        
        sample = {'image': image, 'label': label}
        
        # Apply transform if provided
        if self.transform:
            sample = self.transform(sample)

        sample['case_name'] = slice_name
        
        return sample

class RandomGenerator(object):
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample['image'], sample['label']

        if random.random() > 0.5:
            image, label = random_rot_flip(image, label)
        elif random.random() > 0.5:
            image, label = random_rotate(image, label)
        
        x, y = image.shape[:2]
        if x != self.output_size[0] or y != self.output_size[1]:
            # Resizing image and label
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y, 1), order=3)
            label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        
        image = image.astype(np.float32)
        # Normalization
        image = (image - np.mean(image)) / np.std(image)
        label = label.astype(np.float32)
        
        # Transpose from HWC to CHW for PyTorch
        image = image.transpose((2, 0, 1))
        
        sample = {'image': image, 'label': label.astype(np.uint8)}
        return sample

class ValGenerator(object):
    """A non-random generator for validation/test data, only performs resizing and normalization."""
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        
        x, y = image.shape[:2]
        if x != self.output_size[0] or y != self.output_size[1]:
            # Resizing image and label
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y, 1), order=3)
            label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        
        image = image.astype(np.float32)
        image = (image - np.mean(image)) / np.std(image)
        label = label.astype(np.float32)
        
        # Transpose from HWC to CHW for PyTorch
        image = image.transpose((2, 0, 1))
        
        sample = {'image': image, 'label': label.astype(np.uint8)}
        return sample