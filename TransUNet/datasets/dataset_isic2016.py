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

class ISIC2016_dataset(Dataset):
    def __init__(self, base_dir=None, split='train', transform=None):
        self.transform = transform
        self.split = split
        self.base_dir = base_dir

        # ISIC 2016 directory structure
        if split == 'train' or split == 'val':
            self.input_dir = os.path.join(base_dir, "ISBI2016_ISIC_Part1_Training_Data")
            self.gt_dir = os.path.join(base_dir, "ISBI2016_ISIC_Part1_Training_GroundTruth")
            # Get all image files from the training directory
            all_images = [f for f in os.listdir(self.input_dir) if f.endswith('.jpg')]
            all_samples = [os.path.splitext(f)[0] for f in all_images]
            # Fixed seed split: 80% train, 20% validation
            random.seed(42)
            indices = list(range(len(all_samples)))
            random.shuffle(indices)
            split_idx = int(0.8 * len(indices))
            if split == 'train':
                self.sample_list = [all_samples[i] for i in indices[:split_idx]]
            else:  # val
                self.sample_list = [all_samples[i] for i in indices[split_idx:]]
        elif split == 'test':
            self.input_dir = os.path.join(base_dir, "ISBI2016_ISIC_Part1_Test_Data")
            self.gt_dir = os.path.join(base_dir, "ISBI2016_ISIC_Part1_Test_GroundTruth")
            self.sample_list = [os.path.splitext(f)[0] for f in os.listdir(self.input_dir) if f.endswith('.jpg')]
        else:
            raise ValueError(f"Invalid split: {split}")

        print(f"Found {len(self.sample_list)} images in {split} set for ISIC 2016")

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        slice_name = self.sample_list[idx]

        # Load image
        img_path = os.path.join(self.input_dir, slice_name + '.jpg')
        image = Image.open(img_path).convert('RGB')
        image = np.array(image)  # H, W, C

        # Load mask – try multiple suffixes, starting with '_Segmentation.png'
        mask_candidates = [
            slice_name + '_Segmentation.png',
            slice_name + '_segmentation.png',
            slice_name + '.png',
            slice_name + '_mask.png',
            slice_name + '_groundtruth.png'
        ]
        mask_path = None
        for cand in mask_candidates:
            full_path = os.path.join(self.gt_dir, cand)
            if os.path.exists(full_path):
                mask_path = full_path
                break
        if mask_path is None:
            raise FileNotFoundError(f"No mask found for {slice_name} in {self.gt_dir}")

        label = Image.open(mask_path).convert('L')  # Grayscale
        label = np.array(label)

        # Convert mask to binary (0,1). ISIC 2016 masks use 255 for lesion.
        label = (label > 128).astype(np.uint8)

        sample = {'image': image, 'label': label}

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
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y, 1), order=3)
            label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)

        image = image.astype(np.float32)
        image = (image - np.mean(image)) / np.std(image)
        label = label.astype(np.float32)
        image = image.transpose((2, 0, 1))
        sample = {'image': image, 'label': label.astype(np.uint8)}
        return sample


class ValGenerator(object):
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample['image'], sample['label']

        x, y = image.shape[:2]
        if x != self.output_size[0] or y != self.output_size[1]:
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y, 1), order=3)
            label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)

        image = image.astype(np.float32)
        image = (image - np.mean(image)) / np.std(image)
        label = label.astype(np.float32)
        image = image.transpose((2, 0, 1))
        sample = {'image': image, 'label': label.astype(np.uint8)}
        return sample