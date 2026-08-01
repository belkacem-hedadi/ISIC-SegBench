import os
import random
from PIL import Image
import numpy as np
import torch
from scipy import ndimage
from scipy.ndimage.interpolation import zoom
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Modified to handle binary segmentation (num_classes=1)
def to_one_hot(labels, num_classes):
    """
    Convert a label map to one-hot encoding.
    For num_classes=1, returns a tensor of shape (1, H, W) with values 0/1.
    """
    if num_classes == 1:
        # For binary, just add channel dimension
        return labels.unsqueeze(0).float()
    else:
        labels = labels.clone().detach().long()
        one_hot = torch.zeros(num_classes, labels.size(0), labels.size(1))
        # Scatter and remove background (class 0) if num_classes > 1
        one_hot = one_hot.scatter(0, labels.unsqueeze(0), 1)[1:]
        return one_hot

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

class RandomGenerator(object):
    def __init__(self, output_size, num_classes):
        self.output_size = output_size
        self.num_classes = num_classes

    def __call__(self, sample):
        image, label = sample['image'], sample['label']

        if random.random() > 0.5:
            image, label = random_rot_flip(image, label)
        elif random.random() > 0.5:
            image, label = random_rotate(image, label)

        x, y = image.shape[:2]  # image may be HWC or HW
        if image.ndim == 3:
            # For RGB, resize each channel
            image = np.stack([zoom(image[..., c],
                                   (self.output_size[0] / x, self.output_size[1] / y),
                                   order=3) for c in range(image.shape[-1])], axis=-1)
        else:
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=3)
        label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)

        # Convert to tensor and add channel dimension if grayscale
        if image.ndim == 3:
            image = torch.from_numpy(image.astype(np.float32)).permute(2, 0, 1)
        else:
            image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        label = torch.from_numpy(label.astype(np.float32))

        label = to_one_hot(label, self.num_classes)
        sample = {'image': image, 'label': label.long()}
        return sample

class ValidGenerator(object):
    def __init__(self, output_size, num_classes):
        self.output_size = output_size
        self.num_classes = num_classes

    def __call__(self, sample):
        image, label = sample['image'], sample['label']

        x, y = image.shape[:2]
        if image.ndim == 3:
            image = np.stack([zoom(image[..., c],
                                   (self.output_size[0] / x, self.output_size[1] / y),
                                   order=3) for c in range(image.shape[-1])], axis=-1)
        else:
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=3)
        label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)

        if image.ndim == 3:
            image = torch.from_numpy(image.astype(np.float32)).permute(2, 0, 1)
        else:
            image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        label = torch.from_numpy(label.astype(np.uint8))
        label = to_one_hot(label, self.num_classes)

        sample = {'image': image, 'label': label}
        return sample

class ISICDataset(Dataset):
    def __init__(self, data_root, split, transform=None):
        """
        Args:
            data_root: root directory of ISIC 2016 dataset
            split: 'train', 'val', or 'test'
            transform: optional transform to apply
        """
        self.data_root = data_root
        self.split = split
        self.transform = transform
        self.image_paths = []
        self.mask_paths = []

        # ISIC 2016 directory names
        if split in ['train', 'val']:
            # Both train and val use the official training data.
            # We will split the training samples internally.
            input_folder = 'ISBI2016_ISIC_Part1_Training_Data'
            mask_folder = 'ISBI2016_ISIC_Part1_Training_GroundTruth'
        elif split == 'test':
            input_folder = 'ISBI2016_ISIC_Part1_Test_Data'
            mask_folder = 'ISBI2016_ISIC_Part1_Test_GroundTruth'
        else:
            raise ValueError(f"Unknown split: {split}")

        input_dir = os.path.join(data_root, input_folder)
        mask_dir = os.path.join(data_root, mask_folder)

        # Collect all image files (assuming .jpg)
        all_images = []
        all_masks = []
        # List of possible mask suffixes, try in order (ISIC 2016 uses '_Segmentation.png' with capital S)
        mask_suffixes = ['_Segmentation.png', '_segmentation.png', '.png', '_mask.png', '_groundtruth.png']
        for f in sorted(os.listdir(input_dir)):
            if f.lower().endswith('.jpg'):
                base = os.path.splitext(f)[0]
                img_path = os.path.join(input_dir, f)
                # Try to find matching mask
                found = False
                for suffix in mask_suffixes:
                    mask_path = os.path.join(mask_dir, base + suffix)
                    if os.path.exists(mask_path):
                        all_images.append(img_path)
                        all_masks.append(mask_path)
                        found = True
                        break
                if not found:
                    print(f"Warning: mask not found for {f}")

        # If split is 'train' or 'val', we split the collected training samples
        if split in ['train', 'val']:
            # Use fixed seed for reproducibility
            random.seed(42)
            indices = list(range(len(all_images)))
            random.shuffle(indices)
            split_idx = int(0.8 * len(indices))
            if split == 'train':
                indices = indices[:split_idx]
            else:  # val
                indices = indices[split_idx:]
            self.image_paths = [all_images[i] for i in indices]
            self.mask_paths = [all_masks[i] for i in indices]
        else:  # test
            self.image_paths = all_images
            self.mask_paths = all_masks

        print(f"ISIC 2016 {split} split: {len(self.image_paths)} samples")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        img_path = self.image_paths[index]
        mask_path = self.mask_paths[index]

        # Load image (RGB) and mask (grayscale)
        image = np.array(Image.open(img_path).convert('RGB')).astype(np.float32)
        label = np.array(Image.open(mask_path).convert('L')).astype(np.float32)

        # Normalize image to [0,1] (common practice)
        image = image / 255.0
        # Binarize mask: lesion > 0 becomes 1
        label = (label > 0).astype(np.float32)

        sample = {'image': image, 'label': label}
        if self.transform:
            sample = self.transform(sample)

        sample["file"] = os.path.basename(img_path)
        return sample

def get_loader_isic(data_root, image_size, num_classes, batch_size, split='train'):
    """
    Returns a DataLoader for the specified split.
    """
    if split == 'train':
        transform = transforms.Compose([RandomGenerator([image_size, image_size], num_classes)])
        dataset = ISICDataset(data_root, split, transform=transform)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True)
    else:
        transform = transforms.Compose([ValidGenerator([image_size, image_size], num_classes)])
        dataset = ISICDataset(data_root, split, transform=transform)
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)
    return loader

if __name__ == '__main__':
    # Quick test
    root = "/path/to/ISIC2016"  # Update to your ISIC 2016 root
    train_loader = get_loader_isic(root, 224, 1, 4, 'train')
    for batch in train_loader:
        print(batch['image'].shape, batch['label'].shape)
        break