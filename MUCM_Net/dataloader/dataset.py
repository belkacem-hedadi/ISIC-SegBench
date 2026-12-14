import os

import cv2
import pandas as pd
from torch.utils.data import Dataset


class MedicalDataSets(Dataset):
    def __init__(
        self,
        base_dir=None,
        mode="train",
        transform=None,
        train_file_dir="train.txt",
        val_file_dir="val.txt",
    ):
        self._base_dir = base_dir
        self.sample_list = []
        self.mode = mode
        self.transform = transform
        self.train_list = []
        self.semi_list = []

        if self.mode == "train":
            with open(os.path.join(self._base_dir, train_file_dir), "r") as f1:
                self.sample_list = f1.readlines()
            self.sample_list = [item.replace("\n", "") for item in self.sample_list]

        elif self.mode == "val":
            with open(os.path.join(self._base_dir, val_file_dir), "r") as f:
                self.sample_list = f.readlines()
            self.sample_list = [item.replace("\n", "") for item in self.sample_list]

        print("total {}  {} samples".format(len(self.sample_list), self.mode))

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):

        case = self.sample_list[idx]

        image = cv2.imread(os.path.join(self._base_dir, 'images', case + '.png'))
        label = cv2.imread(os.path.join(self._base_dir, 'masks', '0', case + '.png'), cv2.IMREAD_GRAYSCALE)[..., None]
        augmented = self.transform(image=image, mask=label)
        image = augmented['image']
        label = augmented['mask']

        image = image.astype('float32')
        image = image.transpose(2, 0, 1) / 255

        label = label.astype('float32')
        label = label.transpose(2, 0, 1) / 255

        label[label > 0] = 1

        sample = {"image": image, "label": label, "case": case}
        return sample


class MedicalDataSetsVal(Dataset):
    def __init__(
        self,
        base_dir=None,
        transform=None,
        val_file_dir="val.txt",
    ):
        self._base_dir = base_dir
        self.sample_list = []
        self.transform = transform
        self.train_list = []
        self.semi_list = []
        with open(os.path.join(self._base_dir, val_file_dir), "r") as f1:
            self.sample_list = f1.readlines()
        self.sample_list = [item.replace("\n", "") for item in self.sample_list]

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):

        case = self.sample_list[idx]

        image = cv2.imread(os.path.join(self._base_dir, 'images', case + '.png'))
        label = cv2.imread(os.path.join(self._base_dir, 'masks', '0', case + '.png'), cv2.IMREAD_GRAYSCALE)[..., None]

        augmented = self.transform(image=image, mask=label)
        image = augmented['image']
        label = augmented['mask']

        image = image.astype('float32') / 255
        image = image.transpose(2, 0, 1)

        label = label.astype('float32') / 255
        label = label.transpose(2, 0, 1)

        label[label > 0] = 1

        sample = {"image": image, "label": label, "case": case}
        return sample


class PH2Dataset(Dataset):
    def __init__(self, dataset_dir, mode, transform=None):
        super(PH2Dataset, self).__init__()
        self.image_folder = 'images'
        self.label_folder = 'masks'
        self.mode = mode
        self.dataset_dir = dataset_dir
        self.transform = transform
        self.frame = pd.read_csv(os.path.join(dataset_dir, '{}_frame.csv'.format(mode)))

        print("self.frame", len(self.frame))

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):
        image_path = os.path.join(self.dataset_dir, self.image_folder, self.frame.image_path[idx])
        label_path = os.path.join(self.dataset_dir, self.label_folder, self.frame.mask_path[idx])

        image = cv2.imread(image_path)
        label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)[..., None]

        if self.transform:
            augmented = self.transform(image=image, mask=label)
            image = augmented['image']
            label = augmented['mask']

        image = image.astype('float32') / 255
        image = image.transpose(2, 0, 1)

        label = label.astype('float32') / 255
        label = label.transpose(2, 0, 1)
        label[label >= 0.5] = 1
        label[label < 0.5] = 0
        sample = {"image": image, "label": label, "case": self.frame.image_path[idx]}
        return sample


class ISIC2016Dataset(Dataset):
    """
    ISIC 2016 dataset with official structure.
    Root: ISIC2016/
      - Training images: ISBI2016_ISIC_Part1_Training_Data/
      - Training masks:  ISBI2016_ISIC_Part1_Training_GroundTruth/
      - Test images:     ISBI2016_ISIC_Part1_Test_Data/
      - Test masks:      ISBI2016_ISIC_Part1_Test_GroundTruth/
    No official validation split; we split training set 80/20 with seed=42.
    Mask pattern: ISIC_XXXXXXX_Segmentation.png (capital S).
    """

    def __init__(self, base_dir, mode='train', transform=None):
        self.base_dir = base_dir
        self.mode = mode
        self.transform = transform
        self.samples = []

        if mode == 'train' or mode == 'val':
            img_dir = os.path.join(base_dir, 'ISBI2016_ISIC_Part1_Training_Data')
            mask_dir = os.path.join(base_dir, 'ISBI2016_ISIC_Part1_Training_GroundTruth')
            image_files = [f for f in os.listdir(img_dir) if f.endswith('.jpg')]
            base_names = [f.replace('.jpg', '') for f in image_files]
            pairs = []
            for bn in base_names:
                mask_path = os.path.join(mask_dir, bn + '_Segmentation.png')
                if os.path.exists(mask_path):
                    pairs.append((os.path.join(img_dir, bn + '.jpg'), mask_path))
                else:
                    mask_path2 = os.path.join(mask_dir, bn + '_segmentation.png')
                    if os.path.exists(mask_path2):
                        pairs.append((os.path.join(img_dir, bn + '.jpg'), mask_path2))
                    else:
                        print(f"Warning: mask not found for {bn}")
            import random
            random.seed(42)
            indices = list(range(len(pairs)))
            random.shuffle(indices)
            split = int(0.8 * len(indices))
            if mode == 'train':
                selected = indices[:split]
            else:
                selected = indices[split:]
            self.samples = [pairs[i] for i in selected]
        elif mode == 'test':
            img_dir = os.path.join(base_dir, 'ISBI2016_ISIC_Part1_Test_Data')
            mask_dir = os.path.join(base_dir, 'ISBI2016_ISIC_Part1_Test_GroundTruth')
            image_files = [f for f in os.listdir(img_dir) if f.endswith('.jpg')]
            base_names = [f.replace('.jpg', '') for f in image_files]
            self.samples = []
            for bn in base_names:
                mask_path = os.path.join(mask_dir, bn + '_Segmentation.png')
                if os.path.exists(mask_path):
                    self.samples.append((os.path.join(img_dir, bn + '.jpg'), mask_path))
                else:
                    mask_path2 = os.path.join(mask_dir, bn + '_segmentation.png')
                    if os.path.exists(mask_path2):
                        self.samples.append((os.path.join(img_dir, bn + '.jpg'), mask_path2))
        print(f"ISIC 2016 {mode}: {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]
        image = cv2.imread(img_path)
        label = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)[..., None]
        augmented = self.transform(image=image, mask=label)
        image = augmented['image']
        label = augmented['mask']
        image = image.astype('float32') / 255.0
        image = image.transpose(2, 0, 1)
        label = label.astype('float32') / 255.0
        label = label.transpose(2, 0, 1)
        label[label > 0] = 1
        case = os.path.basename(img_path).replace('.jpg', '')
        return {'image': image, 'label': label, 'case': case}


class ISIC2017Dataset(Dataset):
    """
    ISIC 2017 dataset with official structure.
    Root: ISIC2017/
      - Training images: ISIC-2017_Training_Data/
      - Training masks:  ISIC-2017_Training_Part1_GroundTruth/
      - Validation images: ISIC-2017_Validation_Data/
      - Validation masks:  ISIC-2017_Validation_Part1_GroundTruth/
      - Test images:     ISIC-2017_Test_v2_Data/
      - Test masks:      ISIC-2017_Test_v2_Part1_GroundTruth/
    Mask pattern: ISIC_XXXXXXX_segmentation.png (lowercase s).
    """

    def __init__(self, base_dir, mode='train', transform=None):
        self.base_dir = base_dir
        self.mode = mode
        self.transform = transform
        self.samples = []

        if mode == 'train':
            img_dir = os.path.join(base_dir, 'ISIC-2017_Training_Data')
            mask_dir = os.path.join(base_dir, 'ISIC-2017_Training_Part1_GroundTruth')
        elif mode == 'val':
            img_dir = os.path.join(base_dir, 'ISIC-2017_Validation_Data')
            mask_dir = os.path.join(base_dir, 'ISIC-2017_Validation_Part1_GroundTruth')
        elif mode == 'test':
            img_dir = os.path.join(base_dir, 'ISIC-2017_Test_v2_Data')
            mask_dir = os.path.join(base_dir, 'ISIC-2017_Test_v2_Part1_GroundTruth')
        else:
            raise ValueError(f"Invalid mode: {mode}")

        image_files = [f for f in os.listdir(img_dir) if f.endswith('.jpg')]
        base_names = [f.replace('.jpg', '') for f in image_files]
        for bn in base_names:
            mask_path = os.path.join(mask_dir, bn + '_segmentation.png')
            if os.path.exists(mask_path):
                self.samples.append((os.path.join(img_dir, bn + '.jpg'), mask_path))
            else:
                mask_path2 = os.path.join(mask_dir, bn + '_Segmentation.png')
                if os.path.exists(mask_path2):
                    self.samples.append((os.path.join(img_dir, bn + '.jpg'), mask_path2))
                else:
                    print(f"Warning: mask not found for {bn}")
        print(f"ISIC 2017 {mode}: {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]
        image = cv2.imread(img_path)
        label = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)[..., None]
        augmented = self.transform(image=image, mask=label)
        image = augmented['image']
        label = augmented['mask']
        image = image.astype('float32') / 255.0
        image = image.transpose(2, 0, 1)
        label = label.astype('float32') / 255.0
        label = label.transpose(2, 0, 1)
        label[label > 0] = 1
        case = os.path.basename(img_path).replace('.jpg', '')
        return {'image': image, 'label': label, 'case': case}


class ISIC2018Dataset(Dataset):
    """
    ISIC 2018 dataset with official structure.
    Root: ISIC2018/
      - Training images: ISIC2018_Task1-2_Training_Input/
      - Training masks:  ISIC2018_Task1_Training_GroundTruth/
      - Validation images: ISIC2018_Task1-2_Validation_Input/
      - Validation masks:  ISIC2018_Task1_Validation_GroundTruth/
      - Test images:     ISIC2018_Task1-2_Test_Input/
      - Test masks:      ISIC2018_Task1_Test_GroundTruth/
    Mask pattern: ISIC_XXXXXXX_segmentation.png (lowercase s).
    """

    def __init__(self, base_dir, mode='train', transform=None):
        self.base_dir = base_dir
        self.mode = mode
        self.transform = transform
        self.samples = []

        if mode == 'train':
            img_dir = os.path.join(base_dir, 'ISIC2018_Task1-2_Training_Input')
            mask_dir = os.path.join(base_dir, 'ISIC2018_Task1_Training_GroundTruth')
        elif mode == 'val':
            img_dir = os.path.join(base_dir, 'ISIC2018_Task1-2_Validation_Input')
            mask_dir = os.path.join(base_dir, 'ISIC2018_Task1_Validation_GroundTruth')
        elif mode == 'test':
            img_dir = os.path.join(base_dir, 'ISIC2018_Task1-2_Test_Input')
            mask_dir = os.path.join(base_dir, 'ISIC2018_Task1_Test_GroundTruth')
        else:
            raise ValueError(f"Invalid mode: {mode}")

        image_files = [f for f in os.listdir(img_dir) if f.endswith('.jpg')]
        base_names = [f.replace('.jpg', '') for f in image_files]
        for bn in base_names:
            mask_path = os.path.join(mask_dir, bn + '_segmentation.png')
            if os.path.exists(mask_path):
                self.samples.append((os.path.join(img_dir, bn + '.jpg'), mask_path))
            else:
                mask_path2 = os.path.join(mask_dir, bn + '_Segmentation.png')
                if os.path.exists(mask_path2):
                    self.samples.append((os.path.join(img_dir, bn + '.jpg'), mask_path2))
                else:
                    print(f"Warning: mask not found for {bn}")
        print(f"ISIC 2018 {mode}: {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]
        image = cv2.imread(img_path)
        label = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)[..., None]
        augmented = self.transform(image=image, mask=label)
        image = augmented['image']
        label = augmented['mask']
        image = image.astype('float32') / 255.0
        image = image.transpose(2, 0, 1)
        label = label.astype('float32') / 255.0
        label = label.transpose(2, 0, 1)
        label[label > 0] = 1
        case = os.path.basename(img_path).replace('.jpg', '')
        return {'image': image, 'label': label, 'case': case}
