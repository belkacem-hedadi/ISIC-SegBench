import os
import glob
import numpy as np
import random
from torch.utils.data import Dataset
from PIL import Image

class ISIC2016Dataset(Dataset):
    """
    Dataset loader for ISIC2016 segmentation dataset.
    Official structure:
        data_dir/
            ISBI2016_ISIC_Part1_Training_Data/         # Training images
            ISBI2016_ISIC_Part1_Training_GroundTruth/  # Training masks
            ISBI2016_ISIC_Part1_Test_Data/             # Test images
            ISBI2016_ISIC_Part1_Test_GroundTruth/      # Test masks

    No official validation set → fixed 80/20 split of training (seed=42).
    """
    def __init__(
        self,
        data_dir: str = 'data',
        train_val_test_dir: str = 'Train',   # 'Train', 'Val', or 'Test'
        mask_type: str = "ensemble",         # ISIC2016 has one mask per image
        val_fraction: float = 0.2,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.data_dir = data_dir
        self.mask_type = mask_type
        self.val_fraction = val_fraction
        self.seed = seed

        if train_val_test_dir == 'Train':
            input_folder = 'ISBI2016_ISIC_Part1_Training_Data'
            mask_folder = 'ISBI2016_ISIC_Part1_Training_GroundTruth'
        elif train_val_test_dir == 'Val':
            input_folder = 'ISBI2016_ISIC_Part1_Training_Data'
            mask_folder = 'ISBI2016_ISIC_Part1_Training_GroundTruth'
        elif train_val_test_dir == 'Test':
            input_folder = 'ISBI2016_ISIC_Part1_Test_Data'
            mask_folder = 'ISBI2016_ISIC_Part1_Test_GroundTruth'
        else:
            raise ValueError(f"Invalid split: {train_val_test_dir}")

        self.image_dir = os.path.join(data_dir, input_folder)
        self.mask_dir = os.path.join(data_dir, mask_folder)

        image_paths = sorted(glob.glob(os.path.join(self.image_dir, '*.jpg')))
        self.all_pairs = []
        for img_path in image_paths:
            base = os.path.splitext(os.path.basename(img_path))[0]
            # Mask patterns (first is official ISIC2016 naming)
            mask_candidates = [
                os.path.join(self.mask_dir, f"{base}_Segmentation.png"),
                os.path.join(self.mask_dir, f"{base}_segmentation.png"),
                os.path.join(self.mask_dir, f"{base}.png"),
                os.path.join(self.mask_dir, f"{base}_mask.png"),
                os.path.join(self.mask_dir, f"{base}_groundtruth.png"),
            ]
            for mask_path in mask_candidates:
                if os.path.exists(mask_path):
                    self.all_pairs.append((img_path, mask_path))
                    break

        print(f"Found {len(self.all_pairs)} total pairs for split: {train_val_test_dir}")

        # Split training set into train/val (fixed seed)
        if train_val_test_dir in ('Train', 'Val'):
            random.seed(self.seed)
            indices = list(range(len(self.all_pairs)))
            random.shuffle(indices)
            split = int((1 - self.val_fraction) * len(indices))
            if train_val_test_dir == 'Train':
                self.pairs = [self.all_pairs[i] for i in indices[:split]]
            else:  # 'Val'
                self.pairs = [self.all_pairs[i] for i in indices[split:]]
        else:  # Test
            self.pairs = self.all_pairs

        print(f"Loaded {len(self.pairs)} samples for {train_val_test_dir} split (ISIC 2016)")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        img_path, mask_path = self.pairs[index]

        image = Image.open(img_path).convert('RGB')
        image = np.array(image).astype(np.float32)
        if image.max() > image.min():
            image = (image - image.min()) / (image.max() - image.min())

        mask = Image.open(mask_path).convert('L')
        mask = np.array(mask).astype(np.float32)
        mask = (mask > 127.5).astype(np.uint8)

        return mask, image