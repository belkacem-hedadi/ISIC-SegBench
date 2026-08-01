import os
import glob
import numpy as np
from torch.utils.data import Dataset
from PIL import Image

class ISIC2017Dataset(Dataset):
    """
    Dataset loader for ISIC2017 segmentation dataset.
    Official structure:
        data_dir/
            ISIC-2017_Training_Data/                 # Training images
            ISIC-2017_Training_Part1_GroundTruth/    # Training masks
            ISIC-2017_Validation_Data/               # Validation images
            ISIC-2017_Validation_Part1_GroundTruth/  # Validation masks
            ISIC-2017_Test_v2_Data/                  # Test images
            ISIC-2017_Test_v2_Part1_GroundTruth/     # Test masks
    """
    def __init__(
        self,
        data_dir: str = 'data',
        train_val_test_dir: str = 'Train',   # 'Train', 'Val', or 'Test'
        mask_type: str = "ensemble",         # ISIC2017 has one mask per image
    ) -> None:
        super().__init__()
        self.data_dir = data_dir
        self.mask_type = mask_type
        
        if train_val_test_dir == 'Train':
            input_folder = 'ISIC-2017_Training_Data'
            mask_folder = 'ISIC-2017_Training_Part1_GroundTruth'
        elif train_val_test_dir == 'Val':
            input_folder = 'ISIC-2017_Validation_Data'
            mask_folder = 'ISIC-2017_Validation_Part1_GroundTruth'
        elif train_val_test_dir == 'Test':
            input_folder = 'ISIC-2017_Test_v2_Data'
            mask_folder = 'ISIC-2017_Test_v2_Part1_GroundTruth'
        else:
            raise ValueError(f"Invalid split: {train_val_test_dir}")

        self.image_dir = os.path.join(data_dir, input_folder)
        self.mask_dir = os.path.join(data_dir, mask_folder)

        # Get image paths
        self.image_paths = sorted(glob.glob(os.path.join(self.image_dir, '*.jpg')))
        
        # Filter valid image-mask pairs
        self.valid_pairs = []
        for img_path in self.image_paths:
            img_name = os.path.splitext(os.path.basename(img_path))[0]
            # First check the official pattern: _segmentation.png
            mask_path = os.path.join(self.mask_dir, f"{img_name}_segmentation.png")
            if os.path.exists(mask_path):
                self.valid_pairs.append((img_path, mask_path))
            else:
                # Fallback patterns (though not expected for ISIC2017)
                mask_candidates = [
                    os.path.join(self.mask_dir, f"{img_name}.png"),
                    os.path.join(self.mask_dir, f"{img_name}_mask.png"),
                    os.path.join(self.mask_dir, f"{img_name}_groundtruth.png"),
                ]
                for candidate in mask_candidates:
                    if os.path.exists(candidate):
                        self.valid_pairs.append((img_path, candidate))
                        break
        
        print(f"Loaded {len(self.valid_pairs)} samples for {train_val_test_dir} split (ISIC 2017)")

    def __len__(self):
        return len(self.valid_pairs)

    def __getitem__(self, index):
        img_path, mask_path = self.valid_pairs[index]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        image = np.array(image).astype(np.float32)
        
        # Normalize image to [0, 1]
        if image.max() > image.min():
            image = (image - image.min()) / (image.max() - image.min())
        
        # Load mask
        mask = Image.open(mask_path).convert('L')
        mask = np.array(mask).astype(np.float32)
        
        # Normalize mask to [0, 1] and binarize
        mask = (mask > 127.5).astype(np.uint8)
        
        # The model expects (C, H, W) for image if it's 3D, but here we return (H, W, C)
        # because TransformDataset will handle the transpose and resize.
        return mask, image