import os
import glob
import numpy as np
from torch.utils.data import Dataset
from PIL import Image

class ISIC2018Dataset(Dataset):
    """
    Dataset loader for ISIC2018 segmentation dataset.
    Expected structure:
    data_dir/
        ISIC2018_Task1-2_Training_Input/
        ISIC2018_Task1_Training_GroundTruth/
        ISIC2018_Task1-2_Validation_Input/
        ISIC2018_Task1_Validation_GroundTruth/
        ISIC2018_Task1-2_Test_Input/
        ISIC2018_Task1_Test_GroundTruth/
    """
    def __init__(
        self,
        data_dir: str = 'data',
        train_val_test_dir: str = 'Train',
        mask_type: str = "ensemble", # ISIC2018 usually has 1 mask per image
    ) -> None:
        super().__init__()
        self.data_dir = data_dir
        self.mask_type = mask_type
        
        if train_val_test_dir == 'Train':
            input_folder = 'ISIC2018_Task1-2_Training_Input'
            mask_folder = 'ISIC2018_Task1_Training_GroundTruth'
        elif train_val_test_dir == 'Val':
            input_folder = 'ISIC2018_Task1-2_Validation_Input'
            mask_folder = 'ISIC2018_Task1_Validation_GroundTruth'
        elif train_val_test_dir == 'Test':
            input_folder = 'ISIC2018_Task1-2_Test_Input'
            mask_folder = 'ISIC2018_Task1_Test_GroundTruth'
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
            mask_path = os.path.join(self.mask_dir, f"{img_name}_segmentation.png")
            if os.path.exists(mask_path):
                self.valid_pairs.append((img_path, mask_path))
        
        print(f"Loaded {len(self.valid_pairs)} samples for {train_val_test_dir} split")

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
