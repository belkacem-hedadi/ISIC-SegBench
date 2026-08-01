import numpy as np
import torch
from PIL import Image
from pathlib import Path
from torch.utils.data import Dataset
from torchvision import transforms
import torch.nn.functional as F

# ========== ISIC 2016 Split Dataset ==========
class ISIC2016SplitDataset(Dataset):
    """
    Reads ISIC 2016 data from separate folders for train and test.
    Training set is split into train/val (80/20) with a fixed seed.
    Folder structure expected:
        data_root/
            ISBI2016_ISIC_Part1_Training_Data/
            ISBI2016_ISIC_Part1_Training_GroundTruth/
            ISBI2016_ISIC_Part1_Test_Data/
            ISBI2016_ISIC_Part1_Test_GroundTruth/
    """
    def __init__(self,
                 split,                 # 'train', 'val', or 'test'
                 data_dir,               # root path to ISIC2016 folder
                 one_hot=True,
                 image_size=224,
                 aug=None,
                 aug_empty=None,
                 transform=None,
                 img_transform=None,
                 msk_transform=None,
                 add_boundary_mask=False,
                 add_boundary_dist=False,
                 logger=None,
                 **kwargs):
        self.print = logger.info if logger else print
        self.split = split
        self.data_root = Path(data_dir)
        self.one_hot = one_hot
        self.image_size = image_size
        self.aug = aug
        self.aug_empty = aug_empty
        self.transform = transform
        self.img_transform = img_transform
        self.msk_transform = msk_transform
        self.add_boundary_mask = add_boundary_mask
        self.add_boundary_dist = add_boundary_dist

        # Folder names for ISIC 2016
        if split == 'test':
            self.img_dir = self.data_root / "ISBI2016_ISIC_Part1_Test_Data"
            self.mask_dir = self.data_root / "ISBI2016_ISIC_Part1_Test_GroundTruth"
            self.image_paths = sorted(self.img_dir.glob("*.jpg"))
            self.ids = [p.stem for p in self.image_paths]   # e.g. "ISIC_0000000"
        else:   # train or val
            self.img_dir = self.data_root / "ISBI2016_ISIC_Part1_Training_Data"
            self.mask_dir = self.data_root / "ISBI2016_ISIC_Part1_Training_GroundTruth"
            all_image_paths = sorted(self.img_dir.glob("*.jpg"))
            all_ids = [p.stem for p in all_image_paths]
            # Split with fixed seed (42) into 80% train, 20% val
            np.random.seed(42)
            indices = np.random.permutation(len(all_ids))
            split_idx = int(0.8 * len(indices))
            if split == 'train':
                selected_indices = indices[:split_idx]
            else:  # val
                selected_indices = indices[split_idx:]
            self.image_paths = [all_image_paths[i] for i in selected_indices]
            self.ids = [all_ids[i] for i in selected_indices]

        self.print(f"Split '{split}': {len(self.image_paths)} images found.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        # ISIC 2016 mask suffix: _Segmentation.png (capital S)
        mask_path = self.mask_dir / f"{self.ids[idx]}_Segmentation.png"

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        resize_img = transforms.Resize((self.image_size, self.image_size),
                                       interpolation=transforms.InterpolationMode.BILINEAR)
        resize_mask = transforms.Resize((self.image_size, self.image_size),
                                        interpolation=transforms.InterpolationMode.NEAREST)
        image = resize_img(image)
        mask = resize_mask(mask)

        to_tensor = transforms.ToTensor()
        image = to_tensor(image)
        mask = to_tensor(mask)

        if self.one_hot:
            mask = (mask * 255).long().squeeze(0)
            mask = F.one_hot(mask, num_classes=2)
            mask = mask.permute(2, 0, 1).float()

        if self.aug and self.split == 'train':
            img_np = (image.permute(1,2,0).numpy() * 255).astype('uint8')
            if self.one_hot:
                msk_np = (mask[0].numpy() * 255).astype('uint8')
            else:
                msk_np = (mask.squeeze(0).numpy() * 255).astype('uint8')
            augmented = self.aug(image=img_np, mask=msk_np)
            image = torch.from_numpy(augmented['image']).permute(2,0,1).float() / 255.0
            msk_aug = torch.from_numpy(augmented['mask']).unsqueeze(0).float() / 255.0
            if self.one_hot:
                msk_aug = (msk_aug * 255).long().squeeze(0)
                msk_aug = F.one_hot(msk_aug, num_classes=2).permute(2,0,1).float()
            mask = msk_aug

        if self.add_boundary_mask or self.add_boundary_dist:
            pass

        if self.img_transform:
            image = self.img_transform(image)
        if self.msk_transform:
            mask = self.msk_transform(mask)

        image = torch.nan_to_num(image, 0.5)
        mask = torch.nan_to_num(mask, -1)

        return {"image": image, "mask": mask, "id": self.ids[idx]}
