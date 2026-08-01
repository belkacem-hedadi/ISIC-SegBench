import torch
from PIL import Image
from pathlib import Path
from torch.utils.data import Dataset
from torchvision import transforms
import torch.nn.functional as F

# ========== ISIC 2017 Split Dataset ==========
class ISIC2017SplitDataset(Dataset):
    """
    Reads ISIC 2017 data from official challenge folders.
    The dataset already contains train, validation, and test splits.
    Folder structure expected:
        data_root/
            ISIC-2017_Training_Data/                (train images)
            ISIC-2017_Training_Part1_GroundTruth/   (train masks)
            ISIC-2017_Validation_Data/              (val images)
            ISIC-2017_Validation_Part1_GroundTruth/ (val masks)
            ISIC-2017_Test_v2_Data/                 (test images)
            ISIC-2017_Test_v2_Part1_GroundTruth/    (test masks)
    """
    def __init__(self,
                 split,                 # 'train', 'val', or 'test'
                 data_dir,               # root path to ISIC2017 folder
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

        # Folder names for each split (official ISIC 2017)
        split_folders = {
            'train': ('ISIC-2017_Training_Data', 'ISIC-2017_Training_Part1_GroundTruth'),
            'val':   ('ISIC-2017_Validation_Data', 'ISIC-2017_Validation_Part1_GroundTruth'),
            'test':  ('ISIC-2017_Test_v2_Data', 'ISIC-2017_Test_v2_Part1_GroundTruth')
        }
        input_folder, mask_folder = split_folders[split]
        self.img_dir = self.data_root / input_folder
        self.mask_dir = self.data_root / mask_folder

        # Get all image files (assuming .jpg)
        self.image_paths = sorted(self.img_dir.glob("*.jpg"))
        self.ids = [p.stem for p in self.image_paths]   # e.g. "ISIC_0000000"

        self.print(f"Split '{split}': {len(self.image_paths)} images found.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        mask_path = self.mask_dir / f"{self.ids[idx]}_segmentation.png"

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
            # Placeholder; implement if needed (same as ISIC 2018)
            pass

        if self.img_transform:
            image = self.img_transform(image)
        if self.msk_transform:
            mask = self.msk_transform(mask)

        image = torch.nan_to_num(image, 0.5)
        mask = torch.nan_to_num(mask, -1)

        return {"image": image, "mask": mask, "id": self.ids[idx]}
