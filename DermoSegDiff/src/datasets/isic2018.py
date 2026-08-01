import os
import glob
import numpy as np
import torch
from PIL import Image
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import Dataset
from torchvision import transforms, utils
from torchvision.io import read_image
from torchvision.io.image import ImageReadMode
import torch.nn.functional as F
from utils.helper_funcs import (
    calc_edge,
    calc_distance_map,
    normalize
)


np_normalize = lambda x: (x-x.min())/(x.max()-x.min())


class ISIC2018DatasetFast(Dataset):
    def __init__(self,
                 mode,
                 data_dir=None,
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
        self.print=logger.info if logger else print
        
        # pre-set variables
        self.data_dir = data_dir if data_dir else "/path/to/datasets/ISIC2018"

        # input parameters
        self.one_hot = one_hot
        self.image_size = image_size
        self.aug = aug
        self.aug_empty = aug_empty
        self.transform = transform
        self.img_transform = img_transform
        self.msk_transform = msk_transform
        self.mode = mode

        self.add_boundary_mask = add_boundary_mask
        self.add_boundary_dist = add_boundary_dist


        data_preparer = PrepareISIC2018(
            data_dir=self.data_dir, image_size=self.image_size, logger=logger
        )
        data = data_preparer.get_data()
        X, Y = data["x"], data["y"]

        X = torch.tensor(X)
        Y = torch.tensor(Y)

        if kwargs.get('data_scale', 'full') == 'full':
            tr_length, vl_length = 1815, 259
            
        elif kwargs.get('data_scale') == 'medium':
            tr_length, vl_length = 1815//2, 259
        elif kwargs.get('data_scale') == 'lite':
            tr_length, vl_length = 1815//5, 259
        elif kwargs.get('data_scale') == 'ultra-lite':
            tr_length, vl_length = 1815//10, 259
        else:
            raise ValueError(f"the value of <data_scale> param ({kwargs.get('data_scale')}) is dataset is invalid. valid in (full, medium, lite, ultra-lite)")
          
        if mode == "tr":
            self.imgs = X[:tr_length]
            self.msks = Y[:tr_length]
        elif mode == "vl":
            self.imgs = X[1815:1815 + vl_length]
            self.msks = Y[1815:1815 + vl_length]
        elif mode == "te":
            self.imgs = X[1815 + vl_length :]
            self.msks = Y[1815 + vl_length :]
        else:
            raise ValueError()  

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        data_id = idx
        img = self.imgs[idx]
        msk = self.msks[idx]

        if self.one_hot:
            msk = (msk - msk.min()) / (msk.max() - msk.min())
            msk = F.one_hot(torch.squeeze(msk).to(torch.int64))
            msk = torch.moveaxis(msk, -1, 0).to(torch.float)

        if self.aug:
            if self.mode == "tr":
                img_ = np.uint8(torch.moveaxis(img*255, 0, -1).detach().numpy())
                msk_ = np.uint8(torch.moveaxis(msk*255, 0, -1).detach().numpy())
                augmented = self.aug(image=img_, mask=msk_)
                img = torch.moveaxis(torch.tensor(augmented['image'], dtype=torch.float32), -1, 0)
                msk = torch.moveaxis(torch.tensor(augmented['mask'], dtype=torch.float32), -1, 0)
            elif self.aug_empty: # "tr", "vl", "te"
                img_ = np.uint8(torch.moveaxis(img*255, 0, -1).detach().numpy())
                msk_ = np.uint8(torch.moveaxis(msk*255, 0, -1).detach().numpy())
                augmented = self.aug_empty(image=img_, mask=msk_)
                img = torch.moveaxis(torch.tensor(augmented['image'], dtype=torch.float32), -1, 0)
                msk = torch.moveaxis(torch.tensor(augmented['mask'], dtype=torch.float32), -1, 0)
            img = img.nan_to_num(127)
            img = normalize(img)
            msk = msk.nan_to_num(0)
            msk = normalize(msk)
        
        if self.add_boundary_mask or self.add_boundary_dist:
            msk_ = np.uint8(torch.moveaxis(msk*255, 0, -1).detach().numpy())
                
        if self.add_boundary_mask:
            boundary_mask = calc_edge(msk_, mode='canny')
            # boundary_mask = np_normalize(boundary_mask)
            msk = torch.concatenate([msk, torch.tensor(boundary_mask).unsqueeze(0)], dim=0)

        if self.add_boundary_dist:
            boundary_mask = boundary_mask if self.add_boundary_mask else calc_edge(msk_, mode='canny')
            distance_map = calc_distance_map(boundary_mask, mode='l2')
            distance_map = distance_map/(self.image_size*1.4142)
            distance_map = np.clip(distance_map, a_min=0, a_max=0.2)
            distance_map = (1-np_normalize(distance_map))*255 
            msk = torch.concatenate([msk, torch.tensor(distance_map).unsqueeze(0)], dim=0)
        
        if self.img_transform:
            img = self.img_transform(img)
        if self.msk_transform:
            msk = self.msk_transform(msk)

        img = img.nan_to_num(0.5)
        msk = msk.nan_to_num(-1)
        
        sample = {"image": img, "mask": msk, "id": data_id}
        return sample


class PrepareISIC2018:
    def __init__(self, data_dir, image_size, logger=None):
        self.print = logger.info if logger else print
        
        self.data_dir = data_dir
        self.image_size = image_size
        # preparing input info.
        self.data_prefix = "ISIC_"
        self.target_postfix = "_segmentation"
        self.target_fex = "png"
        self.input_fex = "jpg"
        self.npy_dir = os.path.join(self.data_dir, "np")

    def __get_data_path(self):
        x_path = f"{self.npy_dir}/X_tr_{self.image_size}x{self.image_size}.npy"
        y_path = f"{self.npy_dir}/Y_tr_{self.image_size}x{self.image_size}.npy"
        return {"x": x_path, "y": y_path}

    def __get_img_by_id(self, id):
        img_dir = os.path.join(
            self.imgs_dir, f"{self.data_prefix}{id}.{self.input_fex}"
        )
        img = read_image(img_dir, ImageReadMode.RGB)
        return img

    def __get_msk_by_id(self, id):
        msk_dir = os.path.join(
            self.msks_dir,
            f"{self.data_prefix}{id}{self.target_postfix}.{self.target_fex}",
        )
        msk = read_image(msk_dir, ImageReadMode.GRAY)
        return msk

    def __get_transforms(self):
        # transform for image
        img_transform = transforms.Compose(
            [
                transforms.Resize(
                    size=[self.image_size, self.image_size],
                    interpolation=transforms.functional.InterpolationMode.BILINEAR,
                ),
            ]
        )
        # transform for mask
        msk_transform = transforms.Compose(
            [
                transforms.Resize(
                    size=[self.image_size, self.image_size],
                    interpolation=transforms.functional.InterpolationMode.NEAREST,
                ),
            ]
        )
        return {"img": img_transform, "msk": msk_transform}

    def is_data_existed(self):
        for k, v in self.__get_data_path().items():
            if not os.path.isfile(v):
                return False
        return True

    def prepare_data(self):
        data_path = self.__get_data_path()

        # Parameters
        self.transforms = self.__get_transforms()

        self.imgs_dir = os.path.join(self.data_dir, "ISIC2018_Task1-2_Training_Input")
        self.msks_dir = os.path.join(
            self.data_dir, "ISIC2018_Task1_Training_GroundTruth"
        )

        self.img_dirs = glob.glob(f"{self.imgs_dir}/*.{self.input_fex}")
        self.data_ids = [
            d.split(self.data_prefix)[1].split(f".{self.input_fex}")[0]
            for d in self.img_dirs
        ]

        # gathering images
        imgs = []
        msks = []
        for data_id in tqdm(self.data_ids):
            img = self.__get_img_by_id(data_id)
            msk = self.__get_msk_by_id(data_id)

            img = self.transforms["img"](img)
            img = (img - img.min()) / (img.max() - img.min())

            msk = self.transforms["msk"](msk)
            msk = (msk - msk.min()) / (msk.max() - msk.min())

            imgs.append(img.numpy())
            msks.append(msk.numpy())

        X = np.array(imgs)
        Y = np.array(msks)

        # check dir
        Path(self.npy_dir).mkdir(exist_ok=True)

        self.print("Saving data...")
        np.save(data_path["x"].split(".npy")[0], X)
        np.save(data_path["y"].split(".npy")[0], Y)
        self.print(f"Saved at:\n  X: {data_path['x']}\n  Y: {data_path['y']}")
        return

    def get_data(self):
        data_path = self.__get_data_path()

        self.print("Checking for pre-saved files...")
        if not self.is_data_existed():
            self.print("There are no pre-saved files.")
            self.print("Preparing data...")
            self.prepare_data()
        else:
            self.print(f"Found pre-saved files at {self.npy_dir}")

        self.print("Loading...")
        X = np.load(data_path["x"])
        Y = np.load(data_path["y"])
        self.print("Loaded X and Y npy format")

        return {"x": X, "y": Y}

# ========== NEW class for split folders ==========
class ISIC2018SplitDataset(Dataset):
    """
    Reads ISIC 2018 data from separate folders for train/val/test.
    Folder structure expected:
        data_root/
            ISIC2018_Task1-2_Training_Input/       (train images)
            ISIC2018_Task1_Training_GroundTruth/   (train masks)
            ISIC2018_Task1-2_Validation_Input/     (val images)
            ISIC2018_Task1_Validation_GroundTruth/ (val masks)
            ISIC2018_Task1-2_Test_Input/           (test images)
            ISIC2018_Task1_Test_GroundTruth/       (test masks)
    """
    def __init__(self,
                 split,                 # 'train', 'val', or 'test'
                 data_dir,               # root path to ISIC_2018 folder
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

        # Folder names for each split
        split_folders = {
            'train': ('ISIC2018_Task1-2_Training_Input', 'ISIC2018_Task1_Training_GroundTruth'),
            'val':   ('ISIC2018_Task1-2_Validation_Input', 'ISIC2018_Task1_Validation_GroundTruth'),
            'test':  ('ISIC2018_Task1-2_Test_Input', 'ISIC2018_Task1_Test_GroundTruth')
        }
        input_folder, mask_folder = split_folders[split]
        self.img_dir = self.data_root / input_folder
        self.mask_dir = self.data_root / mask_folder

        # Get all image files (assuming .jpg)
        self.image_paths = sorted(self.img_dir.glob("*.jpg"))
        self.ids = [p.stem for p in self.image_paths]   # e.g. "ISIC_0012345"

        self.print(f"Split '{split}': {len(self.image_paths)} images found.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        mask_path = self.mask_dir / f"{self.ids[idx]}_segmentation.png"

        # Load image and mask
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")   # grayscale

        # Resize
        resize_img = transforms.Resize((self.image_size, self.image_size),
                                       interpolation=transforms.InterpolationMode.BILINEAR)
        resize_mask = transforms.Resize((self.image_size, self.image_size),
                                        interpolation=transforms.InterpolationMode.NEAREST)
        image = resize_img(image)
        mask = resize_mask(mask)

        # Convert to tensor and normalise to [0,1]
        to_tensor = transforms.ToTensor()
        image = to_tensor(image)          # [3, H, W] in [0,1]
        mask = to_tensor(mask)            # [1, H, W] in [0,1]

        # Optional one‑hot encoding
        if self.one_hot:
            mask = (mask * 255).long().squeeze(0)   # shape [H, W] with values 0/1
            mask = F.one_hot(mask, num_classes=2)   # [H, W, 2]
            mask = mask.permute(2, 0, 1).float()     # [2, H, W]

        # Optional augmentations (if using albumentations)
        if self.aug and self.split == 'train':
            # Convert tensors to numpy for albumentations
            img_np = (image.permute(1,2,0).numpy() * 255).astype('uint8')
            if self.one_hot:
                msk_np = (mask[0].numpy() * 255).astype('uint8')  # take first channel
            else:
                msk_np = (mask.squeeze(0).numpy() * 255).astype('uint8')
            augmented = self.aug(image=img_np, mask=msk_np)
            image = torch.from_numpy(augmented['image']).permute(2,0,1).float() / 255.0
            msk_aug = torch.from_numpy(augmented['mask']).unsqueeze(0).float() / 255.0
            if self.one_hot:
                msk_aug = (msk_aug * 255).long().squeeze(0)
                msk_aug = F.one_hot(msk_aug, num_classes=2).permute(2,0,1).float()
            mask = msk_aug

        # Optional boundary mask / distance map
        if self.add_boundary_mask or self.add_boundary_dist:
            # Implement as in your original classes if needed
            pass

        # Apply any extra transforms
        if self.img_transform:
            image = self.img_transform(image)
        if self.msk_transform:
            mask = self.msk_transform(mask)

        # Replace NaNs if any
        image = torch.nan_to_num(image, 0.5)
        mask = torch.nan_to_num(mask, -1)

        return {"image": image, "mask": mask, "id": self.ids[idx]}
