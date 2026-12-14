import albumentations as A
from albumentations import Compose, RandomRotate90, Resize
from torch.utils.data import DataLoader

from dataloader.dataset import (
    MedicalDataSets, MedicalDataSetsVal, PH2Dataset,
    ISIC2016Dataset, ISIC2017Dataset, ISIC2018Dataset
)


def getDataloader(args):
    img_size = args.img_size

    train_transform = Compose([
        RandomRotate90(),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        Resize(img_size, img_size),
        A.Normalize(),
    ])

    val_transform = Compose([
        Resize(img_size, img_size),
        A.Normalize(),
    ])

    if args.dataset_name in ["bus", "busi", "isic18", "tuscui"]:
        db_train = MedicalDataSets(base_dir=args.base_dir, mode="train", transform=train_transform,
                                   train_file_dir=args.train_file_dir, val_file_dir=args.val_file_dir)
        db_val = MedicalDataSets(base_dir=args.base_dir, mode="val", transform=val_transform,
                                 train_file_dir=args.train_file_dir, val_file_dir=args.val_file_dir)
    elif args.dataset_name == "isic2016":
        db_train = ISIC2016Dataset(base_dir=args.base_dir, mode="train", transform=train_transform)
        db_val = ISIC2016Dataset(base_dir=args.base_dir, mode="val", transform=val_transform)
    elif args.dataset_name == "isic2017":
        db_train = ISIC2017Dataset(base_dir=args.base_dir, mode="train", transform=train_transform)
        db_val = ISIC2017Dataset(base_dir=args.base_dir, mode="val", transform=val_transform)
    elif args.dataset_name == "isic2018":
        db_train = ISIC2018Dataset(base_dir=args.base_dir, mode="train", transform=train_transform)
        db_val = ISIC2018Dataset(base_dir=args.base_dir, mode="val", transform=val_transform)
    else:
        print(" data error  \n\n\n")
        exit()
        return 0

    print(f"train num:{len(db_train)}, val num:{len(db_val)}")
    import random

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    trainloader = DataLoader(db_train, batch_size=args.batch_size, shuffle=True,
                             num_workers=4, pin_memory=False, worker_init_fn=worker_init_fn)
    valloader = DataLoader(db_val, batch_size=1, shuffle=False, num_workers=1)
    return trainloader, valloader


def getZeroShotDataloader(args):
    img_size = args.img_size
    val_transform = Compose([
        Resize(img_size, img_size),
        A.Normalize(),
    ])

    if args.zero_shot_dataset_name in ["busi", "isic18", "tuscui", "bus", "Benign", "malignant", "stare"]:
        db_val = MedicalDataSetsVal(base_dir=args.zero_shot_base_dir, transform=val_transform,
                                    val_file_dir=args.val_file_dir)
    elif 'PH2' in args.zero_shot_base_dir:
        db_val = PH2Dataset(args.zero_shot_base_dir, mode='test', transform=val_transform)
    else:
        print(f"zero shot data error {args.zero_shot_base_dir} \n\n\n")
        exit()
        return 0

    valloader = DataLoader(db_val, batch_size=1, shuffle=False, num_workers=1)
    return valloader


def getTestDataloader(args):
    img_size = args.img_size
    val_transform = Compose([
        Resize(img_size, img_size),
        A.Normalize(),
    ])
    if args.dataset_name == "isic2016":
        db_test = ISIC2016Dataset(base_dir=args.base_dir, mode="test", transform=val_transform)
    elif args.dataset_name == "isic2017":
        db_test = ISIC2017Dataset(base_dir=args.base_dir, mode="test", transform=val_transform)
    elif args.dataset_name == "isic2018":
        db_test = ISIC2018Dataset(base_dir=args.base_dir, mode="test", transform=val_transform)
    else:
        return None
    testloader = DataLoader(db_test, batch_size=1, shuffle=False, num_workers=1)
    return testloader
