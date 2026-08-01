from datasets.isic2016 import ISIC2016SplitDataset
from torch.utils.data import DataLoader
from modules.transforms import DiffusionTransform, DataAugmentationTransform
from pathlib import Path
import albumentations as A

def get_isic2016(config, logger=None, verbose=False):
    """
    Returns dataloaders for ISIC 2016 (official train/test split; train is
    further split 80/20 into train/val with a fixed seed).
    """
    if logger:
        print = logger.info
    else:
        print = print

    INPUT_SIZE = config["dataset"]["input_size"]
    DT = DiffusionTransform((INPUT_SIZE, INPUT_SIZE))
    AUGT = DataAugmentationTransform((INPUT_SIZE, INPUT_SIZE))

    # Build augmentation pipeline (only used for training)
    data_dir = config["dataset"]["data_dir"]
    img_dir = Path(data_dir) / "ISBI2016_ISIC_Part1_Training_Data"
    img_path_list = list(img_dir.glob("*.jpg"))

    pixel_level_transform = AUGT.get_pixel_level_transform(config["augmentation"], img_path_list=img_path_list)
    spacial_level_transform = AUGT.get_spacial_level_transform(config["augmentation"])
    tr_aug_transform = A.Compose([
        A.Compose(pixel_level_transform, p=config["augmentation"]["levels"]["pixel"]["p"]),
        A.Compose(spacial_level_transform, p=config["augmentation"]["levels"]["spacial"]["p"])
    ], p=config["augmentation"]["p"])

    # Common keyword arguments
    dataset_kwargs = {
        "data_dir": config["dataset"]["data_dir"],
        "one_hot": False,
        "image_size": config["dataset"]["input_size"],
        "img_transform": DT.get_forward_transform_img(),
        "msk_transform": DT.get_forward_transform_msk(),
        "add_boundary_mask": config["dataset"].get("add_boundary_mask", False),
        "add_boundary_dist": config["dataset"].get("add_boundary_dist", False),
        "logger": logger,
    }

    class_name = config["dataset"]["class_name"]
    if class_name != "ISIC2016SplitDataset":
        raise ValueError(f"Expected class_name='ISIC2016SplitDataset', got {class_name}")

    datasets = {}
    for mode in ["tr", "vl", "te"]:
        split_map = {"tr": "train", "vl": "val", "te": "test"}
        datasets[mode] = ISIC2016SplitDataset(
            split=split_map[mode],
            aug=tr_aug_transform if mode == "tr" else None,
            **dataset_kwargs
        )

    if verbose:
        print("ISIC 2016:")
        print(f"├──> Length of training_dataset:\t   {len(datasets['tr'])}")
        print(f"├──> Length of validation_dataset:\t   {len(datasets['vl'])}")
        print(f"└──> Length of test_dataset:\t   {len(datasets['te'])}")

    # Create dataloaders
    tr_dataloader = DataLoader(datasets['tr'], **config["data_loader"]["train"])
    vl_dataloader = DataLoader(datasets['vl'], **config["data_loader"]["validation"])
    te_dataloader = DataLoader(datasets['te'], **config["data_loader"]["test"])

    return {
        "tr": {"dataset": datasets['tr'], "loader": tr_dataloader},
        "vl": {"dataset": datasets['vl'], "loader": vl_dataloader},
        "te": {"dataset": datasets['te'], "loader": te_dataloader},
    }
