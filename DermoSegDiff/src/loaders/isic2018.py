from datasets.isic2018 import ISIC2018DatasetFast, ISIC2018SplitDataset
from torch.utils.data import DataLoader
from modules.transforms import DiffusionTransform, DataAugmentationTransform
import albumentations as A
import glob


def get_isic2018(config, logger=None, verbose=False):
    """
    Returns dataloaders for ISIC 2018.
    Supports ISIC2018DatasetFast, ISIC2018SplitDataset (and optionally ISIC2018Dataset).
    """
    if logger:
        print = logger.info
    else:
        print = print

    INPUT_SIZE = config["dataset"]["input_size"]
    DT = DiffusionTransform((INPUT_SIZE, INPUT_SIZE))
    AUGT = DataAugmentationTransform((INPUT_SIZE, INPUT_SIZE))

    # Build augmentation pipeline (only used for training)
    img_dir = "ISIC2018_Task1-2_Training_Input"
    img_path_list = glob.glob(f"{config['dataset']['data_dir']}/{img_dir}/ISIC*.jpg")

    pixel_level_transform = AUGT.get_pixel_level_transform(config["augmentation"], img_path_list=img_path_list)
    spacial_level_transform = AUGT.get_spacial_level_transform(config["augmentation"])
    tr_aug_transform = A.Compose([
        A.Compose(pixel_level_transform, p=config["augmentation"]["levels"]["pixel"]["p"]),
        A.Compose(spacial_level_transform, p=config["augmentation"]["levels"]["spacial"]["p"])
    ], p=config["augmentation"]["p"])

    # Common keyword arguments for all datasets
    dataset_kwargs = {
        "data_dir": config["dataset"]["data_dir"],
        "one_hot": False,
        "image_size": config["dataset"]["input_size"],
        "img_transform": DT.get_forward_transform_img(),
        "msk_transform": DT.get_forward_transform_msk(),
        "add_boundary_mask": config["dataset"].get("add_boundary_mask", False),
        "add_boundary_dist": config["dataset"].get("add_boundary_dist", False),
        "logger": logger,
        "data_scale": config["dataset"].get("data_scale", "full")
    }

    class_name = config["dataset"]["class_name"]
    datasets = {}

    # Handle different dataset classes
    if class_name == "ISIC2018SplitDataset":
        for mode in ["tr", "vl", "te"]:
            split_map = {"tr": "train", "vl": "val", "te": "test"}
            datasets[mode] = ISIC2018SplitDataset(
                split=split_map[mode],
                aug=tr_aug_transform if mode == "tr" else None,
                **dataset_kwargs
            )
    elif class_name == "ISIC2018DatasetFast":
        for mode in ["tr", "vl", "te"]:
            datasets[mode] = ISIC2018DatasetFast(
                mode=mode,
                aug=tr_aug_transform if mode == "tr" else None,
                **dataset_kwargs
            )
    # Uncomment if you have ISIC2018Dataset (using Subset)
    # elif class_name == "ISIC2018Dataset":
    #     full_dataset = ISIC2018Dataset(**dataset_kwargs)
    #     tr_dataset = Subset(full_dataset, range(0, 1815))
    #     vl_dataset = Subset(full_dataset, range(1815, 1815+259))
    #     te_dataset = Subset(full_dataset, range(1815+259, 1815+259+520))
    #     datasets = {"tr": tr_dataset, "vl": vl_dataset, "te": te_dataset}
    else:
        raise ValueError(f"Unsupported dataset class: {class_name}. "
                         f"Expected one of ['ISIC2018SplitDataset', 'ISIC2018DatasetFast']")

    if verbose:
        print("ISIC 2018:")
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