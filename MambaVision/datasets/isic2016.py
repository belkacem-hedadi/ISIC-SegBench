# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np
from sklearn.model_selection import train_test_split
from mmseg.datasets import BaseSegDataset
from mmseg.registry import DATASETS


@DATASETS.register_module()
class ISIC2016Dataset(BaseSegDataset):
    """ISIC2016 Dataset for skin lesion segmentation.

    Official structure:
    ISIC2016/
        ISBI2016_ISIC_Part1_Training_Data/
            ISIC_0000000.jpg
        ISBI2016_ISIC_Part1_Training_GroundTruth/
            ISIC_0000000_Segmentation.png
        ISBI2016_ISIC_Part1_Test_Data/
            ISIC_0000000.jpg
        ISBI2016_ISIC_Part1_Test_GroundTruth/
            ISIC_0000000_Segmentation.png

    For validation, we split the training set with fixed seed (80% train, 20% val).
    """
    METAINFO = dict(classes=('background', 'lesion'))

    def __init__(self,
                 img_suffix: str = '.jpg',
                 seg_map_suffix: str = '_Segmentation.png',
                 split: str = 'train',  # 'train', 'val', 'test'
                 val_ratio: float = 0.2,
                 seed: int = 42,
                 **kwargs) -> None:
        self.split = split
        self.val_ratio = val_ratio
        self.seed = seed
        super().__init__(
            img_suffix=img_suffix,
            seg_map_suffix=seg_map_suffix,
            **kwargs)

    def _load_data_list(self):
        """Load data list and apply split for train/val."""
        data_list = super()._load_data_list()
        if self.split == 'test':
            return data_list
        else:
            total = len(data_list)
            indices = np.arange(total)
            train_idx, val_idx = train_test_split(
                indices, test_size=self.val_ratio, random_state=self.seed)
            if self.split == 'train':
                return [data_list[i] for i in train_idx]
            elif self.split == 'val':
                return [data_list[i] for i in val_idx]
            else:
                raise ValueError(f"Invalid split: {self.split}")