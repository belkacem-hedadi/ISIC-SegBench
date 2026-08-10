# Copyright (c) OpenMMLab. All rights reserved.
from mmseg.datasets import BaseSegDataset
from mmseg.registry import DATASETS


@DATASETS.register_module()
class ISIC2018Dataset(BaseSegDataset):
    """ISIC2018 Dataset for skin lesion segmentation.

    The dataset structure should be:
    ISIC_2018/
    ├── ISIC2018_Task1-2_Training_Input/
    │   ├── ISIC_0000000.jpg
    │   └── ...
    ├── ISIC2018_Task1_Training_GroundTruth/
    │   ├── ISIC_0000000_segmentation.png
    │   └── ...
    """
    METAINFO = dict(classes=('background', 'lesion'))

    def __init__(self,
                 img_suffix: str = '.jpg',
                 seg_map_suffix: str = '_segmentation.png',
                 reduce_zero_label: bool = False,
                 **kwargs) -> None:
        super().__init__(
            img_suffix=img_suffix,
            seg_map_suffix=seg_map_suffix,
            reduce_zero_label=reduce_zero_label,
            **kwargs)