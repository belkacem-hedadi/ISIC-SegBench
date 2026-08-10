# Copyright (c) OpenMMLab. All rights reserved.
from mmseg.datasets import BaseSegDataset
from mmseg.registry import DATASETS


@DATASETS.register_module()
class ISIC2017Dataset(BaseSegDataset):
    """ISIC2017 Dataset for skin lesion segmentation.

    Official structure:
    ISIC2017/
    ├── ISIC-2017_Training_Data/
    │   └── ISIC_0000000.jpg
    ├── ISIC-2017_Training_Part1_GroundTruth/
    │   └── ISIC_0000000_segmentation.png
    ├── ISIC-2017_Validation_Data/
    │   └── ISIC_0000000.jpg
    ├── ISIC-2017_Validation_Part1_GroundTruth/
    │   └── ISIC_0000000_segmentation.png
    ├── ISIC-2017_Test_v2_Data/
    │   └── ISIC_0000000.jpg
    └── ISIC-2017_Test_v2_Part1_GroundTruth/
        └── ISIC_0000000_segmentation.png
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