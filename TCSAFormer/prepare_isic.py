"""Prepare an official ISIC 2016/2017/2018 download for this repo's loader.py.

loader.py expects a flat <root>/images/<id> + <root>/masks/<id> layout where the
mask filename is identical to the image filename. The official ISIC downloads use
a different folder per split with year-specific mask suffixes (_Segmentation.png
for 2016, _segmentation.png for 2017/2018), so this script bridges the two.

Splits match the mmseg ISIC2016Dataset/ISIC2017Dataset/ISIC2018Dataset classes
used for the Spatial-Mamba and MambaVision folders, not TCSAFormer's own CSV/
GroupKFold scheme, so all three architectures train and validate on the same
images:
  - 2016: no official validation split. Splits the official training set 80/20
    with sklearn's train_test_split(test_size=0.2, random_state=42), on the
    sorted image list - the same call ISIC2016Dataset makes. Directory listing
    order isn't guaranteed identical to mmengine's own file-scanning order, so
    this reproduces the same method and seed, not a guaranteed byte-identical
    index-for-index match.
  - 2017 / 2018: official Training folder -> train, official Validation folder
    -> val, official Test(_v2) folder -> test. No randomness involved here.

Usage:
    python prepare_isic.py --year 2016 --isic-root /path/to/ISIC2016 --out data/isic2016
    python prepare_isic.py --year 2017 --isic-root /path/to/ISIC2017 --out data/isic2017
    python prepare_isic.py --year 2018 --isic-root /path/to/ISIC_2018 --out data/isic2018
"""
import argparse
import os
import shutil

from sklearn.model_selection import train_test_split

IMAGE_EXTS = ('.jpg', '.jpeg', '.png')

# (image subfolder, mask subfolder, mask suffix) - official ISIC download structure,
# matching the docstrings in the ISIC2016Dataset/ISIC2017Dataset/ISIC2018Dataset classes.
FOLDERS = {
    '2016': {
        'train_src': ('ISBI2016_ISIC_Part1_Training_Data', 'ISBI2016_ISIC_Part1_Training_GroundTruth', '_Segmentation.png'),
        'test_src': ('ISBI2016_ISIC_Part1_Test_Data', 'ISBI2016_ISIC_Part1_Test_GroundTruth', '_Segmentation.png'),
    },
    '2017': {
        'train_src': ('ISIC-2017_Training_Data', 'ISIC-2017_Training_Part1_GroundTruth', '_segmentation.png'),
        'val_src': ('ISIC-2017_Validation_Data', 'ISIC-2017_Validation_Part1_GroundTruth', '_segmentation.png'),
        'test_src': ('ISIC-2017_Test_v2_Data', 'ISIC-2017_Test_v2_Part1_GroundTruth', '_segmentation.png'),
    },
    '2018': {
        'train_src': ('ISIC2018_Task1-2_Training_Input', 'ISIC2018_Task1_Training_GroundTruth', '_segmentation.png'),
        'val_src': ('ISIC2018_Task1-2_Validation_Input', 'ISIC2018_Task1_Validation_GroundTruth', '_segmentation.png'),
        'test_src': ('ISIC2018_Task1-2_Test_Input', 'ISIC2018_Task1_Test_GroundTruth', '_segmentation.png'),
    },
}


def place(src, dst, use_copy):
    if use_copy:
        shutil.copy2(src, dst)
    else:
        if os.path.exists(dst) or os.path.islink(dst):
            os.remove(dst)
        os.symlink(os.path.abspath(src), dst)


def list_images(img_dir):
    return sorted(f for f in os.listdir(img_dir) if os.path.splitext(f)[1].lower() in IMAGE_EXTS)


def write_pool(isic_root, img_subdir, mask_subdir, mask_suffix, filenames, out_split_dir, use_copy):
    img_dir = os.path.join(isic_root, img_subdir)
    mask_dir = os.path.join(isic_root, mask_subdir)
    img_out = os.path.join(out_split_dir, 'images')
    mask_out = os.path.join(out_split_dir, 'masks')
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(mask_out, exist_ok=True)

    for fname in filenames:
        stem, _ = os.path.splitext(fname)
        mask_name = stem + mask_suffix
        mask_path = os.path.join(mask_dir, mask_name)
        if not os.path.isfile(mask_path):
            raise FileNotFoundError(f"no mask found for {fname}: expected {mask_path}")
        # mask filename must match image filename exactly - that's what loader.py assumes
        place(os.path.join(img_dir, fname), os.path.join(img_out, fname), use_copy)
        place(mask_path, os.path.join(mask_out, fname), use_copy)

    return len(filenames)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--year', choices=['2016', '2017', '2018'], required=True)
    parser.add_argument('--isic-root', required=True, help='root of the official ISIC download for this year')
    parser.add_argument('--out', required=True, help='output directory; creates <out>/{train,val,test}')
    parser.add_argument('--val-ratio', type=float, default=0.2,
                         help='2016 only - fraction of the official training set held out for validation')
    parser.add_argument('--seed', type=int, default=42, help='2016 only - split seed, matches ISIC2016Dataset')
    parser.add_argument('--copy', action='store_true',
                         help='copy files instead of symlinking (symlinks may need admin rights / developer mode on Windows)')
    args = parser.parse_args()

    spec = FOLDERS[args.year]

    if args.year == '2016':
        img_subdir, mask_subdir, mask_suffix = spec['train_src']
        all_files = list_images(os.path.join(args.isic_root, img_subdir))
        train_files, val_files = train_test_split(
            all_files, test_size=args.val_ratio, random_state=args.seed)
        n_train = write_pool(args.isic_root, img_subdir, mask_subdir, mask_suffix,
                              sorted(train_files), os.path.join(args.out, 'train'), args.copy)
        n_val = write_pool(args.isic_root, img_subdir, mask_subdir, mask_suffix,
                            sorted(val_files), os.path.join(args.out, 'val'), args.copy)
    else:
        img_subdir, mask_subdir, mask_suffix = spec['train_src']
        n_train = write_pool(args.isic_root, img_subdir, mask_subdir, mask_suffix,
                              list_images(os.path.join(args.isic_root, img_subdir)),
                              os.path.join(args.out, 'train'), args.copy)
        img_subdir, mask_subdir, mask_suffix = spec['val_src']
        n_val = write_pool(args.isic_root, img_subdir, mask_subdir, mask_suffix,
                            list_images(os.path.join(args.isic_root, img_subdir)),
                            os.path.join(args.out, 'val'), args.copy)

    img_subdir, mask_subdir, mask_suffix = spec['test_src']
    n_test = write_pool(args.isic_root, img_subdir, mask_subdir, mask_suffix,
                         list_images(os.path.join(args.isic_root, img_subdir)),
                         os.path.join(args.out, 'test'), args.copy)

    print(f"train: {n_train} pairs -> {os.path.join(args.out, 'train')}")
    print(f"val:   {n_val} pairs -> {os.path.join(args.out, 'val')}")
    print(f"test:  {n_test} pairs -> {os.path.join(args.out, 'test')}")


if __name__ == '__main__':
    main()
