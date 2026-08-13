import pandas as pd
import numpy as np
import os
import argparse


def pre_csv(data_path, frac, out_csv):
    np.random.seed(42)
    image_ids = os.listdir(data_path)
    data_size = len(image_ids)
    train_size = int(round(len(image_ids) * frac, 0))
    train_set = np.random.choice(image_ids, train_size, replace=False)
    ds_split = []
    for img_id in image_ids:
        if img_id in train_set:
            ds_split.append('train')
        else:
            ds_split.append('test')

    ds_dict = {'image_id': image_ids,
               'category': ds_split
               }
    df = pd.DataFrame(ds_dict)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)
    print('Number of train sample: {}'.format(len(train_set)))
    print('Number of test sample: {}'.format(data_size - train_size))
    print('Wrote split to: {}'.format(out_csv))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True, help='the path of images (e.g. .../isic2016/train/images)')
    parser.add_argument('--size', type=float, default=0.9, help='the size of your train set')
    parser.add_argument('--out', type=str, default=None,
                         help='output CSV path; defaults to src/<dataset folder name>/test_train_data.csv')
    args = parser.parse_args()

    out_csv = args.out
    if out_csv is None:
        name = os.path.basename(os.path.normpath(os.path.dirname(args.dataset)))
        out_csv = os.path.join('src', name, 'test_train_data.csv')

    pre_csv(args.dataset, args.size, out_csv)
