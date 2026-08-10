import os
import numpy as np
from sklearn.model_selection import train_test_split

data_path = '/mnt/c/Users/Utilisateur/Desktop/ISIC2016/ISBI2016_ISIC_Part1_Training_Data'
all_images = [f.split('.')[0] for f in os.listdir(data_path) if f.endswith('.jpg')]

train_files, val_files = train_test_split(all_images, test_size=0.2, random_state=42)

with open('/mnt/c/Users/Utilisateur/Desktop/ISIC2016/train.txt', 'w') as f:
    f.write('\n'.join(train_files))

with open('/mnt/c/Users/Utilisateur/Desktop/ISIC2016/val.txt', 'w') as f:
    f.write('\n'.join(val_files))
