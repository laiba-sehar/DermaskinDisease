import os
import shutil
import random

SRC = "training/dataset/structured"
TRAIN = "training/dataset/train"
VAL = "training/dataset/val"

os.makedirs(TRAIN, exist_ok=True)
os.makedirs(VAL, exist_ok=True)

VAL_SPLIT = 0.20  # 20% for validation

for cls in os.listdir(SRC):
    cls_folder = os.path.join(SRC, cls)

    if not os.path.isdir(cls_folder):
        continue

    images = os.listdir(cls_folder)
    random.shuffle(images)

    split_idx = int(len(images) * VAL_SPLIT)
    val_imgs = images[:split_idx]
    train_imgs = images[split_idx:]

    train_cls = os.path.join(TRAIN, cls)
    val_cls = os.path.join(VAL, cls)

    os.makedirs(train_cls, exist_ok=True)
    os.makedirs(val_cls, exist_ok=True)

    for img in train_imgs:
        shutil.copy(os.path.join(cls_folder, img), os.path.join(train_cls, img))

    for img in val_imgs:
        shutil.copy(os.path.join(cls_folder, img), os.path.join(val_cls, img))

print("Dataset split complete!")
