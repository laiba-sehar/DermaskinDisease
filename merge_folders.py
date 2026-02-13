import os
import shutil

src1 = "training/dataset/raw/HAM10000_images_part_1"
src2 = "training/dataset/raw/HAM10000_images_part_2"
dst  = "training/dataset/raw/all_images"

os.makedirs(dst, exist_ok=True)

for folder in [src1, src2]:
    for img in os.listdir(folder):
        shutil.move(os.path.join(folder, img), dst)
