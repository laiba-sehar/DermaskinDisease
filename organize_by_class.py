import os
import shutil
import pandas as pd

csv_file = "training/dataset/raw/HAM10000_metadata.csv"
df = pd.read_csv(csv_file)

src = "training/dataset/raw/all_images"
dst = "training/dataset/structured"
os.makedirs(dst, exist_ok=True)

class_map = {
    "akiec": "actinic_keratosis",
    "bcc": "basal_cell_carcinoma",
    "bkl": "benign_keratosis",
    "df": "dermatofibroma",
    "mel": "melanoma",
    "nv": "melanocytic_nevus",
    "vasc": "vascular_lesion",
}

for _, row in df.iterrows():
    image_file = row["image_id"] + ".jpg"
    label = row["dx"]

    if label not in class_map:
        continue

    class_name = class_map[label]
    class_folder = os.path.join(dst, class_name)
    os.makedirs(class_folder, exist_ok=True)

    src_path = os.path.join(src, image_file)
    dst_path = os.path.join(class_folder, image_file)

    if os.path.exists(src_path):
        shutil.copy(src_path, dst_path)
