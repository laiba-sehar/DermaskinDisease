import zipfile
import os

root = "training/dataset/raw"

zip_files = {
    "HAM10000_images_part_1.zip": "HAM10000_images_part_1",
    "HAM10000_images_part_2.zip": "HAM10000_images_part_2"
}

for z, folder_name in zip_files.items():
    zip_path = os.path.join(root, z)
    extract_to = os.path.join(root, folder_name)
    print(f"Extracting {z} into {extract_to}")

    os.makedirs(extract_to, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_to)
