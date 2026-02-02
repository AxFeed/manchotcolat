import os
from PIL import Image

DATASET_DIR = "dataset_original/train"

def clean_images(root_dir):
    removed = 0
    for species in os.listdir(root_dir):
        species_path = os.path.join(root_dir, species)

        if not os.path.isdir(species_path):
            continue

        for file in os.listdir(species_path):
            file_path = os.path.join(species_path, file)
            try:
                with Image.open(file_path) as img:
                    img.verify()  # vérifie si image valide
            except Exception:
                os.remove(file_path)
                removed += 1

    print(f"Images supprimées : {removed}")

clean_images(DATASET_DIR)
