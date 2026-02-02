import os
import shutil
import random

SOURCE_DIR = "dataset_original/train"  # dossier contenant toutes les espèces originales
TARGET_DIR = "dataset"           # dossier où train/val/test seront créés

TRAIN_RATIO = 0.7
VAL_RATIO = 0.15

random.seed(42)

for species in os.listdir(SOURCE_DIR):
    species_path = os.path.join(SOURCE_DIR, species)
    if not os.path.isdir(species_path):
        continue

    images = [f for f in os.listdir(species_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if not images:
        print(f"Aucune image trouvée pour {species}")
        continue

    random.shuffle(images)

    n = len(images)
    train_end = int(n * TRAIN_RATIO)
    val_end = int(n * (TRAIN_RATIO + VAL_RATIO))

    splits = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split, files in splits.items():
        split_dir = os.path.join(TARGET_DIR, split, species)
        os.makedirs(split_dir, exist_ok=True)
        for file in files:
            shutil.copy(os.path.join(species_path, file), os.path.join(split_dir, file))

print("Split terminé")
