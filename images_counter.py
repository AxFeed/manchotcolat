import os
from collections import Counter

def count_images(split):
    base = os.path.join("dataset_original", split)
    counter = Counter()

    for species in os.listdir(base):
        species_path = os.path.join(base, species)
        counter[species] = len(os.listdir(species_path))

    return counter

print("TRAIN :", count_images("train"))
print("VAL   :", count_images("val"))
print("TEST  :", count_images("test"))
