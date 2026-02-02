import os
import time
import requests
from tqdm import tqdm
from PIL import Image
from io import BytesIO

# =========================
# CONFIG
# =========================

OUTPUT_DIR = "dataset_original/train"
IMAGES_PER_SPECIES = 400   # mets 300, 500 ou 1000 selon ta patience
SLEEP_BETWEEN_REQUESTS = 1  # évite le rate-limit

# =========================
# ESPÈCES (nom dossier + nom scientifique)
# =========================

PENGUINS = {
    "Emperor_Penguin": "Aptenodytes forsteri",
    "Chinstrap_Penguin": "Pygoscelis antarcticus",
    "Little_Penguin": "Eudyptula minor",
    "Galapagos_Penguin": "Spheniscus mendiculus",
    "Humboldt_Penguin": "Spheniscus humboldti",
    "Magellanic_Penguin": "Spheniscus magellanicus",
    "Yellow-eyed_Penguin": "Megadyptes antipodes",
    "Macaroni_Penguin": "Eudyptes chrysolophus",
    "Royal_Penguin": "Eudyptes schlegeli",
    "Northern_Rockhopper_Penguin": "Eudyptes moseleyi",
    "Southern_Rockhopper_Penguin": "Eudyptes chrysocome",
    "Fiordland_Penguin": "Eudyptes pachyrhynchus",
    "Snares_Penguin": "Eudyptes robustus",
    "Erect-crested_Penguin": "Eudyptes sclateri"
}

# =========================
# FONCTIONS
# =========================

def get_observations(scientific_name, page=1, per_page=30):
    url = "https://api.inaturalist.org/v1/observations"
    params = {
        "taxon_name": scientific_name,
        "quality_grade": "research",
        "photos": "true",
        "page": page,
        "per_page": per_page,
        "order": "desc",
        "order_by": "created_at"
    }
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r.json()["results"]

def download_image(url, save_path):
    r = requests.get(url, timeout=30)
    img = Image.open(BytesIO(r.content)).convert("RGB")
    img.save(save_path, "JPEG", quality=95)

# =========================
# MAIN
# =========================

for species, scientific_name in PENGUINS.items():
    print(f"\n🐧 Téléchargement : {species} ({scientific_name})")

    species_dir = os.path.join(OUTPUT_DIR, species)
    os.makedirs(species_dir, exist_ok=True)

    downloaded = 0
    page = 1

    with tqdm(total=IMAGES_PER_SPECIES) as pbar:
        while downloaded < IMAGES_PER_SPECIES:
            observations = get_observations(scientific_name, page=page)

            if not observations:
                print("⚠️ Plus d'observations disponibles")
                break

            for obs in observations:
                if downloaded >= IMAGES_PER_SPECIES:
                    break

                photos = obs.get("photos", [])
                if not photos:
                    continue

                photo = photos[0]
                img_url = photo["url"].replace("square", "original")

                img_name = f"{species}_{downloaded:05d}.jpg"
                img_path = os.path.join(species_dir, img_name)

                try:
                    download_image(img_url, img_path)
                    downloaded += 1
                    pbar.update(1)
                except Exception:
                    continue

            page += 1
            time.sleep(SLEEP_BETWEEN_REQUESTS)

    print(f"✅ {downloaded} images téléchargées pour {species}")

print("\n🎉 Téléchargement terminé pour toutes les espèces !")
