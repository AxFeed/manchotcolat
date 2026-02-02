import os
import time
import random
import requests
from io import BytesIO
from PIL import Image
from tqdm import tqdm
from ddgs import DDGS

# =========================
# CONFIG
# =========================

OUTPUT_DIR = "dataset_original/train/Not_Penguin_Like"
TOTAL_IMAGES = 400
IMAGES_PER_QUERY = 20   # IMPORTANT : bas
MIN_SLEEP = 1.2
MAX_SLEEP = 2.5

os.makedirs(OUTPUT_DIR, exist_ok=True)

NEGATIVE_QUERIES = [
    "cormorant bird standing",
    "guillemot bird",
    "black and white seabird",
    "stuffed penguin taxidermy museum",
    "seal standing upright",
    "sea lion standing",
    "dog wearing black coat",
    "polar bear standing upright",
    "person wearing long black coat standing",
    "penguin costume human",
    "penguin mascot costume",
    "penguin statue",
    "penguin plush toy",
    "penguin figurine toy",
    "anime character black white outfit",
    "anime character long coat standing",
    "fictional character black coat",
    "cartoon penguin character",
    "mascot character black white",
    "zoro one piece standing"
]

# =========================
# HELPERS
# =========================

def download_image(url, path):
    r = requests.get(url, timeout=15)
    r.raise_for_status()
    img = Image.open(BytesIO(r.content)).convert("RGB")
    img.save(path, "JPEG", quality=95)

# =========================
# MAIN
# =========================

downloaded = 0
img_id = 0

with tqdm(total=TOTAL_IMAGES) as pbar:
    for query in NEGATIVE_QUERIES:
        if downloaded >= TOTAL_IMAGES:
            break

        try:
            with DDGS() as ddgs:
                results = ddgs.images(
                    query,
                    max_results=IMAGES_PER_QUERY,
                    safesearch="Off"
                )

                for r in results:
                    if downloaded >= TOTAL_IMAGES:
                        break

                    try:
                        img_url = r.get("image")
                        if not img_url:
                            continue

                        img_path = os.path.join(
                            OUTPUT_DIR, f"not_penguin_{img_id:05d}.jpg"
                        )

                        download_image(img_url, img_path)

                        downloaded += 1
                        img_id += 1
                        pbar.update(1)

                        time.sleep(random.uniform(MIN_SLEEP, MAX_SLEEP))

                    except Exception:
                        continue

        except Exception as e:
            print(f"⚠️ Query bloquée: {query} → {e}")
            time.sleep(10)
            continue

print(f"\n✅ {downloaded} images téléchargées sans clé API")
