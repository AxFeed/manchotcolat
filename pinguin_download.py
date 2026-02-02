from icrawler.builtin import BingImageCrawler
import time

# Variantes de mots-clés pour chaque espèce
PENGUINS = {
    "Emperor_Penguin": [
        "Emperor Penguin",
        "Emperor Penguin Antarctica",
        "Emperor Penguin colony",
        "Emperor Penguin chick",
        "Emperor Penguin adult",
        "Emperor Penguin close up",
        "Emperor Penguin winter"
    ],
    "King_Penguin": [
        "King Penguin",
        "King Penguin colony",
        "King Penguin chick",
        "King Penguin adult",
        "King Penguin close up"
    ],
    "Adelie_Penguin": [
        "Adelie Penguin",
        "Adelie Penguin Antarctica",
        "Adelie Penguin colony",
        "Adelie Penguin chick",
        "Adelie Penguin adult"
    ],
    "Chinstrap_Penguin": [
        "Chinstrap Penguin",
        "Chinstrap Penguin Antarctica",
        "Chinstrap Penguin colony",
        "Chinstrap Penguin chick",
        "Chinstrap Penguin adult"
    ],
    "Gentoo_Penguin": [
        "Gentoo Penguin",
        "Gentoo Penguin Antarctica",
        "Gentoo Penguin colony",
        "Gentoo Penguin chick",
        "Gentoo Penguin adult"
    ],
    "Little_Blue_Penguin": [
        "Little Blue Penguin",
        "Fairy Penguin",
        "Little Blue Penguin Australia",
        "Little Blue Penguin New Zealand"
    ],
    "African_Penguin": [
        "African Penguin",
        "Spheniscus demersus",
        "African Penguin South Africa",
        "African Penguin colony"
    ],
    "Magellanic_Penguin": [
        "Magellanic Penguin",
        "Magellanic Penguin colony",
        "Magellanic Penguin chick",
        "Magellanic Penguin adult"
    ],
    "Humboldt_Penguin": [
        "Humboldt Penguin",
        "Humboldt Penguin colony",
        "Humboldt Penguin adult",
        "Humboldt Penguin chick"
    ],
    "Galapagos_Penguin": [
        "Galapagos Penguin",
        "Galapagos Penguin colony",
        "Galapagos Penguin adult",
        "Galapagos Penguin chick"
    ],
    "Fiordland_Penguin": [
        "Fiordland Penguin",
        "Fiordland Penguin New Zealand",
        "Fiordland Penguin adult",
        "Fiordland Penguin chick"
    ],
    "Snares_Penguin": [
        "Snares Penguin",
        "Snares Penguin New Zealand",
        "Snares Penguin adult",
        "Snares Penguin chick"
    ],
    "Erect-crested_Penguin": [
        "Erect-crested Penguin",
        "Erect-crested Penguin adult",
        "Erect-crested Penguin chick"
    ],
    "Southern_Rockhopper_Penguin": [
        "Southern Rockhopper Penguin",
        "Southern Rockhopper Penguin colony",
        "Southern Rockhopper Penguin chick",
        "Southern Rockhopper Penguin adult"
    ],
    "Northern_Rockhopper_Penguin": [
        "Northern Rockhopper Penguin",
        "Northern Rockhopper Penguin colony",
        "Northern Rockhopper Penguin adult",
        "Northern Rockhopper Penguin chick"
    ],
    "Macaroni_Penguin": [
        "Macaroni Penguin",
        "Macaroni Penguin colony",
        "Macaroni Penguin chick",
        "Macaroni Penguin adult"
    ],
    "Royal_Penguin": [
        "Royal Penguin",
        "Royal Penguin colony",
        "Royal Penguin chick",
        "Royal Penguin adult"
    ],
    "Yellow-eyed_Penguin": [
        "Yellow-eyed Penguin",
        "Yellow-eyed Penguin adult",
        "Yellow-eyed Penguin chick",
        "Yellow-eyed Penguin New Zealand"
    ]
}

# Boucle pour télécharger les images
for species, keywords in PENGUINS.items():
    print(f"\n📥 Téléchargement : {species}")

    crawler = BingImageCrawler(
        downloader_threads=8,
        storage={'root_dir': f'dataset_original/train/{species}'}
    )

    for kw in keywords:
        print(f"🔍 Recherche Bing : {kw}")
        crawler.crawl(
            keyword=kw,
            max_num=300,       # 300 images par mot-clé
            filters={"type": "photo", "size": "large"}
        )
        time.sleep(2)  # délai pour éviter le blocage

print("\n✅ Téléchargement terminé !")
