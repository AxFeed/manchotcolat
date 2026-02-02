# Comment créer un modèle d'image reconnaisseur

Pour faire un modèle qui reconnait les images, on commence par faire un dataset de ce qu'on veut apprendre à reconnaitre.
Donc on créer un dossier "Dataset" ou "Data". Ensuite dedans on créer 3 dossiers "train", "val" et "test".
Puis on mettre encore dans chacuns des dossiers avec le nom de ce qu'il doit reconnaitre.
Pour faire on peut directement télécharger des Dataset déjà prêt OU BIEN faire un téléchargement automatique depuis internet.

## Téléchargement automatique

La bibliothéque google-image-download ne marche plus, depuis que Google à mit à jour Google Images, il faut donc passer par Icrawler.
Et en passant par Icrawler il ne faut pas choisir le navigateur Google. Ici on prendra Bing.
Le script est le suivant, il faut seulement l'adapter à l'image qu'on veut :

```Python
from icrawler.builtin import BingImageCrawler

PENGUIN_TYPES = [
    "Emperor Penguin",
    "King Penguin",
    "Adelie Penguin",
    "Chinstrap Penguin",
    "Gentoo Penguin",

    "Little Blue Penguin",
    "African Penguin",
    "Magellanic Penguin",
    "Humboldt Penguin",
    "Galapagos Penguin",

    "Fiordland Penguin",
    "Snares Penguin",
    "Erect-crested Penguin",
    "Southern Rockhopper Penguin",
    "Northern Rockhopper Penguin",

    "Macaroni Penguin",
    "Royal Penguin",
    "Yellow-eyed Penguin"
]

for penguin in PENGUIN_TYPES:
    crawler = BingImageCrawler(
        storage={'root_dir': f'dataset_original/train/{penguin.replace(" ", "_")}'}
    )
    crawler.crawl(keyword=penguin, max_num=100)
```

Ce script permettra de download des images depuis le web, et les mettra dans un dossier Dataset et train.

## Nettoyer les images

Il arrive que si on télécharge (crawl) depuis Bing, les images puissent être :

- Corrompues
- Des fichiers html renommés en .jpg
- Miniscules

Donc on supprimera tout ce qui n'est pas une bonne image, grâce à ce script :

```Python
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
```

## Split automatique

Maintenant nous avons besoin de split nos images. Pourquoi ?
Car nous ne voulons pas seulement des images d'entrainement mais aussi de val et de test. On veut que au niveau des images 70% soient dans train, 15% dans val et 15% dans test

- Train => C'est le seul dataset qui modifie le modèle. Il regarde les images, il ajuste ses poids et il “apprend” à reconnaître les espèces
- Val => On teste le modèle sur des images qu’il n’a jamais vues, on regarde si la performance monte ou baisse. Puis, on décide du nombre d’epochs, du taux d’apprentissage et de l'architecture. LE MODELE N'APPREND PAS SUR VAL
      => 1 epoch c'est quand le modèle voit TOUT le dataset 1 fois
	  => Le taux d'apprentissage, c’est la taille du pas que fait le modèle quand il corrige ses erreurs. (0.1	beaucoup trop grand 💥 0.01	souvent trop 0.001	⭐ valeur safe 0.0001	lent mais stable)
	  => L'architecture c'est le cerveau du modèle (MobileNet, ResNzt,...), combien de couche on ajoute et la taille. Si l'architecture est trop simple on est en sous-apprentissage, si elle est équilibrée on est bon et si elle est trop grosse on est en overfitting
- Test => Donne la vraie performance, donne une simulation du "monde réel" et aucune décision n'est pris avec

- Si train et val sont bas → modèle trop simple
- Si train haut et val bas → trop complexe

Revenons à notre Split, pour ce faire utilisons ceci :

```Python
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
```

Puis si jamais on peut faire en sorte de pouvoir compter nos images dans chaque dossier :

```Python
import os
from collections import Counter

def count_images(split):
    base = os.path.join("dataset", split)
    counter = Counter()

    for species in os.listdir(base):
        species_path = os.path.join(base, species)
        counter[species] = len(os.listdir(species_path))

    return counter

print("TRAIN :", count_images("train"))
print("VAL   :", count_images("val"))
print("TEST  :", count_images("test"))
```


## Entrainement

Model
```Python
import torch
from torchvision import models
import torch.nn as nn

def get_model(num_classes, device):
    model = models.mobilenet_v2(weights="DEFAULT")
    for param in model.parameters():
        param.requires_grad = False
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    model.to(device)
    return model
```

Train
```Python
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from models.model import get_model
import torch.nn as nn
import torch.optim as optim

device = "cuda" if torch.cuda.is_available() else "cpu"

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

train_dataset = datasets.ImageFolder("dataset/train", transform=transform)
val_dataset   = datasets.ImageFolder("dataset/val", transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=32)

model = get_model(len(train_dataset.classes), device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=0.001)

num_epochs = 10

for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    # validation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    val_acc = correct / total * 100
    print(f"Epoch {epoch+1}/{num_epochs} - Loss: {total_loss:.2f} - Val Acc: {val_acc:.2f}%")

torch.save(model.state_dict(), "manchot_model.pth")
print("Modèle sauvegardé")
```

Test
```Python
import os
from PIL import Image
import torch
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from models.model import get_model

# -----------------------
# Configuration
# -----------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "manchot_model.pth"
TEST_DIR   = "dataset/test"
IMG_PATH   = "test_pingouin.jpg"  # image individuelle à tester
BATCH_SIZE = 32

# Transformations
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

# -----------------------
# Charger le modèle
# -----------------------
# on charge le dataset pour récupérer les classes
train_dataset = datasets.ImageFolder("dataset/train")
classes = train_dataset.classes

model = get_model(len(classes), device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# -----------------------
# Tester une image individuelle
# -----------------------
if os.path.exists(IMG_PATH):
    img = Image.open(IMG_PATH).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(img_tensor)
        pred_label = pred.argmax().item()
        print("Espèce prédite :", classes[pred_label])
else:
    print(f"Image individuelle '{IMG_PATH}' non trouvée, passage au test set...")

# -----------------------
# Tester tout le test set
# -----------------------
test_dataset = datasets.ImageFolder(TEST_DIR, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

# Accuracy
accuracy = sum([p==l for p,l in zip(all_preds, all_labels)]) / len(all_labels) * 100
print(f"\nAccuracy sur tout le test set : {accuracy:.2f}%")

# Matrice de confusion
cm = confusion_matrix(all_labels, all_preds)
disp = ConfusionMatrixDisplay(cm, display_labels=classes)
plt.figure(figsize=(12,12))
disp.plot(cmap=plt.cm.Blues, xticks_rotation=90)
plt.title("Matrice de confusion - Test set")
plt.show()
```


Train optimisé
```Python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import torch.optim as optim

# -----------------------
# Configuration
# -----------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32
NUM_EPOCHS = 25
LR = 1e-3

# -----------------------
# Transforms
# -----------------------
train_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# -----------------------
# Datasets
# -----------------------
train_dataset = datasets.ImageFolder("dataset/train", transform=train_transform)
val_dataset   = datasets.ImageFolder("dataset/val", transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

num_classes = len(train_dataset.classes)

# -----------------------
# Modèle : MobileNetV2 pré-entraîné
# -----------------------
model = models.mobilenet_v2(pretrained=True)

# Freeze les features pour commencer
for param in model.features.parameters():
    param.requires_grad = False

# Remplace le classificateur final
model.classifier[1] = nn.Linear(model.last_channel, num_classes)

model = model.to(device)

# -----------------------
# Loss + Optimizer + Scheduler
# -----------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=LR)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

# -----------------------
# Training loop
# -----------------------
for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

    scheduler.step()
    epoch_loss = running_loss / len(train_dataset)

    # Validation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    val_acc = correct / total * 100
    print(f"Epoch {epoch+1}/{NUM_EPOCHS} - Loss: {epoch_loss:.2f} - Val Acc: {val_acc:.2f}%")

# -----------------------
# Sauvegarde du modèle
# -----------------------
torch.save(model.state_dict(), "manchot_model_optimized.pth")
print("✅ Modèle sauvegardé !")
```