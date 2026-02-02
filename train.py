# train.py - Script d'entraînement du modèle
# ============================================

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from model import get_model
import numpy as np
from collections import Counter

# ═══════════════════════════════════════════════════════════════════════
# 🎮 CONFIGURATION - Les paramètres de l'entraînement
# ═══════════════════════════════════════════════════════════════════════

device = "cuda" if torch.cuda.is_available() else "cpu"
# On utilise le GPU (cuda) si disponible, sinon le CPU (beaucoup plus lent)
print(f"🖥️  Utilisation de : {device}")

BATCH_SIZE = 32
# BATCH_SIZE = nombre d'images traitées en même temps
# Plus c'est grand, plus c'est rapide MAIS ça consomme plus de mémoire GPU
# 32 est un bon compromis. Si tu as des erreurs "out of memory", descends à 16

NUM_EPOCHS = 50
# EPOCH = un passage complet sur toutes les images du dataset
# 50 epochs = le modèle va voir 50 fois chaque image
# Si tu vois que ça stagne avant 50, tu peux arrêter plus tôt

LR = 3e-4  # Learning Rate = 0.0003
# LEARNING RATE = la "taille des pas" que fait le modèle pour apprendre
# Trop grand (0.1) → le modèle n'apprend rien, il saute partout
# Trop petit (0.00001) → le modèle apprend très lentement
# 0.0003 est un bon équilibre pour le fine-tuning

WEIGHT_DECAY = 1e-4  # = 0.0001
# WEIGHT DECAY = régularisation pour éviter l'overfitting
# Empêche les poids du modèle de devenir trop grands


# ═══════════════════════════════════════════════════════════════════════
# 🖼️  DATA AUGMENTATION - Transformations sur les images
# ═══════════════════════════════════════════════════════════════════════

# 🎨 POURQUOI AUGMENTER LES DONNÉES ?
# ------------------------------------
# Si tu as 200 images par classe, c'est peu pour un réseau de neurones.
# L'augmentation crée des "versions modifiées" de chaque image (rotation,
# zoom, luminosité) pour simuler plus de variété. Ça évite l'overfitting.

train_transform = transforms.Compose([
    # Compose = enchaîne plusieurs transformations
    
    # 1. Redimensionner à 300x300 pixels
    transforms.Resize((300, 300)),
    
    # 2. Découper aléatoirement à 224x224 (la taille attendue par EfficientNet)
    # Pourquoi ? Pour que le modèle apprenne à reconnaître les manchots même
    # si ils ne sont pas centrés dans l'image
    transforms.RandomCrop((224, 224)),
    
    # 3. Retourner horizontalement avec 50% de chance
    # Un manchot vu de gauche ou de droite, c'est le même manchot !
    transforms.RandomHorizontalFlip(),
    
    # 4. Rotation aléatoire de -15° à +15°
    # Parfois la photo n'est pas droite
    transforms.RandomRotation(15),
    
    # 5. Modifier les couleurs aléatoirement
    # Simule différentes conditions d'éclairage (soleil, nuages, etc.)
    transforms.ColorJitter(
        brightness=0.3,  # ±30% de luminosité
        contrast=0.3,    # ±30% de contraste
        saturation=0.3,  # ±30% de saturation (vivacité des couleurs)
        hue=0.1          # ±10% de teinte (légère variation de couleur)
    ),
    
    # 6. Déformations géométriques
    # translate = déplacer l'image de ±10%
    # scale = zoomer de 90% à 110%
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    
    # 7. Convertir l'image en tenseur (tableau de nombres)
    # Les images sont des pixels RGB (rouge, vert, bleu) entre 0 et 255
    # ToTensor les convertit en nombres entre 0 et 1
    transforms.ToTensor(),
    
    # 8. Normalisation (étape CRUCIALE)
    # On soustrait la moyenne et divise par l'écart-type d'ImageNet
    # Pourquoi ? EfficientNet a été entraîné avec ces valeurs !
    # Si on ne normalise pas, le modèle ne fonctionnera pas correctement
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],  # Moyenne RGB d'ImageNet
        std=[0.229, 0.224, 0.225]    # Écart-type RGB d'ImageNet
    )
])

# Pour la VALIDATION : pas d'augmentation !
# On veut évaluer le modèle sur des images "normales"
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# ═══════════════════════════════════════════════════════════════════════
# 📂 CHARGEMENT DES DONNÉES
# ═══════════════════════════════════════════════════════════════════════

# STRUCTURE ATTENDUE :
# dataset/
#   train/
#     manchot_empereur/
#       img1.jpg, img2.jpg, ...
#     manchot_royal/
#       img1.jpg, img2.jpg, ...
#     ... (18 dossiers au total)
#   val/
#     manchot_empereur/
#     manchot_royal/
#     ...

train_dataset = datasets.ImageFolder(
    "dataset/train",
    transform=train_transform
)
# ImageFolder charge automatiquement les images et les associe à leur classe
# selon le nom du dossier parent

val_dataset = datasets.ImageFolder(
    "dataset/val",
    transform=val_transform
)

num_classes = len(train_dataset.classes)
print(f"📦 Nombre de classes : {num_classes}")
print(f"📋 Noms des classes : {train_dataset.classes}")


# ═══════════════════════════════════════════════════════════════════════
# ⚖️  GESTION DU DÉSÉQUILIBRE DE CLASSES
# ═══════════════════════════════════════════════════════════════════════

# PROBLÈME : Si tu as 500 photos de manchots empereurs mais seulement 50 photos
# de manchots de Magellan, le modèle va apprendre à toujours prédire "empereur"
# pour avoir raison plus souvent.
#
# SOLUTION : WeightedRandomSampler
# On donne plus d'importance aux classes rares pendant l'entraînement

# Compter combien d'images par classe
class_counts = Counter([label for _, label in train_dataset.samples])
print(f"📊 Répartition des classes :")
for cls_name, cls_idx in zip(train_dataset.classes, range(num_classes)):
    print(f"   {cls_name}: {class_counts[cls_idx]} images")

# Calculer un poids pour chaque classe (inversement proportionnel au nombre d'images)
# Classe avec 50 images → poids = 1/50 = 0.02
# Classe avec 500 images → poids = 1/500 = 0.002
class_weights = {cls: 1.0 / count for cls, count in class_counts.items()}

# Attribuer un poids à chaque image selon sa classe
sample_weights = [class_weights[label] for _, label in train_dataset.samples]

# Créer le sampler qui va piocher les images en tenant compte des poids
sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True  # On peut tirer plusieurs fois la même image
)


# ═══════════════════════════════════════════════════════════════════════
# 🔄 DATA LOADERS - Charger les données par batches
# ═══════════════════════════════════════════════════════════════════════

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=sampler,  # Utilise notre sampler au lieu de shuffle=True
    num_workers=0,    # 0 sous Windows pour éviter les erreurs multiprocessing
    pin_memory=False  # False si on utilise le CPU
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,    # Pas besoin de mélanger la validation
    num_workers=0,    # 0 sous Windows
    pin_memory=False
)


# ═══════════════════════════════════════════════════════════════════════
# 🧠 CRÉATION DU MODÈLE
# ═══════════════════════════════════════════════════════════════════════

model = get_model(num_classes, device)
print(f"✅ Modèle chargé sur {device}")


# ═══════════════════════════════════════════════════════════════════════
# 📉 FONCTION DE PERTE (LOSS)
# ═══════════════════════════════════════════════════════════════════════

# LOSS = mesure à quel point le modèle se trompe
# Plus la loss est basse, mieux c'est !
#
# CrossEntropyLoss est LA loss standard pour la classification
# Elle compare la prédiction du modèle avec la vraie classe
#
# On ajoute des poids pour les classes déséquilibrées

class_weights_tensor = torch.tensor(
    [1.0 / class_counts[i] for i in range(num_classes)],
    dtype=torch.float
).to(device)

criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
# Le modèle sera plus pénalisé s'il se trompe sur une classe rare


# ═══════════════════════════════════════════════════════════════════════
# 🎯 OPTIMIZER - Comment le modèle apprend
# ═══════════════════════════════════════════════════════════════════════

# OPTIMIZER = algorithme qui ajuste les paramètres du modèle pour réduire la loss
#
# AdamW est une version améliorée d'Adam (l'optimizer le plus populaire)
# Il ajuste automatiquement le learning rate pour chaque paramètre

optimizer = optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)


# ═══════════════════════════════════════════════════════════════════════
# 📅 SCHEDULER - Ajuster le learning rate au fil du temps
# ═══════════════════════════════════════════════════════════════════════

# Au début : grand learning rate → apprentissage rapide
# Vers la fin : petit learning rate → ajustements fins
#
# CosineAnnealingWarmRestarts = le LR diminue puis remonte périodiquement
# Ça aide à sortir des "minima locaux" (le modèle coincé dans une solution moyenne)

from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
scheduler = CosineAnnealingWarmRestarts(
    optimizer,
    T_0=10,      # Redémarre tous les 10 epochs
    T_mult=2,    # Puis tous les 20, puis 40, etc.
    eta_min=1e-6 # LR minimum = 0.000001
)


# ═══════════════════════════════════════════════════════════════════════
# 🛑 EARLY STOPPING - Arrêt automatique
# ═══════════════════════════════════════════════════════════════════════

# EARLY STOPPING = arrêter l'entraînement si le modèle ne s'améliore plus
# Évite de perdre du temps et de tomber dans l'overfitting

best_val_acc = 0.0
patience = 10  # On attend 10 epochs sans amélioration avant d'arrêter
patience_counter = 0


# ═══════════════════════════════════════════════════════════════════════
# 🏋️ BOUCLE D'ENTRAÎNEMENT PRINCIPALE
# ═══════════════════════════════════════════════════════════════════════

# PROTECTION WINDOWS : Nécessaire pour le multiprocessing sous Windows
# Tout le code d'entraînement doit être dans ce bloc
if __name__ == '__main__':
    print("\n🚀 Début de l'entraînement...\n")

    for epoch in range(NUM_EPOCHS):
    
    # ─────────────────────────────────────────────────────────────────
    # 🔓 FINE-TUNING PROGRESSIF (DÉGEL DES COUCHES)
    # ─────────────────────────────────────────────────────────────────
    
    # STRATÉGIE :
    # Epochs 0-9 : seul le classifier apprend (fast learning)
    # Epochs 10-19 : on dégèle les 2 derniers blocs de features
    # Epochs 20+ : tout le modèle apprend (slow fine-tuning)
    
        if epoch == 10:
        print("🔓 DÉGEL des 2 derniers blocs EfficientNet")
        for param in model.features[-2:].parameters():
            param.requires_grad = True
        # On réduit le LR pour éviter de "casser" ce qui a été appris
        for g in optimizer.param_groups:
            g['lr'] = LR / 10
    
    if epoch == 20:
        print("🔓 DÉGEL de TOUT le modèle")
        for param in model.features.parameters():
            param.requires_grad = True
        for g in optimizer.param_groups:
            g['lr'] = LR / 20
        
        # ─────────────────────────────────────────────────────────────────
        # 🏋️ PHASE D'ENTRAÎNEMENT
        # ─────────────────────────────────────────────────────────────────
        
        model.train()  # Mode entraînement (active le Dropout, etc.)
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            # Pour chaque batch (paquet de BATCH_SIZE images)
            
            images, labels = images.to(device), labels.to(device)
            # Envoyer les données sur le GPU
            
            # 1️⃣ Remettre les gradients à zéro
            optimizer.zero_grad()
            # (sinon les gradients s'accumulent d'une itération à l'autre)
            
            # 2️⃣ Prédiction du modèle
            outputs = model(images)
            # outputs = [batch_size, num_classes] = probabilités pour chaque classe
            
            # 3️⃣ Calculer la loss (erreur)
            loss = criterion(outputs, labels)
            
            # 4️⃣ Backpropagation : calculer les gradients
            loss.backward()
            # Cette ligne calcule comment ajuster chaque paramètre pour réduire la loss
            
            # 5️⃣ Gradient clipping : éviter les gradients trop grands
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            # Si les gradients dépassent 1.0, on les réduit
            
            # 6️⃣ Mise à jour des paramètres
            optimizer.step()
            # L'optimizer ajuste les poids du modèle selon les gradients
            
            # 📊 Statistiques
            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)  # Classe avec la plus haute probabilité
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        
        # Mettre à jour le learning rate selon le scheduler
        scheduler.step()
        
        # Calculer les métriques moyennes
        train_loss = running_loss / len(train_dataset)
        train_acc = 100 * correct / total
        
        
        # ─────────────────────────────────────────────────────────────────
        # ✅ PHASE DE VALIDATION
        # ─────────────────────────────────────────────────────────────────
        
        model.eval()  # Mode évaluation (désactive le Dropout)
        val_correct = 0
        val_total = 0
        val_loss = 0.0
        
        with torch.no_grad():  # Pas besoin de calculer les gradients pour la validation
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                
                preds = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
        
        val_loss = val_loss / len(val_dataset)
        val_acc = 100 * val_correct / val_total
        
        
        # ─────────────────────────────────────────────────────────────────
        # 📊 AFFICHAGE DES RÉSULTATS
        # ─────────────────────────────────────────────────────────────────
        
        print(
            f"Epoch [{epoch+1}/{NUM_EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
            f"LR: {optimizer.param_groups[0]['lr']:.6f}"
        )
        
        
        # ─────────────────────────────────────────────────────────────────
        # 💾 SAUVEGARDE DU MEILLEUR MODÈLE
        # ─────────────────────────────────────────────────────────────────
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            
            # Sauvegarder le modèle, l'optimizer et les métadonnées
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'class_names': train_dataset.classes
            }, "best_manchot_model.pth")
            
            print(f"   ✅ Nouveau meilleur modèle sauvegardé ! (Val Acc: {val_acc:.2f}%)")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n⏹️  Early stopping à l'epoch {epoch+1}")
                print(f"   Le modèle ne s'améliore plus depuis {patience} epochs")
                break

    print(f"\n🎉 Entraînement terminé !")
    print(f"🏆 Meilleure validation accuracy : {best_val_acc:.2f}%")