# train_WINDOWS.py - Version SPÉCIALE pour Windows
# ==================================================
# Cette version corrige les erreurs de multiprocessing sous Windows

# ═══════════════════════════════════════════════════════════════════════
# 📚 IMPORTS - Importation de toutes les bibliothèques nécessaires
# ═══════════════════════════════════════════════════════════════════════

import torch  # Bibliothèque principale pour le deep learning avec PyTorch
import torch.nn as nn  # Module contenant les couches de réseaux de neurones (Linear, Conv2d, etc.)
import torch.optim as optim  # Module contenant les optimiseurs (Adam, SGD, AdamW, etc.)
from torch.utils.data import DataLoader, WeightedRandomSampler  # DataLoader = chargeur de données par batch, WeightedRandomSampler = échantillonneur pondéré pour équilibrer les classes
from torchvision import datasets, transforms  # datasets = datasets prêts à l'emploi (ImageFolder), transforms = transformations d'images
from model import get_model  # Import de notre fonction qui crée le modèle EfficientNet (depuis model.py)
from collections import Counter  # Outil pour compter rapidement les occurrences d'éléments dans une liste
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts  # Scheduler pour ajuster le learning rate selon un cycle cosinus

# ═══════════════════════════════════════════════════════════════════════
# 🎮 CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════

device = "cuda" if torch.cuda.is_available() else "cpu"  # Détecte si un GPU est disponible. Si oui, on utilise "cuda", sinon "cpu"
print(f"🖥️  Utilisation de : {device}")  # Affiche l'appareil utilisé (GPU ou CPU)

BATCH_SIZE = 32  # Nombre d'images traitées simultanément. 32 = bon compromis entre vitesse et mémoire
NUM_EPOCHS = 50  # Nombre total de passages complets sur l'ensemble des données d'entraînement
LR = 3e-4  # Learning Rate (taux d'apprentissage) = 0.0003. Contrôle la taille des "pas" lors de l'optimisation
WEIGHT_DECAY = 1e-4  # Régularisation L2 = 0.0001. Pénalise les poids trop grands pour éviter l'overfitting

# ═══════════════════════════════════════════════════════════════════════
# 🖼️  TRANSFORMATIONS DES IMAGES - ENTRAÎNEMENT
# ═══════════════════════════════════════════════════════════════════════

train_transform = transforms.Compose([  # Compose = enchaîne plusieurs transformations dans l'ordre
    transforms.Resize((300, 300)),  # Redimensionne l'image à 300x300 pixels (taille intermédiaire)
    transforms.RandomCrop((224, 224)),  # Découpe aléatoirement un carré de 224x224 (augmentation de données)
    transforms.RandomHorizontalFlip(),  # Retourne l'image horizontalement avec une probabilité de 50% (augmentation)
    transforms.RandomRotation(15),  # Rotation aléatoire de l'image entre -15° et +15° (augmentation)
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),  # Modifie aléatoirement luminosité, contraste, saturation et teinte (augmentation)
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),  # Translation aléatoire de ±10% et zoom entre 0.9x et 1.1x (augmentation)
    transforms.ToTensor(),  # Convertit l'image PIL en tensor PyTorch (format [C, H, W] avec valeurs entre 0 et 1)
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # Normalise avec les moyennes et écarts-types d'ImageNet (standard pour EfficientNet)
])

# ═══════════════════════════════════════════════════════════════════════
# 🖼️  TRANSFORMATIONS DES IMAGES - VALIDATION
# ═══════════════════════════════════════════════════════════════════════

val_transform = transforms.Compose([  # Transformations pour la validation (PAS d'augmentation ici !)
    transforms.Resize((224, 224)),  # Redimensionne directement à 224x224 (pas de crop aléatoire)
    transforms.ToTensor(),  # Convertit en tensor PyTorch
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # Normalisation identique à l'entraînement (OBLIGATOIRE)
])

# ═══════════════════════════════════════════════════════════════════════
# 📂 CHARGEMENT DES DONNÉES
# ═══════════════════════════════════════════════════════════════════════

train_dataset = datasets.ImageFolder("dataset/train", transform=train_transform)  # Charge toutes les images du dossier "dataset/train". ImageFolder attend une structure : dataset/train/classe1/, dataset/train/classe2/, etc.
val_dataset = datasets.ImageFolder("dataset/val", transform=val_transform)  # Charge toutes les images de validation depuis "dataset/val"

num_classes = len(train_dataset.classes)  # Compte le nombre de sous-dossiers = nombre de classes à prédire
print(f"📦 Nombre de classes : {num_classes}")  # Affiche le nombre de classes (ex: 3 pour Adelie, Chinstrap, Gentoo)
print(f"📋 Noms des classes : {train_dataset.classes}")  # Affiche la liste des noms de classes

# ═══════════════════════════════════════════════════════════════════════
# ⚖️  GESTION DU DÉSÉQUILIBRE - Comptage des images par classe
# ═══════════════════════════════════════════════════════════════════════

class_counts = Counter([label for _, label in train_dataset.samples])  # Compte combien d'images il y a dans chaque classe. train_dataset.samples = liste de tuples (chemin_image, label)
print(f"📊 Répartition des classes :")  # Affiche un titre
for cls_name, cls_idx in zip(train_dataset.classes, range(num_classes)):  # Boucle sur chaque classe (nom + index)
    print(f"   {cls_name}: {class_counts[cls_idx]} images")  # Affiche le nombre d'images pour cette classe

# ═══════════════════════════════════════════════════════════════════════
# ⚖️  GESTION DU DÉSÉQUILIBRE - Calcul des poids
# ═══════════════════════════════════════════════════════════════════════

class_weights = {cls: 1.0 / count for cls, count in class_counts.items()}  # Calcule un poids inversement proportionnel au nombre d'images. Ex: si classe A = 100 images, classe B = 50 images, alors poids_A = 0.01, poids_B = 0.02
sample_weights = [class_weights[label] for _, label in train_dataset.samples]  # Crée une liste de poids, un poids par image. Chaque image hérite du poids de sa classe

sampler = WeightedRandomSampler(  # Crée un échantillonneur qui va "piocher" les images avec une probabilité proportionnelle à leur poids
    weights=sample_weights,  # Liste des poids de chaque image
    num_samples=len(sample_weights),  # Nombre total d'échantillons à tirer par epoch (= taille du dataset)
    replacement=True  # replacement=True signifie qu'une même image peut être tirée plusieurs fois dans une epoch (nécessaire pour rééquilibrer)
)

# ═══════════════════════════════════════════════════════════════════════
# 🔄 DATA LOADERS - VERSION WINDOWS
# ═══════════════════════════════════════════════════════════════════════
# IMPORTANT : num_workers=0 et pin_memory=False pour éviter les erreurs Windows

train_loader = DataLoader(  # Crée un chargeur de données pour l'entraînement
    train_dataset,  # Dataset à charger
    batch_size=BATCH_SIZE,  # Nombre d'images par batch (32)
    sampler=sampler,  # Utilise notre échantillonneur pondéré (donc shuffle=False est implicite)
    num_workers=0,  # Nombre de processus parallèles pour charger les données. 0 = pas de multiprocessing (OBLIGATOIRE sous Windows pour éviter les bugs)
    pin_memory=False  # Si True, copie les données en mémoire GPU plus rapidement. False = désactivé (recommandé pour CPU ou Windows)
)

val_loader = DataLoader(  # Crée un chargeur de données pour la validation
    val_dataset,  # Dataset de validation
    batch_size=BATCH_SIZE,  # Même taille de batch (32)
    shuffle=False,  # Pas de mélange pour la validation (on veut des résultats reproductibles)
    num_workers=0,  # 0 pour Windows
    pin_memory=False  # False pour éviter les problèmes
)

# ═══════════════════════════════════════════════════════════════════════
# 🧠 MODÈLE
# ═══════════════════════════════════════════════════════════════════════

model = get_model(num_classes, device)  # Appelle la fonction get_model() depuis model.py. Elle crée un EfficientNet-B0 pré-entraîné et adapte la dernière couche au nombre de classes
print(f"✅ Modèle chargé sur {device}")  # Confirme que le modèle est bien sur le bon appareil (GPU ou CPU)

# ═══════════════════════════════════════════════════════════════════════
# 📉 LOSS, OPTIMIZER, SCHEDULER
# ═══════════════════════════════════════════════════════════════════════

class_weights_tensor = torch.tensor(  # Crée un tensor PyTorch contenant les poids de chaque classe
    [1.0 / class_counts[i] for i in range(num_classes)],  # Liste des poids inversement proportionnels au nombre d'images par classe
    dtype=torch.float  # Type de données = float (nombres à virgule)
).to(device)  # Place ce tensor sur le même appareil que le modèle (GPU ou CPU)

criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)  # Fonction de perte (loss). CrossEntropyLoss = log-softmax + negative log likelihood. weight= pondère la loss selon les classes (pour gérer le déséquilibre)

optimizer = optim.AdamW(  # Optimiseur AdamW (version améliorée d'Adam avec meilleure régularisation)
    model.parameters(),  # Tous les paramètres (poids) du modèle à optimiser
    lr=LR,  # Learning rate = 0.0003
    weight_decay=WEIGHT_DECAY  # Régularisation L2 = 0.0001 (pénalise les gros poids)
)

scheduler = CosineAnnealingWarmRestarts(  # Scheduler qui ajuste le learning rate selon un cycle cosinus avec redémarrages
    optimizer,  # Optimiseur à modifier
    T_0=10,  # Premier cycle dure 10 epochs
    T_mult=2,  # Chaque cycle suivant dure 2× plus longtemps (10, 20, 40, ...)
    eta_min=1e-6  # Learning rate minimum = 0.000001 (jamais en dessous)
)

# ═══════════════════════════════════════════════════════════════════════
# 🛑 EARLY STOPPING
# ═══════════════════════════════════════════════════════════════════════

best_val_acc = 0.0  # Variable qui stocke la meilleure accuracy de validation obtenue jusqu'ici (commence à 0%)
patience = 10  # Nombre d'epochs à attendre sans amélioration avant d'arrêter l'entraînement
patience_counter = 0  # Compteur d'epochs sans amélioration (commence à 0)


# ═══════════════════════════════════════════════════════════════════════
# 🏋️ FONCTION D'ENTRAÎNEMENT
# ═══════════════════════════════════════════════════════════════════════

def train_model():  # Définit la fonction principale d'entraînement (DOIT être dans une fonction sous Windows)
    """
    Fonction principale d'entraînement.
    DOIT être dans une fonction pour éviter les erreurs Windows !
    """
    global best_val_acc, patience_counter  # Déclare qu'on va modifier ces variables globales (définies plus haut)
    
    print("\n🚀 Début de l'entraînement...\n")  # Affiche un message de démarrage
    
    for epoch in range(NUM_EPOCHS):  # Boucle sur chaque epoch (0 à 49 si NUM_EPOCHS=50)
        
        # ─────────────────────────────────────────────────────────────
        # 🔓 FINE-TUNING PROGRESSIF
        # ─────────────────────────────────────────────────────────────
        
        if epoch == 10:  # À la 11ème epoch (epoch commence à 0)
            print("🔓 DÉGEL des 2 derniers blocs EfficientNet")  # Message informatif
            for param in model.features[-2:].parameters():  # Boucle sur les paramètres des 2 derniers blocs du backbone EfficientNet
                param.requires_grad = True  # Active le calcul des gradients = permet de mettre à jour ces poids lors du backpropagation
            for g in optimizer.param_groups:  # Boucle sur les groupes de paramètres de l'optimiseur
                g['lr'] = LR / 10  # Divise le learning rate par 10 (fine-tuning plus doux)
        
        if epoch == 20:  # À la 21ème epoch
            print("🔓 DÉGEL de TOUT le modèle")  # Message informatif
            for param in model.features.parameters():  # Boucle sur TOUS les paramètres du backbone EfficientNet
                param.requires_grad = True  # Active le calcul des gradients pour tout le backbone
            for g in optimizer.param_groups:  # Boucle sur les groupes de paramètres
                g['lr'] = LR / 20  # Divise le learning rate par 20 (fine-tuning encore plus doux)
        
        # ─────────────────────────────────────────────────────────────
        # 🏋️ PHASE D'ENTRAÎNEMENT
        # ─────────────────────────────────────────────────────────────
        
        model.train()  # Passe le modèle en mode entraînement (active dropout, batch normalization en mode train, etc.)
        running_loss = 0.0  # Initialise la loss cumulée à 0
        correct = 0  # Initialise le compteur de prédictions correctes à 0
        total = 0  # Initialise le compteur total d'images à 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):  # Boucle sur chaque batch du train_loader. enumerate() donne aussi l'index du batch
            images, labels = images.to(device), labels.to(device)  # Déplace les images et labels sur le bon appareil (GPU ou CPU)
            
            optimizer.zero_grad()  # Remet les gradients à zéro (sinon PyTorch les accumule)
            outputs = model(images)  # Forward pass : passe les images dans le modèle pour obtenir les prédictions
            loss = criterion(outputs, labels)  # Calcule la loss (erreur) entre les prédictions et les vraies étiquettes
            loss.backward()  # Backward pass : calcule les gradients par rétropropagation
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Clipping des gradients : limite leur norme à 1.0 pour éviter les explosions de gradients
            optimizer.step()  # Met à jour les poids du modèle selon les gradients et le learning rate
            
            running_loss += loss.item() * images.size(0)  # Ajoute la loss de ce batch à la loss totale. loss.item() = valeur scalaire, images.size(0) = nombre d'images dans le batch
            preds = outputs.argmax(dim=1)  # Prend l'index de la classe avec la probabilité la plus élevée (= prédiction finale)
            correct += (preds == labels).sum().item()  # Compte combien de prédictions sont correctes dans ce batch
            total += labels.size(0)  # Ajoute le nombre d'images de ce batch au total
        
        scheduler.step()  # Met à jour le learning rate selon le scheduler (cycle cosinus)
        
        train_loss = running_loss / len(train_dataset)  # Calcule la loss moyenne sur tout le dataset d'entraînement
        train_acc = 100 * correct / total  # Calcule l'accuracy en % sur l'entraînement
        
        # ─────────────────────────────────────────────────────────────
        # ✅ PHASE DE VALIDATION
        # ─────────────────────────────────────────────────────────────
        
        model.eval()  # Passe le modèle en mode évaluation (désactive dropout, batch norm en mode eval, etc.)
        val_correct = 0  # Initialise le compteur de prédictions correctes en validation
        val_total = 0  # Initialise le compteur total d'images en validation
        val_loss = 0.0  # Initialise la loss de validation
        
        with torch.no_grad():  # Désactive le calcul des gradients (pas besoin en validation, ça économise de la mémoire et accélère)
            for images, labels in val_loader:  # Boucle sur chaque batch de validation
                images, labels = images.to(device), labels.to(device)  # Déplace sur le bon appareil
                outputs = model(images)  # Forward pass (prédictions)
                loss = criterion(outputs, labels)  # Calcule la loss
                val_loss += loss.item() * images.size(0)  # Accumule la loss
                
                preds = outputs.argmax(dim=1)  # Prédictions finales
                val_correct += (preds == labels).sum().item()  # Compte les bonnes prédictions
                val_total += labels.size(0)  # Compte le total d'images
        
        val_loss = val_loss / len(val_dataset)  # Loss moyenne sur la validation
        val_acc = 100 * val_correct / val_total  # Accuracy en % sur la validation
        
        # ─────────────────────────────────────────────────────────────
        # 📊 AFFICHAGE
        # ─────────────────────────────────────────────────────────────
        
        print(  # Affiche les métriques de cet epoch
            f"Epoch [{epoch+1}/{NUM_EPOCHS}] "  # Numéro de l'epoch (epoch+1 car epoch commence à 0)
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "  # Loss et accuracy d'entraînement (.4f = 4 décimales, .2f = 2 décimales)
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "  # Loss et accuracy de validation
            f"LR: {optimizer.param_groups[0]['lr']:.6f}"  # Learning rate actuel (.6f = 6 décimales)
        )
        
        # ─────────────────────────────────────────────────────────────
        # 💾 SAUVEGARDE
        # ─────────────────────────────────────────────────────────────
        
        if val_acc > best_val_acc:  # Si l'accuracy de validation est meilleure que le précédent record
            best_val_acc = val_acc  # Met à jour le record
            patience_counter = 0  # Remet le compteur de patience à 0 (on a une amélioration !)
            
            torch.save({  # Sauvegarde le modèle dans un fichier .pth
                'epoch': epoch,  # Numéro de l'epoch
                'model_state_dict': model.state_dict(),  # Tous les poids du modèle
                'optimizer_state_dict': optimizer.state_dict(),  # État de l'optimiseur (learning rate, momentum, etc.)
                'val_acc': val_acc,  # Accuracy de validation
                'class_names': train_dataset.classes  # Noms des classes (utile pour l'inférence plus tard)
            }, "best_manchot_model_18.pth")  # Nom du fichier de sauvegarde
            
            print(f"   ✅ Nouveau meilleur modèle sauvegardé ! (Val Acc: {val_acc:.2f}%)")  # Message de confirmation
        else:  # Si pas d'amélioration
            patience_counter += 1  # Incrémente le compteur de patience
            if patience_counter >= patience:  # Si on a attendu trop longtemps sans amélioration (10 epochs)
                print(f"\n⏹️  Early stopping à l'epoch {epoch+1}")  # Message d'arrêt anticipé
                print(f"   Le modèle ne s'améliore plus depuis {patience} epochs")  # Explication
                break  # Sort de la boucle for = arrête l'entraînement
    
    print(f"\n🎉 Entraînement terminé !")  # Message final
    print(f"🏆 Meilleure validation accuracy : {best_val_acc:.2f}%")  # Affiche le meilleur score obtenu


# ═══════════════════════════════════════════════════════════════════════
# 🪟 PROTECTION WINDOWS - OBLIGATOIRE !
# ═══════════════════════════════════════════════════════════════════════
# Cette ligne est CRUCIALE sous Windows pour éviter les erreurs de multiprocessing

if __name__ == '__main__':  # Vérifie si ce script est exécuté directement (pas importé). OBLIGATOIRE sous Windows !
    train_model()  # Lance la fonction d'entraînement