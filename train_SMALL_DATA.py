# train_SMALL_DATA.py
# ========================================
# VERSION SPÉCIALE pour 80 images/espèce (18 classes)
# 
# Optimisations pour très peu de données :
# - Augmentation ULTRA-agressive
# - Régularisation maximale
# - Epochs réduits (30 au lieu de 100)
# - Pas de fine-tuning du backbone
# - Mixup systématique

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from model_optimise_SMALL_DATA import get_model
from collections import Counter
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from PIL import ImageFilter
import random
import numpy as np

# ═══════════════════════════════════════════════════════════════════════
# 🎮 CONFIGURATION POUR SMALL DATA
# ═══════════════════════════════════════════════════════════════════════

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🖥️  Utilisation de : {device}")

# ⬅️ Hyperparamètres adaptés pour PEU DE DONNÉES
BATCH_SIZE = 16  # ⬅️ Plus petit (au lieu de 64)
NUM_EPOCHS = 30  # ⬅️ Réduit (au lieu de 100) pour éviter overfitting
LR = 5e-5  # ⬅️ Plus petit (au lieu de 1e-4)
WEIGHT_DECAY = 1e-3  # ⬅️ Plus fort (au lieu de 1e-4)
MIXUP_ALPHA = 0.6  # ⬅️ Plus fort (au lieu de 0.4)

print(f"\n⚠️  MODE SMALL DATA ACTIVÉ")
print(f"📊 Configuration adaptée à 80 images/classe :")
print(f"   Batch size: {BATCH_SIZE} (petit pour éviter overfitting)")
print(f"   Epochs: {NUM_EPOCHS} (réduit)")
print(f"   Learning rate: {LR} (très petit)")
print(f"   Weight decay: {WEIGHT_DECAY} (fort)")
print(f"   Mixup alpha: {MIXUP_ALPHA} (agressif)")

# ═══════════════════════════════════════════════════════════════════════
# 🖼️  AUGMENTATION ULTRA-ULTRA-AGRESSIVE
# ═══════════════════════════════════════════════════════════════════════
# Avec si peu de données, on doit créer BEAUCOUP de variations !

class RandomGaussianBlur:
    def __init__(self, p=0.5):
        self.p = p
    
    def __call__(self, img):
        if random.random() < self.p:
            radius = random.uniform(0.1, 2.0)
            return img.filter(ImageFilter.GaussianBlur(radius))
        return img

class RandomGaussianNoise:
    """Ajoute du bruit gaussien"""
    def __init__(self, p=0.3):
        self.p = p
    
    def __call__(self, img):
        if random.random() < self.p:
            img_array = np.array(img).astype(np.float32)
            noise = np.random.normal(0, 10, img_array.shape)
            img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
            return Image.fromarray(img_array)
        return img

train_transform = transforms.Compose([
    transforms.Resize((300, 300)),
    
    # ⬅️ AUGMENTATIONS ULTRA-AGRESSIVES
    transforms.RandomResizedCrop((224, 224), scale=(0.5, 1.0)),  # ⬅️ Zoom 50-100%
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.2),  # ⬅️ NOUVEAU
    transforms.RandomRotation(40),  # ⬅️ ±40° au lieu de ±30°
    
    transforms.ColorJitter(
        brightness=0.5,  # ⬅️ Augmenté
        contrast=0.5,
        saturation=0.5,
        hue=0.2
    ),
    
    transforms.RandomAffine(
        degrees=0,
        translate=(0.2, 0.2),  # ⬅️ ±20%
        scale=(0.8, 1.2),      # ⬅️ 80-120%
        shear=15               # ⬅️ Augmenté
    ),
    
    transforms.RandomPerspective(distortion_scale=0.3, p=0.4),  # ⬅️ Augmenté
    RandomGaussianBlur(p=0.4),  # ⬅️ Augmenté
    transforms.RandomGrayscale(p=0.15),  # ⬅️ Augmenté
    
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    
    transforms.RandomErasing(p=0.4, scale=(0.02, 0.2))  # ⬅️ Augmenté
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

print(f"\n🖼️  Augmentation ULTRA-agressive activée")
print(f"   → 12 transformations différentes")
print(f"   → Zoom : 50-100% (très variable)")
print(f"   → Rotation : ±40°")

# ═══════════════════════════════════════════════════════════════════════
# 📂 CHARGEMENT DES DONNÉES
# ═══════════════════════════════════════════════════════════════════════

train_dataset = datasets.ImageFolder("dataset/train", transform=train_transform)
val_dataset = datasets.ImageFolder("dataset/val", transform=val_transform)

num_classes = len(train_dataset.classes)
total_train = len(train_dataset)
total_val = len(val_dataset)

print(f"\n📦 Dataset chargé :")
print(f"   Classes : {num_classes}")
print(f"   Train : {total_train} images ({total_train/num_classes:.0f} par classe)")
print(f"   Val : {total_val} images ({total_val/num_classes:.0f} par classe)")

# Alerte si trop peu de données
if total_train / num_classes < 50:
    print(f"\n⚠️  ATTENTION : Très peu de données par classe !")
    print(f"   → {total_train/num_classes:.0f} images/classe en train")
    print(f"   → Risque d'overfitting élevé")
    print(f"   → Accuracy maximale attendue : 70-75%")

# ═══════════════════════════════════════════════════════════════════════
# ⚖️  GESTION DU DÉSÉQUILIBRE
# ═══════════════════════════════════════════════════════════════════════

class_counts = Counter([label for _, label in train_dataset.samples])
print(f"\n📊 Répartition des classes :")

min_count = min(class_counts.values())
max_count = max(class_counts.values())
print(f"   Min : {min_count} images")
print(f"   Max : {max_count} images")
print(f"   Ratio : {max_count/min_count:.1f}x")

class_weights = {cls: 1.0 / count for cls, count in class_counts.items()}
sample_weights = [class_weights[label] for _, label in train_dataset.samples]

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

# ═══════════════════════════════════════════════════════════════════════
# 🔄 DATA LOADERS
# ═══════════════════════════════════════════════════════════════════════

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=0,
    pin_memory=False
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=False
)

print(f"\n🔄 DataLoaders créés")
print(f"   Batches train : {len(train_loader)}")
print(f"   Batches val : {len(val_loader)}")

# ═══════════════════════════════════════════════════════════════════════
# 🧠 MODÈLE OPTIMISÉ POUR SMALL DATA
# ═══════════════════════════════════════════════════════════════════════

model = get_model(num_classes, device)

# ═══════════════════════════════════════════════════════════════════════
# 📉 LOSS, OPTIMIZER, SCHEDULER
# ═══════════════════════════════════════════════════════════════════════

class_weights_tensor = torch.tensor(
    [1.0 / class_counts[i] for i in range(num_classes)],
    dtype=torch.float
).to(device)

# ⬅️ Label smoothing FORT (0.15 au lieu de 0.1)
criterion = nn.CrossEntropyLoss(weight=class_weights_tensor, label_smoothing=0.15)

optimizer = optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)

# Scheduler plus doux
scheduler = CosineAnnealingWarmRestarts(
    optimizer,
    T_0=10,
    T_mult=1,
    eta_min=1e-7
)

print(f"\n📉 Loss et optimizer :")
print(f"   Label smoothing : 0.15 (fort)")
print(f"   Weight decay : {WEIGHT_DECAY} (fort)")

# ═══════════════════════════════════════════════════════════════════════
# 🔥 MIXUP
# ═══════════════════════════════════════════════════════════════════════

def mixup_data(x, y, alpha=0.6):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)

    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

# ═══════════════════════════════════════════════════════════════════════
# 🛑 EARLY STOPPING AGRESSIF
# ═══════════════════════════════════════════════════════════════════════

best_val_acc = 0.0
patience = 8  # ⬅️ Patience réduite (au lieu de 15)
patience_counter = 0

print(f"\n🛑 Early stopping : patience = {patience} (agressif)")

# ═══════════════════════════════════════════════════════════════════════
# 🏋️ FONCTION D'ENTRAÎNEMENT POUR SMALL DATA
# ═══════════════════════════════════════════════════════════════════════

def train_model():
    global best_val_acc, patience_counter
    
    print("\n" + "="*70)
    print("🚀 ENTRAÎNEMENT MODE SMALL DATA")
    print("="*70)
    print("⚠️  Stratégie adaptée à 80 images/classe :")
    print("   → Augmentation ultra-agressive")
    print("   → Mixup systématique (70% du temps)")
    print("   → Backbone complètement gelé")
    print("   → Régularisation maximale")
    print("="*70 + "\n")
    
    for epoch in range(NUM_EPOCHS):
        
        # ⬅️ PAS DE FINE-TUNING avec si peu de données !
        # Le backbone reste COMPLÈTEMENT gelé tout le temps
        
        # ─────────────────────────────────────────────────────────────
        # 🏋️ PHASE D'ENTRAÎNEMENT avec MIXUP SYSTÉMATIQUE
        # ─────────────────────────────────────────────────────────────
        
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            # ⬅️ MIXUP 70% du temps (au lieu de 50%)
            use_mixup = random.random() < 0.7
            if use_mixup:
                images, labels_a, labels_b, lam = mixup_data(images, labels, MIXUP_ALPHA)
            
            optimizer.zero_grad()
            outputs = model(images)
            
            if use_mixup:
                loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
            else:
                loss = criterion(outputs, labels)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            
            # Accuracy (approximatif si mixup)
            preds = outputs.argmax(dim=1)
            if not use_mixup:
                correct += (preds == labels).sum().item()
                total += labels.size(0)
            else:
                correct += ((preds == labels_a).float() * lam + 
                           (preds == labels_b).float() * (1 - lam)).sum().item()
                total += labels.size(0)
        
        scheduler.step()
        
        train_loss = running_loss / len(train_dataset)
        train_acc = 100 * correct / total
        
        # ─────────────────────────────────────────────────────────────
        # ✅ PHASE DE VALIDATION
        # ─────────────────────────────────────────────────────────────
        
        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0.0
        
        with torch.no_grad():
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
        
        # Calcul de l'overfitting
        overfitting = train_acc - val_acc
        
        # ─────────────────────────────────────────────────────────────
        # 📊 AFFICHAGE
        # ─────────────────────────────────────────────────────────────
        
        progress = (epoch + 1) / NUM_EPOCHS
        bar_length = 20
        filled = int(bar_length * progress)
        bar = "█" * filled + "░" * (bar_length - filled)
        
        # Emoji pour l'overfitting
        if overfitting < 10:
            emoji = "🟢"
        elif overfitting < 20:
            emoji = "🟡"
        else:
            emoji = "🔴"
        
        print(
            f"[{epoch+1:2d}/{NUM_EPOCHS}] {bar} "
            f"Train:{train_acc:5.1f}% Val:{val_acc:5.1f}% "
            f"Overfit:{overfitting:+5.1f}%{emoji} "
            f"Loss:{val_loss:.4f}"
        )
        
        # ─────────────────────────────────────────────────────────────
        # 💾 SAUVEGARDE
        # ─────────────────────────────────────────────────────────────
        
        if val_acc > best_val_acc:
            improvement = val_acc - best_val_acc
            best_val_acc = val_acc
            patience_counter = 0
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'train_acc': train_acc,
                'class_names': train_dataset.classes,
                'num_classes': num_classes,
                'total_images': len(train_dataset) + len(val_dataset)
            }, "best_manchot_SMALL_DATA.pth")
            
            print(f"         🎯 RECORD ! +{improvement:.2f}% → {val_acc:.2f}%")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n{'='*70}")
                print(f"⏹️  EARLY STOPPING (epoch {epoch+1})")
                print(f"   Pas d'amélioration depuis {patience} epochs")
                print(f"{'='*70}")
                break
    
    print(f"\n{'='*70}")
    print(f"🎉 ENTRAÎNEMENT TERMINÉ")
    print(f"{'='*70}")
    print(f"🏆 Meilleure val acc : {best_val_acc:.2f}%")
    
    # Évaluation du résultat
    if best_val_acc >= 75:
        print(f"🌟 EXCELLENT ! Avec seulement 80 images/classe, c'est un exploit !")
    elif best_val_acc >= 70:
        print(f"✅ TRÈS BON ! C'est dans la norme pour si peu de données.")
    elif best_val_acc >= 65:
        print(f"👍 CORRECT. Collectez plus de données pour améliorer.")
    else:
        print(f"⚠️  Modeste. Vérifiez la qualité de vos images.")
    
    print(f"\n💾 Modèle : best_manchot_SMALL_DATA.pth")
    print(f"\n💡 Pour améliorer :")
    print(f"   1. Collectez 150-200 images/classe (le plus efficace)")
    print(f"   2. Lancez confusion_matrix_analyzer.py")
    print(f"   3. Collectez plus d'images pour les classes difficiles")


# ═══════════════════════════════════════════════════════════════════════
# 🪟 PROTECTION WINDOWS
# ═══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    train_model()
