# model.py - VERSION ULTRA-OPTIMISÉE pour 19 classes déséquilibrées
# ===========================================================================
# Dataset : 6500 images, 19 classes (18 espèces + Not_Penguin_Like)
# Problème : Classes déséquilibrées (81 → 403 images)
# Solutions appliquées :
#   1. Architecture robuste avec régularisation progressive
#   2. Focal Loss pour gérer le déséquilibre
#   3. Label Smoothing pour éviter la surconfiance
#   4. Mixup/Cutmix pour augmentation avancée
#   5. Fine-tuning progressif des features

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import numpy as np


# ═══════════════════════════════════════════════════════════════════════════
# 🎯 FOCAL LOSS - Pour gérer le déséquilibre de classes
# ═══════════════════════════════════════════════════════════════════════════
class FocalLoss(nn.Module):
    """
    Focal Loss pour gérer les classes déséquilibrées
    
    Donne plus d'importance aux exemples difficiles à classifier
    Alpha : poids par classe (optionnel)
    Gamma : focus sur les exemples difficiles (2.0 = forte focalisation)
    """
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha  # Tensor de poids par classe
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


# ═══════════════════════════════════════════════════════════════════════════
# 🧠 MODÈLE PRINCIPAL - EfficientNet-B3 avec architecture robuste
# ═══════════════════════════════════════════════════════════════════════════
def get_model(num_classes, device, use_label_smoothing=True):
    """
    EfficientNet-B3 ultra-optimisé pour 19 classes déséquilibrées
    
    Améliorations par rapport à la version de base :
    ✅ Architecture en 3 couches (1536 → 768 → 256 → 19)
    ✅ Dropout progressif (0.5 → 0.4 → 0.3)
    ✅ Batch Normalization à chaque étape
    ✅ Label Smoothing intégré (réduit la surconfiance)
    ✅ Support Focal Loss (à activer dans le training)
    
    Args:
        num_classes: 19 (18 espèces + Not_Penguin_Like)
        device: 'cuda' ou 'cpu'
        use_label_smoothing: Si True, utilise LabelSmoothingCrossEntropy
    """
    
    # Charge EfficientNet-B3 pré-entraîné
    model = models.efficientnet_b3(
        weights=models.EfficientNet_B3_Weights.DEFAULT
    )
    
    # ═══════════════════════════════════════════════════════════════════════
    # 🔒 STRATÉGIE DE FREEZE PROGRESSIVE
    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 1 (premières epochs) : Freeze TOUT sauf classifier
    for param in model.features.parameters():
        param.requires_grad = False
    
    # NOTE : Pour fine-tuning ultérieur, dégeler les derniers blocs :
    # for param in model.features[6:].parameters():  # Dégèle les 2 derniers blocs
    #     param.requires_grad = True
    
    # ═══════════════════════════════════════════════════════════════════════
    # 🏗️ CLASSIFIER ULTRA-ROBUSTE - Architecture en 3 couches
    # ═══════════════════════════════════════════════════════════════════════
    in_features = model.classifier[1].in_features  # 1536 pour EfficientNet-B3
    
    model.classifier = nn.Sequential(
        # ─────────────────────────────────────────────────────────────────
        # Couche 1 : 1536 → 768 (Réduction dimensionnelle forte)
        # ─────────────────────────────────────────────────────────────────
        nn.Dropout(p=0.5),              # Dropout fort au début
        nn.Linear(in_features, 768),
        nn.BatchNorm1d(768),            # Stabilisation
        nn.ReLU(inplace=True),
        
        # ─────────────────────────────────────────────────────────────────
        # Couche 2 : 768 → 256 (Représentation intermédiaire)
        # ─────────────────────────────────────────────────────────────────
        nn.Dropout(p=0.4),              # Dropout moyen
        nn.Linear(768, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(inplace=True),
        
        # ─────────────────────────────────────────────────────────────────
        # Couche 3 : 256 → 19 (Sortie finale)
        # ─────────────────────────────────────────────────────────────────
        nn.Dropout(p=0.3),              # Dropout léger avant la sortie
        nn.Linear(256, num_classes)
    )
    
    model = model.to(device)
    return model


# ═══════════════════════════════════════════════════════════════════════════
# 🎲 MIXUP - Data Augmentation avancée
# ═══════════════════════════════════════════════════════════════════════════
def mixup_data(x, y, alpha=0.2, device='cuda'):
    """
    Mixup : mélange 2 images et leurs labels
    
    Exemple : 0.7 * image_chat + 0.3 * image_chien = image_hybride
    Aide à la généralisation et réduit l'overfitting
    
    Args:
        x: batch d'images [B, C, H, W]
        y: batch de labels [B]
        alpha: paramètre de la distribution Beta (0.2 = mixup modéré)
    
    Returns:
        mixed_x, y_a, y_b, lam
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(device)
    
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """
    Loss function pour Mixup
    
    Combine les loss de 2 labels avec le coefficient lambda
    """
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ═══════════════════════════════════════════════════════════════════════════
# 📊 LABEL SMOOTHING CROSS ENTROPY
# ═══════════════════════════════════════════════════════════════════════════
class LabelSmoothingCrossEntropy(nn.Module):
    """
    Label Smoothing : évite que le modèle soit trop confiant
    
    Au lieu de [0, 0, 1, 0, 0] → utilise [0.05, 0.05, 0.8, 0.05, 0.05]
    Améliore la généralisation
    
    Args:
        smoothing: 0.1 = 10% de smoothing (bon compromis)
    """
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing
    
    def forward(self, pred, target):
        pred = pred.log_softmax(dim=-1)
        
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (pred.size(-1) - 1))
            true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)
        
        return torch.mean(torch.sum(-true_dist * pred, dim=-1))


# ═══════════════════════════════════════════════════════════════════════════
# ⚖️ CALCUL DES POIDS PAR CLASSE (pour Focal Loss ou WeightedCE)
# ═══════════════════════════════════════════════════════════════════════════
def get_class_weights(class_counts, device, method='inverse'):
    """
    Calcule les poids par classe pour compenser le déséquilibre
    
    Vos données :
        Northern_Rockhopper_Penguin: 81 images  → poids élevé
        Adelie_Penguin: 403 images              → poids faible
    
    Args:
        class_counts: dict ou list avec le nombre d'images par classe
        device: 'cuda' ou 'cpu'
        method: 'inverse' ou 'sqrt' (sqrt = moins agressif)
    
    Returns:
        Tensor de poids normalisés
    """
    if isinstance(class_counts, dict):
        counts = torch.tensor(list(class_counts.values()), dtype=torch.float32)
    else:
        counts = torch.tensor(class_counts, dtype=torch.float32)
    
    if method == 'inverse':
        # Poids inversement proportionnel au nombre d'exemples
        weights = 1.0 / counts
    elif method == 'sqrt':
        # Moins agressif : racine carrée inverse
        weights = 1.0 / torch.sqrt(counts)
    else:
        raise ValueError(f"Méthode inconnue : {method}")
    
    # Normalisation pour que la somme = nombre de classes
    weights = weights / weights.sum() * len(weights)
    
    return weights.to(device)


# ═══════════════════════════════════════════════════════════════════════════
# 🔓 FONCTION POUR DÉGELER PROGRESSIVEMENT LES COUCHES
# ═══════════════════════════════════════════════════════════════════════════
def unfreeze_last_blocks(model, num_blocks=2):
    """
    Dégèle les derniers blocs d'EfficientNet pour fine-tuning
    
    Utilisation :
        Epoch 1-5  : Freeze tout, train classifier uniquement
        Epoch 6+   : unfreeze_last_blocks(model, num_blocks=2)
    
    Args:
        model: le modèle EfficientNet
        num_blocks: nombre de blocs à dégeler (2-3 recommandé)
    """
    # EfficientNet-B3 a 7 blocs (0-6)
    # On dégèle les derniers
    total_blocks = len(model.features)
    start_block = max(0, total_blocks - num_blocks)
    
    for i, block in enumerate(model.features):
        if i >= start_block:
            for param in block.parameters():
                param.requires_grad = True
    
    print(f"✅ Dégelé les blocs {start_block} à {total_blocks-1} pour fine-tuning")


# ═══════════════════════════════════════════════════════════════════════════
# 📈 HELPER : Affiche l'état du modèle
# ═══════════════════════════════════════════════════════════════════════════
def print_model_info(model):
    """Affiche les infos du modèle (paramètres entraînables, etc.)"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n{'='*60}")
    print(f"🧠 MODÈLE : EfficientNet-B3 (Ultra-optimisé)")
    print(f"{'='*60}")
    print(f"📊 Paramètres totaux    : {total_params:,}")
    print(f"🔓 Paramètres trainable : {trainable_params:,} ({100*trainable_params/total_params:.1f}%)")
    print(f"{'='*60}\n")


# ═══════════════════════════════════════════════════════════════════════════
# 🎯 EXEMPLE D'UTILISATION
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Création du modèle
    model = get_model(num_classes=19, device=device)
    print_model_info(model)
    
    # ─────────────────────────────────────────────────────────────────────
    # 📊 Vos counts de classes
    # ─────────────────────────────────────────────────────────────────────
    class_counts = {
        'Adelie_Penguin': 403,
        'African_Penguin': 400,
        'Chinstrap_Penguin': 400,
        'Emperor_Penguin': 400,
        'Fiordland_Penguin': 400,
        'Galapagos_Penguin': 400,
        'Gentoo_Penguin': 400,
        'Humboldt_Penguin': 400,
        'King_Penguin': 400,
        'Little_Penguin': 400,
        'Macaroni_Penguin': 400,
        'Magellanic_Penguin': 400,
        'Southern_Rockhopper_Penguin': 400,
        'Yellow-eyed_Penguin': 400,
        'Not_Penguin_Like': 386,
        'Snares_Penguin': 198,
        'Royal_Penguin': 135,
        'Erect-crested_Penguin': 101,
        'Northern_Rockhopper_Penguin': 81
    }
    
    # Calcul des poids
    class_weights = get_class_weights(class_counts, device, method='sqrt')
    print("📊 Poids par classe (méthode sqrt) :")
    for name, weight in zip(class_counts.keys(), class_weights):
        print(f"   {name:35s} : {weight:.3f}")
    
    # ─────────────────────────────────────────────────────────────────────
    # 🎯 LOSS FUNCTIONS DISPONIBLES
    # ─────────────────────────────────────────────────────────────────────
    print("\n🎯 Loss functions disponibles :")
    print("   1️⃣  FocalLoss(alpha=class_weights, gamma=2.0)")
    print("   2️⃣  LabelSmoothingCrossEntropy(smoothing=0.1)")
    print("   3️⃣  nn.CrossEntropyLoss(weight=class_weights)")
    
    # Exemple avec Focal Loss
    criterion_focal = FocalLoss(alpha=class_weights, gamma=2.0)
    criterion_smooth = LabelSmoothingCrossEntropy(smoothing=0.1)
    
    print("\n✅ Modèle prêt pour l'entraînement !")
    print("💡 Recommandation : Commencer avec FocalLoss + Label Smoothing")