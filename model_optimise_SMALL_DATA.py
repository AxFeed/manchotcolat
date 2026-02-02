# model_optimise_SMALL_DATA.py
# ========================================
# VERSION SPÉCIALE pour 80 images/espèce (18 classes)
# 
# Différences avec la version normale :
# - EfficientNet-B0 au lieu de B3 (moins de paramètres)
# - Dropout TRÈS élevé (0.7)
# - Architecture plus simple

import torch
import torch.nn as nn
from torchvision import models

def get_model(num_classes, device):
    """
    Modèle optimisé pour TRÈS PEU de données (80 images/classe)
    
    Changements par rapport à la version standard :
    1. EfficientNet-B0 au lieu de B3 (5M vs 12M paramètres)
    2. Dropout ultra-élevé (0.7 au lieu de 0.5)
    3. Architecture plus simple (évite l'overfitting)
    """
    
    # ⬅️ CHANGEMENT : B0 au lieu de B3 (modèle plus petit)
    print("⚠️  Mode SMALL DATA détecté")
    print("   → Utilisation d'EfficientNet-B0 (5M paramètres)")
    
    model = models.efficientnet_b0(
        weights=models.EfficientNet_B0_Weights.DEFAULT
    )

    # Gèle TOUTES les features (on ne dégelera JAMAIS avec si peu de données)
    for param in model.features.parameters():
        param.requires_grad = False
    
    print("   → Backbone COMPLÈTEMENT gelé (pas de fine-tuning)")

    # ═══════════════════════════════════════════════════════════════
    # 🧠 CLASSIFIER ULTRA-RÉGULARISÉ
    # ═══════════════════════════════════════════════════════════════
    
    in_features = model.classifier[1].in_features  # 1280 pour B0
    
    # Architecture SIMPLE avec régularisation MAXIMALE
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.7),  # ⬅️ Dropout ULTRA-élevé (au lieu de 0.5)
        nn.Linear(in_features, num_classes)
    )
    
    print(f"   → Dropout = 0.7 (ultra-régularisé)")
    print(f"   → Classifier : {in_features} → {num_classes}")

    model = model.to(device)
    
    # Compte les paramètres entraînables
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    
    print(f"   → Paramètres entraînables : {trainable:,} / {total:,}")
    print(f"   → Ratio données/paramètres : {1440 / trainable:.4f}")
    
    return model


def get_model_alternative(num_classes, device):
    """
    Version alternative avec une couche intermédiaire
    
    Testez les deux versions et gardez la meilleure !
    """
    model = models.efficientnet_b0(
        weights=models.EfficientNet_B0_Weights.DEFAULT
    )

    for param in model.features.parameters():
        param.requires_grad = False

    in_features = model.classifier[1].in_features
    
    # Avec couche intermédiaire mais dropout maximal
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.7),
        nn.Linear(in_features, 256),  # Petite couche intermédiaire
        nn.BatchNorm1d(256),
        nn.ReLU(),
        nn.Dropout(p=0.6),
        nn.Linear(256, num_classes)
    )

    model = model.to(device)
    return model
