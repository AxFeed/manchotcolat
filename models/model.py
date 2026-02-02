# model.py - VERSION OPTIMISÉE pour 18 espèces
# ==================================================
# Améliorations : Dropout plus fort, architecture plus robuste

import torch
import torch.nn as nn
from torchvision import models

def get_model(num_classes, device):
    """
    Crée un EfficientNet-B3 optimisé pour 18 classes de manchots
    
    Améliorations par rapport à la version de base :
    - Dropout augmenté de 0.3 à 0.5 (réduit l'overfitting)
    - Couche intermédiaire pour plus de capacité d'apprentissage
    - Batch Normalization pour stabiliser l'entraînement
    """
    
    # Charge EfficientNet-B3 pré-entraîné sur ImageNet
    model = models.efficientnet_b3(
        weights=models.EfficientNet_B3_Weights.DEFAULT
    )

    # Gèle TOUTES les features au début (transfer learning progressif)
    for param in model.features.parameters():
        param.requires_grad = False

    # ═══════════════════════════════════════════════════════════════
    # 🧠 CLASSIFIER AMÉLIORÉ - Plus robuste pour 18 classes
    # ═══════════════════════════════════════════════════════════════
    
    in_features = model.classifier[1].in_features  # 1536 pour EfficientNet-B3
    
    # NOUVEAU : Classifier en plusieurs couches au lieu d'une seule
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.5),  # ⬅️ Dropout augmenté (était 0.3 par défaut)
        nn.Linear(in_features, 512),  # ⬅️ Couche intermédiaire pour plus de capacité
        nn.BatchNorm1d(512),  # ⬅️ Normalisation pour stabiliser
        nn.ReLU(),  # Fonction d'activation
        nn.Dropout(p=0.4),  # ⬅️ Encore du dropout
        nn.Linear(512, num_classes)  # ⬅️ Couche finale vers les 18 classes
    )

    model = model.to(device)
    return model


def get_model_simple(num_classes, device):
    """
    Version simple du modèle (comme avant mais avec dropout augmenté)
    
    Utilisez cette version si la version complexe overfit trop
    """
    model = models.efficientnet_b3(
        weights=models.EfficientNet_B3_Weights.DEFAULT
    )

    for param in model.features.parameters():
        param.requires_grad = False

    in_features = model.classifier[1].in_features
    
    # Classifier simple avec juste plus de dropout
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.5),  # ⬅️ Augmenté de 0.3 à 0.5
        nn.Linear(in_features, num_classes)
    )

    model = model.to(device)
    return model