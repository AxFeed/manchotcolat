# train_gtx1650_compatible.py - VERSION CORRIGÉE
# ===========================================================================
# Optimisé pour GTX 1650 (4GB VRAM)
# CORRECTIONS :
#   ✅ Fix: "does not require grad" - freeze backbone correctement
#   ✅ Fix: FutureWarning autocast
#   ✅ Supporte tous les modèles timm (head, classifier, fc)
# ===========================================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
import time
import copy
from pathlib import Path
import json
from collections import Counter
import numpy as np

# Compatibilité AMP corrigée
try:
    from torch.cuda.amp import autocast, GradScaler
    USE_NEW_AUTOCAST = False
except ImportError:
    from torch.amp import autocast, GradScaler
    USE_NEW_AUTOCAST = True

# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURATION OPTIMISÉE GTX 1650 (4GB VRAM)
# ═══════════════════════════════════════════════════════════════════════════
CONFIG = {
    'train_dir': 'dataset/train',
    'val_dir': 'dataset/val',
    'save_path': 'best_penguin_gtx1650.pth',
    
    # 🎯 CHANGEZ ICI LE MODÈLE
    # Options recommandées GTX 1650 :
    #   - 'mobilenetv3_large_100.ra_in1k'                        (rapide, 80-87%)
    #   - 'swin_tiny_patch4_window7_224.ms_in22k_ft_in1k'       (bon, 88-93%)
    #   - 'tf_efficientnet_b3.aa_in1k'                          (très bon, 85-90%)
    #   - 'convnext_tiny.fb_in22k_ft_in1k'                      (moderne, 86-91%)
    'model_name': 'swin_tiny_patch4_window7_224.ms_in22k_ft_in1k',
    
    'batch_size': 16,
    'gradient_accumulation': 8,  # Effective batch = 128
    'image_size': 224,           # Ajuster selon modèle (224 pour Swin/ConvNeXt)
    'num_epochs': 70,
    'learning_rate': 2e-4,
    'weight_decay': 0.05,
    'warmup_epochs': 5,
    
    'label_smoothing': 0.1,
    'use_gradient_checkpointing': True,
    
    'freeze_backbone_epochs': 5,  # 0 = pas de freeze
    
    'patience': 15,
    'min_delta': 0.001,
    
    'use_amp': True,
    'use_channels_last': True,
    
    'pin_memory': True,
    'num_workers': 4,
    'prefetch_factor': 2,
    'persistent_workers': True,
    
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
}

# ═══════════════════════════════════════════════════════════════════════════
# AUGMENTATIONS
# ═══════════════════════════════════════════════════════════════════════════
train_transform = transforms.Compose([
    transforms.Resize(224),
    transforms.RandomResizedCrop(CONFIG['image_size'], scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.TrivialAugmentWide(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.25),
])

val_transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(CONFIG['image_size']),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ═══════════════════════════════════════════════════════════════════════════
# CRÉATION DU MODÈLE - VERSION CORRIGÉE
# ═══════════════════════════════════════════════════════════════════════════
def create_model(num_classes, config):
    print(f"\n🧠 Création du modèle {config['model_name']}...")
    
    model = timm.create_model(
        config['model_name'],
        pretrained=True,
        num_classes=num_classes,
        drop_rate=0.2,
    )
    
    # ═══════════════════════════════════════════════════════════════════════
    # 🔧 FIX : Freeze backbone correctement (tous types de modèles)
    # ═══════════════════════════════════════════════════════════════════════
    if config['freeze_backbone_epochs'] > 0:
        print(f"❄️  Backbone gelé pour {config['freeze_backbone_epochs']} epochs")
        
        # Détecte automatiquement le nom de la couche de classification
        classifier_names = ['head', 'fc', 'classifier', 'head_fc']
        
        frozen_count = 0
        trainable_count = 0
        
        for name, param in model.named_parameters():
            # Si le nom contient un des noms de classifier, on le garde trainable
            is_classifier = any(clf_name in name for clf_name in classifier_names)
            
            if is_classifier:
                param.requires_grad = True
                trainable_count += 1
            else:
                param.requires_grad = False
                frozen_count += 1
        
        print(f"   ❄️  Gelés : {frozen_count} paramètres")
        print(f"   🔥 Trainables : {trainable_count} paramètres")
        
        # VÉRIFICATION : Au moins 1 paramètre doit être trainable !
        if trainable_count == 0:
            print("\n⚠️  ATTENTION : Aucun paramètre trainable détecté !")
            print("   → Dégel de toutes les couches pour éviter l'erreur")
            for param in model.parameters():
                param.requires_grad = True
    
    # Channels Last
    if config['use_channels_last']:
        model = model.to(memory_format=torch.channels_last)
        print("✅ Channels Last activé")
    
    # Gradient checkpointing
    if config['use_gradient_checkpointing'] and hasattr(model, 'set_grad_checkpointing'):
        try:
            model.set_grad_checkpointing(enable=True)
            print("✅ Gradient Checkpointing activé (économie mémoire)")
        except:
            print("⚠️  Gradient Checkpointing non disponible sur ce modèle")
    
    return model

# ═══════════════════════════════════════════════════════════════════════════
# LABEL SMOOTHING LOSS
# ═══════════════════════════════════════════════════════════════════════════
class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, epsilon=0.1):
        super().__init__()
        self.epsilon = epsilon
    
    def forward(self, output, target):
        n_classes = output.size()[-1]
        log_preds = torch.nn.functional.log_softmax(output, dim=-1)
        loss = -log_preds.sum(dim=-1).mean()
        nll = torch.nn.functional.nll_loss(log_preds, target, reduction='mean')
        return self.epsilon * loss / n_classes + (1 - self.epsilon) * nll

# ═══════════════════════════════════════════════════════════════════════════
# TRAIN EPOCH - VERSION CORRIGÉE (autocast warning fix)
# ═══════════════════════════════════════════════════════════════════════════
def train_epoch(model, dataloader, criterion, optimizer, scaler, config):
    model.train()
    running_loss = 0.0
    running_corrects = 0
    total = 0
    
    optimizer.zero_grad()
    
    for batch_idx, (inputs, labels) in enumerate(dataloader):
        inputs = inputs.to(config['device'], non_blocking=True)
        labels = labels.to(config['device'], non_blocking=True)
        
        if config['use_channels_last']:
            inputs = inputs.to(memory_format=torch.channels_last)
        
        # 🔧 FIX : Autocast corrigé pour éviter le warning
        if USE_NEW_AUTOCAST:
            autocast_context = autocast('cuda')
        else:
            autocast_context = autocast()
        
        with autocast_context:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss = loss / config['gradient_accumulation']
        
        scaler.scale(loss).backward()
        
        if (batch_idx + 1) % config['gradient_accumulation'] == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        
        _, preds = torch.max(outputs, 1)
        running_corrects += (preds == labels).sum().item()
        running_loss += loss.item() * inputs.size(0) * config['gradient_accumulation']
        total += labels.size(0)
    
    # Dernière mise à jour si nécessaire
    if (batch_idx + 1) % config['gradient_accumulation'] != 0:
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
    
    epoch_loss = running_loss / total
    epoch_acc = running_corrects / total
    return epoch_loss, epoch_acc

# ═══════════════════════════════════════════════════════════════════════════
# VALIDATION EPOCH
# ═══════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def validate_epoch(model, dataloader, criterion, config):
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    total = 0
    
    for inputs, labels in dataloader:
        inputs = inputs.to(config['device'], non_blocking=True)
        labels = labels.to(config['device'], non_blocking=True)
        
        if config['use_channels_last']:
            inputs = inputs.to(memory_format=torch.channels_last)
        
        # Validation avec AMP
        if USE_NEW_AUTOCAST:
            autocast_context = autocast('cuda')
        else:
            autocast_context = autocast()
        
        with autocast_context:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
        
        _, preds = torch.max(outputs, 1)
        running_corrects += (preds == labels).sum().item()
        running_loss += loss.item() * inputs.size(0)
        total += labels.size(0)
    
    epoch_loss = running_loss / total
    epoch_acc = running_corrects / total
    return epoch_loss, epoch_acc

# ═══════════════════════════════════════════════════════════════════════════
# UNFREEZE BACKBONE
# ═══════════════════════════════════════════════════════════════════════════
def unfreeze_backbone(model, config):
    print(f"\n🔓 Dégel du backbone pour fine-tuning")
    unfrozen = 0
    for param in model.parameters():
        if not param.requires_grad:
            param.requires_grad = True
            unfrozen += 1
    print(f"   ✅ {unfrozen} paramètres dégelés")

# ═══════════════════════════════════════════════════════════════════════════
# WARMUP SCHEDULER
# ═══════════════════════════════════════════════════════════════════════════
def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))
    
    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

# ═══════════════════════════════════════════════════════════════════════════
# MAIN TRAINING
# ═══════════════════════════════════════════════════════════════════════════
def train_model(config):
    device = config['device']
    
    # Banner
    print(f"\n{'='*80}")
    print(f"🚀 ENTRAÎNEMENT OPTIMISÉ GTX 1650 (4GB VRAM) - VERSION CORRIGÉE")
    print(f"{'='*80}")
    print(f"🖥️  Device: {device}")
    print(f"🔧 PyTorch version: {torch.__version__}")
    if device == 'cuda':
        print(f"📊 GPU: {torch.cuda.get_device_name(0)}")
        print(f"💾 VRAM Total: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"🧠 Model: {config['model_name']}")
    print(f"{'='*80}\n")
    
    # Load datasets
    print("📂 Chargement des datasets...")
    train_dataset = datasets.ImageFolder(config['train_dir'], transform=train_transform)
    val_dataset = datasets.ImageFolder(config['val_dir'], transform=val_transform)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        pin_memory=config['pin_memory'],
        prefetch_factor=config['prefetch_factor'],
        persistent_workers=config['persistent_workers']
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'] * 2,
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=config['pin_memory'],
        prefetch_factor=config['prefetch_factor'],
        persistent_workers=config['persistent_workers']
    )
    
    num_classes = len(train_dataset.classes)
    class_names = train_dataset.classes
    
    print(f"✅ Train: {len(train_dataset)} images")
    print(f"✅ Val: {len(val_dataset)} images")
    print(f"✅ Classes: {num_classes}")
    
    # Class distribution
    class_counts = Counter([label for _, label in train_dataset.samples])
    print(f"\n📊 Distribution des classes:")
    for idx, name in enumerate(class_names):
        print(f"   {name:35s}: {class_counts[idx]:4d} images")
    
    # Create model
    model = create_model(num_classes, config).to(device)
    
    # Loss
    criterion = LabelSmoothingCrossEntropy(epsilon=config['label_smoothing'])
    print(f"\n✅ Loss: Label Smoothing CrossEntropy (ε={config['label_smoothing']})")
    
    # Optimizer
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),  # ✅ Seulement params trainables
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    
    # Scheduler
    num_training_steps = len(train_loader) * config['num_epochs'] // config['gradient_accumulation']
    num_warmup_steps = len(train_loader) * config['warmup_epochs'] // config['gradient_accumulation']
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)
    
    # Scaler
    scaler = GradScaler()
    
    # Training loop
    best_val_acc = 0.0
    best_model_wts = None
    patience_counter = 0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'lr': []}
    
    print(f"\n{'='*80}")
    print(f"🏋️  DÉBUT ENTRAÎNEMENT")
    print(f"{'='*80}\n")
    
    for epoch in range(config['num_epochs']):
        epoch_start = time.time()
        
        # Unfreeze après N epochs
        if epoch == config['freeze_backbone_epochs'] and config['freeze_backbone_epochs'] > 0:
            unfreeze_backbone(model, config)
            # Réinitialise optimizer avec tous les params
            optimizer = optim.AdamW(
                model.parameters(),
                lr=config['learning_rate'] * 0.1,  # LR plus petit pour fine-tuning
                weight_decay=config['weight_decay']
            )
            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps // 2,
                num_training_steps - (epoch * len(train_loader) // config['gradient_accumulation'])
            )
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, scaler, config)
        
        # Validate
        val_loss, val_acc = validate_epoch(model, val_loader, criterion, config)
        
        # Scheduler step
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        # History
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['lr'].append(current_lr)
        
        epoch_time = time.time() - epoch_start
        
        # Save best
        if val_acc > best_val_acc + config['min_delta']:
            best_val_acc = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            patience_counter = 0
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': best_model_wts,
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': best_val_acc,
                'num_classes': num_classes,
                'class_names': class_names,
                'config': config,
                'history': history
            }, config['save_path'])
            
            print(f"✅ E{epoch+1:3d}/{config['num_epochs']} | "
                  f"Train: {train_acc:.4f} | Val: {val_acc:.4f} | "
                  f"LR: {current_lr:.6f} | ⭐ BEST | {epoch_time:.1f}s")
        else:
            patience_counter += 1
            print(f"   E{epoch+1:3d}/{config['num_epochs']} | "
                  f"Train: {train_acc:.4f} | Val: {val_acc:.4f} | "
                  f"LR: {current_lr:.6f} | Pat: {patience_counter}/{config['patience']} | {epoch_time:.1f}s")
        
        # Early stopping
        if patience_counter >= config['patience']:
            print(f"\n⏹️  Early Stopping (Best Val Acc: {best_val_acc:.4f})")
            break
    
    # Restore best
    if best_model_wts is not None:
        model.load_state_dict(best_model_wts)
    
    print(f"\n{'='*80}")
    print(f"🏁 TERMINÉ - Best Val Acc: {best_val_acc:.4f}")
    print(f"💾 Modèle sauvegardé: {config['save_path']}")
    print(f"{'='*80}\n")
    
    return model, history, val_loader

# ═══════════════════════════════════════════════════════════════════════════
# RUN
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print(f"✅ timm version: {timm.__version__}")
    model, history, val_loader = train_model(CONFIG)