import torch
from torchvision import transforms
from PIL import Image
from model import get_model

def predict_penguin(model, image_path, class_names, device):
    """
    Prédit l'espèce d'un manchot
    
    Args:
        model: modèle entraîné
        image_path: chemin vers l'image
        class_names: liste des espèces
        device: 'cuda' ou 'cpu'
    
    Returns:
        predicted_class, confidence, all_probs
    """
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    model.eval()
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probabilities, dim=1)
        confidence = confidence.item()
        predicted_idx = predicted_idx.item()
    
    predicted_class = class_names[predicted_idx]
    all_probs = probabilities[0].cpu().numpy()
    
    return predicted_class, confidence, all_probs


def predict_with_tta(model, image_path, class_names, device, num_augmentations=5):
    """
    Prédiction avec Test-Time Augmentation (plus précis mais plus lent)
    
    Args:
        num_augmentations: nombre de variations à tester
    """
    
    tta_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    image = Image.open(image_path).convert('RGB')
    predictions = []
    
    model.eval()
    with torch.no_grad():
        for i in range(num_augmentations):
            img_tensor = tta_transform(image).unsqueeze(0).to(device)
            outputs = model(img_tensor)
            probs = torch.softmax(outputs, dim=1)
            predictions.append(probs)
    
    avg_probs = torch.stack(predictions).mean(dim=0)
    confidence, predicted_idx = torch.max(avg_probs, dim=1)
    predicted_class = class_names[predicted_idx.item()]
    
    return predicted_class, confidence.item(), avg_probs[0].cpu().numpy()


if __name__ == "__main__":
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = "best_manchot_model.pth"
    image_path = "test_images/manchot_test.jpg"
    
    print("📦 Chargement du modèle...")
    checkpoint = torch.load(model_path, map_location=device)
    
    class_names = checkpoint['class_names']
    num_classes = len(class_names)
    
    model = get_model(num_classes, device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✅ Modèle chargé (Val Acc: {checkpoint['val_acc']:.2f}%)")
    
    # Prédiction simple
    print(f"\n🔍 Prédiction : {image_path}")
    predicted_class, confidence, all_probs = predict_penguin(
        model, image_path, class_names, device
    )
    
    print(f"\n🐧 RÉSULTAT :")
    print(f"   Espèce : {predicted_class}")
    print(f"   Confiance : {confidence*100:.2f}%")
    
    print(f"\n📊 Top 3 :")
    top3_indices = all_probs.argsort()[-3:][::-1]
    for i, idx in enumerate(top3_indices, 1):
        print(f"   {i}. {class_names[idx]}: {all_probs[idx]*100:.2f}%")
    
    # Prédiction avec TTA
    print(f"\n🎯 Prédiction avec TTA...")
    predicted_class_tta, confidence_tta, _ = predict_with_tta(
        model, image_path, class_names, device, num_augmentations=5
    )
    
    print(f"   Espèce : {predicted_class_tta}")
    print(f"   Confiance : {confidence_tta*100:.2f}%")
    
    # Interprétation
    print(f"\n💡 INTERPRÉTATION :")
    if confidence > 0.9:
        print(f"   ✅ Très confiant (>90%)")
    elif confidence > 0.7:
        print(f"   ⚠️  Confiance modérée (70-90%)")
    else:
        print(f"   ❌ Faible confiance (<70%)")