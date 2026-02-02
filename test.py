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
