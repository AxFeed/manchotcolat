from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import io
from datetime import datetime
import time

from database import PenguinDatabase
from config import DB_CONFIG, MODEL_PATH

# Fonction pour créer le modèle
def get_model_for_inference(num_classes, device):
    """Crée le modèle avec l'architecture exacte utilisée pendant l'entraînement"""
    model = models.efficientnet_b3(weights=None)
    
    in_features = model.classifier[1].in_features
    
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(in_features, 768),
        nn.BatchNorm1d(768),
        nn.ReLU(inplace=True),
        
        nn.Dropout(p=0.4),
        nn.Linear(768, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(inplace=True),
        
        nn.Dropout(p=0.3),
        nn.Linear(256, num_classes)
    )
    
    model = model.to(device)
    return model

# API
app = FastAPI(
    title="Penguin Species Classifier API",
    description="API de classification d'espèces de manchots",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Chargement modèle
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🖥️  API utilise : {device}")

try:
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    
    if 'class_names' in checkpoint:
        class_names = checkpoint['class_names']
        num_classes = len(class_names)
    else:
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        last_layer_key = 'classifier.9.weight'
        if last_layer_key in state_dict:
            num_classes = state_dict[last_layer_key].shape[0]
        else:
            num_classes = 19
        
        class_names = [
            'Adelie_Penguin', 'African_Penguin', 'Chinstrap_Penguin',
            'Emperor_Penguin', 'Erect-crested_Penguin', 'Fiordland_Penguin',
            'Galapagos_Penguin', 'Gentoo_Penguin', 'Humboldt_Penguin',
            'King_Penguin', 'Little_Penguin', 'Macaroni_Penguin',
            'Magellanic_Penguin', 'Northern_Rockhopper_Penguin',
            'Royal_Penguin', 'Snares_Penguin', 'Southern_Rockhopper_Penguin',
            'Yellow-eyed_Penguin', 'Not_Penguin_Like'
        ][:num_classes]
    
    model = get_model_for_inference(num_classes, device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    
    print(f"✅ Modèle chargé depuis {MODEL_PATH}")
    print(f"📋 Classes : {class_names}")
    
except Exception as e:
    print(f"❌ Impossible de charger le modèle : {e}")
    model = None
    class_names = []

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Connexion PostgreSQL
db_pg = PenguinDatabase(**DB_CONFIG)
if not db_pg.connect():
    print("⚠️  Impossible de se connecter à PostgreSQL")
    db_pg = None

# Modèles Pydantic
class PredictionResponse(BaseModel):
    prediction_id: int
    predicted_class: str
    confidence: float
    top3_classes: List[str]
    top3_confidences: List[float]
    timestamp: datetime
    
    class Config:
        from_attributes = True

class StatsResponse(BaseModel):
    total_predictions: int
    class_counts: dict
    corrected_count: int

class CorrectionRequest(BaseModel):
    correct_label: str

class FeedbackRequest(BaseModel):
    feedback: str
    comment: str = None

# Fonction prédiction
def predict_image(image: Image.Image):
    if model is None:
        raise HTTPException(status_code=500, detail="Modèle non chargé")
    
    image_rgb = image.convert("RGB")
    image_tensor = transform(image_rgb).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)[0]
    
    top3_probs, top3_indices = torch.topk(probabilities, k=min(3, len(class_names)))
    top3_classes = [class_names[idx] for idx in top3_indices.cpu().numpy()]
    top3_confidences = top3_probs.cpu().numpy().tolist()
    
    return {
        "predicted_class": top3_classes[0],
        "confidence": top3_confidences[0],
        "top3_classes": top3_classes,
        "top3_confidences": top3_confidences
    }

# Endpoints
@app.get("/")
async def root():
    return {
        "message": "Penguin Species Classifier API",
        "version": "1.0.0",
        "endpoints": {
            "POST /predict": "Prédire une espèce",
            "GET /stats": "Statistiques",
            "GET /classes": "Liste des classes",
            "POST /correct/{id}": "Corriger une prédiction",
            "GET /export": "Exporter pour réentraînement",
            "GET /predictions": "Dernières prédictions"
        }
    }

@app.get("/classes", response_model=List[str])
async def get_classes():
    if not class_names:
        raise HTTPException(status_code=500, detail="Modèle non chargé")
    return class_names

@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    print(f"\n{'='*60}")
    print(f"📥 REQUÊTE /predict")
    print(f"📝 Filename: {file.filename}")
    print(f"{'='*60}")
    
    if not db_pg or not db_pg.is_connected():
        print("❌ Base PostgreSQL non connectée")
        raise HTTPException(status_code=500, detail="Base PostgreSQL non connectée")
    
    allowed_content_types = ["image/jpeg", "image/jpg", "image/png", "image/webp"]
    file_extension = file.filename.lower().split('.')[-1] if '.' in file.filename else ''
    allowed_extensions = ['jpg', 'jpeg', 'png', 'webp']
    
    if file.content_type not in allowed_content_types and file_extension not in allowed_extensions:
        error_msg = f"Format non supporté. Type: {file.content_type}, Extension: .{file_extension}"
        print(f"❌ {error_msg}")
        raise HTTPException(status_code=400, detail=error_msg)
    
    try:
        image_bytes = await file.read()
        print(f"📊 Taille : {len(image_bytes)} bytes")
        
        if len(image_bytes) == 0:
            raise HTTPException(status_code=400, detail="Fichier vide")
        
        image = Image.open(io.BytesIO(image_bytes))
        print(f"🖼️  Image : {image.size} pixels - Mode: {image.mode}")
        
        image_width, image_height = image.size
        start_time = time.time()
        result = predict_image(image)
        processing_time_ms = int((time.time() - start_time) * 1000)
        
        print(f"🎯 Prédiction : {result['predicted_class']} ({result['confidence']*100:.1f}%)")
        print(f"⏱️  Temps : {processing_time_ms}ms")
        
        prediction_id = db_pg.add_prediction(
            filename=file.filename,
            top_class=result["predicted_class"],
            confidence=result["confidence"],
            top_classes=result["top3_classes"],
            top_confidences=result["top3_confidences"],
            image_bytes=image_bytes,
            image_width=image_width,
            image_height=image_height,
            processing_time_ms=processing_time_ms,
            user_ip=None,
            user_agent=None,
            upload_source='web'
        )
        
        print(f"✅ Sauvegardé (ID: {prediction_id})")
        print(f"{'='*60}\n")
        
        return PredictionResponse(
            prediction_id=prediction_id,
            predicted_class=result["predicted_class"],
            confidence=result["confidence"],
            top3_classes=result["top3_classes"],
            top3_confidences=result["top3_confidences"],
            timestamp=datetime.now()
        )
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ ERREUR : {str(e)}")
        raise HTTPException(status_code=500, detail=f"Erreur : {str(e)}")

@app.get("/stats", response_model=StatsResponse)
async def get_stats():
    if not db_pg or not db_pg.is_connected():
        raise HTTPException(status_code=500, detail="Base non connectée")
    stats = db_pg.get_stats()
    return StatsResponse(**stats)

@app.post("/correct/{prediction_id}")
async def correct_prediction(prediction_id: int, correction: CorrectionRequest):
    if not db_pg or not db_pg.is_connected():
        raise HTTPException(status_code=500, detail="Base non connectée")
    
    if correction.correct_label not in class_names:
        raise HTTPException(status_code=400, detail=f"Classe inconnue : {correction.correct_label}")
    
    success = db_pg.correct_prediction(prediction_id, correction.correct_label)
    if not success:
        raise HTTPException(status_code=404, detail="Prédiction non trouvée")
    
    return {
        "message": "Prédiction corrigée",
        "prediction_id": prediction_id,
        "corrected_to": correction.correct_label
    }

@app.get("/export")
async def export_dataset():
    if not db_pg or not db_pg.is_connected():
        raise HTTPException(status_code=500, detail="Base non connectée")
    try:
        count = db_pg.export_images_for_retraining(output_dir="dataset_retrain")
        return {
            "message": "Export réussi",
            "images_exported": count,
            "output_directory": "dataset_retrain/"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur : {str(e)}")

@app.get("/predictions")
async def get_recent_predictions(limit: int = 20):
    if not db_pg or not db_pg.is_connected():
        raise HTTPException(status_code=500, detail="Base non connectée")
    
    try:
        predictions = db_pg.get_recent_predictions(limit=limit)
        return predictions
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur : {str(e)}")

# Endpoints supplémentaires pour Streamlit
@app.post("/feedback/{prediction_id}")
async def add_feedback(prediction_id: int, feedback_req: FeedbackRequest):
    if not db_pg or not db_pg.is_connected():
        raise HTTPException(status_code=500, detail="Base non connectée")
    
    success = db_pg.add_user_feedback(
        prediction_id=prediction_id,
        feedback=feedback_req.feedback,
        comment=feedback_req.comment
    )
    
    if not success:
        raise HTTPException(status_code=404, detail="Prédiction non trouvée")
    
    return {
        "message": "Feedback enregistré",
        "prediction_id": prediction_id,
        "feedback": feedback_req.feedback
    }

@app.get("/analytics")
async def get_analytics():
    if not db_pg or not db_pg.is_connected():
        raise HTTPException(status_code=500, detail="Base non connectée")
    
    stats = db_pg.get_stats()
    return stats

@app.get("/uncertain")
async def get_uncertain_predictions(limit: int = 10):
    if not db_pg or not db_pg.is_connected():
        raise HTTPException(status_code=500, detail="Base non connectée")
    
    try:
        from psycopg2.extras import RealDictCursor
        cursor = db_pg.conn.cursor(cursor_factory=RealDictCursor)
        query = """
            SELECT id, filename, predicted_class, confidence, 
                   prediction_entropy, created_at, corrected_label
            FROM api_predictions
            WHERE is_uncertain = TRUE
            ORDER BY created_at DESC
            LIMIT %s
        """
        cursor.execute(query, (limit,))
        results = cursor.fetchall()
        cursor.close()
        
        return [dict(row) for row in results]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur : {str(e)}")

if __name__ == "__main__":
    import uvicorn
    print("\n🚀 DÉMARRAGE API")
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)