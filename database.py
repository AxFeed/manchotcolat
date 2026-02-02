import psycopg2
from psycopg2.extras import RealDictCursor
from datetime import datetime
from typing import Dict, List, Optional
import json
import os
from PIL import Image
import io
import math


class PenguinDatabase:
    """Gestion de la base de données PostgreSQL"""
    
    def __init__(self, host="localhost", port=5432, database="penguin_classifier", 
                 user="postgres", password="admin"):
        self.connection_params = {
            'host': host,
            'port': port,
            'database': database,
            'user': user,
            'password': password
        }
        self.conn = None
        
    def connect(self):
        try:
            self.conn = psycopg2.connect(**self.connection_params)
            print(f"✅ Connecté à PostgreSQL ({self.connection_params['database']})")
            return True
        except Exception as e:
            print(f"❌ Erreur de connexion : {e}")
            return False
            
    def is_connected(self):
        return self.conn is not None
    
    def disconnect(self):
        if self.conn:
            self.conn.close()
            print("🔌 Déconnecté de PostgreSQL")
    
    def __enter__(self):
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()
    
    def update_prediction(self, prediction_id: int, corrected: bool = None, 
                         corrected_label: str = None):
        """Met à jour une prédiction existante"""
        if not self.conn:
            raise Exception("DB non connectée")
        
        cursor = self.conn.cursor()
        updates = []
        values = []
        
        if corrected is not None:
            updates.append("corrected = %s")
            values.append(corrected)
        if corrected_label is not None:
            updates.append("corrected_label = %s")
            values.append(corrected_label)
            updates.append("corrected_at = CURRENT_TIMESTAMP")
        
        if not updates:
            cursor.close()
            return False
        
        query = f"UPDATE api_predictions SET {', '.join(updates)} WHERE id = %s"
        values.append(prediction_id)
        
        cursor.execute(query, values)
        rows_affected = cursor.rowcount
        self.conn.commit()
        cursor.close()
        return rows_affected > 0

    def add_prediction(self, filename: str, top_class: str, confidence: float,
                      top_classes: List[str], top_confidences: List[float],
                      image_bytes: bytes = None, image_width: int = None,
                      image_height: int = None, processing_time_ms: int = None,
                      user_ip: str = None, user_agent: str = None,
                      upload_source: str = 'web'):
        """Ajoute une nouvelle prédiction"""
        cursor = self.conn.cursor()
        
        # Vérifie les colonnes disponibles
        cursor.execute("""
            SELECT column_name FROM information_schema.columns 
            WHERE table_name = 'api_predictions'
        """)
        existing_columns = {row[0] for row in cursor.fetchall()}
        
        base_columns = ['filename', 'predicted_class', 'confidence', 
                       'top3_classes', 'top3_confidences', 'image_data']
        base_values = [
            filename, top_class, confidence,
            json.dumps(top_classes), json.dumps(top_confidences), image_bytes
        ]
        
        # Données enrichies
        enriched_data = {
            'image_width': image_width,
            'image_height': image_height,
            'image_size_bytes': len(image_bytes) if image_bytes else None,
            'image_format': filename.split('.')[-1].upper() if filename and '.' in filename else None,
            'processing_time_ms': processing_time_ms,
            'user_ip': user_ip,
            'user_agent': user_agent,
            'upload_source': upload_source
        }
        
        # Calcul entropie
        if 'prediction_entropy' in existing_columns:
            entropy = 0
            for conf in top_confidences:
                if conf > 0:
                    entropy -= conf * math.log(conf)
            enriched_data['prediction_entropy'] = round(entropy, 4)
        
        if 'is_uncertain' in existing_columns:
            enriched_data['is_uncertain'] = confidence < 0.7
        
        columns = base_columns.copy()
        values = base_values.copy()
        
        for col, val in enriched_data.items():
            if col in existing_columns and val is not None:
                columns.append(col)
                values.append(val)
        
        placeholders = ', '.join(['%s'] * len(columns))
        columns_str = ', '.join(columns)
        
        query = f"INSERT INTO api_predictions ({columns_str}) VALUES ({placeholders}) RETURNING id"
        
        cursor.execute(query, values)
        prediction_id = cursor.fetchone()[0]
        self.conn.commit()
        cursor.close()
        
        status = "⚠️ INCERTAIN" if confidence < 0.7 else "✅"
        print(f"{status} Prédiction {prediction_id}: {top_class} ({confidence:.2%})")
        
        return prediction_id

    def add_user_feedback(self, prediction_id: int, feedback: str, comment: str = None):
        """Ajoute un feedback utilisateur"""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT column_name FROM information_schema.columns 
            WHERE table_name = 'api_predictions' AND column_name = 'user_feedback'
        """)
        if cursor.fetchone() is None:
            cursor.close()
            print("⚠️ La colonne user_feedback n'existe pas")
            return False
        
        query = """
            UPDATE api_predictions
            SET user_feedback = %s, user_comment = %s, updated_at = CURRENT_TIMESTAMP
            WHERE id = %s
        """
        cursor.execute(query, (feedback, comment, prediction_id))
        rows_affected = cursor.rowcount
        self.conn.commit()
        cursor.close()
        
        if rows_affected > 0:
            print(f"👍 Feedback ajouté pour prédiction {prediction_id}: {feedback}")
        
        return rows_affected > 0

    def get_stats(self):
        """Récupère les statistiques globales"""
        cursor = self.conn.cursor(cursor_factory=RealDictCursor)
        
        cursor.execute("""
            SELECT column_name FROM information_schema.columns 
            WHERE table_name = 'api_predictions'
        """)
        existing_columns = {row[0] for row in cursor.fetchall()}
        
        cursor.execute("""
            SELECT 
                COUNT(*) as total_predictions,
                COUNT(corrected_label) as corrected_count,
                ROUND(AVG(confidence), 4) as avg_confidence
            FROM api_predictions
        """)
        base_stats = dict(cursor.fetchone())
        
        enriched_stats = {}
        
        if 'is_uncertain' in existing_columns:
            cursor.execute("SELECT COUNT(*) as uncertain FROM api_predictions WHERE is_uncertain = TRUE")
            enriched_stats['uncertain_count'] = cursor.fetchone()['uncertain']
        else:
            enriched_stats['uncertain_count'] = 0
        
        if 'user_feedback' in existing_columns:
            cursor.execute("SELECT COUNT(*) as pos FROM api_predictions WHERE user_feedback = 'correct'")
            enriched_stats['positive_feedback'] = cursor.fetchone()['pos']
            
            cursor.execute("SELECT COUNT(*) as neg FROM api_predictions WHERE user_feedback = 'incorrect'")
            enriched_stats['negative_feedback'] = cursor.fetchone()['neg']
        else:
            enriched_stats['positive_feedback'] = 0
            enriched_stats['negative_feedback'] = 0
        
        if 'prediction_entropy' in existing_columns:
            cursor.execute("SELECT ROUND(AVG(prediction_entropy), 4) as avg_entropy FROM api_predictions")
            result = cursor.fetchone()
            enriched_stats['avg_entropy'] = result['avg_entropy'] if result['avg_entropy'] else 0
        else:
            enriched_stats['avg_entropy'] = 0
        
        if 'processing_time_ms' in existing_columns:
            cursor.execute("SELECT AVG(processing_time_ms) as avg_time FROM api_predictions")
            result = cursor.fetchone()
            enriched_stats['avg_processing_time_ms'] = result['avg_time']
        else:
            enriched_stats['avg_processing_time_ms'] = None
        
        cursor.execute("""
            SELECT predicted_class, COUNT(*) as count
            FROM api_predictions
            GROUP BY predicted_class
            ORDER BY count DESC
        """)
        class_counts = {row['predicted_class']: row['count'] for row in cursor.fetchall()}
        
        if 'is_uncertain' in existing_columns:
            cursor.execute("""
                SELECT 
                    CASE 
                        WHEN confidence >= 0.9 THEN 'high'
                        WHEN confidence >= 0.7 THEN 'medium'
                        ELSE 'low'
                    END as confidence_level,
                    COUNT(*) as count
                FROM api_predictions
                GROUP BY confidence_level
            """)
            confidence_distribution = {row['confidence_level']: row['count'] 
                                      for row in cursor.fetchall()}
        else:
            confidence_distribution = {}
        
        if 'is_uncertain' in existing_columns:
            cursor.execute("""
                SELECT predicted_class, COUNT(*) as count, ROUND(AVG(confidence), 4) as avg_conf
                FROM api_predictions
                WHERE is_uncertain = TRUE
                GROUP BY predicted_class
                ORDER BY count DESC
                LIMIT 5
            """)
            uncertain_classes = [dict(row) for row in cursor.fetchall()]
        else:
            uncertain_classes = []
        
        cursor.close()
        
        return {
            **base_stats,
            **enriched_stats,
            'class_counts': class_counts,
            'confidence_distribution': confidence_distribution,
            'uncertain_classes': uncertain_classes
        }

    def correct_prediction(self, prediction_id: int, correct_label: str):
        """Corrige une prédiction"""
        cursor = self.conn.cursor()
        query = """
            UPDATE api_predictions
            SET corrected_label = %s, corrected_at = CURRENT_TIMESTAMP
            WHERE id = %s
        """
        cursor.execute(query, (correct_label, prediction_id))
        rows_affected = cursor.rowcount
        self.conn.commit()
        cursor.close()
        return rows_affected > 0

    def export_images_for_retraining(self, output_dir: str = "dataset_retrain"):
        """Exporte les images pour réentraînement"""
        cursor = self.conn.cursor(cursor_factory=RealDictCursor)
        query = """
            SELECT id, filename, image_data, 
                   COALESCE(corrected_label, predicted_class) as label
            FROM api_predictions
            WHERE image_data IS NOT NULL
        """
        cursor.execute(query)
        predictions = cursor.fetchall()
        cursor.close()
        
        count = 0
        for pred in predictions:
            label = pred['label']
            label_dir = os.path.join(output_dir, label)
            os.makedirs(label_dir, exist_ok=True)
            
            img_path = os.path.join(label_dir, f"{pred['id']}_{pred['filename']}")
            
            try:
                image = Image.open(io.BytesIO(pred['image_data']))
                image.save(img_path)
                count += 1
            except Exception as e:
                print(f"⚠️ Erreur export image {pred['id']}: {e}")
        
        return count

    def get_recent_predictions(self, limit: int = 20):
        """Récupère les dernières prédictions"""
        cursor = self.conn.cursor(cursor_factory=RealDictCursor)
        query = """
            SELECT id, filename, predicted_class, confidence, 
                   created_at as timestamp, corrected_label
            FROM api_predictions
            ORDER BY created_at DESC
            LIMIT %s
        """
        cursor.execute(query, (limit,))
        results = cursor.fetchall()
        cursor.close()
        return [dict(row) for row in results]