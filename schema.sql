-- ═══════════════════════════════════════════════════════════════════════
-- Base de données PostgreSQL pour Penguin Classifier
-- ═══════════════════════════════════════════════════════════════════════

-- Créer la base de données
CREATE DATABASE penguin_classifier
    WITH 
    ENCODING = 'UTF8'
    LC_COLLATE = 'fr_FR.UTF-8'
    LC_CTYPE = 'fr_FR.UTF-8'
    TEMPLATE = template0;

-- Se connecter à la base
\c penguin_classifier;

-- Table principale des prédictions
CREATE TABLE api_predictions (
    id SERIAL PRIMARY KEY,
    
    -- Infos de base
    filename VARCHAR(255) NOT NULL,
    predicted_class VARCHAR(100) NOT NULL,
    confidence FLOAT NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
    
    -- Top 3 prédictions (format JSON)
    top3_classes JSONB NOT NULL,
    top3_confidences JSONB NOT NULL,
    
    -- Image stockée pour réentraînement
    image_data BYTEA,
    
    -- Métadonnées image
    image_width INTEGER,
    image_height INTEGER,
    image_size_bytes INTEGER,
    image_format VARCHAR(10),
    
    -- Performance
    processing_time_ms INTEGER,
    
    -- Qualité prédiction
    prediction_entropy FLOAT,
    is_uncertain BOOLEAN DEFAULT FALSE,
    
    -- Infos utilisateur (optionnel)
    user_ip VARCHAR(45),
    user_agent TEXT,
    upload_source VARCHAR(50) DEFAULT 'web',
    
    -- Correction manuelle
    corrected_label VARCHAR(100),
    corrected_at TIMESTAMP,
    corrected BOOLEAN DEFAULT NULL,
    
    -- Feedback utilisateur
    user_feedback VARCHAR(20),
    user_comment TEXT,
    
    -- Timestamps
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Index pour optimiser les requêtes
CREATE INDEX idx_predicted_class ON api_predictions(predicted_class);
CREATE INDEX idx_confidence ON api_predictions(confidence);
CREATE INDEX idx_is_uncertain ON api_predictions(is_uncertain);
CREATE INDEX idx_created_at ON api_predictions(created_at DESC);
CREATE INDEX idx_corrected_label ON api_predictions(corrected_label);
CREATE INDEX idx_user_feedback ON api_predictions(user_feedback);
CREATE INDEX idx_upload_source ON api_predictions(upload_source);

-- Trigger pour mettre à jour updated_at automatiquement
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER update_api_predictions_updated_at
    BEFORE UPDATE ON api_predictions
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

-- Trigger pour calculer is_uncertain automatiquement
CREATE OR REPLACE FUNCTION set_is_uncertain()
RETURNS TRIGGER AS $$
BEGIN
    NEW.is_uncertain = (NEW.confidence < 0.7);
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER auto_set_is_uncertain
    BEFORE INSERT OR UPDATE ON api_predictions
    FOR EACH ROW
    EXECUTE FUNCTION set_is_uncertain();

-- Vues utiles
CREATE VIEW stats_by_class AS
SELECT 
    predicted_class,
    COUNT(*) as total_predictions,
    AVG(confidence) as avg_confidence,
    COUNT(CASE WHEN is_uncertain THEN 1 END) as uncertain_count,
    COUNT(corrected_label) as corrected_count,
    COUNT(CASE WHEN user_feedback = 'correct' THEN 1 END) as positive_feedback,
    COUNT(CASE WHEN user_feedback = 'incorrect' THEN 1 END) as negative_feedback
FROM api_predictions
GROUP BY predicted_class
ORDER BY total_predictions DESC;

CREATE VIEW model_performance AS
SELECT 
    COUNT(*) as total_predictions,
    AVG(confidence) as avg_confidence,
    AVG(prediction_entropy) as avg_entropy,
    AVG(processing_time_ms) as avg_processing_time,
    COUNT(CASE WHEN is_uncertain THEN 1 END) as uncertain_predictions,
    ROUND(100.0 * COUNT(CASE WHEN is_uncertain THEN 1 END) / COUNT(*), 2) as uncertainty_rate,
    COUNT(CASE WHEN user_feedback = 'correct' THEN 1 END) as confirmed_correct,
    COUNT(CASE WHEN user_feedback = 'incorrect' THEN 1 END) as confirmed_incorrect
FROM api_predictions;
