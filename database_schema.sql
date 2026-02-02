# database_schema.sql
# ========================================
# Schéma PostgreSQL pour le projet de classification de manchots
# 
# Tables :
# 1. species - Les 18 espèces de manchots
# 2. images - Toutes les images du dataset
# 3. training_runs - Historique des entraînements
# 4. predictions - Prédictions du modèle
# 5. model_performance - Métriques par classe et par modèle

-- ═══════════════════════════════════════════════════════════════════════
-- 🐧 TABLE : species (Les espèces de manchots)
-- ═══════════════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS species (
    species_id SERIAL PRIMARY KEY,
    species_name VARCHAR(100) NOT NULL UNIQUE,
    scientific_name VARCHAR(100),
    description TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Insertion des 18 espèces communes de manchots
INSERT INTO species (species_name, scientific_name) VALUES
    ('Emperor Penguin', 'Aptenodytes forsteri'),
    ('King Penguin', 'Aptenodytes patagonicus'),
    ('Adelie Penguin', 'Pygoscelis adeliae'),
    ('Chinstrap Penguin', 'Pygoscelis antarcticus'),
    ('Gentoo Penguin', 'Pygoscelis papua'),
    ('Macaroni Penguin', 'Eudyptes chrysolophus'),
    ('Royal Penguin', 'Eudyptes schlegeli'),
    ('Rockhopper Penguin', 'Eudyptes chrysocome'),
    ('Fiordland Penguin', 'Eudyptes pachyrhynchus'),
    ('Snares Penguin', 'Eudyptes robustus'),
    ('Erect-crested Penguin', 'Eudyptes sclateri'),
    ('Yellow-eyed Penguin', 'Megadyptes antipodes'),
    ('Little Penguin', 'Eudyptula minor'),
    ('African Penguin', 'Spheniscus demersus'),
    ('Humboldt Penguin', 'Spheniscus humboldti'),
    ('Magellanic Penguin', 'Spheniscus magellanicus'),
    ('Galapagos Penguin', 'Spheniscus mendiculus'),
    ('Other Penguin', 'Unknown species')
ON CONFLICT (species_name) DO NOTHING;


-- ═══════════════════════════════════════════════════════════════════════
-- 📸 TABLE : images (Métadonnées des images)
-- ═══════════════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS images (
    image_id SERIAL PRIMARY KEY,
    file_path VARCHAR(500) NOT NULL UNIQUE,
    file_name VARCHAR(255) NOT NULL,
    species_id INTEGER REFERENCES species(species_id),
    split VARCHAR(20) CHECK (split IN ('train', 'val', 'test')),
    width INTEGER,
    height INTEGER,
    file_size_bytes INTEGER,
    source VARCHAR(100),  -- 'manual', 'web_scraping', 'api', etc.
    quality_score DECIMAL(3, 2) CHECK (quality_score >= 0 AND quality_score <= 1),
    is_verified BOOLEAN DEFAULT FALSE,
    notes TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Index pour recherche rapide
CREATE INDEX idx_images_species ON images(species_id);
CREATE INDEX idx_images_split ON images(split);
CREATE INDEX idx_images_source ON images(source);


-- ═══════════════════════════════════════════════════════════════════════
-- 🏋️ TABLE : training_runs (Historique des entraînements)
-- ═══════════════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS training_runs (
    run_id SERIAL PRIMARY KEY,
    run_name VARCHAR(100),
    model_architecture VARCHAR(50),  -- 'efficientnet_b0', 'efficientnet_b3', etc.
    num_epochs INTEGER,
    batch_size INTEGER,
    learning_rate DECIMAL(10, 8),
    weight_decay DECIMAL(10, 8),
    dropout_rate DECIMAL(3, 2),
    use_mixup BOOLEAN,
    mixup_alpha DECIMAL(3, 2),
    augmentation_level VARCHAR(20),  -- 'basic', 'aggressive', 'ultra'
    
    -- Résultats
    best_val_accuracy DECIMAL(5, 2),
    best_train_accuracy DECIMAL(5, 2),
    final_val_loss DECIMAL(10, 6),
    final_train_loss DECIMAL(10, 6),
    total_training_time_seconds INTEGER,
    stopped_at_epoch INTEGER,
    early_stopping_triggered BOOLEAN,
    
    -- Métadonnées
    num_train_images INTEGER,
    num_val_images INTEGER,
    num_classes INTEGER,
    model_file_path VARCHAR(500),
    device_used VARCHAR(20),  -- 'cpu', 'cuda', 'mps'
    
    started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMP,
    notes TEXT
);

-- Index pour recherche
CREATE INDEX idx_training_runs_accuracy ON training_runs(best_val_accuracy DESC);
CREATE INDEX idx_training_runs_date ON training_runs(started_at DESC);


-- ═══════════════════════════════════════════════════════════════════════
-- 📊 TABLE : epoch_metrics (Métriques par epoch)
-- ═══════════════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS epoch_metrics (
    metric_id SERIAL PRIMARY KEY,
    run_id INTEGER REFERENCES training_runs(run_id) ON DELETE CASCADE,
    epoch_number INTEGER NOT NULL,
    
    train_loss DECIMAL(10, 6),
    train_accuracy DECIMAL(5, 2),
    val_loss DECIMAL(10, 6),
    val_accuracy DECIMAL(5, 2),
    learning_rate DECIMAL(10, 8),
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    UNIQUE(run_id, epoch_number)
);

CREATE INDEX idx_epoch_metrics_run ON epoch_metrics(run_id);


-- ═══════════════════════════════════════════════════════════════════════
-- 🎯 TABLE : predictions (Prédictions du modèle)
-- ═══════════════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id SERIAL PRIMARY KEY,
    image_id INTEGER REFERENCES images(image_id),
    run_id INTEGER REFERENCES training_runs(run_id),
    
    predicted_species_id INTEGER REFERENCES species(species_id),
    true_species_id INTEGER REFERENCES species(species_id),
    confidence DECIMAL(5, 4) CHECK (confidence >= 0 AND confidence <= 1),
    is_correct BOOLEAN,
    
    -- Top 3 prédictions
    top1_species_id INTEGER REFERENCES species(species_id),
    top1_confidence DECIMAL(5, 4),
    top2_species_id INTEGER REFERENCES species(species_id),
    top2_confidence DECIMAL(5, 4),
    top3_species_id INTEGER REFERENCES species(species_id),
    top3_confidence DECIMAL(5, 4),
    
    inference_time_ms DECIMAL(10, 2),
    used_tta BOOLEAN DEFAULT FALSE,  -- Test-Time Augmentation
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Index pour analyses
CREATE INDEX idx_predictions_image ON predictions(image_id);
CREATE INDEX idx_predictions_run ON predictions(run_id);
CREATE INDEX idx_predictions_correct ON predictions(is_correct);
CREATE INDEX idx_predictions_confidence ON predictions(confidence);


-- ═══════════════════════════════════════════════════════════════════════
-- 📈 TABLE : class_performance (Performance par classe)
-- ═══════════════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS class_performance (
    performance_id SERIAL PRIMARY KEY,
    run_id INTEGER REFERENCES training_runs(run_id) ON DELETE CASCADE,
    species_id INTEGER REFERENCES species(species_id),
    
    precision_score DECIMAL(5, 4),
    recall_score DECIMAL(5, 4),
    f1_score DECIMAL(5, 4),
    support INTEGER,  -- Nombre d'images de cette classe
    
    num_correct INTEGER,
    num_incorrect INTEGER,
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    UNIQUE(run_id, species_id)
);

CREATE INDEX idx_class_performance_run ON class_performance(run_id);
CREATE INDEX idx_class_performance_f1 ON class_performance(f1_score DESC);


-- ═══════════════════════════════════════════════════════════════════════
-- 🔥 TABLE : confusion_pairs (Paires d'espèces confondues)
-- ═══════════════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS confusion_pairs (
    confusion_id SERIAL PRIMARY KEY,
    run_id INTEGER REFERENCES training_runs(run_id) ON DELETE CASCADE,
    
    true_species_id INTEGER REFERENCES species(species_id),
    predicted_species_id INTEGER REFERENCES species(species_id),
    
    num_confusions INTEGER,
    confusion_rate DECIMAL(5, 4),  -- Pourcentage
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    UNIQUE(run_id, true_species_id, predicted_species_id)
);

CREATE INDEX idx_confusion_run ON confusion_pairs(run_id);
CREATE INDEX idx_confusion_rate ON confusion_pairs(confusion_rate DESC);


-- ═══════════════════════════════════════════════════════════════════════
-- 🔍 VUES UTILES
-- ═══════════════════════════════════════════════════════════════════════

-- Vue : Meilleurs modèles
CREATE OR REPLACE VIEW best_models AS
SELECT 
    run_id,
    run_name,
    model_architecture,
    best_val_accuracy,
    best_train_accuracy,
    num_epochs,
    started_at,
    RANK() OVER (ORDER BY best_val_accuracy DESC) as rank
FROM training_runs
WHERE completed_at IS NOT NULL
ORDER BY best_val_accuracy DESC;


-- Vue : Classes les plus difficiles
CREATE OR REPLACE VIEW difficult_classes AS
SELECT 
    s.species_name,
    AVG(cp.f1_score) as avg_f1_score,
    AVG(cp.precision_score) as avg_precision,
    AVG(cp.recall_score) as avg_recall,
    COUNT(cp.performance_id) as num_evaluations
FROM species s
JOIN class_performance cp ON s.species_id = cp.species_id
GROUP BY s.species_id, s.species_name
ORDER BY avg_f1_score ASC;


-- Vue : Confusion pairs les plus fréquentes
CREATE OR REPLACE VIEW top_confusions AS
SELECT 
    s1.species_name as true_species,
    s2.species_name as predicted_species,
    SUM(cf.num_confusions) as total_confusions,
    AVG(cf.confusion_rate) as avg_confusion_rate
FROM confusion_pairs cf
JOIN species s1 ON cf.true_species_id = s1.species_id
JOIN species s2 ON cf.predicted_species_id = s2.species_id
GROUP BY s1.species_name, s2.species_name
ORDER BY total_confusions DESC
LIMIT 20;


-- Vue : Statistiques du dataset
CREATE OR REPLACE VIEW dataset_stats AS
SELECT 
    s.species_name,
    COUNT(CASE WHEN i.split = 'train' THEN 1 END) as train_count,
    COUNT(CASE WHEN i.split = 'val' THEN 1 END) as val_count,
    COUNT(CASE WHEN i.split = 'test' THEN 1 END) as test_count,
    COUNT(*) as total_count,
    AVG(i.quality_score) as avg_quality,
    COUNT(CASE WHEN i.is_verified = TRUE THEN 1 END) as verified_count
FROM species s
LEFT JOIN images i ON s.species_id = i.species_id
GROUP BY s.species_id, s.species_name
ORDER BY total_count DESC;


-- ═══════════════════════════════════════════════════════════════════════
-- 📝 FONCTIONS UTILES
-- ═══════════════════════════════════════════════════════════════════════

-- Fonction : Calculer l'accuracy d'un run
CREATE OR REPLACE FUNCTION calculate_run_accuracy(p_run_id INTEGER)
RETURNS DECIMAL(5, 2) AS $$
DECLARE
    accuracy DECIMAL(5, 2);
BEGIN
    SELECT 
        100.0 * COUNT(CASE WHEN is_correct = TRUE THEN 1 END) / COUNT(*)
    INTO accuracy
    FROM predictions
    WHERE run_id = p_run_id;
    
    RETURN COALESCE(accuracy, 0);
END;
$$ LANGUAGE plpgsql;


-- Fonction : Obtenir les top N modèles
CREATE OR REPLACE FUNCTION get_top_models(n INTEGER DEFAULT 5)
RETURNS TABLE (
    run_id INTEGER,
    run_name VARCHAR,
    val_accuracy DECIMAL,
    model_file VARCHAR
) AS $$
BEGIN
    RETURN QUERY
    SELECT 
        tr.run_id,
        tr.run_name,
        tr.best_val_accuracy,
        tr.model_file_path
    FROM training_runs tr
    WHERE tr.completed_at IS NOT NULL
    ORDER BY tr.best_val_accuracy DESC
    LIMIT n;
END;
$$ LANGUAGE plpgsql;


-- ═══════════════════════════════════════════════════════════════════════
-- 🔧 TRIGGERS
-- ═══════════════════════════════════════════════════════════════════════

-- Trigger : Mise à jour automatique de updated_at pour images
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER update_images_updated_at
    BEFORE UPDATE ON images
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();


-- ═══════════════════════════════════════════════════════════════════════
-- ✅ VÉRIFICATION DU SCHÉMA
-- ═══════════════════════════════════════════════════════════════════════

-- Afficher toutes les tables créées
SELECT table_name 
FROM information_schema.tables 
WHERE table_schema = 'public' 
ORDER BY table_name;

-- Afficher toutes les vues créées
SELECT table_name 
FROM information_schema.views 
WHERE table_schema = 'public' 
ORDER BY table_name;
