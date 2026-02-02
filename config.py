import os

# Discord
TOKEN = os.getenv("DISCORD_TOKEN")
DISCORD_TOKEN = TOKEN
GUILD_ID = 1461682729992060950

# PostgreSQL
DB_CONFIG = {
    'host': 'localhost',
    'port': 5432,
    'database': 'penguin_classifier',
    'user': 'postgres',
    'password': 'admin'
}

# Modèle
MODEL_PATH = "best_manchot_model.pth"
USE_CUDA = True

# Prédiction
CONFIDENCE_THRESHOLD = 0.7
TOP_K_PREDICTIONS = 3

# Image
IMAGE_SIZE = (224, 224)
ALLOWED_IMAGE_FORMATS = ['jpg', 'jpeg', 'png', 'webp']
MAX_IMAGE_SIZE = 10 * 1024 * 1024  # 10 MB

# Stockage
STORE_IMAGES = True
STORE_METADATA = True

# Bot
AUTO_ANALYZE_IMAGES = True
COMMAND_PREFIX = "!"

# Logging
LOG_LEVEL = "INFO"
PRINT_PREDICTIONS = True

# Features
ENABLE_STATS = True
ENABLE_EXPORT = True
ENABLE_CORRECTION = True

# Couleurs embeds Discord
EMBED_COLOR_SUCCESS = 0x00FF00
EMBED_COLOR_WARNING = 0xFFAA00
EMBED_COLOR_ERROR = 0xFF0000
EMBED_COLOR_INFO = 0x0099FF

# Messages
MESSAGES = {
    'analyzing': '🔍 Analyse de l\'image en cours...',
    'error_no_model': '❌ Le modèle de prédiction n\'est pas chargé.',
    'error_no_db': '❌ Base de données non connectée',
    'error_processing': '❌ Erreur lors de l\'analyse : {}',
    'upload_instruction': '🐧 Envoyez une image de manchot et je l\'analyserai automatiquement!',
}