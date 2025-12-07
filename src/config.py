from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "oxford-iiit-pet"
IMAGES_DIR = DATA_DIR / "images"
ANNOTATIONS_DIR = DATA_DIR / "annotations"

OTHER_ROOT_DIR = PROJECT_ROOT / "data" / "other"     
CALTECH256_DIR = OTHER_ROOT_DIR / "256_ObjectCategories"

IMAGE_SIZE = (224, 224)   
BATCH_SIZE = 32
NUM_SPECIES = 3         
NUM_BREEDS = 37          
RANDOM_SEED = 42

SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"
SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)

PAWENTA_MOBILENETV2_PATH = SAVED_MODELS_DIR / "pawenta_mobilenetv2.keras"
PAWENTA_EFFICIENTNETB0_PATH = SAVED_MODELS_DIR / "pawenta_efficientnetb0.keras"
PAWENTA_EFFICIENTNETB0_OTHER_PATH = SAVED_MODELS_DIR / "pawenta_efficientnetb0_other.keras"

PAWENTA_MODEL_PATH = PAWENTA_EFFICIENTNETB0_OTHER_PATH