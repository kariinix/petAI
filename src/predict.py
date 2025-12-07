import sys
from pathlib import Path
import re

import numpy as np
import tensorflow as tf

from .config import PAWENTA_MODEL_PATH
from .model_utils import masked_sparse_cce

SPECIES_LABELS = ["cat", "dog", "other"]

BREED_LABELS = [
    "Abyssinian",
    "american_bulldog",
    "american_pit_bull_terrier",
    "basset_hound",
    "beagle",
    "Bengal",
    "Birman",
    "Bombay",
    "boxer",
    "British_Shorthair",
    "chihuahua",
    "Egyptian_Mau",
    "English_cocker_spaniel",
    "English_setter",
    "german_shorthaired",
    "great_pyrenees",
    "havanese",
    "japanese_chin",
    "keeshond",
    "leonberger",
    "Maine_Coon",
    "miniature_pinscher",
    "newfoundland",
    "Persian",
    "pomeranian",
    "pug",
    "Ragdoll",
    "Russian_Blue",
    "saint_bernard",
    "Samoyed",
    "scottish_terrier",
    "shiba_inu",
    "Siamese",
    "Sphynx",
    "staffordshire_bull_terrier",
    "wheaten_terrier",
    "yorkshire_terrier",
][:37]

BREED_CONF_THRESHOLD = 0.70
NO_BREED_LABEL = "NO breed"


def load_image_for_inference(image_path: Path, target_size) -> tf.Tensor:
    image_bytes = tf.io.read_file(str(image_path))
    image = tf.image.decode_jpeg(image_bytes, channels=3)
    image = tf.image.resize(image, target_size)
    image = tf.cast(image, tf.float32)
    image = tf.expand_dims(image, axis=0)
    return image


def run_single_prediction(model: tf.keras.Model, image_path: Path, target_size):
    image = load_image_for_inference(image_path, target_size)
    species_pred, breed_pred = model.predict(image)

    species_idx = int(np.argmax(species_pred[0]))
    species_conf = float(np.max(species_pred[0]))
    species_name = SPECIES_LABELS[species_idx]

    breed_idx = int(np.argmax(breed_pred[0]))
    breed_conf = float(np.max(breed_pred[0]))

    if species_name == "other":
        breed_name = NO_BREED_LABEL
    elif breed_conf < BREED_CONF_THRESHOLD:
        breed_name = NO_BREED_LABEL
    else:
        breed_name = BREED_LABELS[breed_idx]

    print(f"=== Результат для {image_path.name} ===")
    print(f"На фото: {species_name} (ймовірність: {species_conf:.3f})")
    print(f"Порода: {breed_name} (ймовірність: {breed_conf:.3f})")

    if species_name == "other":
        print("Модель вважає, що це не кіт і не собака.")
    elif breed_name == NO_BREED_LABEL:
        print(f"Модель не впевнена у породі (менше {BREED_CONF_THRESHOLD*100:.0f}% впевненості)")


def extract_number(path: Path) -> int:
    match = re.search(r"\d+", path.stem)
    return int(match.group()) if match else 0


def main():
    if len(sys.argv) < 2:
        print("Використання:")
        print("  python -m src.predict test_images/test38.jpg")
        print("  python -m src.predict test_images")
        sys.exit(1)

    image_path = Path(sys.argv[1])
    if not image_path.exists():
        print(f"Файл або директорію {image_path} не знайдено")
        sys.exit(1)

    print("Завантаження моделі...")
    model = tf.keras.models.load_model(
    PAWENTA_MODEL_PATH,
    custom_objects={"masked_sparse_cce": masked_sparse_cce},
    )


    input_shape = model.input_shape  
    target_size = (input_shape[1], input_shape[2])

    if image_path.is_dir():
        images = sorted(list(image_path.glob("*.jpg")), key=extract_number)
        if not images:
            print("У директорії немає .jpg файлів")
            sys.exit(0)

        for img in images:
            run_single_prediction(model, img, target_size)
            print()
    else:
        run_single_prediction(model, image_path, target_size)


if __name__ == "__main__":
    main()