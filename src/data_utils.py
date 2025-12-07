from pathlib import Path
from typing import Tuple, List

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from .config import (
    IMAGES_DIR,
    ANNOTATIONS_DIR,
    CALTECH256_DIR,
    IMAGE_SIZE,
    BATCH_SIZE,
    RANDOM_SEED,
    NUM_SPECIES,
)


def _load_oxford_pet_annotations() -> Tuple[List[str], List[int], List[int]]:
    list_path = ANNOTATIONS_DIR / "list.txt"
    image_paths: List[str] = []
    species_labels: List[int] = []
    breed_labels: List[int] = []

    with open(list_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            image_name = parts[0]
            class_id = int(parts[1])    
            species_id = int(parts[2])  

            species = species_id - 1            
            breed = class_id - 1               

            img_path = IMAGES_DIR / f"{image_name}.jpg"
            image_paths.append(str(img_path))
            species_labels.append(species)
            breed_labels.append(breed)

    return image_paths, species_labels, breed_labels


def _load_other_images() -> Tuple[List[str], List[int], List[int]]:
    if not CALTECH256_DIR.exists():
        print(f"[CALTECH256_DIR не знайдена: {CALTECH256_DIR}")
        return [], [], []

    image_paths: List[str] = []
    species_labels: List[int] = []
    breed_labels: List[int] = []

    for class_dir in sorted(CALTECH256_DIR.iterdir()):
        if not class_dir.is_dir():
            continue

        for img_path in class_dir.glob("*.jpg"):
            image_paths.append(str(img_path))
            species_labels.append(2)  
            breed_labels.append(-1)  

    print(f"Завантажено {len(image_paths)} зображень для класу 'other' з Caltech-256")
    return image_paths, species_labels, breed_labels


def _make_tf_dataset(
    paths: np.ndarray,
    species_labels: np.ndarray,
    breed_labels: np.ndarray,
    batch_size: int,
    image_size: Tuple[int, int],
    shuffle: bool,
) -> tf.data.Dataset:

    def _parse_fn(path, species, breed):
        image_bytes = tf.io.read_file(path)
        image = tf.image.decode_jpeg(image_bytes, channels=3)
        image = tf.image.resize(image, image_size)
        image = tf.cast(image, tf.float32)
        return image, {
            "species_output": species,
            "breed_output": breed,
        }

    ds = tf.data.Dataset.from_tensor_slices((paths, species_labels, breed_labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(paths), seed=RANDOM_SEED)
    ds = ds.map(_parse_fn, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def build_datasets(
    batch_size: int = BATCH_SIZE,
    image_size: Tuple[int, int] = IMAGE_SIZE,
):
    pet_paths, pet_species, pet_breeds = _load_oxford_pet_annotations()
    other_paths, other_species, other_breeds = _load_other_images()

    all_paths = np.array(pet_paths + other_paths)
    all_species = np.array(pet_species + other_species, dtype=np.int32)
    all_breeds = np.array(pet_breeds + other_breeds, dtype=np.int32)

    print(f"Всього зображень: {len(all_paths)}")
    unique_species, counts_species = np.unique(all_species, return_counts=True)
    print("Розподіл по species (0=cat,1=dog,2=other):")
    for s, c in zip(unique_species, counts_species):
        print(f"  species={s}: {c}")

    train_val_paths, test_paths, train_val_species, test_species, train_val_breeds, test_breeds = train_test_split(
        all_paths,
        all_species,
        all_breeds,
        test_size=0.1,
        random_state=RANDOM_SEED,
        stratify=all_species,
    )

    train_paths, val_paths, train_species, val_species, train_breeds, val_breeds = train_test_split(
        train_val_paths,
        train_val_species,
        train_val_breeds,
        test_size=0.1,
        random_state=RANDOM_SEED,
        stratify=train_val_species,
    )

    train_ds = _make_tf_dataset(train_paths, train_species, train_breeds, batch_size, image_size, shuffle=True)
    val_ds = _make_tf_dataset(val_paths, val_species, val_breeds, batch_size, image_size, shuffle=False)
    test_ds = _make_tf_dataset(test_paths, test_species, test_breeds, batch_size, image_size, shuffle=False)

    return train_ds, val_ds, test_ds