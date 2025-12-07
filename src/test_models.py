from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, List

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from .config import (
    PROJECT_ROOT,
    PAWENTA_MOBILENETV2_PATH,
    PAWENTA_EFFICIENTNETB0_PATH,
    PAWENTA_EFFICIENTNETB0_OTHER_PATH,
)
from .model_utils import masked_sparse_cce
from .predict import (
    SPECIES_LABELS,
    BREED_LABELS,
    BREED_CONF_THRESHOLD,
    NO_BREED_LABEL,
    load_image_for_inference,
)

GROUND_TRUTH: Dict[str, Dict[str, Optional[str]]] = {
    "test1.jpg": {"species": "cat", "breed": "Abyssinian"},
    "test2.jpg": {"species": "dog", "breed": "american_bulldog"},
    "test3.jpg": {"species": "dog", "breed": "american_pit_bull_terrier"},
    "test4.jpg": {"species": "dog", "breed": "basset_hound"},
    "test5.jpg": {"species": "dog", "breed": "beagle"},
    "test6.jpg": {"species": "cat", "breed": "Bengal"},
    "test7.jpg": {"species": "cat", "breed": "Birman"},
    "test8.jpg": {"species": "cat", "breed": "Bombay"},
    "test9.jpg": {"species": "dog", "breed": "boxer"},
    "test10.jpg": {"species": "cat", "breed": "British_Shorthair"},
    "test11.jpg": {"species": "dog", "breed": "chihuahua"},
    "test12.jpg": {"species": "cat", "breed": "Egyptian_Mau"},
    "test13.jpg": {"species": "dog", "breed": "English_cocker_spaniel"},
    "test14.jpg": {"species": "dog", "breed": "English_setter"},
    "test15.jpg": {"species": "dog", "breed": "german_shorthaired"},
    "test16.jpg": {"species": "dog", "breed": "great_pyrenees"},
    "test17.jpg": {"species": "dog", "breed": "havanese"},
    "test18.jpg": {"species": "dog", "breed": "japanese_chin"},
    "test19.jpg": {"species": "dog", "breed": "keeshond"},
    "test20.jpg": {"species": "dog", "breed": "leonberger"},
    "test21.jpg": {"species": "cat", "breed": "Maine_Coon"},
    "test22.jpg": {"species": "dog", "breed": "miniature_pinscher"},
    "test23.jpg": {"species": "dog", "breed": "newfoundland"},
    "test24.jpg": {"species": "cat", "breed": "Persian"},
    "test25.jpg": {"species": "dog", "breed": "pomeranian"},
    "test26.jpg": {"species": "dog", "breed": "pug"},
    "test27.jpg": {"species": "cat", "breed": "Ragdoll"},
    "test28.jpg": {"species": "cat", "breed": "Russian_Blue"},
    "test29.jpg": {"species": "dog", "breed": "saint_bernard"},
    "test30.jpg": {"species": "dog", "breed": "Samoyed"},
    "test31.jpg": {"species": "dog", "breed": "scottish_terrier"},
    "test32.jpg": {"species": "dog", "breed": "shiba_inu"},
    "test33.jpg": {"species": "cat", "breed": "Siamese"},
    "test34.jpg": {"species": "cat", "breed": "Sphynx"},
    "test35.jpg": {"species": "dog", "breed": "staffordshire_bull_terrier"},
    "test36.jpg": {"species": "dog", "breed": "wheaten_terrier"},
    "test37.jpg": {"species": "dog", "breed": "yorkshire_terrier"},

    "test38.jpg": {"species": "other", "breed": None},
    "test39.jpg": {"species": "other", "breed": None},

    "test40.jpg": {"species": "dog", "breed": None},
    "test41.jpg": {"species": "dog", "breed": None},
    "test42.jpg": {"species": "dog", "breed": None},

    "test43.jpg": {"species": "cat", "breed": None},
    "test44.jpg": {"species": "cat", "breed": None},
    "test45.jpg": {"species": "other", "breed": None},
    "test46.jpg": {"species": "other", "breed": None},
    "test47.jpg": {"species": "other", "breed": None},
    "test48.jpg": {"species": "dog", "breed": "basset_hound"},   
    "test49.jpg": {"species": "dog", "breed": "beagle"},
    "test50.jpg": {"species": "cat", "breed": "Bengal"},
    "test51.jpg": {"species": "cat", "breed": "Egyptian_Mau"},
    "test52.jpg": {"species": "dog", "breed": "newfoundland"},
    "test53.jpg": {"species": "cat", "breed": "Ragdoll"},
    "test54.jpg": {"species": "cat", "breed": "Russian_Blue"},
    "test55.jpg": {"species": "dog", "breed": "staffordshire_bull_terrier"},
    "test56.jpg": {"species": "dog", "breed": "basset_hound"}, 
    "test57.jpg": {"species": "cat", "breed": "Russian_Blue"},
    "test58.jpg": {"species": "dog", "breed": "staffordshire_bull_terrier"}, 
    "test59.jpg": {"species": "cat", "breed": "Russian_Blue"},
    "test60.jpg": {"species": "cat", "breed": "Russian_Blue"},
    "test61.jpg": {"species": "dog", "breed": "basset_hound"}, 
    "test62.jpg": {"species": "dog", "breed": "basset_hound"}, 
    "test63.jpg": {"species": "dog", "breed": "basset_hound"}, 
    "test64.jpg": {"species": "dog", "breed": "staffordshire_bull_terrier"}, 
    "test65.jpg": {"species": "dog", "breed": "staffordshire_bull_terrier"}, 
    "test66.jpg": {"species": "cat", "breed": "Bengal"},
    "test67.jpg": {"species": "cat", "breed": "Abyssinian"},
    "test68.jpg": {"species": "cat", "breed": "Bengal"},
    "test69.jpg": {"species": "cat", "breed": "Bengal"},
    "test70.jpg": {"species": "cat", "breed": "Bengal"},
    "test71.jpg": {"species": "dog", "breed": "staffordshire_bull_terrier"},
    "test72.jpg": {"species": "dog", "breed": "staffordshire_bull_terrier"},
    "test73.jpg": {"species": "dog", "breed": "staffordshire_bull_terrier"},

}

TEST_IMAGES_DIR = PROJECT_ROOT / "test_images"

def get_image_index(filename: str) -> int:

    stem = Path(filename).stem  # 'test1'
    return int(stem.replace("test", ""))


def load_model(model_path: Path) -> tf.keras.Model:
    """Завантаження моделі з урахуванням custom loss."""
    print(f"\n=== Завантаження моделі ===")
    print(f"Шлях: {model_path}")
    model = tf.keras.models.load_model(
        model_path,
        custom_objects={"masked_sparse_cce": masked_sparse_cce},
    )
    print(model.summary(expand_nested=False))
    return model


def predict_single(
    model: tf.keras.Model, image_path: Path
) -> Tuple[str, str, float, float]:

    input_shape = model.input_shape
    target_size = (input_shape[1], input_shape[2])

    image = load_image_for_inference(image_path, target_size)
    species_pred, breed_pred = model.predict(image, verbose=0)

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

    return species_name, breed_name, species_conf, breed_conf


def evaluate_on_test_images(
    model: tf.keras.Model, model_name: str
) -> Tuple[float, Optional[float], List[float], List[float]]:

    print(f"\n=== Оцінка моделі на test_images: {model_name} ===")

    num_images = len(GROUND_TRUTH)
    species_conf_per_image: List[float] = [np.nan] * num_images
    breed_conf_per_image: List[float] = [np.nan] * num_images

    species_correct = 0
    species_total = 0

    breed_correct = 0
    breed_total = 0

    image_paths = sorted(
        TEST_IMAGES_DIR.glob("test*.jpg"),
        key=lambda p: get_image_index(p.name),
    )

    for img_path in image_paths:
        filename = img_path.name
        gt = GROUND_TRUTH.get(filename)

        if gt is None:
            print(f"[skip] {filename}: ground truth не заданий")
            continue

        img_idx = get_image_index(filename) - 1  

        gt_species = gt["species"]        
        gt_breed = gt["breed"]  

        pred_species, pred_breed, species_conf, breed_conf = predict_single(
            model, img_path
        )

        print(
            f"{filename}: "
            f"GT species = {gt_species}, pred = {pred_species} ({species_conf:.3f}); "
            f"GT breed = {gt_breed}, pred = {pred_breed} ({breed_conf:.3f})"
        )

        species_conf_per_image[img_idx] = species_conf
        if gt_breed is not None:
            breed_conf_per_image[img_idx] = breed_conf

        species_total += 1

        if gt_species == "other":
            if pred_species == "other":
                species_correct += 1
        else:
            if pred_species == gt_species:
                species_correct += 1

        if gt_breed is not None:
            breed_total += 1
            if pred_breed == gt_breed:
                breed_correct += 1

    species_acc = species_correct / species_total if species_total > 0 else 0.0
    breed_acc = breed_correct / breed_total if breed_total > 0 else None

    print(
        f"\n[{model_name}] Точність по виду (species): "
        f"{species_correct}/{species_total} = {species_acc:.3f}"
    )
    if breed_total:
        print(
            f"[{model_name}] Точність по породі (breed): "
            f"{breed_correct}/{breed_total} = {breed_acc:.3f}"
        )
    else:
        print(f"[{model_name}] Точність по породі (breed): немає даних (breed_total=0)")

    return species_acc, breed_acc, species_conf_per_image, breed_conf_per_image


def plot_species_accuracy(results):

    names = [r["name"] for r in results]
    species_accs = [r["species_acc"] for r in results]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(names, species_accs, color="#F4A259") 

    plt.ylim(0, 1.05)
    plt.ylabel("Точність визначення виду тварини")
    plt.title("Порівняння моделей (species)")

    for bar, acc in zip(bars, species_accs):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.015,
            f"{acc * 100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=12,
        )

    plt.tight_layout()
    out_path = PROJECT_ROOT / "species_accuracy.png"
    plt.savefig(out_path)
    print(f"\nГрафік species збережено в: {out_path}")


def plot_breed_accuracy(results):

    names = [r["name"] for r in results]
    breed_accs = [
        r["breed_acc"] if r["breed_acc"] is not None else 0 for r in results
    ]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(names, breed_accs, color="#8C5E3C")

    plt.ylim(0, 1.05)
    plt.ylabel("Точність визначення породи")
    plt.title("Порівняння моделей (breed)")

    for bar, acc in zip(bars, breed_accs):
        label = f"{acc * 100:.1f}%" if acc > 0 else "—"
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.015,
            label,
            ha="center",
            va="bottom",
            fontsize=12,
        )

    plt.tight_layout()
    out_path = PROJECT_ROOT / "breed_accuracy.png"
    plt.savefig(out_path)
    print(f"Графік breed збережено в: {out_path}")


def main():
    if not TEST_IMAGES_DIR.exists():
        raise SystemExit(f"Не знайдено директорію test_images: {TEST_IMAGES_DIR}")

    models_info = [
        (PAWENTA_MOBILENETV2_PATH, "MobileNetV2"),
        (PAWENTA_EFFICIENTNETB0_PATH, "EfficientNetB0"),
        (PAWENTA_EFFICIENTNETB0_OTHER_PATH, "EfficientNetB0 + other"),
    ]

    results = []

    for path, name in models_info:
        if not path.exists():
            print(f"\nПропускаю {name}: файл моделі не знайдено ({path})")
            continue

        model = load_model(path)
        species_acc, breed_acc, species_conf, breed_conf = evaluate_on_test_images(
            model, name
        )
        results.append(
            {
                "name": name,
                "species_acc": species_acc,
                "breed_acc": breed_acc,
                "species_conf": species_conf,
                "breed_conf": breed_conf,
            }
        )

    if not results:
        print("Немає жодної моделі для порівняння.")
        return

    plot_species_accuracy(results)
    plot_breed_accuracy(results)


if __name__ == "__main__":
    main()
