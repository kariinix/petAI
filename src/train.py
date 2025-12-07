import tensorflow as tf

from .config import (
    IMAGE_SIZE,
    BATCH_SIZE,
    PAWENTA_MODEL_PATH,
)
from .data_utils import build_datasets
from .model_utils import build_pawenta_model, unfreeze_top_layers


def main():
    print("Готуємо датасети...")
    train_ds, val_ds, test_ds = build_datasets(
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
    )

    print("Будуємо модель...")
    model = build_pawenta_model(IMAGE_SIZE)
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_species_output_accuracy",
            patience=5,
            restore_best_weights=True,
            mode="max",  
        )
    ]

    print("=== Стадія 1: навчання голів ===")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=15,
        callbacks=callbacks,
    )

    print("=== Стадія 2: fine-tuning верхніх шарів EfficientNetB0 ===")
    model = unfreeze_top_layers(model, num_layers=80, fine_tune_lr=1e-5)
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=15,
        callbacks=callbacks,
    )

    print("Оцінка на тестовому наборі...")
    results = model.evaluate(test_ds, return_dict=True)
    print("Test metrics:", results)

    print(f"Зберігання моделі в: {PAWENTA_MODEL_PATH}")
    model.save(PAWENTA_MODEL_PATH)


if __name__ == "__main__":
    main()