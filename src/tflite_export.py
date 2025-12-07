from pathlib import Path

import tensorflow as tf

from .config import PAWENTA_MODEL_PATH, SAVED_MODELS_DIR
from .model_utils import masked_sparse_cce 

def main():
    model_path = PAWENTA_MODEL_PATH
    print(f"Завантажую модель з: {model_path}")

    model = tf.keras.models.load_model(
        model_path,
        custom_objects={"masked_sparse_cce": masked_sparse_cce},
    )

    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    tflite_model = converter.convert()

    out_path = SAVED_MODELS_DIR / "pawenta_efficientnetb0_other.tflite"
    out_path.write_bytes(tflite_model)

    print(f"TFLite-модель збережено в: {out_path}")


if __name__ == "__main__":
    main()
