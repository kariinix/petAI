from typing import Tuple

import tensorflow as tf
from tensorflow.keras import layers, models

from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input

from .config import IMAGE_SIZE, NUM_SPECIES, NUM_BREEDS

from keras.saving import register_keras_serializable

def masked_sparse_cce(y_true, y_pred):

    y_true = tf.cast(y_true, tf.int32)
    mask = tf.not_equal(y_true, -1)

    safe_y_true = tf.where(mask, y_true, 0)
    loss = tf.keras.losses.sparse_categorical_crossentropy(safe_y_true, y_pred)
    loss = tf.where(mask, loss, 0.0)

    return loss


def build_pawenta_model(image_size: Tuple[int, int] = IMAGE_SIZE) -> tf.keras.Model:

    inputs = layers.Input(shape=(*image_size, 3), name="image_input")

    x = preprocess_input(inputs)

    x = layers.RandomFlip("horizontal")(x)
    x = layers.RandomRotation(0.05)(x)
    x = layers.RandomZoom(0.1)(x)

    base_model = EfficientNetB0(
        input_shape=(*image_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)

    species_output = layers.Dense(
        NUM_SPECIES,
        activation="softmax",
        name="species_output",
    )(x)

    breed_output = layers.Dense(
        NUM_BREEDS,
        activation="softmax",
        name="breed_output",
    )(x)

    model = models.Model(inputs=inputs, outputs=[species_output, breed_output], name="pawenta_efficientnetb0")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss={
            "species_output": tf.keras.losses.SparseCategoricalCrossentropy(),
            "breed_output": masked_sparse_cce,
        },
        loss_weights={
            "species_output": 1.0,
            "breed_output": 1.0,
        },
        metrics={
            "species_output": ["accuracy"],
            "breed_output": ["accuracy"],
        },
    )

    return model


def unfreeze_top_layers(model: tf.keras.Model, num_layers: int = 80, fine_tune_lr: float = 1e-5):
    
    base_model = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and layer.name.startswith("efficientnetb0"):
            base_model = layer
            break

    if base_model is None:
        print("Не знайдено підмодель EfficientNetB0.")
        return model

    base_model.trainable = True
    for layer in base_model.layers[:-num_layers]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=fine_tune_lr),
        loss={
            "species_output": tf.keras.losses.SparseCategoricalCrossentropy(),
            "breed_output": masked_sparse_cce,
        },
        loss_weights={
            "species_output": 1.0,
            "breed_output": 1.0,
        },
        metrics={
            "species_output": ["accuracy"],
            "breed_output": ["accuracy"],
        },
    )

    return model