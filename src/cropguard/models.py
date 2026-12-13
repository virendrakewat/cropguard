"""Model definitions."""

import keras
from keras import layers

from cropguard.config import IMAGE_SIZE


def build_baseline_cnn(num_classes, image_size=IMAGE_SIZE, filters=(32, 64, 128),
                       dense_units=128, dropout_rate=0.3):
    """Build a small CNN baseline: Conv/Pool blocks, global pooling and a softmax head."""
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")
    if not filters:
        raise ValueError("filters must not be empty")
    if not 0.0 <= dropout_rate < 1.0:
        raise ValueError("dropout_rate must be in [0, 1)")
    inputs = keras.Input(shape=(*image_size, 3))
    x = layers.Rescaling(1.0 / 255)(inputs)
    for channel_count in filters:
        x = layers.Conv2D(channel_count, 3, padding="same", activation="relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(dense_units, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="baseline_cnn")
