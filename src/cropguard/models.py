"""Model definitions."""

import keras
from keras import layers

from cropguard.config import IMAGE_SIZE, RANDOM_SEED


def build_augmentation(rotation_factor=0.1, zoom_factor=0.1, brightness_factor=0.15,
                       seed=RANDOM_SEED):
    """Build random flip, rotation, zoom and brightness layers (active only in training)."""
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical", seed=seed),
            layers.RandomRotation(rotation_factor, seed=seed),
            layers.RandomZoom(zoom_factor, seed=seed),
            layers.RandomBrightness(brightness_factor, value_range=(0, 255), seed=seed),
        ],
        name="augmentation",
    )


def build_baseline_cnn(num_classes, image_size=IMAGE_SIZE, filters=(32, 64, 128),
                       dense_units=128, dropout_rate=0.3, augmentation=None,
                       name="baseline_cnn"):
    """Build a small CNN: optional augmentation, Conv/Pool blocks, global pooling, softmax."""
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")
    if not filters:
        raise ValueError("filters must not be empty")
    if not 0.0 <= dropout_rate < 1.0:
        raise ValueError("dropout_rate must be in [0, 1)")
    inputs = keras.Input(shape=(*image_size, 3))
    x = inputs
    if augmentation is not None:
        x = augmentation(x)
    x = layers.Rescaling(1.0 / 255)(x)
    for channel_count in filters:
        x = layers.Conv2D(channel_count, 3, padding="same", activation="relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(dense_units, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name=name)


def build_mobilenetv2_classifier(num_classes, image_size=IMAGE_SIZE, dropout_rate=0.2,
                                 weights="imagenet", augmentation=None,
                                 name="mobilenetv2_cropguard"):
    """Build a frozen MobileNetV2 feature extractor with a new softmax head.

    The model takes raw 0-255 RGB pixels and scales them to [-1, 1] internally,
    which is the preprocessing MobileNetV2 was trained with.
    """
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")
    if not 0.0 <= dropout_rate < 1.0:
        raise ValueError("dropout_rate must be in [0, 1)")
    if weights not in ("imagenet", None):
        raise ValueError("weights must be 'imagenet' or None")
    base_model = keras.applications.MobileNetV2(
        input_shape=(*image_size, 3), include_top=False, weights=weights
    )
    base_model.trainable = False
    inputs = keras.Input(shape=(*image_size, 3))
    x = inputs
    if augmentation is not None:
        x = augmentation(x)
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="mobilenet_preprocessing")(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name=name)


def unfreeze_top_layers(model, layer_count, base_name="mobilenetv2_1.00_224"):
    """Make the last `layer_count` layers of the base trainable, keeping BatchNorm frozen.

    The model must be compiled again after this call for the change to take effect.
    """
    base_model = model.get_layer(base_name)
    if not 0 < layer_count <= len(base_model.layers):
        raise ValueError(
            f"layer_count must be between 1 and {len(base_model.layers)}"
        )
    base_model.trainable = True
    for layer in base_model.layers[:-layer_count]:
        layer.trainable = False
    for layer in base_model.layers[-layer_count:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    return model


def unfreeze_top_layers(model, layer_count=30, base_name="mobilenetv2_1.00_224"):
    """Unfreeze the last `layer_count` base layers, keeping BatchNormalization frozen.

    The model must be compiled again after this call for the change to take effect.
    """
    if layer_count < 1:
        raise ValueError("layer_count must be at least 1")
    base_model = model.get_layer(base_name)
    if layer_count > len(base_model.layers):
        raise ValueError(
            f"layer_count {layer_count} exceeds the {len(base_model.layers)} base layers"
        )
    base_model.trainable = True
    for layer in base_model.layers[:-layer_count]:
        layer.trainable = False
    for layer in base_model.layers[-layer_count:]:
        layer.trainable = not isinstance(layer, layers.BatchNormalization)
    return model
