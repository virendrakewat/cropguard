"""Grad-CAM: highlight the image regions that drove a classifier's prediction."""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image

from cropguard.config import RANDOM_SEED

BASE_LAYER_NAME = "mobilenetv2_1.00_224"


def compute_gradcam(model, image, class_index=None, base_name=BASE_LAYER_NAME):
    """Return (heatmap in [0, 1], explained class index, class probabilities)."""
    image = np.asarray(image, dtype="float32")
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("image must have shape (height, width, 3)")
    if base_name not in [layer.name for layer in model.layers]:
        raise ValueError(f"Layer '{base_name}' not found in the model")
    batch = tf.convert_to_tensor(image[np.newaxis])
    with tf.GradientTape() as tape:
        tape.watch(batch)
        activations = batch
        feature_maps = None
        for layer in model.layers:
            if isinstance(layer, keras.layers.InputLayer):
                continue
            activations = layer(activations)
            if layer.name == base_name:
                feature_maps = activations
        probabilities = activations
        if class_index is None:
            class_index = int(tf.argmax(probabilities[0]))
        if not 0 <= class_index < probabilities.shape[-1]:
            raise ValueError("class_index is outside the model's output range")
        class_score = probabilities[0, class_index]
    gradients = tape.gradient(class_score, feature_maps)
    if gradients is None:
        raise RuntimeError("No gradient reached the feature maps")
    channel_weights = tf.reduce_mean(gradients, axis=(1, 2))
    heatmap = tf.nn.relu(tf.reduce_sum(feature_maps[0] * channel_weights[0], axis=-1))
    peak = float(tf.reduce_max(heatmap))
    heatmap = heatmap.numpy()
    if peak > 0.0:
        heatmap = heatmap / peak
    return heatmap, int(class_index), probabilities[0].numpy()


def resize_heatmap(heatmap, size):
    """Resize a small heatmap to `size` = (height, width) with bilinear interpolation."""
    heatmap = np.asarray(heatmap, dtype="float32")
    if heatmap.ndim != 2:
        raise ValueError("heatmap must be 2-D")
    height, width = size
    resized = Image.fromarray(heatmap, mode="F").resize((width, height), Image.BILINEAR)
    return np.clip(np.asarray(resized), 0.0, 1.0)


def select_examples(labels, predictions, correct_count=3, wrong_count=3, seed=RANDOM_SEED):
    """Pick random correct and wrong prediction indices; return both as sorted arrays."""
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    if labels.ndim != 1 or labels.shape != predictions.shape:
        raise ValueError("labels and predictions must be 1-D arrays of equal length")
    if correct_count < 0 or wrong_count < 0:
        raise ValueError("counts must not be negative")
    rng = np.random.default_rng(seed)
    chosen = []
    for pool, count in ((np.flatnonzero(labels == predictions), correct_count),
                        (np.flatnonzero(labels != predictions), wrong_count)):
        take = min(count, len(pool))
        chosen.append(np.sort(rng.choice(pool, size=take, replace=False)))
    return chosen[0], chosen[1]


def fetch_images(dataset, indices):
    """Return (images, labels) for the given positions of an unshuffled dataset."""
    indices = np.asarray(indices, dtype=int)
    if indices.ndim != 1 or len(indices) == 0:
        raise ValueError("indices must be a non-empty 1-D array")
    position_of = {int(index): place for place, index in enumerate(indices)}
    if len(position_of) != len(indices):
        raise ValueError("indices must be unique")
    images = [None] * len(indices)
    labels = [None] * len(indices)
    offset = 0
    for batch_images, batch_labels in dataset:
        batch_images = np.asarray(batch_images)
        batch_labels = np.asarray(batch_labels)
        for within_batch in range(len(batch_images)):
            place = position_of.get(offset + within_batch)
            if place is not None:
                images[place] = batch_images[within_batch]
                labels[place] = int(batch_labels[within_batch])
        offset += len(batch_images)
    if any(image is None for image in images):
        raise IndexError("Some indices are outside the dataset")
    return np.stack(images).astype("float32"), np.asarray(labels)
