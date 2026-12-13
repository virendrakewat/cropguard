"""Plotting helpers for dataset exploration."""

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def plot_image_grid(samples, columns=3):
    """Show (path, label) samples as a grid of images with class titles."""
    rows = -(-len(samples) // columns)
    fig, axes = plt.subplots(
        rows, columns, figsize=(4 * columns, 4 * rows), squeeze=False
    )
    for axis in axes.flat:
        axis.axis("off")
    for axis, (path, class_name) in zip(axes.flat, samples):
        with Image.open(path) as img:
            axis.imshow(img.convert("RGB"))
        axis.set_title(class_name, fontsize=9)
    plt.tight_layout()
    return fig


def plot_class_counts(table):
    """Draw a horizontal bar chart of the image count per class."""
    fig, axis = plt.subplots(figsize=(10, 6))
    axis.barh(table["class_name"], table["image_count"])
    axis.invert_yaxis()
    axis.set_xlabel("Number of images")
    axis.set_title("Images per class (Tomato and Potato)")
    plt.tight_layout()
    return fig


def plot_labeled_batch(images, labels, class_names, columns=3, limit=9):
    """Show the first `limit` images of a batch with their class names as titles."""
    count = min(limit, len(images))
    rows = -(-count // columns)
    fig, axes = plt.subplots(
        rows, columns, figsize=(4 * columns, 4 * rows), squeeze=False
    )
    for axis in axes.flat:
        axis.axis("off")
    for axis, image, label in zip(axes.flat, images[:count], labels[:count]):
        axis.imshow(np.asarray(image).astype("uint8"))
        axis.set_title(class_names[int(label)], fontsize=9)
    plt.tight_layout()
    return fig


def plot_labeled_batch(images, labels, class_names, columns=3, count=6):
    """Show the first `count` images of a batch with their class names."""
    count = min(count, len(images))
    rows = -(-count // columns)
    fig, axes = plt.subplots(
        rows, columns, figsize=(4 * columns, 4 * rows), squeeze=False
    )
    for axis in axes.flat:
        axis.axis("off")
    for axis, image, label in zip(axes.flat, images[:count], labels[:count]):
        axis.imshow(image.astype("uint8"))
        axis.set_title(class_names[int(label)], fontsize=8)
    plt.tight_layout()
    return fig


def plot_training_curves(history):
    """Plot loss and accuracy for train and validation across epochs."""
    epochs = range(1, len(history["loss"]) + 1)
    fig, (loss_axis, accuracy_axis) = plt.subplots(1, 2, figsize=(11, 4))
    loss_axis.plot(epochs, history["loss"], label="train")
    loss_axis.plot(epochs, history["val_loss"], label="validation")
    loss_axis.set_title("Loss")
    accuracy_axis.plot(epochs, history["accuracy"], label="train")
    accuracy_axis.plot(epochs, history["val_accuracy"], label="validation")
    accuracy_axis.set_title("Accuracy")
    for axis in (loss_axis, accuracy_axis):
        axis.set_xlabel("Epoch")
        axis.legend()
    plt.tight_layout()
    return fig
