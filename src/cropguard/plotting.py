"""Plotting helpers for dataset exploration."""

import matplotlib.pyplot as plt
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
