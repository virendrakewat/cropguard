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


def plot_confusion_matrix(matrix, class_names):
    """Plot a row-normalised confusion matrix (each row shows recall per class)."""
    matrix = np.asarray(matrix, dtype=float)
    row_totals = matrix.sum(axis=1, keepdims=True)
    normalised = np.divide(matrix, row_totals, out=np.zeros_like(matrix),
                           where=row_totals > 0)
    count = len(class_names)
    fig, axis = plt.subplots(figsize=(11, 9))
    image = axis.imshow(normalised, cmap="Blues", vmin=0.0, vmax=1.0)
    axis.set_xticks(range(count))
    axis.set_yticks(range(count))
    axis.set_xticklabels(range(count), fontsize=8)
    axis.set_yticklabels([f"{i} {name}" for i, name in enumerate(class_names)],
                         fontsize=8)
    axis.set_xlabel("Predicted class index")
    axis.set_ylabel("True class")
    for row in range(count):
        for column in range(count):
            value = normalised[row, column]
            if value >= 0.005:
                axis.text(column, row, f"{value:.2f}", ha="center", va="center",
                          fontsize=6,
                          color="white" if value > 0.5 else "black")
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    plt.tight_layout()
    return fig


def plot_augmentation_preview(augmentation, image, count=5):
    """Show one original image next to `count` randomly augmented versions."""
    batch = np.repeat(np.asarray(image, dtype="float32")[np.newaxis], count, axis=0)
    augmented = np.asarray(augmentation(batch, training=True))
    columns = count + 1
    fig, axes = plt.subplots(1, columns, figsize=(3 * columns, 3.4), squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    axes[0, 0].imshow(np.clip(image, 0, 255).astype("uint8"))
    axes[0, 0].set_title("Original", fontsize=9)
    for index in range(count):
        axes[0, index + 1].imshow(np.clip(augmented[index], 0, 255).astype("uint8"))
        axes[0, index + 1].set_title(f"Augmented {index + 1}", fontsize=9)
    plt.tight_layout()
    return fig


def plot_confidence_analysis(confidences, correct, table, threshold=None):
    """Plot confidence histograms (correct vs wrong) and the coverage/accuracy trade-off."""
    confidences = np.asarray(confidences, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    fig, (hist_axis, trade_axis) = plt.subplots(1, 2, figsize=(12, 4))
    bins = np.linspace(0.0, 1.0, 21)
    hist_axis.hist(confidences[correct], bins=bins, alpha=0.7, label="correct")
    hist_axis.hist(confidences[~correct], bins=bins, alpha=0.7, label="wrong")
    hist_axis.set_yscale("log")
    hist_axis.set_xlabel("Confidence")
    hist_axis.set_ylabel("Images (log scale)")
    hist_axis.set_title("Confidence distribution")
    trade_axis.plot(table["threshold"], table["coverage"], marker="o", label="coverage")
    trade_axis.plot(table["threshold"], table["answered_accuracy"], marker="o",
                    label="accuracy on answered")
    trade_axis.set_xlabel("Threshold")
    trade_axis.set_title("Coverage vs accuracy")
    if threshold is not None:
        for axis in (hist_axis, trade_axis):
            axis.axvline(threshold, color="gray", linestyle="--", label="chosen threshold")
    for axis in (hist_axis, trade_axis):
        axis.legend()
    plt.tight_layout()
    return fig


def plot_gradcam_grid(images, heatmaps, true_labels, predicted_labels, confidences,
                      class_names, alpha=0.45):
    """Show each image with its Grad-CAM overlay; green titles are correct, red are wrong."""
    count = len(images)
    if not (len(heatmaps) == len(true_labels) == len(predicted_labels)
            == len(confidences) == count) or count == 0:
        raise ValueError("All inputs must be non-empty and have the same length")
    colormap = plt.get_cmap("jet")
    fig, axes = plt.subplots(2, count, figsize=(3 * count, 6.6), squeeze=False)
    for column in range(count):
        image = np.clip(images[column], 0, 255).astype("uint8")
        overlay = colormap(heatmaps[column])[..., :3] * 255.0
        blended = ((1.0 - alpha) * image + alpha * overlay).astype("uint8")
        is_correct = int(true_labels[column]) == int(predicted_labels[column])
        axes[0, column].imshow(image)
        axes[0, column].set_title(
            "True: " + class_names[int(true_labels[column])].replace("___", "\n"), fontsize=7
        )
        axes[1, column].imshow(blended)
        axes[1, column].set_title(
            "Pred: " + class_names[int(predicted_labels[column])].replace("___", "\n")
            + f"\n({confidences[column]:.2f})",
            fontsize=7, color="green" if is_correct else "red",
        )
    for axis in axes.flat:
        axis.axis("off")
    plt.tight_layout()
    return fig
