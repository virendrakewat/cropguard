"""Dataset loading: class names, class-folder checks and batched Keras datasets."""

import json
import os
import shutil

import keras

from cropguard.config import BATCH_SIZE, IMAGE_SIZE, RANDOM_SEED, SPLIT_NAMES
from cropguard.data import count_split_images, list_class_folders


def load_class_names(path):
    """Load the ordered class names saved in class_names.json."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Class names file not found: {path}")
    with open(path, encoding="utf-8") as file:
        class_names = json.load(file)
    if not isinstance(class_names, list) or not class_names:
        raise ValueError("class_names.json must contain a non-empty list")
    if not all(isinstance(name, str) for name in class_names):
        raise ValueError("class_names.json must contain only strings")
    if len(set(class_names)) != len(class_names):
        raise ValueError("class_names.json contains duplicate names")
    return class_names


def verify_class_folders(split_root, class_names):
    """Raise ValueError unless every split has exactly the given class folders."""
    expected = sorted(class_names)
    for split in SPLIT_NAMES:
        found = list_class_folders(os.path.join(split_root, split))
        if found != expected:
            missing = sorted(set(expected) - set(found))
            extra = sorted(set(found) - set(expected))
            raise ValueError(
                f"Class folders in '{split}' differ: missing={missing}, extra={extra}"
            )


def copy_split_to_local(source_root, local_root):
    """Copy the split to local disk for fast reads; reuse a complete local copy."""
    if not os.path.isdir(source_root):
        raise FileNotFoundError(f"Split folder not found: {source_root}")
    source_counts = count_split_images(source_root)
    try:
        if count_split_images(local_root).equals(source_counts):
            return local_root
    except FileNotFoundError:
        pass
    shutil.copytree(source_root, local_root, dirs_exist_ok=True)
    if not count_split_images(local_root).equals(source_counts):
        raise RuntimeError("Local copy does not match the source split")
    return local_root


def build_datasets(split_root, class_names, image_size=IMAGE_SIZE,
                   batch_size=BATCH_SIZE, seed=RANDOM_SEED):
    """Load train, val and test as batched Keras datasets with integer labels.

    Only the training set is shuffled, so validation and test order stays fixed.
    """
    verify_class_folders(split_root, class_names)
    datasets = {}
    for split in SPLIT_NAMES:
        dataset = keras.utils.image_dataset_from_directory(
            os.path.join(split_root, split),
            labels="inferred",
            label_mode="int",
            class_names=list(class_names),
            color_mode="rgb",
            image_size=image_size,
            batch_size=batch_size,
            shuffle=(split == "train"),
            seed=seed,
        )
        if dataset.class_names != list(class_names):
            raise ValueError(f"Class order mismatch in the '{split}' dataset")
        datasets[split] = dataset
    return datasets
