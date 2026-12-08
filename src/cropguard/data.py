"""Dataset utilities: class selection, integrity checks and the train/val/test split."""

import hashlib
import itertools
import json
import os
import random
import shutil

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from cropguard.config import (
    CLASS_SEPARATOR,
    HASH_CHUNK_SIZE,
    IMAGE_EXTENSIONS,
    MIN_IMAGES_PER_CLASS,
    RANDOM_SEED,
    SPLIT_NAMES,
    TARGET_CROPS,
    TEST_RATIO,
    VAL_RATIO,
)

UNREADABLE_ERRORS = (OSError, ValueError, SyntaxError, Image.DecompressionBombError)


def find_color_dir(root):
    """Return the path of the 'color' folder inside the downloaded dataset."""
    for current_dir, _, _ in os.walk(root):
        if os.path.basename(current_dir).lower() == "color":
            return current_dir
    raise FileNotFoundError(f"No 'color' folder found under: {root}")


def list_class_folders(color_dir):
    """Return the sorted class folder names inside the color directory."""
    return sorted(
        name for name in os.listdir(color_dir)
        if os.path.isdir(os.path.join(color_dir, name))
    )


def list_image_paths(folder):
    """Return the sorted image file paths inside a folder."""
    return sorted(
        os.path.join(folder, name)
        for name in os.listdir(folder)
        if name.lower().endswith(IMAGE_EXTENSIONS)
    )


def sample_images(color_dir, count=9, seed=RANDOM_SEED):
    """Pick one random image from each of `count` randomly chosen classes."""
    rng = random.Random(seed)
    images_by_class = {
        name: list_image_paths(os.path.join(color_dir, name))
        for name in list_class_folders(color_dir)
    }
    non_empty = [name for name, paths in images_by_class.items() if paths]
    chosen = rng.sample(non_empty, k=min(count, len(non_empty)))
    return [(rng.choice(images_by_class[name]), name) for name in chosen]


def select_target_classes(class_folders, crops=TARGET_CROPS):
    """Keep only the class folders that belong to the target crops."""
    prefixes = tuple(f"{crop}{CLASS_SEPARATOR}" for crop in crops)
    return [name for name in class_folders if name.startswith(prefixes)]


def split_label(class_name):
    """Split 'Crop___Disease' into a (crop, disease) tuple."""
    if CLASS_SEPARATOR not in class_name:
        raise ValueError(f"Unexpected class folder name: {class_name}")
    crop, disease = class_name.split(CLASS_SEPARATOR, maxsplit=1)
    return crop, disease


def is_healthy(class_name):
    """Return True if the label belongs to a healthy-leaf class."""
    return class_name.endswith("healthy")


def build_class_count_table(color_dir, class_names):
    """Return a DataFrame with the image count and share of each class."""
    if not class_names:
        raise ValueError("class_names is empty")
    rows = []
    for class_name in class_names:
        crop, disease = split_label(class_name)
        folder = os.path.join(color_dir, class_name)
        rows.append({
            "class_name": class_name,
            "crop": crop,
            "disease": disease,
            "image_count": len(list_image_paths(folder)),
        })
    table = pd.DataFrame(rows)
    total = table["image_count"].sum()
    table["percent"] = (100 * table["image_count"] / total).round(2)
    return table.sort_values("image_count", ascending=False).reset_index(drop=True)


def build_image_index(color_dir, class_names):
    """Return a DataFrame with one row per image file of the target classes."""
    rows = [
        {"class_name": class_name, "filename": os.path.basename(path), "path": path}
        for class_name in class_names
        for path in list_image_paths(os.path.join(color_dir, class_name))
    ]
    return pd.DataFrame(rows)


def inspect_image(path):
    """Fully decode an image and return its readability, size and colour mode."""
    try:
        with Image.open(path) as img:
            img.load()
            return {"readable": True, "width": img.width,
                    "height": img.height, "mode": img.mode}
    except UNREADABLE_ERRORS:
        return {"readable": False, "width": None, "height": None, "mode": None}


def file_md5(path):
    """Return the MD5 hash of a file's bytes, used to find exact duplicates."""
    digest = hashlib.md5()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(HASH_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_integrity_columns(index):
    """Return a copy of the index with readability, size, mode and hash columns."""
    info = pd.DataFrame([inspect_image(path) for path in index["path"]])
    checked = pd.concat([index.reset_index(drop=True), info], axis=1)
    checked["md5"] = [file_md5(path) for path in checked["path"]]
    return checked


def select_unique_images(checked):
    """Drop unreadable files, label conflicts and exact duplicates.

    Returns the kept images and a dictionary that reports every removal.
    """
    readable = checked[checked["readable"]]
    classes_per_hash = readable.groupby("md5")["class_name"].nunique()
    conflicting = classes_per_hash[classes_per_hash > 1].index
    conflict_mask = readable["md5"].isin(conflicting)
    candidates = readable[~conflict_mask]
    kept = candidates.drop_duplicates(subset="md5", keep="first")
    report = {
        "total_files": len(checked),
        "unreadable": int((~checked["readable"]).sum()),
        "label_conflict_files": int(conflict_mask.sum()),
        "same_class_duplicates_removed": len(candidates) - len(kept),
        "kept": len(kept),
    }
    return kept.reset_index(drop=True), report


def stratified_split(images, seed=RANDOM_SEED):
    """Split images 70/15/15 into train/val/test, keeping class proportions."""
    counts = images["class_name"].value_counts()
    too_small = counts[counts < MIN_IMAGES_PER_CLASS]
    if not too_small.empty:
        raise ValueError(f"Classes with too few images: {too_small.to_dict()}")
    holdout_ratio = VAL_RATIO + TEST_RATIO
    train, holdout = train_test_split(
        images, test_size=holdout_ratio,
        stratify=images["class_name"], random_state=seed,
    )
    val, test = train_test_split(
        holdout, test_size=TEST_RATIO / holdout_ratio,
        stratify=holdout["class_name"], random_state=seed,
    )
    parts = [part.assign(split=name)
             for name, part in zip(SPLIT_NAMES, (train, val, test))]
    manifest = pd.concat(parts, ignore_index=True)
    return manifest.sort_values(["split", "class_name", "filename"]).reset_index(drop=True)


def assert_no_leakage(manifest):
    """Raise ValueError if the same image content appears in two splits."""
    hashes = {name: set(group["md5"]) for name, group in manifest.groupby("split")}
    for first, second in itertools.combinations(SPLIT_NAMES, 2):
        overlap = hashes[first] & hashes[second]
        if overlap:
            raise ValueError(f"{len(overlap)} images appear in both {first} and {second}")


def copy_split_images(manifest, destination_root):
    """Copy images into split/class folders; skip files that are already complete."""
    folders = manifest[["split", "class_name"]].drop_duplicates()
    for split, class_name in folders.itertuples(index=False):
        os.makedirs(os.path.join(destination_root, split, class_name), exist_ok=True)
    copied = skipped = 0
    for row in manifest.itertuples():
        target = os.path.join(destination_root, row.split, row.class_name, row.filename)
        if os.path.exists(target) and os.path.getsize(target) == os.path.getsize(row.path):
            skipped += 1
            continue
        shutil.copyfile(row.path, target)
        copied += 1
    return copied, skipped


def count_split_images(destination_root):
    """Count the image files on disk for every split and class folder."""
    rows = []
    for split in SPLIT_NAMES:
        split_dir = os.path.join(destination_root, split)
        for class_name in list_class_folders(split_dir):
            count = len(list_image_paths(os.path.join(split_dir, class_name)))
            rows.append({"split": split, "class_name": class_name, "on_disk": count})
    return pd.DataFrame(rows)


def save_class_names(split_root, output_path):
    """Save the sorted class names of the train split and check val/test match."""
    class_names = list_class_folders(os.path.join(split_root, "train"))
    if not class_names:
        raise ValueError(f"No class folders found in {split_root}/train")
    for split in SPLIT_NAMES[1:]:
        if list_class_folders(os.path.join(split_root, split)) != class_names:
            raise ValueError(f"Class folders in '{split}' do not match 'train'")
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(class_names, file, indent=2)
    return class_names
