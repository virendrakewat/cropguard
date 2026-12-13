"""Model compilation, training with checkpoints, and history handling."""

import os

import keras
import tensorflow as tf

from cropguard.config import (EARLY_STOPPING_PATIENCE, EPOCHS, LEARNING_RATE,
                              RANDOM_SEED)


def compile_model(model, learning_rate=LEARNING_RATE):
    """Compile with Adam and sparse categorical cross-entropy for integer labels."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_callbacks(output_dir, model_name, patience=EARLY_STOPPING_PATIENCE):
    """Create checkpoint, early stopping and CSV logging callbacks."""
    os.makedirs(output_dir, exist_ok=True)
    return [
        keras.callbacks.ModelCheckpoint(
            os.path.join(output_dir, f"{model_name}_best.keras"),
            monitor="val_loss",
            save_best_only=True,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True
        ),
        keras.callbacks.CSVLogger(
            os.path.join(output_dir, f"{model_name}_history.csv")
        ),
    ]


def train_model(model, datasets, output_dir, model_name, epochs=EPOCHS):
    """Train on the train split, validate on the val split, return the history dict."""
    if "train" not in datasets or "val" not in datasets:
        raise ValueError("datasets must contain 'train' and 'val'")
    keras.utils.set_random_seed(RANDOM_SEED)
    train_data = datasets["train"].prefetch(tf.data.AUTOTUNE)
    val_data = datasets["val"].prefetch(tf.data.AUTOTUNE)
    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=epochs,
        callbacks=build_callbacks(output_dir, model_name),
    )
    return history.history
