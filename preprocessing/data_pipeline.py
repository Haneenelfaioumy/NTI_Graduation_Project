"""
HAM10000 - tf.data pipeline for the whole team (TensorFlow / Keras).

Uses the files created by the preprocessing notebook:
    splits/train.csv, splits/val.csv, splits/test.csv   (image_id + labels, no file paths)

Each teammate only sets DATA_DIR to THEIR OWN dataset folder; paths are rebuilt automatically.

Example (a teammate working on VGG16):
    from data_pipeline import get_datasets, get_class_weights

    DATA_DIR = "/path/to/skin-cancer-mnist-ham10000"
    train_ds, val_ds, test_ds = get_datasets("vgg16", data_dir=DATA_DIR, batch_size=32)

    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds,
              epochs=20, class_weight=get_class_weights())
"""
import os
import glob
from functools import lru_cache

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.applications import (
    vgg16, resnet50, mobilenet_v2, densenet, efficientnet, inception_v3,
)
from sklearn.utils.class_weight import compute_class_weight

SPLITS_DIR = "splits"
SEED = 42
NUM_CLASSES = 7
AUTOTUNE = tf.data.AUTOTUNE

# model name -> (input size, official preprocess function)
# Note: Keras EfficientNet rescales inside the model, so its values stay 0-255.
MODEL_CONFIG = {
    "vgg16":           (224, vgg16.preprocess_input),
    "resnet50":        (224, resnet50.preprocess_input),
    "mobilenet_v2":    (224, mobilenet_v2.preprocess_input),
    "densenet121":     (224, densenet.preprocess_input),
    "efficientnet_b0": (224, efficientnet.preprocess_input),
    "inception_v3":    (299, inception_v3.preprocess_input),
    "custom_cnn":      (128, lambda x: x / 255.0),  # simple 0-1 scaling
}

# Augmentation: used on the TRAINING set only.
augmenter = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical", seed=SEED),
    layers.RandomRotation(0.25, fill_mode="nearest", seed=SEED),
    layers.RandomZoom(0.15, fill_mode="nearest", seed=SEED),
    layers.RandomContrast(0.15, seed=SEED),
], name="augmentation")


@lru_cache(maxsize=None)
def find_image_paths(data_dir):
    """image_id -> full path of the .jpg file inside data_dir."""
    return {
        os.path.splitext(os.path.basename(p))[0]: p
        for p in glob.glob(os.path.join(data_dir, "**", "*.jpg"), recursive=True)
    }


def load_split(name, data_dir, splits_dir=SPLITS_DIR):
    """Read train/val/test CSV and attach the image path on this machine."""
    df = pd.read_csv(os.path.join(splits_dir, f"{name}.csv"))
    df["path"] = df["image_id"].map(find_image_paths(data_dir))
    missing = int(df["path"].isna().sum())
    assert missing == 0, f"{missing} images were not found inside {data_dir}"
    return df


def _load_image(path, label, img_size):
    img = tf.io.read_file(path)
    img = tf.io.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (img_size, img_size))  # float32, values 0-255
    return img, label


def make_dataset(df, model_name, batch_size=32, training=False):
    """Build a batched tf.data.Dataset from a split DataFrame (needs a 'path' column)."""
    img_size, preprocess = MODEL_CONFIG[model_name]

    ds = tf.data.Dataset.from_tensor_slices(
        (df["path"].values, df["label"].values.astype("int32"))
    )
    if training:
        ds = ds.shuffle(len(df), seed=SEED, reshuffle_each_iteration=True)

    ds = ds.map(lambda p, y: _load_image(p, y, img_size), num_parallel_calls=AUTOTUNE)
    ds = ds.batch(batch_size)

    if training:
        ds = ds.map(lambda x, y: (augmenter(x, training=True), y),
                    num_parallel_calls=AUTOTUNE)

    # model-specific normalization comes last (after augmentation)
    ds = ds.map(lambda x, y: (preprocess(x), y), num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


def get_datasets(model_name, data_dir, batch_size=32, splits_dir=SPLITS_DIR):
    """Return (train_ds, val_ds, test_ds) ready for model.fit()."""
    train_df = load_split("train", data_dir, splits_dir)
    val_df = load_split("val", data_dir, splits_dir)
    test_df = load_split("test", data_dir, splits_dir)
    return (
        make_dataset(train_df, model_name, batch_size, training=True),
        make_dataset(val_df, model_name, batch_size),
        make_dataset(test_df, model_name, batch_size),
    )


def get_class_weights(splits_dir=SPLITS_DIR):
    """Class weights to help with the heavy imbalance (nv dominates)."""
    labels = pd.read_csv(os.path.join(splits_dir, "train.csv"))["label"].values
    classes = np.arange(NUM_CLASSES)
    weights = compute_class_weight("balanced", classes=classes, y=labels)
    return {int(c): float(w) for c, w in zip(classes, weights)}
