#!/usr/bin/env python3
"""Train a non-attention Deep Sets baseline on ALICE detector-level jets."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import tensorflow as tf
from tensorflow import keras

from .alice_npz_loader import AliceNPZDataLoader


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--nid", type=int, default=0)
    return parser.parse_args()


def masked_pool(tensors):
    values, mask = tensors
    mask = tf.cast(mask[..., None], values.dtype)
    count = tf.maximum(tf.reduce_sum(mask, axis=1), 1.0)
    mean = tf.reduce_sum(values * mask, axis=1) / count
    summed = tf.reduce_sum(values * mask, axis=1)
    masked_values = tf.where(mask > 0, values, tf.cast(-1e9, values.dtype))
    maximum = tf.reduce_max(masked_values, axis=1)
    return tf.concat([mean, summed, maximum], axis=-1)


def build_model(num_part, num_feat, num_jet, dropout):
    features = keras.Input((num_part, num_feat), name="input_features")
    mask = keras.Input((num_part,), name="input_mask")
    jet = keras.Input((num_jet,), name="input_jet")

    # Shared MLP: exactly the same transformation for every constituent.
    x = keras.layers.Dense(128, activation="gelu")(features)
    x = keras.layers.Dense(128, activation="gelu")(x)
    x = keras.layers.Dropout(dropout)(x)
    x = keras.layers.Dense(128, activation="gelu")(x)

    pooled = keras.layers.Lambda(masked_pool, name="masked_mean_sum_max")([x, mask])
    jet_branch = keras.layers.Dense(64, activation="gelu")(jet)
    x = keras.layers.Concatenate()([pooled, jet_branch])
    x = keras.layers.Dense(256, activation="gelu")(x)
    x = keras.layers.Dropout(dropout)(x)
    x = keras.layers.Dense(128, activation="gelu")(x)
    logits = keras.layers.Dense(2, name="logits")(x)
    return keras.Model(
        inputs={"input_features": features, "input_mask": mask, "input_jet": jet},
        outputs=logits,
        name="alice_detector16_deepsets",
    )


def select_inputs(inputs, labels):
    return {
        "input_features": inputs["input_features"],
        "input_mask": inputs["input_mask"],
        "input_jet": inputs["input_jet"],
    }, labels


def main():
    args = parse_args()
    root = args.folder.resolve()
    split_root = root / "data" / "qgml_finetune" / "splits"
    tf.keras.utils.set_random_seed(20260915)

    train_loader = AliceNPZDataLoader(
        str(split_root / "train"), split="train", batch_size=args.batch,
        feature_mode="detector16",
    )
    validation_loader = AliceNPZDataLoader(
        str(split_root / "validation"), split="validation", batch_size=args.batch,
        feature_mode="detector16",
    )

    train_dataset = train_loader.make_tfdata().map(
        select_inputs, num_parallel_calls=tf.data.AUTOTUNE
    )
    validation_dataset = validation_loader.make_tfdata().map(
        select_inputs, num_parallel_calls=tf.data.AUTOTUNE
    )

    model = build_model(
        train_loader.num_part, train_loader.num_feat, train_loader.num_jet, args.dropout
    )
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=args.lr, weight_decay=1e-4),
        loss=keras.losses.CategoricalCrossentropy(from_logits=True),
        metrics=[keras.metrics.CategoricalAccuracy(name="acc")],
    )

    checkpoint_dir = root / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    stem = f"DeepSets_alice_detector16_classifier_{args.nid}"
    best_weights = checkpoint_dir / f"{stem}.weights.h5"
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=args.patience, restore_best_weights=True
        ),
        keras.callbacks.ModelCheckpoint(
            best_weights, monitor="val_loss", mode="min", save_best_only=True,
            save_weights_only=True,
        ),
    ]

    print("=" * 72)
    print("ALICE DETECTOR16 — DEEP SETS (NO ATTENTION)")
    print("=" * 72)
    print("GPUs:", tf.config.list_physical_devices("GPU"))
    print("Particle features:", train_loader.num_feat)
    print("Best weights:", best_weights)

    model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=args.epochs,
        steps_per_epoch=train_loader.steps_per_epoch,
        validation_steps=validation_loader.steps_per_epoch,
        callbacks=callbacks,
    )


if __name__ == "__main__":
    main()
