#!/usr/bin/env python3
"""Run the ALICE ClosestMatch10 fine-tuned classifier on the held-out test split."""

import os

# Must be set before importing TensorFlow / PET.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

from pathlib import Path
import sys

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from alice_npz_loader import AliceNPZDataLoader
from PET import PET

TEST_DIR = ROOT / "data" / "qgml_finetune" / "splits" / "test"
CHECKPOINT = ROOT / "checkpoints" / "PET_aliceqg_8_local_layer_scale_token_fine_tune_classifier.weights.h5"
OUTPUT = ROOT / "data" / "alice_finetuned_test_predictions.npz"
BATCH_SIZE = 256


def add_zero_time(inputs, labels):
    """Supply PET's inference-time diffusion input required by Keras predict()."""
    inputs = dict(inputs)
    inputs["input_time"] = tf.zeros(
        (tf.shape(inputs["input_jet"])[0], 1), dtype=tf.float32
    )
    return inputs, labels


def main():
    for required in (TEST_DIR, CHECKPOINT):
        if not required.exists():
            raise FileNotFoundError(required)

    print("TensorFlow:", tf.__version__)
    print("GPUs:", tf.config.list_physical_devices("GPU"))
    print("Checkpoint:", CHECKPOINT)
    print("Test split:", TEST_DIR)

    loader = AliceNPZDataLoader(
        str(TEST_DIR), split="test", batch_size=BATCH_SIZE, rank=0, size=1,
        feature_mode="closestmatch10",
    )
    model = PET(
        num_feat=loader.num_feat, num_jet=loader.num_jet,
        num_classes=loader.num_classes, local=True, num_layers=8,
        drop_probability=0.0, simple=False, layer_scale=True,
        talking_head=False, mode="classifier", class_activation=None,
    )
    model.load_weights(str(CHECKPOINT))

    prediction_output = model.predict(
        loader.make_tfdata().map(add_zero_time), verbose=1
    )
    probabilities = (
        prediction_output[0]
        if isinstance(prediction_output, (tuple, list))
        else prediction_output
    )
    p_gluon = np.asarray(probabilities)[:, 1]

    labels, jets, nconst, pid_fractions, event_keys = [], [], [], [], []
    for filename in loader.files:
        with np.load(filename, allow_pickle=False) as data:
            raw_x = np.asarray(data["X"][:, :loader.num_part], dtype=np.float32)
            mask = np.asarray(data["mask"][:, :loader.num_part], dtype=bool)
            raw_jet = np.asarray(data["jet_features"], dtype=np.float32)
            transformed, _ = loader._build_model_inputs(raw_x, raw_jet, mask, data)
            valid = np.maximum(mask.sum(axis=1, keepdims=True), 1)
            pid_fractions.append(transformed[:, :, 7:10].sum(axis=1) / valid)
            labels.append(np.asarray(data["y"], dtype=np.int64))
            jets.append(raw_jet)
            nconst.append(np.asarray(
                data["n_constituents_total"]
                if "n_constituents_total" in data.files else mask.sum(axis=1),
                dtype=np.float32,
            ))
            event_keys.append(np.stack(
                [data["source_file_id"], data["source_group_id"], data["event_id"]], axis=1
            ))

    y_true = np.concatenate(labels)
    jet_raw = np.concatenate(jets)
    n_constituents = np.concatenate(nconst)
    pid_fraction = np.concatenate(pid_fractions)
    event_key = np.concatenate(event_keys)
    if len(y_true) != len(p_gluon):
        raise RuntimeError(
            f"Prediction/label mismatch: {len(p_gluon)} predictions for {len(y_true)} labels. "
            "Use the updated AliceNPZDataLoader, which keeps the final test batch."
        )

    # Legacy comparison notebook convention: 0=gluon, 1=quark.
    np.savez_compressed(
        OUTPUT,
        y_true=y_true, p_gluon=p_gluon, jet_raw=jet_raw,
        n_constituents=n_constituents, pid_fraction=pid_fraction, event_key=event_key,
        y=1 - y_true, pred=np.column_stack([p_gluon, 1.0 - p_gluon]), jet=jet_raw,
    )
    print(f"Saved {len(y_true):,} test predictions to {OUTPUT}")


if __name__ == "__main__":
    main()
