#!/usr/bin/env python3
"""Generate held-out ALICE test predictions for a selected PET checkpoint."""

import os

# Must be set before importing TensorFlow / PET.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

from pathlib import Path
import argparse

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[2]

from .alice_npz_loader import AliceNPZDataLoader
from ..core.PET import PET

TEST_DIR = ROOT / "data" / "qgml_reconstructed_577" / "test"
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "PET_aliceqg_8_local_layer_scale_token_baseline_classifier_577.weights.h5"
DEFAULT_OUTPUT = ROOT / "data" / "alice_test_predictions.npz"
DEFAULT_NORMALIZATION = ROOT / "data" / "qgml_reconstructed_577_balanced" / "alice_normalization.npz"
BATCH_SIZE = 256


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--test-dir", type=Path, default=TEST_DIR)
    parser.add_argument("--normalization-file", type=Path, default=DEFAULT_NORMALIZATION)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--feature-mode",
        choices=("kinematics7", "closestmatch10", "forcedpid10", "detector16"),
        default="kinematics7",
    )
    return parser.parse_args()


def add_zero_time(inputs, labels):
    """Supply PET's inference-time diffusion input required by Keras predict()."""
    inputs = dict(inputs)
    inputs["input_time"] = tf.zeros(
        (tf.shape(inputs["input_jet"])[0], 1), dtype=tf.float32
    )
    return inputs, labels


def main():
    args = parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    output = args.output.expanduser().resolve()
    test_dir = args.test_dir.expanduser().resolve()
    normalization_file = args.normalization_file.expanduser().resolve()

    for required in (test_dir, checkpoint, normalization_file):
        if not required.exists():
            raise FileNotFoundError(required)

    print("TensorFlow:", tf.__version__)
    print("GPUs:", tf.config.list_physical_devices("GPU"))
    print("Checkpoint:", checkpoint)
    print("Feature mode:", args.feature_mode)
    print("Test split:", test_dir)

    loader = AliceNPZDataLoader(
        str(test_dir), split="test", batch_size=args.batch_size, rank=0, size=1,
        feature_mode=args.feature_mode,
        normalization_file=normalization_file,
    )
    model = PET(
        num_feat=loader.num_feat, num_jet=loader.num_jet,
        num_classes=loader.num_classes, local=True, num_layers=8,
        drop_probability=0.0, simple=False, layer_scale=True,
        talking_head=False, mode="classifier", class_activation=None,
    )
    model.load_weights(str(checkpoint))

    prediction_output = model.predict(
        loader.make_tfdata().map(add_zero_time), verbose=1
    )
    logits = np.asarray(
        prediction_output[0]
        if isinstance(prediction_output, (tuple, list))
        else prediction_output
    )

    shifted_logits = logits - logits.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted_logits)
    probabilities /= probabilities.sum(axis=1, keepdims=True)

    p_gluon = probabilities[:, 1]
    labels, jets, nconst, event_keys = [], [], [], []
    for filename in loader.files:
        with np.load(filename, allow_pickle=False) as data:
            raw_x = np.asarray(data["X"][:, :loader.num_part], dtype=np.float32)
            mask = np.asarray(data["mask"][:, :loader.num_part], dtype=bool)
            raw_jet = np.asarray(data["jet_features"], dtype=np.float32)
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
    pid_fraction = np.zeros((len(y_true), 3), dtype=np.float32)
    event_key = np.concatenate(event_keys)
    if len(y_true) != len(p_gluon):
        raise RuntimeError(
            f"Prediction/label mismatch: {len(p_gluon)} predictions for {len(y_true)} labels. "
            "Use the updated AliceNPZDataLoader, which keeps the final test batch."
        )

    # Legacy comparison notebook convention: 0=gluon, 1=quark.
    np.savez_compressed(
        output,
        y_true=y_true, p_gluon=p_gluon, jet_raw=jet_raw,
        n_constituents=n_constituents, pid_fraction=pid_fraction, event_key=event_key,
        y=1 - y_true, pred=np.column_stack([p_gluon, 1.0 - p_gluon]), jet=jet_raw,
    )
    print(f"Saved {len(y_true):,} test predictions to {output}")


if __name__ == "__main__":
    main()
