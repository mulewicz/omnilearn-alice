"""Generate Pythia Q/G test predictions for any PET checkpoint."""

import argparse
import math
import os
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np
import tensorflow as tf

from ..core.PET import PET
from ..core.utils import PythiaQGDataLoader


ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/datasets")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--fit-reliability", action="store_true")
    parser.add_argument(
        "--reliability-dir",
        type=Path,
        default=ROOT / "data/reliability/pythia_qg",
    )
    return parser.parse_args()


def softmax(values):
    values = np.asarray(values, dtype=np.float64)
    values -= values.max(axis=1, keepdims=True)
    exponentials = np.exp(values)
    return (exponentials / exponentials.sum(axis=1, keepdims=True)).astype(np.float32)


def probabilities(model_output):
    values = np.asarray(model_output[0] if isinstance(model_output, (tuple, list)) else model_output)
    if values.ndim != 2 or values.shape[1] != 2:
        raise RuntimeError(f"Expected classifier output with shape (N, 2), got {values.shape}")
    if np.all(values >= -1e-6) and np.all(values <= 1.0 + 1e-6) and np.allclose(values.sum(axis=1), 1.0, atol=1e-4):
        return values.astype(np.float32)
    return softmax(values)


def add_time(inputs, labels):
    inputs = dict(inputs)
    inputs["input_time"] = tf.zeros((tf.shape(inputs["input_features"])[0], 1), dtype=tf.float32)
    return inputs, labels


def build_model(loader, checkpoint):
    model = PET(
        num_feat=loader.num_feat,
        num_jet=loader.num_jet,
        num_classes=loader.num_classes,
        local=True,
        num_layers=8,
        drop_probability=0.0,
        simple=False,
        layer_scale=True,
        talking_head=False,
        mode="classifier",
        class_activation=None,
    )
    model.load_weights(str(checkpoint))
    return model


def collect_predictions(model, loader, batch_size):
    labels, predictions, jets = [], [], []
    steps = math.ceil(loader.nevts / batch_size)
    for inputs, onehot in loader.make_tfdata().take(steps).map(add_time):
        output = probabilities(model(inputs, training=False))
        labels.append(np.argmax(np.asarray(onehot), axis=1).astype(np.int32))
        predictions.append(output)
        network_jet = np.asarray(inputs["input_jet"], dtype=np.float32)
        jets.append(network_jet[:, :4] * loader.pythia_std_jet_base + loader.pythia_mean_jet_base)
    y_true = np.concatenate(labels)[:loader.nevts]
    prediction = np.concatenate(predictions)[:loader.nevts]
    jet = np.concatenate(jets)[:loader.nevts]
    if prediction.shape != (loader.nevts, 2) or not np.allclose(prediction.sum(axis=1), 1.0, atol=1e-4):
        raise RuntimeError("Invalid prediction archive")
    return y_true, prediction, jet


def main():
    args = parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    output = args.output.expanduser().resolve()
    data_dir = args.data_dir.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not data_dir.is_dir():
        raise FileNotFoundError(data_dir)

    test_loader = PythiaQGDataLoader(str(data_dir), split="test", batch_size=args.batch_size, rank=0, size=1)
    model = build_model(test_loader, checkpoint)

    if args.fit_reliability:
        from ..reliability.posthoc import fit_posthoc_tools

        validation_loader = PythiaQGDataLoader(str(data_dir), split="val", batch_size=args.batch_size, rank=0, size=1)
        validation_steps = math.ceil(validation_loader.nevts / args.batch_size)
        _, _, report = fit_posthoc_tools(
            model=model,
            validation_dataset=validation_loader.make_tfdata().map(add_time),
            output_dir=args.reliability_dir,
            max_prediction_batches=validation_steps,
            max_ood_batches=validation_steps,
        )
        print(f"Reliability report: {args.reliability_dir / 'reliability_report.json'}")
        print(f"Calibrated ECE: {report['calibrated']['ece']:.6f}")

    y_true, prediction, jet = collect_predictions(model, test_loader, args.batch_size)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        y=y_true,
        pred=prediction,
        jet=jet,
        split=np.array("test"),
        source_files=np.asarray(test_loader.files),
        checkpoint=np.array(str(checkpoint)),
        class_names=np.array(["gluon", "quark"]),
        particle_feature_names=np.asarray(test_loader.particle_feature_names),
        jet_feature_names=np.array(["jet_pt", "jet_eta", "jet_mass", "NConstituents"]),
        max_num_particles=np.array(test_loader.num_part),
        num_particle_features=np.array(test_loader.num_feat),
        num_network_jet_features=np.array(test_loader.num_jet),
    )
    print(f"Saved {len(y_true):,} test predictions to {output}")


if __name__ == "__main__":
    main()
