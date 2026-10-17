#!/usr/bin/env python3
"""Create a compact, deterministic reconstructed Q/G NPZ example for GitHub."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--balanced-train-dir",
        type=Path,
        default=root / "data" / "qgml_reconstructed_577_balanced" / "train",
    )
    parser.add_argument(
        "--validation-dir",
        type=Path,
        default=root / "data" / "qgml_reconstructed_577" / "validation",
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        default=root / "data" / "qgml_reconstructed_577" / "test",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "data" / "qgml_reconstructed_577_example",
    )
    parser.add_argument("--train-per-class", type=int, default=2_500)
    parser.add_argument("--evaluation-jets", type=int, default=2_500)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def select_rows(y: np.ndarray, required: int, balanced: bool) -> np.ndarray:
    if not balanced:
        return np.arange(min(len(y), required), dtype=np.int64)
    selected = []
    for label in (0, 1):
        rows = np.flatnonzero(y == label)
        selected.append(rows[:required])
    return np.sort(np.concatenate(selected))


def write_example(source_dir: Path, output_dir: Path, count: int, balanced: bool) -> dict[str, int]:
    files = sorted(source_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No NPZ shards in {source_dir}")
    remaining = np.full(2, count, dtype=np.int64) if balanced else np.asarray([count])
    parts: dict[str, list[np.ndarray]] = {}
    scalars: dict[str, np.ndarray] = {}
    nrows = 0
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            y = np.asarray(data["y"], dtype=np.int64)
            if balanced:
                rows = np.concatenate(
                    [np.flatnonzero(y == label)[: remaining[label]] for label in (0, 1)]
                )
                remaining -= np.bincount(y[rows], minlength=2)
            else:
                rows = np.arange(min(len(y), int(remaining[0])), dtype=np.int64)
                remaining[0] -= len(rows)
            if not len(rows):
                continue
            nrows += len(rows)
            for key in data.files:
                array = data[key]
                if array.ndim and array.shape[0] == len(y):
                    parts.setdefault(key, []).append(array[rows])
                else:
                    scalars.setdefault(key, array)
        if np.all(remaining == 0):
            break
    if np.any(remaining):
        raise RuntimeError(f"Not enough examples in {source_dir}: still need {remaining.tolist()}")
    payload = {key: np.concatenate(values) for key, values in parts.items()}
    payload.update(scalars)
    output_dir.mkdir(parents=True, exist_ok=True)
    split = "train" if balanced else source_dir.name
    np.savez_compressed(output_dir / f"QG_{split}_000.npz", **payload)
    labels = np.bincount(payload["y"], minlength=2)
    return {"jets": int(nrows), "quark": int(labels[0]), "gluon": int(labels[1])}


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output already exists: {args.output_dir}")
        shutil.rmtree(args.output_dir)
    result = {
        "train": write_example(
            args.balanced_train_dir, args.output_dir / "train", args.train_per_class, True
        ),
        "validation": write_example(
            args.validation_dir, args.output_dir / "validation", args.evaluation_jets, False
        ),
        "test": write_example(args.test_dir, args.output_dir / "test", args.evaluation_jets, False),
        "source": {
            "train": str(args.balanced_train_dir.resolve()),
            "validation": str(args.validation_dir.resolve()),
            "test": str(args.test_dir.resolve()),
        },
    }
    with (args.output_dir / "README.json").open("w") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
