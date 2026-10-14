#!/usr/bin/env python3
"""Train a cleaned jet-summary tree baseline for reconstructed ALICE Q/G data.

The particle cloud is converted to fixed-size, physically interpretable jet
summaries.  Sentinel PID values (<= -900) are *never* averaged as measurements:
their availability fraction is stored separately.  This makes the script a
useful diagnostic as well as a non-neural baseline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    log_loss,
    roc_auc_score,
)


PARTICLE_NAMES = (
    "part_deta", "part_dphi", "log_part_pt_rel", "log_part_pt",
    "log_part_e_rel", "log_part_e", "part_hyp", "TpcNSigmaPi",
    "TpcNSigmaKa", "TpcNSigmaPr", "TofNSigmaPi", "TofNSigmaKa",
    "TofNSigmaPr", "TofBeta", "HasTOF",
)
JET_NAMES = ("jet_pt", "jet_eta", "jet_mass", "NConstituents")
KINEMATIC_INDICES = tuple(range(7))
TPC_INDICES = (7, 8, 9)
TOF_INDICES = (10, 11, 12, 13)


def _stats(values: np.ndarray, available: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Return mean/std/q10/q90 and availability for one particle feature.

    ``values`` and ``available`` have shape (jets, particles).  Missing values
    are changed to NaN intentionally: HistGradientBoosting can route missing
    values, while availability is an explicit input rather than an accidental
    numerical signal.
    """
    clean = np.where(available, values, np.nan).astype(np.float32)
    with np.errstate(invalid="ignore"):
        result = np.stack(
            [
                np.nanmean(clean, axis=1),
                np.nanstd(clean, axis=1),
                np.nanquantile(clean, 0.10, axis=1),
                np.nanquantile(clean, 0.90, axis=1),
                available.mean(axis=1),
            ],
            axis=1,
        )
    return result, ["mean", "std", "q10", "q90", "available_fraction"]


def build_features(shard: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Read one NPZ shard and create clean per-jet features."""
    with np.load(shard, allow_pickle=False) as data:
        raw = np.asarray(data["X"], dtype=np.float32)
        mask = np.asarray(data["mask"], dtype=bool)
        jet = np.asarray(data["jet_features"], dtype=np.float32)
        y = np.asarray(data["y"], dtype=np.int8)
        n_total = np.asarray(data["n_constituents_total"], dtype=np.float32)

    columns = list(JET_NAMES) + ["n_constituents_total", "n_valid_particles"]
    pieces = [jet, n_total[:, None], mask.sum(axis=1, dtype=np.int16)[:, None]]

    # Geometry/kinematics exist whenever the constituent exists.
    for idx in KINEMATIC_INDICES:
        values, suffixes = _stats(raw[..., idx], mask)
        pieces.append(values)
        columns.extend(f"{suffix}_{PARTICLE_NAMES[idx]}" for suffix in suffixes)

    # TPC is usable only if all three n-sigma values are non-sentinel.
    has_tpc = mask & np.all(raw[..., list(TPC_INDICES)] > -900.0, axis=-1)
    pieces.append(has_tpc.mean(axis=1, dtype=np.float32)[:, None])
    columns.append("has_tpc_fraction")
    for idx in TPC_INDICES:
        values, suffixes = _stats(raw[..., idx], has_tpc)
        pieces.append(values)
        columns.extend(f"{suffix}_{PARTICLE_NAMES[idx]}" for suffix in suffixes)

    # TOF requires its detector flag and finite non-sentinel PID response.
    has_tof = (
        mask
        & (raw[..., 14] > 0.5)
        & np.all(raw[..., list(TOF_INDICES[:3])] > -900.0, axis=-1)
    )
    pieces.append(has_tof.mean(axis=1, dtype=np.float32)[:, None])
    columns.append("has_tof_fraction")
    for idx in TOF_INDICES:
        values, suffixes = _stats(raw[..., idx], has_tof)
        pieces.append(values)
        columns.extend(f"{suffix}_{PARTICLE_NAMES[idx]}" for suffix in suffixes)

    x = np.concatenate(pieces, axis=1).astype(np.float32)
    # True NaNs remain only where a jet has no available detector reading. The
    # tree handles those; infinity is always invalid input and is cleaned.
    x[~np.isfinite(x)] = np.nan
    return x, y, columns


def load_split(path: Path, max_jets: int | None, seed: int):
    files = sorted(path.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No NPZ shards in {path}")
    xs, ys, names = [], [], None
    for shard in files:
        x, y, current_names = build_features(shard)
        if names is None:
            names = current_names
        elif names != current_names:
            raise RuntimeError(f"Feature mismatch in {shard}")
        xs.append(x)
        ys.append(y)
        print(f"Loaded {shard.name}: {len(y):,} jets")
    x, y = np.concatenate(xs), np.concatenate(ys)
    if max_jets and len(y) > max_jets:
        rng = np.random.default_rng(seed)
        take = rng.choice(len(y), size=max_jets, replace=False)
        x, y = x[take], y[take]
    return x, y, names


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-root", type=Path, default=root / "data/qgml_finetune/splits")
    parser.add_argument("--max-train", type=int, default=500_000,
                        help="0 means all training jets; default limits CPU/RAM use")
    parser.add_argument("--max-validation", type=int, default=0)
    parser.add_argument("--max-test", type=int, default=0)
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.06)
    parser.add_argument("--max-leaf-nodes", type=int, default=63)
    parser.add_argument("--seed", type=int, default=20261014)
    parser.add_argument("--output-prefix", type=Path,
                        default=root / "artifacts/alice_tree_clean")
    args = parser.parse_args()

    max_train = args.max_train or None
    x_train, y_train, names = load_split(args.split_root / "train", max_train, args.seed)
    x_val, y_val, _ = load_split(args.split_root / "validation", args.max_validation or None, args.seed + 1)
    x_test, y_test, _ = load_split(args.split_root / "test", args.max_test or None, args.seed + 2)
    print(f"\nFeatures: {x_train.shape[1]}; train/val/test: {len(y_train):,}/{len(y_val):,}/{len(y_test):,}")
    print(f"Train labels (0=quark, 1=gluon): {np.bincount(y_train, minlength=2).tolist()}")

    model = HistGradientBoostingClassifier(
        learning_rate=args.learning_rate,
        max_iter=args.max_iter,
        max_leaf_nodes=args.max_leaf_nodes,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=25,
        random_state=args.seed,
        verbose=1,
    )
    model.fit(x_train, y_train)

    p_val = model.predict_proba(x_val)[:, 1]
    p_test = model.predict_proba(x_test)[:, 1]
    metrics = {
        "validation_roc_auc": float(roc_auc_score(y_val, p_val)),
        "validation_pr_auc": float(average_precision_score(y_val, p_val)),
        "test_accuracy": float(accuracy_score(y_test, p_test >= 0.5)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_test, p_test >= 0.5)),
        "test_roc_auc": float(roc_auc_score(y_test, p_test)),
        "test_pr_auc": float(average_precision_score(y_test, p_test)),
        "test_log_loss": float(log_loss(y_test, p_test)),
    }
    print("\n" + json.dumps(metrics, indent=2))

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_names": names}, args.output_prefix.with_suffix(".joblib"))
    np.savez_compressed(args.output_prefix.with_name(args.output_prefix.name + "_test_predictions.npz"),
                        y_true=y_test, p_gluon=p_test, feature_names=np.asarray(names, dtype="U"))
    metrics_path = args.output_prefix.parent / f"{args.output_prefix.name}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"\nSaved model and predictions under {args.output_prefix.parent}")


if __name__ == "__main__":
    main()
