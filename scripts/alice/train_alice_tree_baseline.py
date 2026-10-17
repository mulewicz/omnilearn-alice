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
import warnings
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
    # Entirely missing detector subsets are legitimate (for example, a jet
    # without a TOF-associated constituent).  Keep their summaries as NaN,
    # which tree learners treat as a separate missing branch, but do not emit a
    # warning once per shard.
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        warnings.filterwarnings("ignore", message="Degrees of freedom <= 0 for slice")
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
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


def _safe_fraction(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Per-jet fraction, returning NaN rather than inventing a zero."""
    out = np.full(len(denominator), np.nan, dtype=np.float32)
    np.divide(numerator, denominator, out=out, where=denominator > 0)
    return out


def _pid_summary(
    scores: np.ndarray,
    available: np.ndarray,
    pt: np.ndarray,
    source: str,
) -> tuple[np.ndarray, list[str]]:
    """Create cleaned ClosestMatch features for one detector PID source.

    ``scores`` holds |n-sigma| for pi/K/p.  Only entries selected by
    ``available`` may contribute.  Fractions use all valid constituents as
    their denominator so detector coverage and PID composition are separate.
    """
    valid_count = available.sum(axis=1).astype(np.float32)
    finite_scores = np.where(available[..., None], scores, np.inf)
    minimum = finite_scores.min(axis=-1)
    choice = finite_scores.argmin(axis=-1)
    # log_part_pt stores log(pT): clipping avoids an outlier dominating every
    # pT-weighted summary, without changing ordinary PID features.
    weights = np.where(available, np.exp(np.clip(pt, -12.0, 12.0)), 0.0)
    weight_sum = weights.sum(axis=1)
    names, pieces = [], []

    pieces.extend([valid_count[:, None], _safe_fraction(valid_count, valid_count)[:, None]])
    names.extend([f"n_{source}_pid", f"fraction_{source}_pid"])

    selected3 = available & (minimum < 3.0)
    for threshold in (1.0, 2.0, 3.0):
        selected = available & (minimum < threshold)
        pieces.append(_safe_fraction(selected.sum(axis=1), valid_count)[:, None])
        names.append(f"fraction_{source}_min_nsigma_lt_{int(threshold)}")
        weighted = (weights * selected).sum(axis=1)
        pieces.append(_safe_fraction(weighted, weight_sum)[:, None])
        names.append(f"pt_weighted_fraction_{source}_min_nsigma_lt_{int(threshold)}")

    for species, label in enumerate(("pi", "ka", "pr")):
        selected = selected3 & (choice == species)
        pieces.append(_safe_fraction(selected.sum(axis=1), valid_count)[:, None])
        names.append(f"fraction_{source}_closest_{label}_nsigma_lt_3")
        pieces.append(_safe_fraction((weights * selected).sum(axis=1), weight_sum)[:, None])
        names.append(f"pt_weighted_fraction_{source}_closest_{label}_nsigma_lt_3")

    # Do not form 0 * inf for unavailable particles.  Missing per-jet means
    # intentionally remain NaN through _safe_fraction.
    safe_minimum = np.where(available, minimum, 0.0)
    mean_minimum = _safe_fraction(safe_minimum.sum(axis=1), valid_count)
    weighted_minimum = _safe_fraction((weights * safe_minimum).sum(axis=1), weight_sum)
    pieces.extend([mean_minimum[:, None], weighted_minimum[:, None]])
    names.extend([f"mean_{source}_min_nsigma", f"pt_weighted_mean_{source}_min_nsigma"])
    return np.concatenate(pieces, axis=1).astype(np.float32), names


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
    pieces.extend([
        has_tpc.sum(axis=1, dtype=np.int16)[:, None],
        has_tpc.mean(axis=1, dtype=np.float32)[:, None],
    ])
    columns.extend(["n_tpc_available", "has_tpc_fraction"])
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
    pieces.extend([
        has_tof.sum(axis=1, dtype=np.int16)[:, None],
        has_tof.mean(axis=1, dtype=np.float32)[:, None],
    ])
    columns.extend(["n_tof_available", "has_tof_fraction"])
    for idx in TOF_INDICES:
        values, suffixes = _stats(raw[..., idx], has_tof)
        pieces.append(values)
        columns.extend(f"{suffix}_{PARTICLE_NAMES[idx]}" for suffix in suffixes)

    # Explicit, physically interpretable PID composition.  This is more useful
    # to a tabular model than asking it to infer species fractions from means.
    pt = raw[..., 3]
    tpc_pid, tpc_names = _pid_summary(np.abs(raw[..., list(TPC_INDICES)]), has_tpc, pt, "tpc")
    tof_pid, tof_names = _pid_summary(np.abs(raw[..., list(TOF_INDICES[:3])]), has_tof, pt, "tof")
    both = has_tpc & has_tof
    combined_scores = np.where(
        both[..., None],
        np.hypot(raw[..., list(TPC_INDICES)], raw[..., list(TOF_INDICES[:3])]),
        np.where(has_tpc[..., None], np.abs(raw[..., list(TPC_INDICES)]), np.abs(raw[..., list(TOF_INDICES[:3])])),
    )
    combined_pid, combined_names = _pid_summary(combined_scores, has_tpc | has_tof, pt, "combined")
    pieces.extend([tpc_pid, tof_pid, combined_pid])
    columns.extend(tpc_names + tof_names + combined_names)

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
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-root", type=Path, default=root / "data/qgml_finetune/splits")
    parser.add_argument("--max-train", type=int, default=500_000,
                        help="0 means all training jets; default limits CPU/RAM use")
    parser.add_argument("--max-validation", type=int, default=0)
    parser.add_argument("--max-test", type=int, default=0)
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.06)
    parser.add_argument("--max-leaf-nodes", type=int, default=63)
    parser.add_argument("--backend", choices=("hist", "xgboost"), default="xgboost")
    parser.add_argument("--xgb-device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--xgb-max-depth", type=int, default=7)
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

    if args.backend == "hist":
        model = HistGradientBoostingClassifier(
            learning_rate=args.learning_rate, max_iter=args.max_iter,
            max_leaf_nodes=args.max_leaf_nodes, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=25,
            random_state=args.seed, verbose=1,
        )
        model.fit(x_train, y_train)
    else:
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise SystemExit(
                "XGBoost is not installed. Run: python -m pip install 'xgboost>=2.1'"
            ) from exc
        model = XGBClassifier(
            n_estimators=args.max_iter, learning_rate=args.learning_rate,
            max_depth=args.xgb_max_depth, min_child_weight=10,
            subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
            tree_method="hist", device=args.xgb_device, eval_metric="logloss",
            early_stopping_rounds=25, random_state=args.seed, n_jobs=0,
        )
        model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=25)

    p_val = model.predict_proba(x_val)[:, 1]
    p_test = model.predict_proba(x_test)[:, 1]
    metrics = {
        "validation_roc_auc": float(roc_auc_score(y_val, p_val)),
        "validation_pr_auc_gluon": float(average_precision_score(y_val, p_val)),
        "validation_pr_auc_quark": float(average_precision_score(1 - y_val, 1 - p_val)),
        "test_accuracy": float(accuracy_score(y_test, p_test >= 0.5)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_test, p_test >= 0.5)),
        "test_roc_auc": float(roc_auc_score(y_test, p_test)),
        "test_pr_auc_gluon": float(average_precision_score(y_test, p_test)),
        "test_pr_auc_quark": float(average_precision_score(1 - y_test, 1 - p_test)),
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
