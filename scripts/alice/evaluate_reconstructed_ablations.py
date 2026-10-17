#!/usr/bin/env python3
"""Comparable reconstructed-data ablations and PID-quality evaluation.

The four feature-set models are trained on exactly the same sampled training
jets and evaluated on the fixed validation/test splits.  Existing PET
prediction files can be passed with --predictions to obtain the same TOF-quality
breakdown, without pretending that their inputs can be ablated after training.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
from .train_alice_tree_baseline import JET_NAMES, load_split


GLOBAL_FEATURES = set(JET_NAMES) | {"n_constituents_total", "n_valid_particles"}


def scores(y: np.ndarray, p_gluon: np.ndarray) -> dict[str, float | int]:
    prediction = p_gluon >= 0.5
    return {
        "jets": int(len(y)),
        "accuracy": float(accuracy_score(y, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "roc_auc": float(roc_auc_score(y, p_gluon)),
    }


def quality_rows(model: str, y: np.ndarray, p: np.ndarray, tof_fraction: np.ndarray):
    groups = {
        "all": np.ones(len(y), dtype=bool),
        "no_tof (fraction = 0)": tof_fraction == 0,
        "low_tof (0, 0.2]": (tof_fraction > 0) & (tof_fraction <= 0.2),
        "tof_rich (> 0.2)": tof_fraction > 0.2,
    }
    rows = []
    for group, selected in groups.items():
        # AUC is undefined if a small group happens to contain one class only.
        if selected.sum() and len(np.unique(y[selected])) == 2:
            row = scores(y[selected], p[selected])
        else:
            row = {"jets": int(selected.sum()), "accuracy": np.nan,
                   "balanced_accuracy": np.nan, "roc_auc": np.nan}
        row.update(model=model, tof_group=group)
        rows.append(row)
    return rows


def selected_columns(names: list[str]) -> dict[str, np.ndarray]:
    names_array = np.asarray(names)
    global_mask = np.asarray([name in GLOBAL_FEATURES for name in names])
    jet_pt_mask = names_array == "jet_pt"
    return {
        "full": np.ones(len(names), dtype=bool),
        "without_jet_pt": ~jet_pt_mask,
        "without_global_jet_features": ~global_mask,
        "global_jet_features_only": global_mask,
    }


def train_xgboost(x_train, y_train, x_val, y_val, args):
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise SystemExit("Install XGBoost first: python -m pip install 'xgboost>=2.1'") from exc
    model = XGBClassifier(
        n_estimators=args.max_iter, learning_rate=args.learning_rate,
        max_depth=args.max_depth, min_child_weight=10,
        subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
        tree_method="hist", device=args.device, eval_metric="logloss",
        early_stopping_rounds=25, random_state=args.seed, n_jobs=0,
    )
    model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=25)
    return model


def evaluate_existing_predictions(files: list[Path], y_test, tof_fraction):
    rows = []
    for file in files:
        with np.load(file, allow_pickle=False) as data:
            y = np.asarray(data["y_true"], dtype=np.int8)
            p = np.asarray(data["p_gluon"], dtype=np.float32)
        if not np.array_equal(y, y_test):
            raise RuntimeError(f"{file}: labels do not match the canonical test split order")
        rows.extend(quality_rows(file.stem, y, p, tof_fraction))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-root", type=Path, default=ROOT / "data/qgml_finetune/splits")
    parser.add_argument("--max-train", type=int, default=500_000)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--max-depth", type=int, default=7)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=20261016)
    parser.add_argument("--predictions", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/reconstructed_ablations")
    args = parser.parse_args()

    x_train, y_train, names = load_split(args.split_root / "train", args.max_train or None, args.seed)
    x_val, y_val, val_names = load_split(args.split_root / "validation", None, args.seed + 1)
    x_test, y_test, test_names = load_split(args.split_root / "test", None, args.seed + 2)
    if names != val_names or names != test_names:
        raise RuntimeError("Feature definitions differ between splits")

    tof_index = names.index("has_tof_fraction")
    tof_fraction = x_test[:, tof_index]
    selections = selected_columns(names)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary, all_quality = [], []

    for label, keep in selections.items():
        print(f"\n{'=' * 72}\nTraining {label}: {keep.sum()} features")
        model = train_xgboost(x_train[:, keep], y_train, x_val[:, keep], y_val, args)
        p_val = model.predict_proba(x_val[:, keep])[:, 1]
        p_test = model.predict_proba(x_test[:, keep])[:, 1]
        row = {"model": f"xgboost_{label}", "features": int(keep.sum())}
        row.update({f"validation_{k}": v for k, v in scores(y_val, p_val).items()})
        row.update({f"test_{k}": v for k, v in scores(y_test, p_test).items()})
        summary.append(row)
        all_quality.extend(quality_rows(row["model"], y_test, p_test, tof_fraction))
        np.savez_compressed(
            args.output_dir / f"{label}_test_predictions.npz",
            y_true=y_test, p_gluon=p_test, has_tof_fraction=tof_fraction,
            feature_names=np.asarray([name for name, use in zip(names, keep) if use], dtype="U"),
        )

    existing = [p for p in args.predictions if p.exists()]
    all_quality.extend(evaluate_existing_predictions(existing, y_test, tof_fraction))
    pd.DataFrame(summary).to_csv(args.output_dir / "ablation_summary.csv", index=False)
    pd.DataFrame(all_quality).to_csv(args.output_dir / "tof_quality_breakdown.csv", index=False)
    (args.output_dir / "run_config.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
    print("\nAblation summary:")
    print(pd.DataFrame(summary).to_string(index=False))
    print("\nTOF quality breakdown:")
    print(pd.DataFrame(all_quality).to_string(index=False))
    print(f"\nSaved reports to {args.output_dir}")


if __name__ == "__main__":
    main()
