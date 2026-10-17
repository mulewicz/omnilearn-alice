#!/usr/bin/env python3

from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]

SPLIT_ROOT = ROOT / "data" / "qgml_finetune" / "splits"

SPLITS = {
    "train": SPLIT_ROOT / "train",
    "validation": SPLIT_ROOT / "validation",
    "test": SPLIT_ROOT / "test",
}


def inspect_split(
    split_name,
    directory,
):

    files = sorted(
        directory.glob("*.npz")
    )

    if not files:
        raise RuntimeError(
            f"No NPZ files in {directory}"
        )

    total = 0
    counts = None

    feature_names_ref = None
    jet_feature_names_ref = None
    label_names_ref = None

    event_keys = set()

    print()
    print("=" * 80)
    print(split_name.upper())
    print("=" * 80)
    print("directory:", directory)
    print("files:", len(files))

    for file_index, filename in enumerate(
        files
    ):

        with np.load(
            filename,
            allow_pickle=False,
        ) as data:

            required = {
                "X",
                "y",
                "mask",
                "jet_features",
            }

            missing = required - set(
                data.files
            )

            if missing:
                raise RuntimeError(
                    f"{filename}: missing "
                    f"{sorted(missing)}"
                )

            X = data["X"]
            y = np.asarray(
                data["y"],
                dtype=np.int64,
            )

            mask = data["mask"]
            jet = data["jet_features"]

            if X.ndim != 3:
                raise RuntimeError(
                    f"{filename}: invalid X shape "
                    f"{X.shape}"
                )

            if mask.shape != X.shape[:2]:
                raise RuntimeError(
                    f"{filename}: mask/X mismatch "
                    f"{mask.shape} vs {X.shape}"
                )

            if jet.shape[0] != X.shape[0]:
                raise RuntimeError(
                    f"{filename}: jet/X mismatch"
                )

            if len(y) != X.shape[0]:
                raise RuntimeError(
                    f"{filename}: y/X mismatch"
                )

            if not np.all(
                np.isfinite(X)
            ):
                raise RuntimeError(
                    f"{filename}: NaN/Inf in X"
                )

            if not np.all(
                np.isfinite(jet)
            ):
                raise RuntimeError(
                    f"{filename}: NaN/Inf "
                    f"in jet_features"
                )

            feature_names = tuple(
                str(x)
                for x in data[
                    "feature_names"
                ].tolist()
            )

            jet_feature_names = tuple(
                str(x)
                for x in data[
                    "jet_feature_names"
                ].tolist()
            )

            label_names = tuple(
                str(x)
                for x in data[
                    "label_names"
                ].tolist()
            )

            if feature_names_ref is None:
                feature_names_ref = feature_names
                jet_feature_names_ref = (
                    jet_feature_names
                )
                label_names_ref = label_names

            if feature_names != feature_names_ref:
                raise RuntimeError(
                    f"{filename}: feature_names "
                    f"changed"
                )

            if (
                jet_feature_names
                != jet_feature_names_ref
            ):
                raise RuntimeError(
                    f"{filename}: "
                    f"jet_feature_names changed"
                )

            if label_names != label_names_ref:
                raise RuntimeError(
                    f"{filename}: "
                    f"label_names changed"
                )

            nclasses = len(
                label_names
            )

            if counts is None:
                counts = np.zeros(
                    nclasses,
                    dtype=np.int64,
                )

            if np.any(y < 0) or np.any(
                y >= nclasses
            ):
                raise RuntimeError(
                    f"{filename}: invalid labels "
                    f"{np.unique(y)}"
                )

            counts += np.bincount(
                y,
                minlength=nclasses,
            )

            total += len(y)

            # Event-level split leakage check.
            if all(
                key in data.files
                for key in (
                    "source_file_id",
                    "source_group_id",
                    "event_id",
                )
            ):

                source_file_id = np.asarray(
                    data["source_file_id"]
                )

                source_group_id = np.asarray(
                    data["source_group_id"]
                )

                event_id = np.asarray(
                    data["event_id"]
                )

                event_keys.update(
                    zip(
                        source_file_id.tolist(),
                        source_group_id.tolist(),
                        event_id.tolist(),
                    )
                )

            print(
                f"{filename.name:30s} "
                f"events={len(y):7d} "
                f"X={X.shape} "
                f"jet={jet.shape}"
            )

    print()
    print("Feature names:")
    for i, name in enumerate(
        feature_names_ref
    ):
        print(
            f"  [{i:2d}] {name}"
        )

    print()
    print("Jet feature names:")
    for i, name in enumerate(
        jet_feature_names_ref
    ):
        print(
            f"  [{i:2d}] {name}"
        )

    print()
    print("Labels:")

    for i, name in enumerate(
        label_names_ref
    ):
        fraction = (
            counts[i] / total
            if total
            else 0.0
        )

        print(
            f"  {i}: {name:12s} "
            f"{counts[i]:9,d} "
            f"({100.0 * fraction:6.2f}%)"
        )

    print()
    print("Total jets:", f"{total:,}")
    print(
        "Unique event keys:",
        f"{len(event_keys):,}",
    )

    return {
        "features": feature_names_ref,
        "jet_features": jet_feature_names_ref,
        "labels": label_names_ref,
        "events": event_keys,
        "total": total,
        "counts": counts,
    }


results = {}

for name, directory in SPLITS.items():
    results[name] = inspect_split(
        name,
        directory,
    )


# ============================================================
# METADATA CONSISTENCY BETWEEN SPLITS
# ============================================================

for key in (
    "features",
    "jet_features",
    "labels",
):

    train_value = results[
        "train"
    ][key]

    for split in (
        "validation",
        "test",
    ):

        if results[split][key] != train_value:
            raise RuntimeError(
                f"{key} mismatch between "
                f"train and {split}"
            )


# ============================================================
# EVENT LEAKAGE CHECK
# ============================================================

train_events = results[
    "train"
]["events"]

val_events = results[
    "validation"
]["events"]

test_events = results[
    "test"
]["events"]

train_val_overlap = (
    train_events & val_events
)

train_test_overlap = (
    train_events & test_events
)

val_test_overlap = (
    val_events & test_events
)

print()
print("=" * 80)
print("EVENT SPLIT LEAKAGE CHECK")
print("=" * 80)

print(
    "train ∩ validation:",
    len(train_val_overlap),
)

print(
    "train ∩ test:      ",
    len(train_test_overlap),
)

print(
    "validation ∩ test: ",
    len(val_test_overlap),
)

if (
    train_val_overlap
    or train_test_overlap
    or val_test_overlap
):

    raise RuntimeError(
        "Event leakage detected between splits."
    )


print()
print("=" * 80)
print("ALICE NPZ PREFLIGHT: PASS")
print("=" * 80)
