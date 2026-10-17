#!/usr/bin/env python3
"""Create a deterministic 50:50, kinematically stratified ALICE train split."""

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
        "--input-train-dir",
        type=Path,
        default=root / "data" / "qgml_reconstructed_577" / "train",
    )
    parser.add_argument(
        "--output-train-dir",
        type=Path,
        default=root / "data" / "qgml_reconstructed_577_balanced" / "train",
    )
    parser.add_argument("--seed", type=int, default=577)
    parser.add_argument("--max-jets-per-shard", type=int, default=5_000)
    parser.add_argument(
        "--pt-bin-edges",
        type=float,
        nargs="+",
        default=[10.0, 12.0, 15.0, 20.0, 30.0, 50.0],
    )
    parser.add_argument(
        "--eta-bin-edges",
        type=float,
        nargs="+",
        default=[-0.5, -0.25, 0.0, 0.25, 0.5],
    )
    parser.add_argument(
        "--nconst-bin-edges",
        type=float,
        nargs="+",
        default=[0.0, 3.0, 5.0, 8.0, 12.0, float("inf")],
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    for name in ("pt_bin_edges", "eta_bin_edges", "nconst_bin_edges"):
        edges = np.asarray(getattr(args, name), dtype=np.float64)
        if len(edges) < 2 or not np.all(np.diff(edges) > 0):
            parser.error(f"--{name.replace('_', '-')} must be strictly increasing")
    if args.max_jets_per_shard < 1:
        parser.error("--max-jets-per-shard must be positive")
    return args


def feature_index(names: np.ndarray, name: str) -> int:
    values = [str(value) for value in names.tolist()]
    if name not in values:
        raise KeyError(f"Missing required jet feature {name!r}; available: {values}")
    return values.index(name)


def bin_numbers(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.clip(np.digitize(values, edges[1:-1], right=False), 0, len(edges) - 2)


def stratum_ids(
    jet_features: np.ndarray,
    n_constituents: np.ndarray,
    jet_feature_names: np.ndarray,
    pt_edges: np.ndarray,
    eta_edges: np.ndarray,
    nconst_edges: np.ndarray,
) -> np.ndarray:
    pt = jet_features[:, feature_index(jet_feature_names, "jet_pt")]
    eta = jet_features[:, feature_index(jet_feature_names, "jet_eta")]
    pt_bin = bin_numbers(pt, pt_edges)
    eta_bin = bin_numbers(eta, eta_edges)
    nconst_bin = bin_numbers(n_constituents, nconst_edges)
    return (
        pt_bin * (len(eta_edges) - 1) * (len(nconst_edges) - 1)
        + eta_bin * (len(nconst_edges) - 1)
        + nconst_bin
    ).astype(np.int32)


def rng_for(*values: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(values))


def load_summary(
    path: Path,
    pt_edges: np.ndarray,
    eta_edges: np.ndarray,
    nconst_edges: np.ndarray,
    n_strata: int,
) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        y = np.asarray(data["y"], dtype=np.int8)
        if np.any((y < 0) | (y > 1)):
            raise ValueError(f"{path}: y must contain only 0/1")
        strata = stratum_ids(
            data["jet_features"],
            data["n_constituents_total"],
            data["jet_feature_names"],
            pt_edges,
            eta_edges,
            nconst_edges,
        )
    counts = np.zeros((n_strata, 2), dtype=np.int64)
    np.add.at(counts, (strata, y), 1)
    return strata, counts


def build_majority_quotas(
    per_file_counts: list[np.ndarray],
    total_counts: np.ndarray,
    seed: int,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    quotas = [np.zeros_like(counts) for counts in per_file_counts]
    targets = total_counts.min(axis=1)
    minority = np.argmin(total_counts, axis=1).astype(np.int8)
    nfiles, nstrata = len(per_file_counts), len(targets)
    for stratum in range(nstrata):
        majority = 1 - int(minority[stratum])
        remaining_total = int(total_counts[stratum, majority])
        remaining_keep = int(targets[stratum])
        file_order = np.arange(nfiles)
        rng_for(seed, stratum).shuffle(file_order)
        for file_index in file_order:
            available = int(per_file_counts[file_index][stratum, majority])
            if available == 0:
                continue
            keep = int(
                rng_for(seed, stratum, file_index, majority).hypergeometric(
                    remaining_keep,
                    remaining_total - remaining_keep,
                    available,
                )
            )
            quotas[file_index][stratum, majority] = keep
            remaining_keep -= keep
            remaining_total -= available
        if remaining_keep != 0:
            raise RuntimeError(f"Failed to allocate stratum {stratum}")
    return quotas, targets, minority


def select_rows(
    strata: np.ndarray,
    y: np.ndarray,
    quota: np.ndarray,
    minority: np.ndarray,
    seed: int,
    file_index: int,
) -> np.ndarray:
    selected = np.zeros(len(y), dtype=bool)
    for stratum in np.unique(strata):
        in_stratum = np.flatnonzero(strata == stratum)
        for label in (0, 1):
            rows = in_stratum[y[in_stratum] == label]
            if label == int(minority[stratum]):
                selected[rows] = True
                continue
            keep = int(quota[stratum, label])
            if keep:
                choice = rng_for(seed, file_index, int(stratum), label).choice(
                    rows, size=keep, replace=False
                )
                selected[choice] = True
    return selected


def filtered_payload(data: np.lib.npyio.NpzFile, rows: np.ndarray) -> dict[str, np.ndarray]:
    nrows = len(data["y"])
    payload = {}
    for key in data.files:
        array = data[key]
        payload[key] = array[rows] if array.ndim and array.shape[0] == nrows else array
    return payload


def write_chunks(
    payload: dict[str, np.ndarray], output_dir: Path, index: int, max_rows: int
) -> tuple[int, int]:
    nrows = len(payload["y"])
    written = 0
    for start in range(0, nrows, max_rows):
        stop = min(start + max_rows, nrows)
        chunk = {
            key: value[start:stop] if value.ndim and value.shape[0] == nrows else value
            for key, value in payload.items()
        }
        np.savez_compressed(output_dir / f"QG_train_{index:04d}.npz", **chunk)
        index += 1
        written += stop - start
    return index, written


def main() -> None:
    args = parse_args()
    files = sorted(args.input_train_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No train shards in {args.input_train_dir}")
    if args.output_train_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output already exists: {args.output_train_dir}")
        shutil.rmtree(args.output_train_dir)
    args.output_train_dir.mkdir(parents=True)

    pt_edges = np.asarray(args.pt_bin_edges, dtype=np.float64)
    eta_edges = np.asarray(args.eta_bin_edges, dtype=np.float64)
    nconst_edges = np.asarray(args.nconst_bin_edges, dtype=np.float64)
    n_strata = (len(pt_edges) - 1) * (len(eta_edges) - 1) * (len(nconst_edges) - 1)
    per_file_counts: list[np.ndarray] = []
    total_counts = np.zeros((n_strata, 2), dtype=np.int64)

    for file_index, path in enumerate(files):
        _, counts = load_summary(path, pt_edges, eta_edges, nconst_edges, n_strata)
        per_file_counts.append(counts)
        total_counts += counts
        if (file_index + 1) % 100 == 0 or file_index + 1 == len(files):
            print(f"Counted {file_index + 1}/{len(files)} input shards")

    quotas, targets, minority = build_majority_quotas(per_file_counts, total_counts, args.seed)
    output_index = 0
    output_counts = np.zeros(2, dtype=np.int64)
    for file_index, path in enumerate(files):
        with np.load(path, allow_pickle=False) as data:
            y = np.asarray(data["y"], dtype=np.int8)
            strata = stratum_ids(
                data["jet_features"],
                data["n_constituents_total"],
                data["jet_feature_names"],
                pt_edges,
                eta_edges,
                nconst_edges,
            )
            rows = select_rows(strata, y, quotas[file_index], minority, args.seed, file_index)
            payload = filtered_payload(data, rows)
        output_index, written = write_chunks(
            payload, args.output_train_dir, output_index, args.max_jets_per_shard
        )
        output_counts += np.bincount(payload["y"], minlength=2)
        if (file_index + 1) % 100 == 0 or file_index + 1 == len(files):
            print(f"Wrote {file_index + 1}/{len(files)} input shards ({written:,} in last shard)")

    if output_counts[0] != output_counts[1]:
        raise RuntimeError(f"Balance failed: {output_counts.tolist()}")
    manifest = {
        "source_train_dir": str(args.input_train_dir.resolve()),
        "seed": args.seed,
        "balance": "undersample only the majority class within jet_pt × jet_eta × n_constituents strata",
        "pt_bin_edges": pt_edges.tolist(),
        "eta_bin_edges": eta_edges.tolist(),
        "nconst_bin_edges": nconst_edges.tolist(),
        "input_class_counts": {"quark": int(total_counts[:, 0].sum()), "gluon": int(total_counts[:, 1].sum())},
        "output_class_counts": {"quark": int(output_counts[0]), "gluon": int(output_counts[1])},
        "output_jets": int(output_counts.sum()),
        "output_shards": output_index,
    }
    with (args.output_train_dir.parent / "balance_manifest.json").open("w") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
