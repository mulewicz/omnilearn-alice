#!/usr/bin/env python3
"""Build compact, leakage-safe reconstructed Q/G NPZ shards from an AO2D file."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
from collections import Counter
from pathlib import Path

import numpy as np
import uproot


PARTICLE_FEATURES = np.asarray(
    [
        "part_deta",
        "part_dphi",
        "log_part_pt_rel",
        "log_part_pt",
        "log_part_e_rel",
        "log_part_e",
        "part_hyp",
        "TpcNSigmaPi",
        "TpcNSigmaKa",
        "TpcNSigmaPr",
        "TofNSigmaPi",
        "TofNSigmaKa",
        "TofNSigmaPr",
        "TofBeta",
        "HasTOF",
    ]
)

JET_FEATURES = np.asarray(["jet_pt", "jet_eta", "jet_phi", "jet_mass"])
LABEL_NAMES = np.asarray(["quark", "gluon"])
PION_MASS_GEV = np.float32(0.13957039)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "data" / "qgml_reconstructed_577",
    )
    parser.add_argument("--seed", type=int, default=577)
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--min-jet-pt", type=float, default=10.0)
    parser.add_argument("--max-jet-pt", type=float, default=50.0)
    parser.add_argument("--max-abs-jet-eta", type=float, default=0.5)
    parser.add_argument("--max-particles", type=int, default=150)
    parser.add_argument("--max-jets-per-shard", type=int, default=5_000)
    parser.add_argument(
        "--max-jets-per-split",
        type=int,
        help="Optional cap for a compact public/example dataset.",
    )
    parser.add_argument("--quark-label", type=int, default=1)
    parser.add_argument("--gluon-label", type=int, default=2)
    parser.add_argument("--source-file-id", type=int, default=577)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    fractions = args.train_fraction + args.validation_fraction + args.test_fraction
    if not np.isclose(fractions, 1.0):
        parser.error("train/validation/test fractions must sum to 1")
    if args.min_jet_pt >= args.max_jet_pt:
        parser.error("--min-jet-pt must be smaller than --max-jet-pt")
    if args.max_particles < 1 or args.max_jets_per_shard < 1:
        parser.error("particle and shard limits must be positive")
    if args.max_jets_per_split is not None and args.max_jets_per_split < 1:
        parser.error("--max-jets-per-split must be positive")
    if args.quark_label == args.gluon_label:
        parser.error("quark and gluon raw labels must differ")
    return args


def root_file_end(path: Path) -> int:
    with path.open("rb") as stream:
        header = stream.read(32)
    if header[:4] != b"root":
        raise ValueError(f"Not a ROOT file: {path}")
    version = struct.unpack(">I", header[4:8])[0]
    if version >= 1_000_000:
        return struct.unpack(">Q", header[12:20])[0]
    return struct.unpack(">I", header[12:16])[0]


def verify_input(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    expected_size = root_file_end(path)
    actual_size = path.stat().st_size
    if actual_size < expected_size:
        raise RuntimeError(
            f"Truncated ROOT file: {actual_size:,} B on disk, "
            f"but fEND is {expected_size:,} B"
        )


def qgml_tree_pairs(root_file: uproot.ReadOnlyDirectory) -> list[tuple[str, str]]:
    keys = root_file.keys(recursive=True, cycle=False)
    jet_keys = [key for key in keys if key.endswith("/O2qgmljet")]
    pairs = []
    for jet_key in jet_keys:
        const_key = f"{jet_key.rsplit('/', 1)[0]}/O2qgmlconsts"
        if const_key not in root_file:
            raise KeyError(f"Missing constituent table for {jet_key}")
        pairs.append((jet_key, const_key))
    if not pairs:
        raise RuntimeError("No O2qgmljet/O2qgmlconsts table pairs found")
    return pairs


def stable_group_order(group_ids: np.ndarray, seed: int) -> np.ndarray:
    keys = []
    for group_id in group_ids:
        digest = hashlib.blake2b(
            f"{seed}:{int(group_id)}".encode(), digest_size=8
        ).digest()
        keys.append(int.from_bytes(digest, "little"))
    return np.argsort(np.asarray(keys, dtype=np.uint64), kind="stable")


def split_groups(
    group_counts: np.ndarray,
    fractions: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Assign whole DF groups while matching the requested class proportions."""
    target = group_counts.sum(axis=0, dtype=np.float64)[None, :] * fractions[:, None]
    assigned = np.zeros_like(target)
    group_splits = np.empty(len(group_counts), dtype=np.int8)
    denominator = np.maximum(target, 1.0)
    for group_id in stable_group_order(np.arange(len(group_counts)), seed):
        fill_fraction = np.mean(assigned / denominator, axis=1)
        split_id = int(np.argmin(fill_fraction))
        group_splits[group_id] = split_id
        assigned[split_id] += group_counts[group_id]
    return group_splits


def known_jet_mask(jets: dict[str, np.ndarray], args: argparse.Namespace) -> np.ndarray:
    label = jets["fFlavorLabel"]
    pt = jets["fJetPt"]
    eta = jets["fJetEta"]
    nconst = jets["fNConstituents"]
    return (
        ((label == args.quark_label) | (label == args.gluon_label))
        & np.isfinite(pt)
        & np.isfinite(eta)
        & (pt >= args.min_jet_pt)
        & (pt < args.max_jet_pt)
        & (np.abs(eta) <= args.max_abs_jet_eta)
        & (nconst > 0)
    )


def group_class_counts(
    root_file: uproot.ReadOnlyDirectory,
    pairs: list[tuple[str, str]],
    args: argparse.Namespace,
) -> np.ndarray:
    branches = ["fFlavorLabel", "fJetPt", "fJetEta", "fNConstituents"]
    counts = np.zeros((len(pairs), 2), dtype=np.int64)
    for group_id, (jet_key, _) in enumerate(pairs):
        jets = root_file[jet_key].arrays(branches, library="np")
        labels = jets["fFlavorLabel"][known_jet_mask(jets, args)]
        counts[group_id, 0] = np.count_nonzero(labels == args.quark_label)
        counts[group_id, 1] = np.count_nonzero(labels == args.gluon_label)
    return counts


def wrap_delta_phi(delta_phi: np.ndarray) -> np.ndarray:
    return ((delta_phi + np.pi) % (2.0 * np.pi) - np.pi).astype(np.float32)


def finite_or(values: np.ndarray, replacement: float) -> np.ndarray:
    return np.nan_to_num(
        values.astype(np.float32), nan=replacement, posinf=replacement, neginf=replacement
    )


def forced_pid_assignment(constituents: dict[str, np.ndarray]) -> np.ndarray:
    tpc = np.stack(
        [
            finite_or(constituents["fTpcNSigmaPi"], 1e6),
            finite_or(constituents["fTpcNSigmaKa"], 1e6),
            finite_or(constituents["fTpcNSigmaPr"], 1e6),
        ],
        axis=1,
    )
    tof = np.stack(
        [
            finite_or(constituents["fTofNSigmaPi"], 1e6),
            finite_or(constituents["fTofNSigmaKa"], 1e6),
            finite_or(constituents["fTofNSigmaPr"], 1e6),
        ],
        axis=1,
    )
    distance = np.abs(tpc)
    has_tof = constituents["fHasTOF"].astype(bool)
    distance[has_tof] = np.hypot(tpc[has_tof], tof[has_tof])
    return np.argmin(distance, axis=1).astype(np.int8)


def valid_particles(constituents: dict[str, np.ndarray]) -> np.ndarray:
    required = [
        "fPt",
        "fP",
        "fPx",
        "fPy",
        "fPz",
        "fDeltaEta",
        "fDeltaPhi",
        "fCharge",
    ]
    finite = np.ones(len(constituents["fPt"]), dtype=bool)
    for branch in required:
        finite &= np.isfinite(constituents[branch])
    return finite & (constituents["fPt"] > 0.0) & (constituents["fP"] > 0.0) & (
        constituents["fCharge"] != 0
    )


def particle_energy(momentum: np.ndarray) -> np.ndarray:
    return np.sqrt(momentum.astype(np.float64) ** 2 + float(PION_MASS_GEV) ** 2).astype(
        np.float32
    )


def make_jet_record(
    jet: dict[str, np.ndarray],
    constituents: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> dict[str, np.ndarray] | None:
    keep = valid_particles(constituents)
    if not np.any(keep):
        return None
    c = {name: values[keep] for name, values in constituents.items()}
    order = np.argsort(c["fPt"], kind="stable")[::-1]
    c = {name: values[order] for name, values in c.items()}
    energy = particle_energy(c["fP"])
    px = c["fPx"].astype(np.float64).sum()
    py = c["fPy"].astype(np.float64).sum()
    pz = c["fPz"].astype(np.float64).sum()
    jet_energy = float(energy.sum(dtype=np.float64))
    jet_mass = np.sqrt(max(jet_energy**2 - px**2 - py**2 - pz**2, 0.0))
    n_total = len(c["fPt"])
    n_saved = min(n_total, args.max_particles)
    c = {name: values[:n_saved] for name, values in c.items()}
    energy = energy[:n_saved]
    pt = c["fPt"].astype(np.float32)
    jet_pt = float(jet["fJetPt"])
    deta = c["fDeltaEta"].astype(np.float32)
    dphi = wrap_delta_phi(c["fDeltaPhi"])
    raw = np.stack(
        [
            deta,
            dphi,
            np.log(np.maximum(pt / jet_pt, 1e-12)),
            np.log(np.maximum(pt, 1e-12)),
            np.log(np.maximum(energy / jet_energy, 1e-12)),
            np.log(np.maximum(energy, 1e-12)),
            np.hypot(deta, dphi),
            finite_or(c["fTpcNSigmaPi"], 99.0),
            finite_or(c["fTpcNSigmaKa"], 99.0),
            finite_or(c["fTpcNSigmaPr"], 99.0),
            finite_or(c["fTofNSigmaPi"], 99.0),
            finite_or(c["fTofNSigmaKa"], 99.0),
            finite_or(c["fTofNSigmaPr"], 99.0),
            finite_or(c["fTofBeta"], 0.0),
            c["fHasTOF"].astype(np.float32),
        ],
        axis=1,
    ).astype(np.float32)
    pid = forced_pid_assignment(c)
    pid_onehot = np.zeros((n_saved, 3), dtype=np.uint8)
    pid_onehot[np.arange(n_saved), pid] = 1
    return {
        "X": raw,
        "part_charge": c["fCharge"].astype(np.int8),
        "pid_forced_onehot": pid_onehot,
        "length": np.int32(n_saved),
        "n_total": np.int32(n_total),
        "jet_features": np.asarray(
            [jet_pt, jet["fJetEta"], jet["fJetPhi"], jet_mass], dtype=np.float32
        ),
    }


def empty_shard(max_particles: int) -> dict[str, list[np.ndarray]]:
    return {
        "X": [],
        "part_charge": [],
        "pid_forced_onehot": [],
        "y": [],
        "mask": [],
        "lengths": [],
        "n_constituents_total": [],
        "jet_features": [],
        "jet_id": [],
        "event_id": [],
        "flavor_label": [],
        "label_ambiguous": [],
        "source_file_id": [],
        "source_group_id": [],
        "jet_row_in_group": [],
    }


def append_record(
    shard: dict[str, list[np.ndarray]],
    record: dict[str, np.ndarray],
    *,
    y: int,
    raw_label: int,
    ambiguous: bool,
    source_file_id: int,
    source_group_id: int,
    jet_row: int,
    max_particles: int,
) -> None:
    X = np.zeros((max_particles, len(PARTICLE_FEATURES)), dtype=np.float32)
    charge = np.zeros(max_particles, dtype=np.int8)
    pid = np.zeros((max_particles, 3), dtype=np.uint8)
    length = int(record["length"])
    X[:length] = record["X"]
    charge[:length] = record["part_charge"]
    pid[:length] = record["pid_forced_onehot"]
    shard["X"].append(X)
    shard["part_charge"].append(charge)
    shard["pid_forced_onehot"].append(pid)
    shard["y"].append(np.int64(y))
    shard["mask"].append(np.arange(max_particles) < length)
    shard["lengths"].append(record["length"])
    shard["n_constituents_total"].append(record["n_total"])
    shard["jet_features"].append(record["jet_features"])
    shard["jet_id"].append(np.int64(jet_row))
    shard["event_id"].append(np.int64(-1))
    shard["flavor_label"].append(np.int8(raw_label))
    shard["label_ambiguous"].append(bool(ambiguous))
    shard["source_file_id"].append(np.int32(source_file_id))
    shard["source_group_id"].append(np.int32(source_group_id))
    shard["jet_row_in_group"].append(np.int32(jet_row))


def write_shard(
    output_dir: Path,
    split: str,
    index: int,
    shard: dict[str, list[np.ndarray]],
    args: argparse.Namespace,
) -> Path:
    payload = {key: np.asarray(values) for key, values in shard.items()}
    payload.update(
        {
            "feature_names": PARTICLE_FEATURES,
            "jet_feature_names": JET_FEATURES,
            "label_names": LABEL_NAMES,
            "max_constituents": np.int32(args.max_particles),
            "dataset_split": np.asarray(split),
            "split_seed": np.int64(args.seed),
            "train_fraction": np.float64(args.train_fraction),
            "validation_fraction": np.float64(args.validation_fraction),
            "test_fraction": np.float64(args.test_fraction),
        }
    )
    path = output_dir / split / f"QG_{split}_{index:03d}.npz"
    np.savez_compressed(path, **payload)
    return path


def selected_constituents(
    arrays: dict[str, np.ndarray], positions: slice
) -> dict[str, np.ndarray]:
    return {name: values[positions] for name, values in arrays.items()}


def main() -> None:
    args = parse_args()
    verify_input(args.input_root)
    if args.output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output already exists: {args.output_dir}; use --overwrite")
        shutil.rmtree(args.output_dir)
    for split in ("train", "validation", "test"):
        (args.output_dir / split).mkdir(parents=True)

    jet_branches = [
        "fFlavorLabel",
        "fLabelAmbiguous",
        "fJetPt",
        "fJetEta",
        "fJetPhi",
        "fNConstituents",
    ]
    const_branches = [
        "fIndexQGMLJets",
        "fPt",
        "fP",
        "fPx",
        "fPy",
        "fPz",
        "fDeltaEta",
        "fDeltaPhi",
        "fCharge",
        "fHasTOF",
        "fTpcNSigmaPi",
        "fTpcNSigmaKa",
        "fTpcNSigmaPr",
        "fTofNSigmaPi",
        "fTofNSigmaKa",
        "fTofNSigmaPr",
        "fTofBeta",
    ]
    fractions = np.asarray(
        [args.train_fraction, args.validation_fraction, args.test_fraction]
    )
    split_names = ("train", "validation", "test")
    counters: dict[str, Counter] = {name: Counter() for name in split_names}
    shard_indices = Counter()
    skipped_no_particles = 0

    with uproot.open(args.input_root) as root_file:
        pairs = qgml_tree_pairs(root_file)
        class_counts = group_class_counts(root_file, pairs, args)
        group_splits = split_groups(class_counts, fractions, args.seed)
        shards = {name: empty_shard(args.max_particles) for name in split_names}

        for group_id, ((jet_key, const_key), split_id) in enumerate(zip(pairs, group_splits)):
            split = split_names[int(split_id)]
            if (
                args.max_jets_per_split is not None
                and counters[split]["jets"] >= args.max_jets_per_split
            ):
                print(f"{group_id + 1:02d}/{len(pairs)} {split:10s} {jet_key}: cap reached")
                continue
            jets = root_file[jet_key].arrays(jet_branches, library="np")
            consts = root_file[const_key].arrays(const_branches, library="np")
            order = np.argsort(consts["fIndexQGMLJets"], kind="stable")
            consts = {name: values[order] for name, values in consts.items()}
            const_indices = consts["fIndexQGMLJets"]
            selected = np.flatnonzero(known_jet_mask(jets, args))
            for jet_row in selected:
                if (
                    args.max_jets_per_split is not None
                    and counters[split]["jets"] >= args.max_jets_per_split
                ):
                    break
                lower = np.searchsorted(const_indices, jet_row, side="left")
                upper = np.searchsorted(const_indices, jet_row, side="right")
                record = make_jet_record(
                    {name: values[jet_row] for name, values in jets.items()},
                    selected_constituents(consts, slice(lower, upper)),
                    args,
                )
                if record is None:
                    skipped_no_particles += 1
                    continue
                raw_label = int(jets["fFlavorLabel"][jet_row])
                y = 0 if raw_label == args.quark_label else 1
                append_record(
                    shards[split],
                    record,
                    y=y,
                    raw_label=raw_label,
                    ambiguous=bool(jets["fLabelAmbiguous"][jet_row]),
                    source_file_id=args.source_file_id,
                    source_group_id=group_id,
                    jet_row=int(jet_row),
                    max_particles=args.max_particles,
                )
                counters[split]["jets"] += 1
                counters[split][f"label_{y}"] += 1
                counters[split]["ambiguous"] += int(jets["fLabelAmbiguous"][jet_row])
                if len(shards[split]["y"]) == args.max_jets_per_shard:
                    write_shard(args.output_dir, split, shard_indices[split], shards[split], args)
                    shard_indices[split] += 1
                    shards[split] = empty_shard(args.max_particles)
            print(
                f"{group_id + 1:02d}/{len(pairs)} {split:10s} {jet_key}: "
                f"selected={len(selected):,}"
            )

        for split in split_names:
            if shards[split]["y"]:
                write_shard(args.output_dir, split, shard_indices[split], shards[split], args)
                shard_indices[split] += 1

    manifest = {
        "input_root": str(args.input_root.resolve()),
        "input_root_bytes": args.input_root.stat().st_size,
        "seed": args.seed,
        "split_fractions": dict(zip(split_names, fractions.tolist())),
        "selection": {
            "raw_quark_label": args.quark_label,
            "raw_gluon_label": args.gluon_label,
            "jet_pt": [args.min_jet_pt, args.max_jet_pt],
            "max_abs_jet_eta": args.max_abs_jet_eta,
            "unknown_labels": "dropped",
            "ambiguous_labels": "kept_as_label_ambiguous_metadata",
            "nonzero_charge_constituents": True,
        },
        "particle_features": PARTICLE_FEATURES.tolist(),
        "jet_features": JET_FEATURES.tolist(),
        "extra_arrays": ["part_charge", "pid_forced_onehot", "label_ambiguous"],
        "pid_forced_onehot_order": ["pion", "kaon", "proton"],
        "jet_mass": "reconstructed from tracks using the charged-pion mass hypothesis",
        "split_unit": "whole DF_* group; AO2D tables do not expose collision/event IDs",
        "groups_per_split": {
            split: int(np.count_nonzero(group_splits == index))
            for index, split in enumerate(split_names)
        },
        "shards_per_split": dict(shard_indices),
        "max_jets_per_split": args.max_jets_per_split,
        "jets_per_split": {split: counters[split]["jets"] for split in split_names},
        "labels_per_split": {
            split: {"quark": counters[split]["label_0"], "gluon": counters[split]["label_1"]}
            for split in split_names
        },
        "ambiguous_per_split": {split: counters[split]["ambiguous"] for split in split_names},
        "skipped_no_valid_charged_constituents": skipped_no_particles,
    }
    with (args.output_dir / "manifest.json").open("w") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
