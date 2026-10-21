#!/usr/bin/env python3

from pathlib import Path
import argparse
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
PARSER = argparse.ArgumentParser(description="Compute ALICE normalization from train shards only.")
PARSER.add_argument(
    "--train-dir",
    type=Path,
    default=ROOT / "data" / "qgml_finetune" / "splits" / "train",
)
PARSER.add_argument(
    "--output",
    type=Path,
    default=ROOT / "data" / "alice_normalization.npz",
)
ARGS = PARSER.parse_args()
TRAIN_DIR = ARGS.train_dir
OUT = ARGS.output

files = sorted(TRAIN_DIR.glob("*.npz"))

if not files:
    raise RuntimeError("No train NPZ files")


# ============================================================
# Running statistics
# ============================================================

def update_stats(count, mean, M2, x):

    if len(x) == 0:
        return count, mean, M2

    x = np.asarray(x, dtype=np.float64)

    n = len(x)
    batch_mean = np.mean(x, axis=0)
    batch_M2 = np.sum(
        (x - batch_mean) ** 2,
        axis=0
    )

    if count == 0:
        return n, batch_mean, batch_M2

    delta = batch_mean - mean
    total = count + n

    mean_new = mean + delta * n / total

    M2_new = (
        M2
        + batch_M2
        + delta**2 * count * n / total
    )

    return total, mean_new, M2_new


# ============================================================
# Jet:
# pt, eta, mass, NConstituents
# ============================================================

jet_count = 0
jet_mean = np.zeros(4, dtype=np.float64)
jet_M2 = np.zeros(4, dtype=np.float64)


# Particle kinematics after the same ALICE -> OmniLearn transformation used
# in AliceNPZDataLoader.  PID n-sigma values are deliberately excluded: the
# ClosestMatch PID decision uses their physical n-sigma scale and cut at 3.
kin_count = 0
kin_mean = np.zeros(7, dtype=np.float64)
kin_M2 = np.zeros(7, dtype=np.float64)


# TPC PID: all valid constituents, after the detector16 clipping transform.
tpc_count = 0
tpc_mean = np.zeros(3, dtype=np.float64)
tpc_M2 = np.zeros(3, dtype=np.float64)


# TOF PID: ONLY constituents with HasTOF == 1, after the detector16 transform.
tof_count = 0
tof_mean = np.zeros(4, dtype=np.float64)
tof_M2 = np.zeros(4, dtype=np.float64)


for filename in files:

    print("Reading:", filename.name)

    with np.load(
        filename,
        allow_pickle=False
    ) as d:

        X = d["X"].astype(np.float64)
        mask = d["mask"].astype(bool)

        feature_names = [
            str(x)
            for x in d["feature_names"]
        ]

        jet_features = d[
            "jet_features"
        ].astype(np.float64)

        jet_names = [
            str(x)
            for x in d["jet_feature_names"]
        ]

        # ---------------------------
        # JET
        # ---------------------------

        i_pt = jet_names.index("jet_pt")
        i_eta = jet_names.index("jet_eta")
        i_mass = jet_names.index("jet_mass")

        nconst = d[
            "n_constituents_total"
        ].astype(np.float64)

        J = np.stack(
            [
                jet_features[:, i_pt],
                jet_features[:, i_eta],
                jet_features[:, i_mass],
                nconst,
            ],
            axis=-1
        )

        J = J[np.all(np.isfinite(J), axis=1)]

        jet_count, jet_mean, jet_M2 = update_stats(
            jet_count,
            jet_mean,
            jet_M2,
            J
        )

        # ---------------------------
        # PARTICLE KINEMATICS
        # ---------------------------
        # Input features 0..6 are:
        # deta, dphi, log(pt_i/pt_jet), log(pt_i), log(E_i/E_jet),
        # log(E_i), part_hyp.  Reproduce the loader transform before
        # computing train-only normalization statistics.
        kin = X[:, :, :7].copy()

        eta_sign = np.where(
            jet_features[:, i_eta] >= 0.0,
            1.0,
            -1.0,
        )
        kin[:, :, 0] *= eta_sign[:, None]

        pt_fraction = np.exp(np.clip(kin[:, :, 2], -50.0, 20.0))
        pt_argument = 1.0 - pt_fraction
        kin[:, :, 2] = np.where(
            pt_argument > 0.0,
            np.log(np.maximum(pt_argument, 1e-30)),
            0.0,
        )

        e_fraction = np.exp(np.clip(kin[:, :, 4], -50.0, 20.0))
        e_argument = 1.0 - e_fraction
        kin[:, :, 4] = np.where(
            e_argument > 0.0,
            np.log(np.maximum(e_argument, 1e-30)),
            0.0,
        )

        kin = kin[mask]
        kin = kin[np.all(np.isfinite(kin), axis=1)]

        kin_count, kin_mean, kin_M2 = update_stats(
            kin_count,
            kin_mean,
            kin_M2,
            kin,
        )

        # ---------------------------
        # PARTICLE PID
        # ---------------------------

        i_tpc_pi = feature_names.index(
            "TpcNSigmaPi"
        )
        i_tpc_ka = feature_names.index(
            "TpcNSigmaKa"
        )
        i_tpc_pr = feature_names.index(
            "TpcNSigmaPr"
        )

        i_tof_pi = feature_names.index(
            "TofNSigmaPi"
        )
        i_tof_ka = feature_names.index(
            "TofNSigmaKa"
        )
        i_tof_pr = feature_names.index(
            "TofNSigmaPr"
        )

        i_beta = feature_names.index(
            "TofBeta"
        )

        i_has_tof = feature_names.index(
            "HasTOF"
        )

        valid_X = X[mask]

        TPC = valid_X[
            :,
            [
                i_tpc_pi,
                i_tpc_ka,
                i_tpc_pr,
            ]
        ]

        # protection against pathological values
        good_tpc = (
            np.all(np.isfinite(TPC), axis=1)
            & np.all(TPC > -900.0, axis=1)
        )

        TPC = np.clip(TPC[good_tpc], -5.0, 5.0)

        tpc_count, tpc_mean, tpc_M2 = update_stats(
            tpc_count,
            tpc_mean,
            tpc_M2,
            TPC
        )

        has_tof = (
            valid_X[:, i_has_tof] > 0.5
        )

        TOF = valid_X[
            :,
            [
                i_tof_pi,
                i_tof_ka,
                i_tof_pr,
                i_beta,
            ]
        ]

        good_tof = (
            has_tof
            & np.all(np.isfinite(TOF), axis=1)
            & np.all(TOF[:, :3] > -900.0, axis=1)
        )

        TOF = TOF[good_tof]
        TOF[:, :3] = np.clip(TOF[:, :3], -5.0, 5.0)
        TOF[:, 3] = np.clip(TOF[:, 3], 0.0, 1.5) - 1.0

        tof_count, tof_mean, tof_M2 = update_stats(
            tof_count,
            tof_mean,
            tof_M2,
            TOF
        )


jet_std = np.sqrt(
    jet_M2 / max(jet_count - 1, 1)
)

kin_std = np.sqrt(
    kin_M2 / max(kin_count - 1, 1)
)

tpc_std = np.sqrt(
    tpc_M2 / max(tpc_count - 1, 1)
)

tof_std = np.sqrt(
    tof_M2 / max(tof_count - 1, 1)
)


# avoid division by zero
jet_std = np.where(
    jet_std > 1e-8,
    jet_std,
    1.0
)

kin_std = np.where(
    kin_std > 1e-8,
    kin_std,
    1.0
)

tpc_std = np.where(
    tpc_std > 1e-8,
    tpc_std,
    1.0
)

tof_std = np.where(
    tof_std > 1e-8,
    tof_std,
    1.0
)


OUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

np.savez(
    OUT,

    jet_mean=jet_mean.astype(np.float32),
    jet_std=jet_std.astype(np.float32),

    kin_mean=kin_mean.astype(np.float32),
    kin_std=kin_std.astype(np.float32),

    tpc_mean=tpc_mean.astype(np.float32),
    tpc_std=tpc_std.astype(np.float32),

    tof_mean=tof_mean.astype(np.float32),
    tof_std=tof_std.astype(np.float32),
)


print()
print("=" * 70)
print("ALICE TRAIN NORMALIZATION")
print("=" * 70)

print()
print("JET:")
print("names = jet_pt, jet_eta, jet_mass, NConstituents")
print("mean =", jet_mean)
print("std  =", jet_std)

print()
print("PARTICLE KINEMATICS:")
print("names = deta, dphi, log_pt_rel, log_pt, log_e_rel, log_e, part_hyp")
print("count =", kin_count)
print("mean =", kin_mean)
print("std  =", kin_std)

print()
print("TPC:")
print("mean =", tpc_mean)
print("std  =", tpc_std)

print()
print("TOF + beta_minus_one:")
print("mean =", tof_mean)
print("std  =", tof_std)

print()
print("Saved:", OUT)
