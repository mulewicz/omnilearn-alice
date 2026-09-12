import os
import re
import glob
from pathlib import Path

import numpy as np
import tensorflow as tf


class AliceNPZDataLoader:

    # ========================================================
    # PID representation
    #
    # 0 = ClosestMatch
    # 1 = ExclusiveMatch
    # 2 = RejectionBased
    #
    # Same convention as jetHadronsPid.cxx
    # ========================================================

    # Final PID choice for Q/G tagging:
    # 0 = ClosestMatch
    PID_METHOD = 0

    PID_NSIGMA_CUT_PI = 3.0
    PID_NSIGMA_CUT_KA = 3.0
    PID_NSIGMA_CUT_PR = 3.0

    PID_REJECTION_SIGMA = 3.0

    PID_PT_THRESHOLD_PI = 0.75
    PID_PT_THRESHOLD_KA = 0.50
    PID_PT_THRESHOLD_PR = 0.75

    PID_MIN_PT_PI = 0.20
    PID_MAX_PT_PI = 4.00

    PID_MIN_PT_KA = 0.30
    PID_MAX_PT_KA = 3.00

    PID_MIN_PT_PR = 0.50
    PID_MAX_PT_PR = 4.00

    """
    ALICE detector-level Q/G loader.

    NPZ stores:
      X:
        0  part_deta
        1  part_dphi
        2  log(part_pt / jet_pt)
        3  log(part_pt)
        4  log(part_E / jet_E)
        5  log(part_E)
        6  part_hyp
        7  TpcNSigmaPi
        8  TpcNSigmaKa
        9  TpcNSigmaPr
        10 TofNSigmaPi
        11 TofNSigmaKa
        12 TofNSigmaPr
        13 TofBeta
        14 HasTOF

    Loader converts the first seven kinematic features
    to the OmniLearn representation and reconstructs
    detector-level PID as binary:
      isPion, isKaon, isProton

    PID method:
      ClosestMatch

    PET jet features:
      jet_pt
      jet_eta
      jet_mass
      NConstituents

    Absolute jet_phi is NOT given to PET.
    """

    # ========================================================
    # ORIGINAL OMNILEARN NORMALIZATION
    #
    # Applied to first 7 particle features after converting
    # their definitions to the original OmniLearn convention.
    # ========================================================

    OMNILEARN_MEAN_PART = np.asarray(
        [
            0.0,        # deta
            0.0,        # dphi
            -0.0278,    # log(1 - pt_i / pt_jet)
            1.8999407,  # log(pt_i)
            -0.027,     # log(1 - E_i / E_jet)
            2.244736,   # log(E_i)
            0.0,        # delta R
        ],
        dtype=np.float32,
    )

    OMNILEARN_STD_PART = np.asarray(
        [
            0.215,
            0.215,
            0.070,
            1.2212526,
            0.069,
            1.2334691,
            1.0,
        ],
        dtype=np.float32,
    )


    def __init__(
        self,
        path,
        split="train",
        batch_size=256,
        rank=0,
        size=1,
        max_num_particles=150,
        balance_classes=False,
        feature_mode="closestmatch10",
    ):

        self.path = os.path.abspath(path)
        self.split = split

        self.batch_size = int(
            batch_size
        )

        self.rank = int(rank)
        self.size = int(size)

        self.max_num_particles = int(
            max_num_particles
        )

        if feature_mode not in {"closestmatch10", "detector16"}:
            raise ValueError(
                "feature_mode must be 'closestmatch10' or 'detector16', "
                f"got {feature_mode!r}"
            )
        self.feature_mode = feature_mode

        # Balance is a training-only operation.  Validation and test retain
        # their natural class composition for an unbiased evaluation.
        self.balance_classes = bool(balance_classes and split == "train")


        # ====================================================
        # NORMALIZATION FILE
        # ====================================================

        root = (
            Path(__file__)
            .resolve()
            .parents[1]
        )

        normalization_file = (
            root
            / "data"
            / "alice_normalization.npz"
        )

        if not normalization_file.exists():

            raise FileNotFoundError(
                "\nALICE normalization not found:\n"
                f"  {normalization_file}\n\n"
                "Run first:\n"
                "  python "
                "scripts/compute_alice_normalization.py\n"
            )

        with np.load(
            normalization_file,
            allow_pickle=False,
        ) as norm:

            self.kin_mean = np.asarray(
                norm["kin_mean"],
                dtype=np.float32,
            )

            self.kin_std = np.asarray(
                norm["kin_std"],
                dtype=np.float32,
            )

            self.jet_mean = np.asarray(
                norm["jet_mean"],
                dtype=np.float32,
            )

            self.jet_std = np.asarray(
                norm["jet_std"],
                dtype=np.float32,
            )



        # ====================================================
        # FILES
        # ====================================================

        all_files = glob.glob(
            os.path.join(
                self.path,
                "*.npz",
            )
        )

        if not all_files:
            raise FileNotFoundError(
                f"No NPZ files found in {self.path}"
            )


        def natural_key(filename):

            pieces = re.split(
                r"(\d+)",
                os.path.basename(filename),
            )

            return [
                int(x)
                if x.isdigit()
                else x
                for x in pieces
            ]


        all_files = sorted(
            all_files,
            key=natural_key,
        )

        self.all_files = all_files


        # ====================================================
        # SPLIT BETWEEN HOROVOD RANKS
        # ====================================================

        chunks = np.array_split(
            all_files,
            self.size,
        )

        self.files = list(
            chunks[self.rank]
        )

        if not self.files:
            raise RuntimeError(
                "No files assigned to "
                f"rank {self.rank}"
            )


        # ====================================================
        # INSPECT FORMAT
        # ====================================================

        with np.load(
            all_files[0],
            allow_pickle=False,
        ) as d:

            required = {
                "X",
                "y",
                "mask",
                "jet_features",
                "n_constituents_total",
                "feature_names",
                "jet_feature_names",
            }

            missing = (
                required
                - set(d.files)
            )

            if missing:
                raise KeyError(
                    f"Missing keys: {missing}"
                )

            X_shape = d["X"].shape

            self.num_part = min(
                X_shape[1],
                self.max_num_particles,
            )

            self.raw_num_feat = int(
                X_shape[2]
            )

            if self.raw_num_feat != 15:
                raise ValueError(
                    "Expected 15 raw ALICE particle "
                    f"features, got {self.raw_num_feat}"
                )

            self.num_feat = 10 if self.feature_mode == "closestmatch10" else 16

            self.raw_feature_names = [
                str(x)
                for x
                in d["feature_names"].tolist()
            ]

            self.raw_jet_feature_names = [
                str(x)
                for x
                in d[
                    "jet_feature_names"
                ].tolist()
            ]

            self.label_names = [
                str(x)
                for x
                in d["label_names"].tolist()
            ]

        self.feature_names = [
            "part_deta",
            "part_dphi",
            "log_part_pt_rel",
            "log_part_pt",
            "log_part_e_rel",
            "log_part_e",
            "part_hyp",
        ]
        if self.feature_mode == "closestmatch10":
            self.feature_names += ["isPion", "isKaon", "isProton"]
        else:
            self.feature_names += [
                "tpc_nsigma_pi_clipped",
                "tpc_nsigma_k_clipped",
                "tpc_nsigma_p_clipped",
                "tof_nsigma_pi_clipped",
                "tof_nsigma_k_clipped",
                "tof_nsigma_p_clipped",
                "tof_beta_minus_one",
                "has_tpc",
                "has_tof",
            ]

        self.jet_feature_names = [
            "jet_pt",
            "jet_eta",
            "jet_mass",
            "NConstituents",
        ]

        self.num_jet = 4
        self.num_classes = 2

        self.feature_index = {
            name: i
            for i, name
            in enumerate(
                self.raw_feature_names
            )
        }

        self.jet_index = {
            name: i
            for i, name
            in enumerate(
                self.raw_jet_feature_names
            )
        }


        required_particle_names = {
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
        }

        missing_features = (
            required_particle_names
            - set(self.raw_feature_names)
        )

        if missing_features:
            raise RuntimeError(
                "Missing ALICE particle features: "
                f"{sorted(missing_features)}"
            )


        # ====================================================
        # COUNT EVENTS / CLASSES
        # ====================================================

        self.nevts = 0

        self.class_counts = np.zeros(
            2,
            dtype=np.int64,
        )

        for filename in all_files:

            with np.load(
                filename,
                allow_pickle=False,
            ) as d:

                labels = np.asarray(
                    d["y"],
                    dtype=np.int64,
                )

                if np.any(
                    (labels < 0)
                    | (labels > 1)
                ):
                    raise ValueError(
                        f"{filename}: labels are "
                        f"{np.unique(labels)}; "
                        "expected 0/1"
                    )

                self.nevts += len(
                    labels
                )

                self.class_counts += (
                    np.bincount(
                        labels,
                        minlength=2,
                    )
                )


        events_per_epoch = self.nevts
        if self.balance_classes:
            events_per_epoch = 2 * int(self.class_counts.min())

        self.steps_per_epoch = max(
            1,
            events_per_epoch
            // self.size
            // self.batch_size,
        )


        # ====================================================
        # PRINT
        # ====================================================

        print()
        print("=" * 72)
        print("ALICE NPZ DATASET -- OMNILEARN PREPROCESSING")
        print("=" * 72)

        print("split:          ", self.split)
        print("directory:      ", self.path)
        print("files:          ", len(all_files))

        print()
        print("Model input:")
        print("  particles:      ", self.num_part)
        print("  particle feats: ", self.num_feat)
        print("  jet feats:      ", self.num_jet)
        print("  classes:        ", self.num_classes)

        print()
        print("Particle features:")

        for i, name in enumerate(
            self.feature_names
        ):
            print(
                f"  [{i:2d}] {name}"
            )

        print()
        print("PET jet features:")

        for i, name in enumerate(
            self.jet_feature_names
        ):
            print(
                f"  [{i}] {name}"
            )

        print()
        print(
            "Absolute jet_phi: NOT USED by PET"
        )

        print()
        print("Labels:")

        for i, name in enumerate(
            self.label_names
        ):
            print(
                f"  {i}: {name} "
                f"({self.class_counts[i]:,})"
            )

        print()
        print("Events:       ", f"{self.nevts:,}")
        if self.balance_classes:
            print("Training sampling: balanced 1:1")
        print("Batch:        ", self.batch_size)
        print("Steps/epoch:  ", self.steps_per_epoch)

        print()
        print(
            "Preprocessing:"
        )
        print(
            "  deta -> hemisphere folded"
        )
        print(
            "  log_pt_rel -> log(1 - pt_i/pt_jet)"
        )
        print(
            "  log_e_rel  -> log(1 - E_i/E_jet)"
        )
        print(
            "  first 7 -> original OmniLearn normalization"
        )
        print(
            f"  detector representation -> {self.feature_mode}"
        )
        print(
            "  jet -> ALICE train normalization"
        )

        print("=" * 72)
        print()


    # ========================================================
    # RECONSTRUCTED PID FLAGS
    #
    # Python equivalent of JetHadronsPid::getPid().
    # ========================================================

    def _build_pid_flags(
        self,
        raw,
        mask_bool,
    ):

        fi = self.feature_index

        # ----------------------------------------------------
        # constituent pT
        #
        # raw feature 3 = log(part_pt)
        # ----------------------------------------------------

        pt = np.exp(
            np.clip(
                raw[..., fi["log_part_pt"]],
                -50.0,
                20.0,
            )
        ).astype(np.float32)


        # ----------------------------------------------------
        # raw TPC
        # ----------------------------------------------------

        tpc_pi = raw[
            ...,
            fi["TpcNSigmaPi"]
        ].astype(np.float32)

        tpc_ka = raw[
            ...,
            fi["TpcNSigmaKa"]
        ].astype(np.float32)

        tpc_pr = raw[
            ...,
            fi["TpcNSigmaPr"]
        ].astype(np.float32)


        # ----------------------------------------------------
        # raw TOF
        # ----------------------------------------------------

        tof_pi = raw[
            ...,
            fi["TofNSigmaPi"]
        ].astype(np.float32)

        tof_ka = raw[
            ...,
            fi["TofNSigmaKa"]
        ].astype(np.float32)

        tof_pr = raw[
            ...,
            fi["TofNSigmaPr"]
        ].astype(np.float32)


        has_tof = (
            raw[
                ...,
                fi["HasTOF"]
            ] > 0.5
        )


        # ----------------------------------------------------
        # Missing TPC in QGML is represented by -999.
        #
        # abs(-999) -> huge distance, which is equivalent
        # to an invalid PID hypothesis.
        # ----------------------------------------------------

        valid_tpc = (
            (tpc_pi > -900.0)
            & (tpc_ka > -900.0)
            & (tpc_pr > -900.0)
            & np.isfinite(tpc_pi)
            & np.isfinite(tpc_ka)
            & np.isfinite(tpc_pr)
        )

        valid_tof = (
            has_tof
            & np.isfinite(tof_pi)
            & np.isfinite(tof_ka)
            & np.isfinite(tof_pr)
        )


        buffer = np.float32(999.0)


        # ====================================================
        # Helper:
        #
        # For a given species-specific pT threshold:
        #
        # low pT:
        #     |TPC nSigma|
        #
        # high pT + TOF:
        #     sqrt(TPC^2 + TOF^2)
        #
        # high pT without TOF:
        #     999
        #
        # This reproduces jetHadronsPid.cxx.
        # ====================================================

        def distances(threshold):

            low_pt = (
                pt < threshold
            )

            d_pi = np.full(
                pt.shape,
                buffer,
                dtype=np.float32,
            )

            d_ka = np.full(
                pt.shape,
                buffer,
                dtype=np.float32,
            )

            d_pr = np.full(
                pt.shape,
                buffer,
                dtype=np.float32,
            )


            # -------------------------------
            # TPC-only region
            # -------------------------------

            use_tpc = (
                low_pt
                & valid_tpc
                & mask_bool
            )

            d_pi[use_tpc] = np.abs(
                tpc_pi[use_tpc]
            )

            d_ka[use_tpc] = np.abs(
                tpc_ka[use_tpc]
            )

            d_pr[use_tpc] = np.abs(
                tpc_pr[use_tpc]
            )


            # -------------------------------
            # TPC + TOF region
            # -------------------------------

            use_combined = (
                (~low_pt)
                & valid_tpc
                & valid_tof
                & mask_bool
            )

            d_pi[use_combined] = np.hypot(
                tpc_pi[use_combined],
                tof_pi[use_combined],
            )

            d_ka[use_combined] = np.hypot(
                tpc_ka[use_combined],
                tof_ka[use_combined],
            )

            d_pr[use_combined] = np.hypot(
                tpc_pr[use_combined],
                tof_pr[use_combined],
            )

            return (
                d_pi,
                d_ka,
                d_pr,
            )


        # ====================================================
        # Species-specific distance triplets
        # ====================================================

        (
            dForPionsPi,
            dForPionsKa,
            dForPionsPr,
        ) = distances(
            self.PID_PT_THRESHOLD_PI
        )

        (
            dForKaonsPi,
            dForKaonsKa,
            dForKaonsPr,
        ) = distances(
            self.PID_PT_THRESHOLD_KA
        )

        (
            dForProtonsPi,
            dForProtonsKa,
            dForProtonsPr,
        ) = distances(
            self.PID_PT_THRESHOLD_PR
        )


        # ====================================================
        # Acceptance
        # ====================================================

        isPiMatch = (
            dForPionsPi
            <= self.PID_NSIGMA_CUT_PI
        )

        isKaMatch = (
            dForKaonsKa
            <= self.PID_NSIGMA_CUT_KA
        )

        isPrMatch = (
            dForProtonsPr
            <= self.PID_NSIGMA_CUT_PR
        )


        is_pion = np.zeros(
            pt.shape,
            dtype=bool,
        )

        is_kaon = np.zeros(
            pt.shape,
            dtype=bool,
        )

        is_proton = np.zeros(
            pt.shape,
            dtype=bool,
        )


        # ====================================================
        # METHOD 0: ClosestMatch
        # ====================================================

        if self.PID_METHOD == 0:

            is_pion = (
                isPiMatch
                & (
                    dForPionsPi
                    < dForPionsKa
                )
                & (
                    dForPionsPi
                    < dForPionsPr
                )
            )

            is_kaon = (
                isKaMatch
                & (
                    dForKaonsKa
                    < dForKaonsPi
                )
                & (
                    dForKaonsKa
                    < dForKaonsPr
                )
            )

            is_proton = (
                isPrMatch
                & (
                    dForProtonsPr
                    < dForProtonsPi
                )
                & (
                    dForProtonsPr
                    < dForProtonsKa
                )
            )


        # ====================================================
        # METHOD 1: ExclusiveMatch
        # ====================================================

        elif self.PID_METHOD == 1:

            is_pion = (
                isPiMatch
                & ~isKaMatch
                & ~isPrMatch
            )

            is_kaon = (
                isKaMatch
                & ~isPiMatch
                & ~isPrMatch
            )

            is_proton = (
                isPrMatch
                & ~isPiMatch
                & ~isKaMatch
            )


        # ====================================================
        # METHOD 2: RejectionBased
        # ====================================================

        elif self.PID_METHOD == 2:

            is_kaon = (
                isKaMatch
                & (
                    dForKaonsPi
                    > self.PID_REJECTION_SIGMA
                )
                & (
                    dForKaonsPr
                    > self.PID_REJECTION_SIGMA
                )
            )

            is_pion = (
                isPiMatch
                & (
                    dForPionsKa
                    > self.PID_REJECTION_SIGMA
                )
                & (
                    dForPionsPr
                    > self.PID_REJECTION_SIGMA
                )
            )

            is_proton = (
                isPrMatch
                & (
                    dForProtonsPi
                    > self.PID_REJECTION_SIGMA
                )
                & (
                    dForProtonsKa
                    > self.PID_REJECTION_SIGMA
                )
            )

        else:

            raise ValueError(
                "ALICE_PID_METHOD must be "
                "0, 1 or 2; got "
                f"{self.PID_METHOD}"
            )


        # ====================================================
        # Species-specific physical pT ranges
        # ====================================================

        is_pion &= (
            (pt >= self.PID_MIN_PT_PI)
            & (pt <= self.PID_MAX_PT_PI)
        )

        is_kaon &= (
            (pt >= self.PID_MIN_PT_KA)
            & (pt <= self.PID_MAX_PT_KA)
        )

        is_proton &= (
            (pt >= self.PID_MIN_PT_PR)
            & (pt <= self.PID_MAX_PT_PR)
        )


        # Padding must never be identified.
        is_pion &= mask_bool
        is_kaon &= mask_bool
        is_proton &= mask_bool


        pid_flags = np.stack(
            [
                is_pion,
                is_kaon,
                is_proton,
            ],
            axis=-1,
        ).astype(np.float32)

        return pid_flags


    def _build_detector_features(self, raw, mask_bool):
        """Continuous detector response with explicit missing-readout masks.

        n-sigma is already in detector units, so it is clipped but never
        standardized.  The -999 missing-value sentinel is mapped to zero and
        accompanied by has_tpc/has_tof, making zero an unambiguous placeholder.
        """
        fi = self.feature_index

        tpc = np.stack(
            [raw[..., fi[name]] for name in ("TpcNSigmaPi", "TpcNSigmaKa", "TpcNSigmaPr")],
            axis=-1,
        ).astype(np.float32)
        tof = np.stack(
            [raw[..., fi[name]] for name in ("TofNSigmaPi", "TofNSigmaKa", "TofNSigmaPr")],
            axis=-1,
        ).astype(np.float32)
        beta = raw[..., fi["TofBeta"]].astype(np.float32)
        has_tof_input = raw[..., fi["HasTOF"]] > 0.5

        has_tpc = (
            np.all(np.isfinite(tpc), axis=-1)
            & np.all(tpc > -900.0, axis=-1)
            & mask_bool
        )
        has_tof = (
            has_tof_input
            & np.all(np.isfinite(tof), axis=-1)
            & np.all(tof > -900.0, axis=-1)
            & np.isfinite(beta)
            & mask_bool
        )

        tpc = np.where(has_tpc[..., None], np.clip(tpc, -5.0, 5.0), 0.0)
        tof = np.where(has_tof[..., None], np.clip(tof, -5.0, 5.0), 0.0)
        beta = np.where(has_tof, np.clip(beta, 0.0, 1.5) - 1.0, 0.0)

        return np.concatenate(
            [
                tpc,
                tof,
                beta[..., None],
                has_tpc[..., None].astype(np.float32),
                has_tof[..., None].astype(np.float32),
            ],
            axis=-1,
        ).astype(np.float32)


    # ========================================================
    # PREPROCESS ONE FILE
    # ========================================================

    def single_file_generator(
        self,
        file_path,
    ):

        print(
            f"[{self.split}] Loading:",
            os.path.basename(file_path),
        )

        with np.load(
            file_path,
            allow_pickle=False,
        ) as d:

            raw = np.asarray(
                d["X"][
                    :,
                    :self.num_part,
                    :
                ],
                dtype=np.float32,
            )

            mask_bool = np.asarray(
                d["mask"][
                    :,
                    :self.num_part
                ],
                dtype=bool,
            )

            labels = np.asarray(
                d["y"],
                dtype=np.int64,
            )

            raw_jet = np.asarray(
                d["jet_features"],
                dtype=np.float32,
            )

            nconst = np.asarray(
                d["n_constituents_total"],
                dtype=np.float32,
            )


            # =================================================
            # RAW JET VARIABLES
            # =================================================

            jet_pt = raw_jet[
                :,
                self.jet_index["jet_pt"]
            ]

            jet_eta = raw_jet[
                :,
                self.jet_index["jet_eta"]
            ]

            jet_mass = raw_jet[
                :,
                self.jet_index["jet_mass"]
            ]


            # =================================================
            # PARTICLES
            # =================================================

            particles = raw.copy()


            # -------------------------------------------------
            # 0. deta
            #
            # OmniLearn folds eta hemisphere:
            #
            # (eta_i - eta_jet) * sign(eta_jet)
            # -------------------------------------------------

            eta_sign = np.where(
                jet_eta >= 0.0,
                1.0,
                -1.0,
            ).astype(np.float32)

            particles[..., 0] = (
                particles[..., 0]
                * eta_sign[:, None]
            )


            # -------------------------------------------------
            # 2. log_part_pt_rel
            #
            # stored NPZ:
            # log(pt_i / pt_jet)
            #
            # desired OmniLearn:
            # log(1 - pt_i / pt_jet)
            # -------------------------------------------------

            pt_fraction = np.exp(
                np.clip(
                    particles[..., 2],
                    -50.0,
                    20.0,
                )
            )

            # Exact OmniLearn behaviour:
            # log(1 - pt_i/pt_jet), but invalid/non-positive
            # arguments are filled with 0.
            pt_rel_argument = (
                1.0 - pt_fraction
            )

            log_pt_rel = np.zeros_like(
                pt_rel_argument,
                dtype=np.float32,
            )

            valid_pt_rel = (
                pt_rel_argument > 0.0
            )

            log_pt_rel[valid_pt_rel] = np.log(
                pt_rel_argument[
                    valid_pt_rel
                ]
            ).astype(np.float32)

            particles[..., 2] = log_pt_rel


            # -------------------------------------------------
            # 4. log_part_e_rel
            #
            # stored NPZ:
            # log(E_i / E_jet)
            #
            # desired OmniLearn:
            # log(1 - E_i / E_jet)
            # -------------------------------------------------

            e_fraction = np.exp(
                np.clip(
                    particles[..., 4],
                    -50.0,
                    20.0,
                )
            )

            # Exact OmniLearn behaviour:
            # log(1 - E_i/E_jet), invalid/non-positive
            # arguments are filled with 0.
            e_rel_argument = (
                1.0 - e_fraction
            )

            log_e_rel = np.zeros_like(
                e_rel_argument,
                dtype=np.float32,
            )

            valid_e_rel = (
                e_rel_argument > 0.0
            )

            log_e_rel[valid_e_rel] = np.log(
                e_rel_argument[
                    valid_e_rel
                ]
            ).astype(np.float32)

            particles[..., 4] = log_e_rel


            # =================================================
            # ORIGINAL OMNILEARN NORMALIZATION:
            # first seven features
            # =================================================

            # Preserve the OmniLearn feature definitions,
            # but normalize them using ALICE TRAIN statistics.
            particles[..., :7] = (
                particles[..., :7]
                - self.kin_mean[
                    None,
                    None,
                    :
                ]
            ) / self.kin_std[
                None,
                None,
                :
            ]


            # =================================================
            # DETECTOR REPRESENTATION
            # =================================================

            if self.feature_mode == "closestmatch10":
                detector_features = self._build_pid_flags(raw, mask_bool)
            else:
                detector_features = self._build_detector_features(raw, mask_bool)

            particles = np.concatenate(
                [
                    particles[..., :7],
                    detector_features,
                ],
                axis=-1,
            ).astype(np.float32)


            # =================================================
            # CLEAN / PADDING
            # =================================================

            particles = np.nan_to_num(
                particles,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).astype(np.float32)

            particles *= (
                mask_bool[..., None]
                .astype(np.float32)
            )


            # =================================================
            # PET LOCAL COORDINATES
            #
            # normalized deta, dphi
            # =================================================

            points = particles[
                ...,
                :2
            ].astype(np.float32)


            # =================================================
            # JET INPUT
            #
            # IMPORTANT:
            #
            # jet_pt
            # jet_eta
            # jet_mass
            # NConstituents
            #
            # NO absolute jet_phi
            # =================================================

            jet = np.stack(
                [
                    jet_pt,
                    jet_eta,
                    jet_mass,
                    nconst,
                ],
                axis=-1,
            ).astype(np.float32)

            jet = (
                jet
                - self.jet_mean[
                    None,
                    :
                ]
            ) / self.jet_std[
                None,
                :
            ]

            jet = np.nan_to_num(
                jet,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).astype(np.float32)


            # =================================================
            # LABELS
            # =================================================

            labels_onehot = np.eye(
                2,
                dtype=np.float32,
            )[labels]


            # =================================================
            # YIELD EVENTS
            # =================================================

            for i in range(
                len(labels)
            ):

                yield (
                    {
                        "input_features":
                            particles[i],

                        "input_points":
                            points[i],

                        "input_mask":
                            mask_bool[
                                i
                            ].astype(
                                np.float32
                            ),

                        "input_jet":
                            jet[i],
                    },
                    labels_onehot[i],
                )


    # ========================================================
    # MULTI-FILE GENERATOR
    # ========================================================

    def generator(self):

        files = list(
            self.files
        )

        if self.split == "train":
            np.random.shuffle(
                files
            )

        for filename in files:

            yield from (
                self.single_file_generator(
                    filename
                )
            )


    # ========================================================
    # TF.DATA
    # ========================================================

    def make_tfdata(self):

        dataset = (
            tf.data.Dataset
            .from_generator(
                self.generator,

                output_signature=(
                    {
                        "input_features":
                            tf.TensorSpec(
                                shape=(
                                    self.num_part,
                                    self.num_feat,
                                ),
                                dtype=tf.float32,
                            ),

                        "input_points":
                            tf.TensorSpec(
                                shape=(
                                    self.num_part,
                                    2,
                                ),
                                dtype=tf.float32,
                            ),

                        "input_mask":
                            tf.TensorSpec(
                                shape=(
                                    self.num_part,
                                ),
                                dtype=tf.float32,
                            ),

                        "input_jet":
                            tf.TensorSpec(
                                shape=(
                                    self.num_jet,
                                ),
                                dtype=tf.float32,
                            ),
                    },

                    tf.TensorSpec(
                        shape=(2,),
                        dtype=tf.float32,
                    ),
                ),
            )
        )

        if self.split == "train":

            if self.balance_classes:
                # Each infinite stream contains one truth class.  Sampling
                # them at equal probability gives 1:1 batches without writing
                # a duplicate, re-sharded dataset to disk.
                quarks = dataset.filter(
                    lambda _inputs, target: tf.equal(
                        tf.argmax(target, output_type=tf.int32), 0
                    )
                ).repeat()
                gluons = dataset.filter(
                    lambda _inputs, target: tf.equal(
                        tf.argmax(target, output_type=tf.int32), 1
                    )
                ).repeat()
                dataset = tf.data.Dataset.sample_from_datasets(
                    [quarks, gluons], weights=[0.5, 0.5], seed=1337
                )

            dataset = dataset.shuffle(
                max(
                    self.batch_size * 100,
                    2048,
                ),
                reshuffle_each_iteration=True,
            )

            if not self.balance_classes:
                dataset = dataset.repeat()

        dataset = dataset.batch(
            self.batch_size,
            # Keep every validation/test jet. Training repeats indefinitely
            # and can safely discard its final partial batch.
            drop_remainder=(self.split == "train"),
        )

        dataset = dataset.prefetch(
            tf.data.AUTOTUNE
        )

        return dataset
