import os
import re
import glob

import numpy as np
import tensorflow as tf


class AliceNPZDataLoader:
    """

    Data loader for the new ALICE Q/G NPZ dataset.

    Expected NPZ content:
        X              : (N, P, F)
        y              : (N,)
        mask           : (N, P)
        jet_features   : (N, J)

    Additional metadata such as feature_names, jet_feature_names,
    label_names, event_id, sampling information etc. is preserved
    in the NPZ files but is not passed to PET.

    IMPORTANT:
        sampling_weight is intentionally NOT used during training.
        The training sample already contains the selected
        undersampled Q/G population.
    """

    OUTPUT_FEATURE_NAMES = (
        "part_deta", "part_dphi", "log_part_pt_rel", "log_part_pt",
        "log_part_e_rel", "log_part_e", "part_hyp",
        "isPion", "isKaon", "isProton",
    )
    OUTPUT_JET_FEATURE_NAMES = (
        "jet_pt", "jet_eta", "jet_mass", "NConstituents",
    )
    PID_SPECIES = ("Pi", "Ka", "Pr")
    PID_THRESHOLD = 3.0

    def __init__(
        self,
        path,
        split="train",
        batch_size=16,
        rank=0,
        size=1,
        max_num_particles=150,
        feature_mode="closestmatch10",
    ):

        self.path = os.path.abspath(path)
        self.split = split
        self.batch_size = int(batch_size)
        self.rank = int(rank)
        self.size = int(size)
        self.max_num_particles = int(max_num_particles)
        self.feature_mode = str(feature_mode)

        if self.feature_mode not in ("closestmatch10", "raw15"):
            raise ValueError(
                "feature_mode must be 'closestmatch10' or 'raw15', "
                f"got {self.feature_mode!r}"
            )

        # ====================================================
        # FIND FILES
        # ====================================================

        all_files = glob.glob(
            os.path.join(
                self.path,
                "*.npz",
            )
        )

        if not all_files:
            raise FileNotFoundError(
                f"No NPZ files found in: {self.path}"
            )

        def natural_key(filename):
            name = os.path.basename(filename)
            pieces = re.split(r"(\d+)", name)

            result = []

            for piece in pieces:
                if piece.isdigit():
                    result.append(int(piece))
                else:
                    result.append(piece)

            return result

        all_files = sorted(
            all_files,
            key=natural_key,
        )

        self.all_files = all_files

        print()
        print("=" * 72)
        print("ALICE NPZ DATASET")
        print("=" * 72)
        print("split:          ", self.split)
        print("directory:      ", self.path)
        print("files:          ", len(all_files))

        for f in all_files:
            print("  ", os.path.basename(f))

        # ====================================================
        # DISTRIBUTE FILES BETWEEN RANKS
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
                f"No files assigned to rank={self.rank}, "
                f"size={self.size}, split={self.split}"
            )

        # ====================================================
        # INSPECT FIRST FILE
        # ====================================================

        required_keys = {
            "X",
            "y",
            "mask",
            "jet_features",
        }

        with np.load(
            all_files[0],
            allow_pickle=False,
        ) as data:

            missing = required_keys - set(data.files)

            if missing:
                raise KeyError(
                    f"Missing required NPZ keys: {sorted(missing)}. "
                    f"Available keys: {data.files}"
                )

            x_shape = data["X"].shape
            mask_shape = data["mask"].shape
            jet_shape = data["jet_features"].shape

            if len(x_shape) != 3:
                raise ValueError(
                    f"X must have shape (N,P,F), got {x_shape}"
                )

            if len(mask_shape) != 2:
                raise ValueError(
                    f"mask must have shape (N,P), got {mask_shape}"
                )

            if len(jet_shape) != 2:
                raise ValueError(
                    f"jet_features must have shape (N,J), "
                    f"got {jet_shape}"
                )

            if x_shape[:2] != mask_shape:
                raise ValueError(
                    f"X/mask mismatch: {x_shape} vs {mask_shape}"
                )

            if x_shape[0] != jet_shape[0]:
                raise ValueError(
                    f"X/jet_features mismatch: "
                    f"{x_shape[0]} vs {jet_shape[0]}"
                )

            self.num_part = min(
                x_shape[1],
                self.max_num_particles,
            )

            if "feature_names" in data.files:
                self.raw_feature_names = [
                    str(x)
                    for x in data["feature_names"].tolist()
                ]
            else:
                self.raw_feature_names = [
                    f"feature_{i}"
                    for i in range(x_shape[2])
                ]

            if "jet_feature_names" in data.files:
                self.raw_jet_feature_names = [
                    str(x)
                    for x in data[
                        "jet_feature_names"
                    ].tolist()
                ]
            else:
                self.raw_jet_feature_names = [
                    f"jet_feature_{i}"
                    for i in range(jet_shape[1])
                ]

            if "label_names" in data.files:
                self.label_names = [
                    str(x)
                    for x in data[
                        "label_names"
                    ].tolist()
                ]
            else:
                self.label_names = [
                    "class_0",
                    "class_1",
                ]

            self.num_classes = len(
                self.label_names
            )

            if self.num_classes != 2:
                raise ValueError(
                    "Expected exactly 2 Q/G classes, "
                    f"found {self.num_classes}: "
                    f"{self.label_names}"
                )

        self._raw_feature_index = {
            name: i for i, name in enumerate(self.raw_feature_names)
        }
        self._raw_jet_feature_index = {
            name: i for i, name in enumerate(self.raw_jet_feature_names)
        }
        required = [
            *self.OUTPUT_FEATURE_NAMES[:7],
            *[f"TpcNSigma{x}" for x in self.PID_SPECIES],
            *[f"TofNSigma{x}" for x in self.PID_SPECIES],
            "HasTOF",
        ]
        missing = [x for x in required if x not in self._raw_feature_index]
        missing_jet = [
            x for x in ("jet_pt", "jet_eta", "jet_mass")
            if x not in self._raw_jet_feature_index
        ]
        if missing or missing_jet:
            raise KeyError(
                f"Missing ALICE input features: {missing}; jets: {missing_jet}"
            )

        if self.feature_mode == "raw15":
            self.feature_names = list(self.raw_feature_names)
            self.jet_feature_names = list(self.raw_jet_feature_names)
        else:
            self.feature_names = list(self.OUTPUT_FEATURE_NAMES)
            self.jet_feature_names = list(self.OUTPUT_JET_FEATURE_NAMES)
        self.num_feat = len(self.feature_names)
        self.num_jet = len(self.jet_feature_names)

        # ====================================================
        # FIND COORDINATES FOR PET LOCAL ATTENTION
        # ====================================================

        def normalize_name(name):
            return re.sub(
                r"[^a-z0-9]",
                "",
                str(name).lower(),
            )

        normalized_names = [
            normalize_name(x)
            for x in self.feature_names
        ]

        def find_feature(
            exact_candidates,
            contains_candidates,
        ):

            for candidate in exact_candidates:
                candidate = normalize_name(candidate)

                if candidate in normalized_names:
                    return normalized_names.index(
                        candidate
                    )

            for token in contains_candidates:
                token = normalize_name(token)

                for i, name in enumerate(
                    normalized_names
                ):
                    if token in name:
                        return i

            return None

        eta_index = find_feature(
            exact_candidates=[
                "part_deta",
                "deta",
                "delta_eta",
                "part_eta",
                "constituent_eta",
                "track_eta",
                "eta",
                "rapidity",
                "y",
            ],
            contains_candidates=[
                "deta",
                "deltaeta",
                "rapidity",
                "eta",
            ],
        )

        phi_index = find_feature(
            exact_candidates=[
                "part_dphi",
                "dphi",
                "delta_phi",
                "part_phi",
                "constituent_phi",
                "track_phi",
                "phi",
            ],
            contains_candidates=[
                "dphi",
                "deltaphi",
                "phi",
            ],
        )

        if eta_index is None:
            raise RuntimeError(
                "Could not identify eta/rapidity coordinate "
                f"from feature_names={self.feature_names}"
            )

        if phi_index is None:
            raise RuntimeError(
                "Could not identify phi coordinate "
                f"from feature_names={self.feature_names}"
            )

        self.point_eta_index = eta_index
        self.point_phi_index = phi_index

        # ====================================================
        # COUNT EVENTS + LABELS
        # ====================================================

        total_events = 0

        class_counts = np.zeros(
            self.num_classes,
            dtype=np.int64,
        )

        reference_features = tuple(self.raw_feature_names)
        reference_jet_features = tuple(self.raw_jet_feature_names)

        reference_labels = tuple(
            self.label_names
        )

        for filename in all_files:

            with np.load(
                filename,
                allow_pickle=False,
            ) as data:

                labels = np.asarray(
                    data["y"],
                    dtype=np.int64,
                )

                if labels.ndim != 1:
                    raise ValueError(
                        f"{filename}: y has shape "
                        f"{labels.shape}, expected (N,)"
                    )

                if np.any(labels < 0):
                    raise ValueError(
                        f"{filename}: negative labels found"
                    )

                if np.any(
                    labels >= self.num_classes
                ):
                    raise ValueError(
                        f"{filename}: labels outside "
                        f"[0,{self.num_classes - 1}]"
                    )

                total_events += len(labels)

                class_counts += np.bincount(
                    labels,
                    minlength=self.num_classes,
                )

                if "feature_names" in data.files:
                    names = tuple(
                        str(x)
                        for x in data[
                            "feature_names"
                        ].tolist()
                    )

                    if names != reference_features:
                        raise RuntimeError(
                            f"Inconsistent feature_names in "
                            f"{filename}"
                        )

                if "jet_feature_names" in data.files:
                    names = tuple(
                        str(x)
                        for x in data[
                            "jet_feature_names"
                        ].tolist()
                    )

                    if names != reference_jet_features:
                        raise RuntimeError(
                            f"Inconsistent jet_feature_names "
                            f"in {filename}"
                        )

                if "label_names" in data.files:
                    names = tuple(
                        str(x)
                        for x in data[
                            "label_names"
                        ].tolist()
                    )

                    if names != reference_labels:
                        raise RuntimeError(
                            f"Inconsistent label_names "
                            f"in {filename}"
                        )

        self.nevts = int(
            total_events
        )

        self.class_counts = class_counts

        self.steps_per_epoch = max(
            1,
            self.nevts
            // self.size
            // self.batch_size,
        )

        print()
        print("Model input:")
        print("  particles:       ", self.num_part)
        print("  particle feats:  ", self.num_feat)
        print("  jet feats:       ", self.num_jet)
        print("  classes:         ", self.num_classes)

        print()
        print("Particle feature names:")
        for i, name in enumerate(
            self.feature_names
        ):
            print(
                f"  [{i:2d}] {name}"
            )

        print()
        print("Jet feature names:")
        for i, name in enumerate(
            self.jet_feature_names
        ):
            print(
                f"  [{i:2d}] {name}"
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
        print("PET local coordinates:")
        print(
            "  coordinate 0:",
            self.feature_names[
                self.point_eta_index
            ],
            f"(index {self.point_eta_index})",
        )
        print(
            "  coordinate 1:",
            self.feature_names[
                self.point_phi_index
            ],
            f"(index {self.point_phi_index})",
        )

        print()
        print("Events:          ", f"{self.nevts:,}")
        print("Batch:           ", self.batch_size)
        print("Steps/epoch:     ", self.steps_per_epoch)
        print(
            "Sampling weights:",
            "stored in NPZ but NOT used for training",
        )
        print("=" * 72)
        print()

    # ========================================================
    # GENERATE ONE FILE
    # ========================================================

    def _build_model_inputs(self, raw_particles, raw_jet, mask_bool, data):
        """Build the requested 10 particle and 4 jet input features.

        PID Method 0 (ClosestMatch): use |TPC n-sigma| when TOF is absent;
        otherwise use sqrt(TPC^2 + TOF^2).  The closest pi/K/p hypothesis is
        one-hot encoded only if its distance is strictly below 3.
        """
        if self.feature_mode == "raw15":
            particles = np.where(
                mask_bool[..., None], raw_particles, 0.0
            ).astype(np.float32)
            return particles, raw_jet.astype(np.float32)

        index = self._raw_feature_index
        kin = np.stack(
            [raw_particles[..., index[name]] for name in self.OUTPUT_FEATURE_NAMES[:7]],
            axis=-1,
        ).astype(np.float32)
        tpc = np.stack(
            [raw_particles[..., index[f"TpcNSigma{x}"]] for x in self.PID_SPECIES],
            axis=-1,
        ).astype(np.float32)
        tof = np.stack(
            [raw_particles[..., index[f"TofNSigma{x}"]] for x in self.PID_SPECIES],
            axis=-1,
        ).astype(np.float32)
        has_tof = raw_particles[..., index["HasTOF"]] > 0.5
        use_tof = has_tof & np.all(np.isfinite(tof), axis=-1)
        distance = np.where(use_tof[..., None], np.hypot(tpc, tof), np.abs(tpc))
        distance = np.where(np.isfinite(distance), distance, np.inf)
        closest = np.argmin(distance, axis=-1)
        accepted = (
            np.take_along_axis(distance, closest[..., None], axis=-1)[..., 0]
            < self.PID_THRESHOLD
        ) & mask_bool
        pid = np.zeros((*closest.shape, 3), dtype=np.float32)
        for species_index in range(3):
            pid[..., species_index] = accepted & (closest == species_index)

        particles = np.concatenate([kin, pid], axis=-1)
        particles = np.where(mask_bool[..., None], particles, 0.0)
        particles = np.nan_to_num(particles, nan=0.0, posinf=0.0, neginf=0.0)

        if "n_constituents_total" in data.files:
            n_constituents = np.asarray(data["n_constituents_total"], dtype=np.float32)
        else:
            n_constituents = np.sum(mask_bool, axis=1, dtype=np.float32)

        jet_index = self._raw_jet_feature_index
        jet = np.stack(
            [
                raw_jet[:, jet_index["jet_pt"]],
                raw_jet[:, jet_index["jet_eta"]],
                raw_jet[:, jet_index["jet_mass"]],
                n_constituents,
            ],
            axis=-1,
        ).astype(np.float32)
        return particles.astype(np.float32), jet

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
        ) as data:

            raw_particles = np.asarray(
                data["X"][
                    :,
                    :self.num_part,
                    :
                ],
                dtype=np.float32,
            )

            mask_bool = np.asarray(
                data["mask"][
                    :,
                    :self.num_part
                ],
                dtype=bool,
            )

            labels = np.asarray(
                data["y"],
                dtype=np.int64,
            )

            raw_jet = np.asarray(
                data["jet_features"],
                dtype=np.float32,
            )

            n = len(labels)

            if raw_particles.shape[0] != n:
                raise ValueError(
                    f"{file_path}: X/y event count mismatch"
                )

            if mask_bool.shape[0] != n:
                raise ValueError(
                    f"{file_path}: mask/y event count mismatch"
                )

            if raw_jet.shape[0] != n:
                raise ValueError(
                    f"{file_path}: jet_features/y "
                    f"event count mismatch"
                )

            particles, jet = self._build_model_inputs(
                raw_particles, raw_jet, mask_bool, data
            )

            # Coordinates used by PET local neighborhood.
            points = np.stack(
                [
                    particles[
                        ...,
                        self.point_eta_index
                    ],
                    particles[
                        ...,
                        self.point_phi_index
                    ],
                ],
                axis=-1,
            ).astype(np.float32)

            points = np.where(
                mask_bool[..., None],
                points,
                0.0,
            ).astype(np.float32)

            mask = mask_bool.astype(
                np.float32
            )

            labels_onehot = np.eye(
                self.num_classes,
                dtype=np.float32,
            )[labels]

            for i in range(n):

                yield (
                    {
                        "input_features":
                            particles[i],

                        "input_points":
                            points[i],

                        "input_mask":
                            mask[i],

                        "input_jet":
                            jet[i],
                    },
                    labels_onehot[i],
                )

    # ========================================================
    # GENERATOR ACROSS FILES
    # ========================================================

    def generator(self):

        files = list(
            self.files
        )

        if self.split == "train":
            np.random.shuffle(
                files
            )

        for file_path in files:

            yield from (
                self.single_file_generator(
                    file_path
                )
            )

    # ========================================================
    # TF.DATA
    # ========================================================

    def make_tfdata(self):

        dataset = tf.data.Dataset.from_generator(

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
                    shape=(
                        self.num_classes,
                    ),
                    dtype=tf.float32,
                ),
            ),
        )

        if self.split == "train":

            dataset = dataset.shuffle(
                max(
                    self.batch_size * 100,
                    2048,
                ),
                reshuffle_each_iteration=True,
            )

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
