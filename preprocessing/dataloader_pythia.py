import os
import re
import glob
import numpy as np
import tensorflow as tf


class PythiaQGDataLoader:

    def __init__(
        self,
        path,
        split="train",
        batch_size=16,
        rank=0,
        size=1,
        max_num_particles=150,
    ):

        self.path = path
        self.split = split
        self.batch_size = batch_size
        self.rank = rank
        self.size = size
        self.max_num_particles = max_num_particles

        # ====================================================
        # FIND FILES
        # ====================================================

        all_files = glob.glob(
            os.path.join(
                path,
                "QG_jets*.npz"
            )
        )

        if len(all_files) == 0:
            raise FileNotFoundError(
                f"No QG_jets*.npz files found in {path}"
            )

        # Natural order:
        # QG_jets.npz
        # QG_jets_1.npz
        # ...
        # QG_jets_19.npz

        def file_number(filename):

            name = os.path.basename(filename)

            if name == "QG_jets.npz":
                return 0

            match = re.search(
                r"QG_jets_(\d+)\.npz",
                name
            )

            if match is None:
                return 999999

            return int(match.group(1))

        all_files = sorted(
            all_files,
            key=file_number
        )

        print()
        print("Found Pythia files:")
        for f in all_files:
            print(" ", os.path.basename(f))

        print()
        print("Number of files:", len(all_files))

        # ====================================================
        # STANDARD ENERGYFLOW SPLIT
        # ====================================================

        if len(all_files) >= 20:

            train_files = all_files[:16]
            val_files = all_files[16:18]
            test_files = all_files[18:20]

        else:
            # fallback 80/10/10
            n = len(all_files)

            n_train = int(0.8 * n)
            n_val = max(1, int(0.1 * n))

            train_files = all_files[:n_train]

            val_files = all_files[
                n_train:n_train + n_val
            ]

            test_files = all_files[
                n_train + n_val:
            ]

        if split == "train":
            files = train_files

        elif split == "val":
            files = val_files

        elif split == "test":
            files = test_files

        else:
            raise ValueError(
                f"Unknown split: {split}"
            )

        # Horovod/local distribution
        self.files = list(
            np.array_split(
                files,
                size
            )[rank]
        )

        if len(self.files) == 0:
            raise RuntimeError(
                f"No files for split={split}, "
                f"rank={rank}, size={size}"
            )

        print()
        print(
            f"{split.upper()} files:"
        )

        for f in self.files:
            print(
                " ",
                os.path.basename(f)
            )

        # ====================================================
        # INSPECT FIRST FILE
        # ====================================================

        with np.load(
            self.files[0],
            allow_pickle=False
        ) as data:

            if "X" not in data.files:
                raise KeyError(
                    f"'X' not found. Keys: {data.files}"
                )

            if "y" not in data.files:
                raise KeyError(
                    f"'y' not found. Keys: {data.files}"
                )

            raw_shape = data["X"].shape

        self.num_part = min(
            raw_shape[1],
            max_num_particles
        )

        # ----------------------------------------------------
        # particle features:
        #
        # pt
        # rapidity
        # phi
        # isPion
        # isKaon
        # isProton
        # ----------------------------------------------------

        self.num_feat = 6

        # ----------------------------------------------------
        # jet features:
        #
        # NConstituents
        # NPions
        # NKaons
        # NProtons
        # ----------------------------------------------------

        self.num_jet = 4

        self.num_classes = 2

        self.particle_feature_names = [
            "pt",
            "rapidity",
            "phi",
            "isPion",
            "isKaon",
            "isProton",
        ]

        self.jet_feature_names = [
            "NConstituents",
            "NPions",
            "NKaons",
            "NProtons",
        ]

        # ====================================================
        # COUNT EVENTS
        # ====================================================

        total_events = 0

        for filename in files:

            with np.load(
                filename,
                allow_pickle=False
            ) as data:

                total_events += len(
                    data["y"]
                )

        self.nevts = total_events

        self.steps_per_epoch = (
            self.nevts
            // self.size
            // self.batch_size
        )

        print()
        print("=" * 60)
        print("PythiaQGDataLoader")
        print("=" * 60)
        print("split:           ", split)
        print("events:          ", self.nevts)
        print("particles:       ", self.num_part)
        print("particle feats:  ", self.num_feat)
        print("jet feats:       ", self.num_jet)
        print("classes:         ", self.num_classes)
        print("steps/epoch:     ", self.steps_per_epoch)
        print("=" * 60)

    # ========================================================
    # PROCESS ONE FILE
    # ========================================================

    def single_file_generator(
        self,
        file_path
    ):

        print(
            "Loading:",
            os.path.basename(file_path)
        )

        with np.load(
            file_path,
            allow_pickle=False
        ) as data:

            raw = data["X"]
            labels = data["y"].astype(
                np.int32
            )

            # ================================================
            # ORIGINAL FULL PARTICLES
            # ================================================

            full_pt = raw[..., 0]

            full_pdgid = raw[
                ..., 3
            ].astype(np.int64)

            full_mask = full_pt > 0

            abs_full_pid = np.abs(
                full_pdgid
            )

            full_pion = (
                (abs_full_pid == 211)
                & full_mask
            )

            full_kaon = (
                (abs_full_pid == 321)
                & full_mask
            )

            full_proton = (
                (abs_full_pid == 2212)
                & full_mask
            )

            # ================================================
            # JET FEATURES
            # counts BEFORE truncation
            # ================================================

            n_constituents = np.sum(
                full_mask,
                axis=1
            )

            n_pions = np.sum(
                full_pion,
                axis=1
            )

            n_kaons = np.sum(
                full_kaon,
                axis=1
            )

            n_protons = np.sum(
                full_proton,
                axis=1
            )

            jet = np.stack(
                [
                    n_constituents,
                    n_pions,
                    n_kaons,
                    n_protons,
                ],
                axis=-1
            ).astype(np.float32)

            # Scale counts before PET
            jet = (
                jet
                / float(self.max_num_particles)
            )

            # ================================================
            # PARTICLES
            # ================================================

            raw = raw[
                :,
                :self.num_part,
                :
            ]

            pt = raw[
                ..., 0
            ].astype(np.float32)

            rapidity = raw[
                ..., 1
            ].astype(np.float32)

            phi = raw[
                ..., 2
            ].astype(np.float32)

            pdgid = raw[
                ..., 3
            ].astype(np.int64)

            mask = pt > 0

            abs_pid = np.abs(
                pdgid
            )

            is_pion = (
                (abs_pid == 211)
                & mask
            )

            is_kaon = (
                (abs_pid == 321)
                & mask
            )

            is_proton = (
                (abs_pid == 2212)
                & mask
            )

            # ================================================
            # MODEL INPUT
            # ================================================

            particles = np.stack(
                [
                    pt,
                    rapidity,
                    phi,
                    is_pion,
                    is_kaon,
                    is_proton,
                ],
                axis=-1
            ).astype(np.float32)

            # Zero padding stays zero
            particles *= mask[
                ..., None
            ]

            # coordinates for local neighborhood
            points = np.stack(
                [
                    rapidity,
                    phi
                ],
                axis=-1
            ).astype(np.float32)

            points *= mask[
                ..., None
            ]

            labels_onehot = np.eye(
                2,
                dtype=np.float32
            )[labels]

            # ================================================
            # YIELD EVENTS
            # ================================================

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
                            mask[i].astype(
                                np.float32
                            ),

                        "input_jet":
                            jet[i],
                    },

                    labels_onehot[i]
                )

    # ========================================================
    # ALL FILE GENERATOR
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
    # TF DATA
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
                                self.num_feat
                            ),
                            dtype=tf.float32
                        ),

                    "input_points":
                        tf.TensorSpec(
                            shape=(
                                self.num_part,
                                2
                            ),
                            dtype=tf.float32
                        ),

                    "input_mask":
                        tf.TensorSpec(
                            shape=(
                                self.num_part,
                            ),
                            dtype=tf.float32
                        ),

                    "input_jet":
                        tf.TensorSpec(
                            shape=(
                                self.num_jet,
                            ),
                            dtype=tf.float32
                        ),
                },

                tf.TensorSpec(
                    shape=(
                        self.num_classes,
                    ),
                    dtype=tf.float32
                )
            )
        )

        if self.split == "train":

            dataset = dataset.shuffle(
                self.batch_size * 100
            )

            dataset = dataset.repeat()

        dataset = dataset.batch(
            self.batch_size
        )

        dataset = dataset.prefetch(
            tf.data.AUTOTUNE
        )

        return dataset