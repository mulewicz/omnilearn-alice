#!/usr/bin/env python3

# ============================================================
# IMPORTANT: legacy Keras must be selected BEFORE TensorFlow
# ============================================================

import os

os.environ["TF_USE_LEGACY_KERAS"] = "1"


from pathlib import Path
import math

import numpy as np
import tensorflow as tf

from PET import PET
from utils import PythiaQGDataLoader


# ============================================================
# PATHS
# ============================================================

DATA_DIR = Path(
    "/home/amulewicz/OmniLearn/data/datasets"
)

CHECKPOINT = Path(
    "/home/amulewicz/OmniLearn/data/checkpoints/"
    "PET_pythiaqg_8_local_layer_scale_token_fine_tune_classifier_epochs/"
    "PET_pythiaqg_8_local_layer_scale_token_fine_tune_classifier_"
    "epoch_015_val_loss_0.3774.weights.h5"
)

OUTPUT = Path(
    "/home/amulewicz/OmniLearn/data/"
    "omnilearn_epoch15_finetune_predictions.npz"
)


# ============================================================
# SETTINGS
# ============================================================

BATCH_SIZE = 256

# MUST match training
MAX_NUM_PARTICLES = 150


# ============================================================
# SOFTMAX
# ============================================================

def softmax_np(x):

    x = np.asarray(
        x,
        dtype=np.float64
    )

    x = (
        x
        -
        np.max(
            x,
            axis=1,
            keepdims=True
        )
    )

    exp_x = np.exp(x)

    return (
        exp_x
        /
        np.sum(
            exp_x,
            axis=1,
            keepdims=True
        )
    ).astype(np.float32)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 72)
    print("OMNILEARN EPOCH 6 — FINAL TEST INFERENCE")
    print("=" * 72)

    print()
    print("Checkpoint:")
    print(CHECKPOINT)

    if not CHECKPOINT.exists():

        raise FileNotFoundError(
            CHECKPOINT
        )


   # ========================================================
   # VALIDATION LOADER
   #
   # Files:
   # 16..17 -> validation
   #
   # Used ONLY for:
   #   - confidence calibration
   #   - fitting the OOD reference distribution
   #
   # Test set remains untouched.
   # ========================================================

    print()
    print("Creating VALIDATION loader...")

    val_loader = PythiaQGDataLoader(
       path=str(DATA_DIR),
       split="val",
       batch_size=BATCH_SIZE,
       rank=0,
       size=1,
       max_num_particles=MAX_NUM_PARTICLES,
    )


   # ========================================================
   # TEST LOADER
   #
   # Files:
   # 18..19 -> test
   #
   # Used later for the final evaluation.
   # ========================================================

    print()
    print("Creating TEST loader...")

    test_loader = PythiaQGDataLoader(
       path=str(DATA_DIR),
       split="test",
       batch_size=BATCH_SIZE,
       rank=0,
       size=1,
       max_num_particles=MAX_NUM_PARTICLES,
    )

    print()
    print("=" * 72)
    print("TEST SPLIT VERIFICATION")
    print("=" * 72)

    print(
        "Particle features:",
        test_loader.num_feat
    )

    print(
        "Jet features:",
        test_loader.num_jet
    )

    print(
        "Particles / jet:",
        test_loader.num_part
    )

    print(
        "Test events:",
        test_loader.nevts
    )

    print()
    print("TEST FILES:")

    for filename in test_loader.files:

        print(
            "  ",
            os.path.basename(filename)
        )


    # Explicit safety check.
    expected_test_files = {
        "QG_jets_18.npz",
        "QG_jets_19.npz",
    }

    actual_test_files = {
        os.path.basename(filename)
        for filename in test_loader.files
    }


    if actual_test_files != expected_test_files:

        raise RuntimeError(
            "\nUnexpected TEST split!\n"
            f"Expected: {sorted(expected_test_files)}\n"
            f"Found:    {sorted(actual_test_files)}"
        )


    # These dimensions must correspond to the epoch-6 checkpoint.

    assert test_loader.num_feat == 12, (
        f"Expected 12 particle features, "
        f"got {test_loader.num_feat}"
    )

    assert test_loader.num_jet == 7, (
        f"Expected 7 jet features, "
        f"got {test_loader.num_jet}"
    )

    assert test_loader.num_part == 150, (
        f"Expected 150 particles, "
        f"got {test_loader.num_part}"
    )


    print()
    print("Split verified.")
    print("No train or validation files will be used.")
    print()


    # ========================================================
    # MODEL
    # ========================================================

    tf.keras.backend.clear_session()


    model = PET(

        num_feat=test_loader.num_feat,

        num_jet=test_loader.num_jet,

        num_classes=test_loader.num_classes,

        local=True,

        num_layers=8,

        drop_probability=0.0,

        simple=False,

        layer_scale=True,

        talking_head=False,

        mode="classifier",

        class_activation=None,
    )


    print(
        "Loading epoch 6 weights..."
    )


    model.load_weights(
        str(CHECKPOINT)
    )

    from reliability.posthoc import fit_posthoc_tools


    RELIABILITY_DIR = (
        "/home/amulewicz/OmniLearn/data/reliability/"
        "fine_tune_epoch_015"
    )


    print("=" * 70)
    print("FITTING CONFIDENCE CALIBRATION + OOD MODEL")
    print("=" * 70)


    val_dataset = val_loader.make_tfdata()


    VAL_STEPS = val_loader.steps_per_epoch

    print(f"Validation jets   : {val_loader.nevts:,}")

    print(f"Validation steps  : {VAL_STEPS:,}")


    temperature_scaler, ood_detector, report = fit_posthoc_tools(
       model=model,
       validation_dataset=val_dataset,
       output_dir=RELIABILITY_DIR,

       # exactly ONE complete pass over validation
       max_prediction_batches=VAL_STEPS,

       # exactly ONE complete pass for OOD reference
       max_ood_batches=VAL_STEPS,
    )

    print("\nDONE")
    print("Temperature =", temperature_scaler.temperature)
    print("Raw ECE     =", report["raw"]["ece"])
    print("Calibrated ECE =", report["calibrated"]["ece"])

    print(
        "Epoch 6 weights loaded successfully."
    )


    # ========================================================
    # DATASET
    # ========================================================

    test_dataset = (
        test_loader.make_tfdata()
    )


    n_steps = math.ceil(
        test_loader.nevts
        /
        BATCH_SIZE
    )


    print()
    print(
        "Number of test batches:",
        n_steps
    )

    print(
        "Expected number of jets:",
        test_loader.nevts
    )


    # ========================================================
    # INFERENCE
    # ========================================================

    all_y = []

    all_pred = []

    all_jet_raw = []


    processed = 0


    for batch_index, (
        inputs,
        labels_onehot
    ) in enumerate(
        test_dataset.take(n_steps)
    ):


        # ----------------------------------------------------
        # Predictions
        # ----------------------------------------------------

        inputs["input_time"] = tf.zeros(
            (
                tf.shape(
                    inputs["input_features"]
                )[0],
                1,
            ),
            dtype=tf.float32,
        )




        model_output = model(
            inputs,
            training=False
        )


        if isinstance(
            model_output,
            (list, tuple)
        ):

            classifier_output = (
                model_output[0]
            )

        else:

            classifier_output = (
                model_output
            )


        classifier_output = np.asarray(
            classifier_output
        )


        if (
            classifier_output.ndim != 2
            or
            classifier_output.shape[1] != 2
        ):

            raise RuntimeError(
                "Expected classifier output "
                f"with shape (N,2), got "
                f"{classifier_output.shape}"
            )


        # ----------------------------------------------------
        # Detect probabilities vs logits
        # ----------------------------------------------------

        row_sums = np.sum(
            classifier_output,
            axis=1
        )


        already_probabilities = (

            np.all(
                classifier_output >= -1e-6
            )

            and

            np.all(
                classifier_output <= 1.0 + 1e-6
            )

            and

            np.allclose(
                row_sums,
                1.0,
                atol=1e-4
            )
        )


        if already_probabilities:

            pred = (
                classifier_output
                .astype(np.float32)
            )

        else:

            pred = softmax_np(
                classifier_output
            )


        # ----------------------------------------------------
        # Labels
        #
        # Pythia loader:
        # 0 = gluon
        # 1 = quark
        # ----------------------------------------------------

        labels_onehot_np = np.asarray(
            labels_onehot
        )


        y = np.argmax(
            labels_onehot_np,
            axis=1
        ).astype(np.int32)


        # ----------------------------------------------------
        # Recover PHYSICAL jet variables
        #
        # Loader feeds normalized 7-dimensional input_jet:
        #
        # 0 jet_pt
        # 1 jet_eta
        # 2 jet_mass
        # 3 NConstituents
        # 4 NPions / 150
        # 5 NKaons / 150
        # 6 NProtons / 150
        #
        # Existing comparison notebook expects:
        #
        # jet[:, 0] = pT
        # jet[:, 1] = eta
        # jet[:, 2] = mass
        # jet[:, 3] = multiplicity
        # ----------------------------------------------------

        jet_network = np.asarray(
            inputs["input_jet"]
        ).astype(np.float32)


        jet_raw_base = (

            jet_network[:, :4]

            *

            test_loader.pythia_std_jet_base[
                None,
                :
            ]

            +

            test_loader.pythia_mean_jet_base[
                None,
                :
            ]
        ).astype(np.float32)


        # Store exactly 4 raw jet features to remain
        # compatible with comparison_and_analysis.ipynb.

        all_jet_raw.append(
            jet_raw_base
        )


        all_y.append(
            y
        )

        all_pred.append(
            pred
        )


        processed += len(y)


        if (
            batch_index % 20 == 0
            or
            batch_index + 1 == n_steps
        ):

            print(
                f"\rProcessed: "
                f"{processed:,} / "
                f"{test_loader.nevts:,}",
                end="",
                flush=True
            )


    print()


    # ========================================================
    # CONCATENATE
    # ========================================================

    y_all = np.concatenate(
        all_y,
        axis=0
    )


    pred_all = np.concatenate(
        all_pred,
        axis=0
    )


    jet_all = np.concatenate(
        all_jet_raw,
        axis=0
    )


    # Because make_tfdata().repeat() is infinite,
    # take(n_steps) can produce at most one partial final batch.
    # Keep exactly nevts events.

    y_all = (
        y_all[
            :test_loader.nevts
        ]
    )

    pred_all = (
        pred_all[
            :test_loader.nevts
        ]
    )

    jet_all = (
        jet_all[
            :test_loader.nevts
        ]
    )


    # ========================================================
    # SANITY CHECKS
    # ========================================================

    print()
    print("=" * 72)
    print("FINAL TEST SANITY CHECK")
    print("=" * 72)


    print(
        "y shape:",
        y_all.shape
    )

    print(
        "pred shape:",
        pred_all.shape
    )

    print(
        "jet shape:",
        jet_all.shape
    )


    assert len(y_all) == test_loader.nevts

    assert pred_all.shape == (
        test_loader.nevts,
        2
    )

    assert jet_all.shape == (
        test_loader.nevts,
        4
    )


    assert np.allclose(
        np.sum(
            pred_all,
            axis=1
        ),
        1.0,
        atol=1e-4
    )


    unique_labels = np.unique(
        y_all
    )


    print(
        "Labels:",
        unique_labels
    )


    if not set(
        unique_labels.tolist()
    ).issubset({0, 1}):

        raise RuntimeError(
            f"Unexpected labels: {unique_labels}"
        )


    n_gluons = np.sum(
        y_all == 0
    )

    n_quarks = np.sum(
        y_all == 1
    )


    print(
        "Gluons:",
        f"{n_gluons:,}"
    )

    print(
        "Quarks:",
        f"{n_quarks:,}"
    )


    print()
    print(
        "Jet pT range:",
        float(
            np.min(
                jet_all[:, 0]
            )
        ),
        "->",
        float(
            np.max(
                jet_all[:, 0]
            )
        )
    )


    print(
        "Jet eta range:",
        float(
            np.min(
                jet_all[:, 1]
            )
        ),
        "->",
        float(
            np.max(
                jet_all[:, 1]
            )
        )
    )


    # --------------------------------------------------------
    # quick classification sanity check
    # --------------------------------------------------------

    y_pred_default = np.argmax(
        pred_all,
        axis=1
    )


    accuracy_default = np.mean(
        y_pred_default == y_all
    )


    print()
    print(
        "Accuracy @ default decision:",
        f"{accuracy_default:.5f}"
    )


    print(
        "Mean P(quark) for TRUE gluons:",
        float(
            np.mean(
                pred_all[
                    y_all == 0,
                    1
                ]
            )
        )
    )


    print(
        "Mean P(quark) for TRUE quarks:",
        float(
            np.mean(
                pred_all[
                    y_all == 1,
                    1
                ]
            )
        )
    )


    # Mean quark score should normally be larger for quarks.

    if (
        np.mean(
            pred_all[
                y_all == 1,
                1
            ]
        )
        <=
        np.mean(
            pred_all[
                y_all == 0,
                1
            ]
        )
    ):

        print()
        print(
            "WARNING:"
        )

        print(
            "P(quark) is not larger for true quarks."
        )

        print(
            "Check classifier output class ordering."
        )


    # ========================================================
    # SAVE
    # ========================================================

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )


    np.savez_compressed(

        OUTPUT,

        # ----------------------------------------------------
        # Arrays expected by comparison_and_analysis.ipynb
        # ----------------------------------------------------

        y=y_all.astype(
            np.int32
        ),

        pred=pred_all.astype(
            np.float32
        ),

        jet=jet_all.astype(
            np.float32
        ),


        # ----------------------------------------------------
        # Metadata
        # ----------------------------------------------------

        split=np.array(
            "test"
        ),

        source_files=np.array(
            [
                str(filename)
                for filename
                in test_loader.files
            ]
        ),

        checkpoint=np.array(
            str(CHECKPOINT)
        ),

        class_names=np.array(
            [
                "gluon",
                "quark"
            ]
        ),

        particle_feature_names=np.array(
            test_loader.particle_feature_names
        ),

        jet_feature_names=np.array(
            [
                "jet_pt",
                "jet_eta",
                "jet_mass",
                "NConstituents",
            ]
        ),

        max_num_particles=np.array(
            test_loader.num_part
        ),

        num_particle_features=np.array(
            test_loader.num_feat
        ),

        num_network_jet_features=np.array(
            test_loader.num_jet
        ),
    )


    # ========================================================
    # VERIFY SAVED FILE
    # ========================================================

    print()
    print("=" * 72)
    print("SAVED")
    print("=" * 72)

    print(
        OUTPUT
    )


    with np.load(
        OUTPUT,
        allow_pickle=False
    ) as check:

        print()
        print(
            "NPZ arrays:",
            check.files
        )

        print(
            "y:",
            check["y"].shape
        )

        print(
            "pred:",
            check["pred"].shape
        )

        print(
            "jet:",
            check["jet"].shape
        )

        print(
            "split:",
            check["split"]
        )

        print(
            "class_names:",
            check["class_names"]
        )

        print()
        print(
            "source_files:"
        )

        for filename in check[
            "source_files"
        ]:

            print(
                "  ",
                filename
            )


    print()
    print("=" * 72)
    print("DONE")
    print("=" * 72)


if __name__ == "__main__":
    main()
