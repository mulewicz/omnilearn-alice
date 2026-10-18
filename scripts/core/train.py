import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
import argparse
import logging
import pickle

from ..reliability.training_hooks import prepare_train_dataset
from ..alice.alice_npz_loader import AliceNPZDataLoader
from . import utils
from .hvd_compat import hvd
from .PET import PET

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_arguments():
    parser = argparse.ArgumentParser(description="Train the PET model on different datasets.")
    parser.add_argument("--dataset", type=str, default="jetclass", help="Dataset to use")
    parser.add_argument("--folder", type=str, default="/pscratch/sd/v/vmikuni/PET/", help="Folder containing input files")
    parser.add_argument("--mode", type=str, default="all", help="Loss type to train the model")
    parser.add_argument("--batch", type=int, default=250, help="Batch size")
    parser.add_argument("--epoch", type=int, default=200, help="Max epoch")
    parser.add_argument("--warm_epoch", type=int, default=3, help="Warm up epochs")
    parser.add_argument("--stop_epoch", type=int, default=30, help="Epochs before reducing lr")
    parser.add_argument("--lr", type=float, default=3e-5, help="learning rate")
    parser.add_argument("--wd", type=float, default=1e-5, help="weight decay")
    parser.add_argument("--b1", type=float, default=0.95, help="beta1 for Lion optimizer")
    parser.add_argument("--b2", type=float, default=0.99, help="beta2 for Lion optimizer")
    parser.add_argument("--lr_factor", type=float, default=10., help="factor for slower learning rate")
    parser.add_argument("--nid", type=int, default=0, help="Training ID for multiple trainings")
    parser.add_argument("--fine_tune", action='store_true', default=False, help='Fine tune a model')
    parser.add_argument("--local", action='store_true', default=False, help='Use local embedding')
    parser.add_argument("--num_layers", type=int, default=8, help="Number of transformer layers")
    parser.add_argument("--drop_probability", type=float, default=0.0, help="Drop probability")
    parser.add_argument("--simple", action='store_true', default=False, help='Use simplified head model')
    parser.add_argument("--talking_head", action='store_true', default=False, help='Use talking head attention')
    parser.add_argument("--layer_scale", action='store_true', default=False, help='Use layer scale in the residual connections')
    parser.add_argument(
        "--alice_balance_classes",
        action="store_true",
        default=False,
        help="Sample ALICE training jets at a 1:1 quark/gluon ratio",
    )
    parser.add_argument(
        "--alice_feature_mode",
        choices=("kinematics7", "closestmatch10", "forcedpid10", "detector16"),
        default="closestmatch10",
        help="ALICE particle representation",
    )
    parser.add_argument(
        "--alice_train_dir",
        type=str,
        default=None,
        help="Override the default ALICE Q/G train shard directory",
    )
    parser.add_argument(
        "--alice_validation_dir",
        type=str,
        default=None,
        help="Override the default ALICE Q/G validation shard directory",
    )
    parser.add_argument(
        "--alice_normalization_file",
        type=str,
        default=None,
        help="Train-only ALICE normalization archive",
    )
    return parser.parse_args()

def get_data_loader(flags):

    if flags.dataset == 'top':
        train = utils.TopDataLoader(os.path.join(flags.folder,'TOP', 'train_ttbar.h5'),flags.batch,hvd.rank(),hvd.size())
        val = utils.TopDataLoader(os.path.join(flags.folder,'TOP', 'val_ttbar.h5'),flags.batch,hvd.rank(),hvd.size())
    if flags.dataset == 'opt':
        train = utils.TopDataLoader(os.path.join(flags.folder,'Opt', 'train_ttbar.h5'),flags.batch,hvd.rank(),hvd.size())
        val = utils.TopDataLoader(os.path.join(flags.folder,'Opt', 'test_ttbar.h5'),flags.batch,hvd.rank(),hvd.size())
    if flags.dataset == 'toy':
        train = utils.ToyDataLoader(100000//hvd.size(),flags.batch,hvd.rank(),hvd.size())
        val = utils.ToyDataLoader(100000//hvd.size(),flags.batch,hvd.rank(),hvd.size())
    elif flags.dataset == 'tau':
        train = utils.TauDataLoader(os.path.join(flags.folder,'TAU', 'train_tau.h5'),flags.batch,hvd.rank(),hvd.size())
        val = utils.TauDataLoader(os.path.join(flags.folder,'TAU', 'val_tau.h5'),flags.batch,hvd.rank(),hvd.size())
    elif flags.dataset == 'qg':
        train = utils.QGDataLoader(os.path.join(flags.folder,'QG', 'train_qg.h5'),flags.batch,hvd.rank(),hvd.size())
        val = utils.QGDataLoader(os.path.join(flags.folder,'QG', 'val_qg.h5'),flags.batch,hvd.rank(),hvd.size())
    elif flags.dataset == 'cms':
        train = utils.CMSQGDataLoader(os.path.join(flags.folder,'CMSQG', 'train_qgcms_pid.h5'),flags.batch,hvd.rank(),hvd.size())
        val = utils.CMSQGDataLoader(os.path.join(flags.folder,'CMSQG', 'val_qgcms_pid.h5'),flags.batch,hvd.rank(),hvd.size())
    elif flags.dataset == 'h1':
        train = utils.H1DataLoader(os.path.join(flags.folder,'H1', 'train.h5'),flags.batch,hvd.rank(),hvd.size())
        val = utils.H1DataLoader(os.path.join(flags.folder,'H1', 'val.h5'),flags.batch,hvd.rank(),hvd.size())
    elif flags.dataset == 'jetclass':
        train = utils.JetClassDataLoader(os.path.join(flags.folder,'JetClass','train'),
                                         flags.batch,hvd.rank(),hvd.size())
        val = utils.JetClassDataLoader(os.path.join(flags.folder,'JetClass','val'),
                                        flags.batch,hvd.rank(),hvd.size())
    elif flags.dataset == "pythiaqg":

        data_dir = os.path.join(
            flags.folder,
            "datasets"
        )

        train = utils.PythiaQGDataLoader(
            data_dir,
            split="train",
            batch_size=flags.batch,
            rank=0,
            size=1,
        )

        val = utils.PythiaQGDataLoader(
            data_dir,
            split="val",
            batch_size=flags.batch,
            rank=hvd.rank(),
            size=hvd.size(),
        )


    elif flags.dataset == "aliceqg":

        split_root = os.path.join(
            flags.folder,
            "data",
            "qgml_finetune",
            "splits",
        )

        train_dir = flags.alice_train_dir or os.path.join(split_root, "train")
        val_dir = flags.alice_validation_dir or os.path.join(split_root, "validation")

        logger.info(
            f"ALICE Q/G train directory: "
            f"{train_dir}"
        )

        logger.info(
            f"ALICE Q/G validation directory: "
            f"{val_dir}"
        )

        train = AliceNPZDataLoader(
            train_dir,
            split="train",
            batch_size=flags.batch,
            rank=hvd.rank(),
            size=hvd.size(),
            max_num_particles=150,
            balance_classes=flags.alice_balance_classes,
            feature_mode=flags.alice_feature_mode,
            normalization_file=flags.alice_normalization_file,
        )

        val = AliceNPZDataLoader(
            val_dir,
            split="validation",
            batch_size=flags.batch,
            rank=hvd.rank(),
            size=hvd.size(),
            max_num_particles=150,
            feature_mode=flags.alice_feature_mode,
            normalization_file=flags.alice_normalization_file,
        )

    return train,val

def configure_optimizers(flags, train_loader, lr_factor=1.0):
    scale_lr = flags.lr * np.sqrt(hvd.size())
    lr_schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=flags.lr/lr_factor,
        warmup_target = scale_lr/lr_factor,
        warmup_steps= flags.warm_epoch*train_loader.nevts//flags.batch//hvd.size(),
        decay_steps=flags.epoch*train_loader.nevts//flags.batch//hvd.size(),
    )
    optimizer = keras.optimizers.Lion(
        learning_rate=lr_schedule,
        weight_decay=flags.wd*lr_factor,
        beta_1=flags.b1,
        beta_2=flags.b2)
    return hvd.DistributedOptimizer(optimizer)

def main():
    utils.setup_gpus()
    flags = parse_arguments()

    train_loader, val_loader = get_data_loader(flags)

    model = PET(
        num_feat=train_loader.num_feat,
        num_jet=train_loader.num_jet,
        num_classes=train_loader.num_classes,
        local=flags.local,
        num_layers=flags.num_layers,
        drop_probability=flags.drop_probability,
        simple=flags.simple,
        layer_scale=flags.layer_scale,
        talking_head=flags.talking_head,
        mode=flags.mode,
    )

    # ============================================================
    # DIRECT HDF5 OMNILEARN PRETRAINED TRANSFER
    #
    # Target representation intentionally remains:
    #
    #   particle features = 10
    #   jet features      = 4
    #   classes           = 2
    #
    # Pretrained JetClass source:
    #
    #   particle features = 13
    #   jet features      = 4
    #   classes           = 10
    #
    # The legacy checkpoint cannot be loaded correctly through
    # tf_keras 2.21 load_weights(). Therefore we read the tracked
    # layer tensors directly from the HDF5 checkpoint.
    # ============================================================

    if flags.fine_tune and hvd.rank() == 0:

        import h5py
        import re
        import numpy as np
        from collections import defaultdict

        logger.info("=" * 72)
        logger.info("DIRECT HDF5 OMNILEARN PRETRAINED TRANSFER")
        logger.info("=" * 72)

        # --------------------------------------------------------
        # Locate pretrained JetClass checkpoint
        # --------------------------------------------------------

        pretrained_name = (
            utils.get_model_name(
                flags,
                flags.fine_tune,
            )
            .replace(
                flags.dataset,
                "jetclass",
            )
            .replace(
                "fine_tune",
                "baseline",
            )
            .replace(
                flags.mode,
                "all",
            )
        )

        pretrained_path = os.path.join(
            flags.folder,
            "checkpoints",
            pretrained_name,
        )

        logger.info(
            f"Checkpoint: {pretrained_path}"
        )

        logger.info(
            f"TARGET MODEL: "
            f"num_feat={train_loader.num_feat}, "
            f"num_jet={train_loader.num_jet}, "
            f"num_classes={train_loader.num_classes}"
        )

        if not os.path.isfile(pretrained_path):
            raise FileNotFoundError(
                f"Missing pretrained checkpoint: "
                f"{pretrained_path}"
            )


        # --------------------------------------------------------
        # Reconstruct exact pretrained JetClass architecture.
        #
        # IMPORTANT:
        # We do NOT call source_model.load_weights().
        # --------------------------------------------------------

        source_model = PET(
            num_feat=13,
            num_jet=4,
            num_classes=10,
            local=flags.local,
            num_layers=flags.num_layers,
            drop_probability=flags.drop_probability,
            simple=flags.simple,
            layer_scale=flags.layer_scale,
            talking_head=flags.talking_head,
            mode="all",
        )

        logger.info(
            f"Source PET body tensors: "
            f"{len(source_model.body.weights)}"
        )


        # ========================================================
        # HDF5 HELPERS
        # ========================================================

        def camel_to_snake(name):

            first = re.sub(
                r"(.)([A-Z][a-z]+)",
                r"\1_\2",
                name,
            )

            return re.sub(
                r"([a-z0-9])([A-Z])",
                r"\1_\2",
                first,
            ).lower()


        def group_index(name, base):

            if name == base:
                return 0

            prefix = base + "_"

            if name.startswith(prefix):

                suffix = name[len(prefix):]

                if suffix.isdigit():
                    return int(suffix) + 1

            return 10**9


        def matching_groups(deps, class_name):

            base = camel_to_snake(
                class_name
            )

            found = []

            for key in deps.keys():

                if key == base:
                    found.append(key)
                    continue

                prefix = base + "_"

                if key.startswith(prefix):

                    suffix = key[
                        len(prefix):
                    ]

                    if suffix.isdigit():
                        found.append(key)

            return sorted(
                found,
                key=lambda x: group_index(
                    x,
                    base,
                ),
            )


        def read_vars(group):

            if "vars" not in group:
                return []

            vars_group = group["vars"]

            keys = list(
                vars_group.keys()
            )

            def sort_key(value):

                value = str(value)

                if value.isdigit():
                    return (0, int(value))

                return (1, value)

            keys = sorted(
                keys,
                key=sort_key,
            )

            return [
                np.asarray(
                    vars_group[key][()]
                )
                for key in keys
            ]


        def same_shapes(
            target_weights,
            source_weights,
        ):

            if len(target_weights) != len(
                source_weights
            ):
                return False

            return all(
                target.shape == source.shape
                for target, source in zip(
                    target_weights,
                    source_weights,
                )
            )


        def find_mha_subgroup(
            parent,
            candidates,
        ):

            for candidate in candidates:

                if candidate in parent:
                    return parent[candidate]

            return None


        # ========================================================
        # LOAD ONE COMPONENT FROM HDF5 INTO EXACT SOURCE MODEL
        # ========================================================

        def load_component_from_hdf5(
            h5,
            component_name,
            component_model,
        ):

            deps_path = (
                f"{component_name}/"
                f"_layer_checkpoint_dependencies"
            )

            if deps_path not in h5:

                raise RuntimeError(
                    f"HDF5 path not found: "
                    f"{deps_path}"
                )

            deps = h5[deps_path]

            occurrences = defaultdict(int)

            loaded_layers = 0
            loaded_tensors = 0

            logger.info("-" * 72)
            logger.info(
                f"LOADING SOURCE COMPONENT: "
                f"{component_name}"
            )
            logger.info("-" * 72)

            for layer_index, layer in enumerate(
                component_model.layers
            ):

                current = layer.get_weights()

                if len(current) == 0:
                    continue

                class_name = (
                    layer.__class__.__name__
                )

                groups = matching_groups(
                    deps,
                    class_name,
                )

                occurrence = occurrences[
                    class_name
                ]

                occurrences[
                    class_name
                ] += 1

                if occurrence >= len(groups):

                    raise RuntimeError(
                        f"No HDF5 group for "
                        f"{component_name} layer "
                        f"{layer_index}: "
                        f"{class_name} "
                        f"{layer.name}. "
                        f"Found groups: {groups}"
                    )

                group_name = groups[
                    occurrence
                ]

                group = deps[
                    group_name
                ]

                # ================================================
                # MultiHeadAttention
                # ================================================

                if class_name == "MultiHeadAttention":

                    mha_parts = [
                        (
                            "_query_dense",
                            [
                                "_query_dense",
                                "query",
                            ],
                        ),
                        (
                            "_key_dense",
                            [
                                "_key_dense",
                                "key",
                            ],
                        ),
                        (
                            "_value_dense",
                            [
                                "_value_dense",
                                "value",
                            ],
                        ),
                        (
                            "_output_dense",
                            [
                                "_output_dense",
                                "attention_output",
                                "output_dense",
                            ],
                        ),
                    ]

                    tensors_here = 0

                    for (
                        target_attribute,
                        h5_candidates,
                    ) in mha_parts:

                        target_sub = getattr(
                            layer,
                            target_attribute,
                            None,
                        )

                        if target_sub is None:
                            raise RuntimeError(
                                f"{layer.name} has no "
                                f"{target_attribute}"
                            )

                        source_sub = find_mha_subgroup(
                            group,
                            h5_candidates,
                        )

                        if source_sub is None:

                            raise RuntimeError(
                                f"Cannot find HDF5 MHA subgroup "
                                f"for {group_name}/"
                                f"{target_attribute}. "
                                f"Available: "
                                f"{list(group.keys())}"
                            )

                        source_weights = read_vars(
                            source_sub
                        )

                        target_weights = (
                            target_sub.get_weights()
                        )

                        if not same_shapes(
                            target_weights,
                            source_weights,
                        ):

                            raise RuntimeError(
                                f"MHA shape mismatch:\n"
                                f"  component = "
                                f"{component_name}\n"
                                f"  layer     = "
                                f"{layer.name}\n"
                                f"  part      = "
                                f"{target_attribute}\n"
                                f"  HDF5      = "
                                f"{group_name}\n"
                                f"  target    = "
                                f"{[w.shape for w in target_weights]}\n"
                                f"  source    = "
                                f"{[w.shape for w in source_weights]}"
                            )

                        target_sub.set_weights(
                            source_weights
                        )

                        verification = (
                            target_sub.get_weights()
                        )

                        for src, dst in zip(
                            source_weights,
                            verification,
                        ):

                            if not np.array_equal(
                                src,
                                dst,
                            ):
                                raise RuntimeError(
                                    f"Numerical MHA verification "
                                    f"failed: "
                                    f"{layer.name}/"
                                    f"{target_attribute}"
                                )

                        tensors_here += len(
                            source_weights
                        )

                    loaded_layers += 1
                    loaded_tensors += (
                        tensors_here
                    )

                    logger.info(
                        f"[SOURCE LOADED] "
                        f"{component_name} "
                        f"{layer_index:03d} "
                        f"{layer.name} "
                        f"<- {group_name} "
                        f"({tensors_here} tensors)"
                    )

                    continue


                # ================================================
                # Dense / GroupNormalization / LayerScale / etc.
                # ================================================

                source_weights = read_vars(
                    group
                )

                if not same_shapes(
                    current,
                    source_weights,
                ):

                    raise RuntimeError(
                        f"Source architecture does not match "
                        f"checkpoint:\n"
                        f"  component = "
                        f"{component_name}\n"
                        f"  layer     = "
                        f"{layer_index} "
                        f"{class_name} "
                        f"{layer.name}\n"
                        f"  HDF5      = "
                        f"{group_name}\n"
                        f"  model     = "
                        f"{[w.shape for w in current]}\n"
                        f"  checkpoint= "
                        f"{[w.shape for w in source_weights]}"
                    )

                layer.set_weights(
                    source_weights
                )

                verification = (
                    layer.get_weights()
                )

                for src, dst in zip(
                    source_weights,
                    verification,
                ):

                    if not np.array_equal(
                        src,
                        dst,
                    ):
                        raise RuntimeError(
                            f"Numerical verification failed: "
                            f"{component_name}/"
                            f"{layer.name}"
                        )

                loaded_layers += 1
                loaded_tensors += len(
                    source_weights
                )

                logger.info(
                    f"[SOURCE LOADED] "
                    f"{component_name} "
                    f"{layer_index:03d} "
                    f"{class_name} "
                    f"{layer.name} "
                    f"<- {group_name} "
                    f"({len(source_weights)} tensors)"
                )

            logger.info(
                f"{component_name}: "
                f"loaded layers={loaded_layers}, "
                f"tensors={loaded_tensors}"
            )

            return (
                loaded_layers,
                loaded_tensors,
            )


        # ========================================================
        # TRANSFER SOURCE COMPONENT -> CUSTOM TARGET COMPONENT
        # ========================================================

        def transfer_compatible(
            source_component,
            target_component,
            component_name,
            strict_non_dense=False,
        ):

            source_layers = (
                source_component.layers
            )

            target_layers = (
                target_component.layers
            )

            if len(source_layers) != len(
                target_layers
            ):

                raise RuntimeError(
                    f"{component_name}: "
                    f"source/target layer count differs: "
                    f"{len(source_layers)} vs "
                    f"{len(target_layers)}"
                )

            copied = defaultdict(int)
            skipped = defaultdict(int)

            skipped_details = []

            for layer_index, (
                source_layer,
                target_layer,
            ) in enumerate(
                zip(
                    source_layers,
                    target_layers,
                )
            ):

                source_weights = (
                    source_layer.get_weights()
                )

                target_weights = (
                    target_layer.get_weights()
                )

                if (
                    len(source_weights) == 0
                    and len(target_weights) == 0
                ):
                    continue

                source_class = (
                    source_layer
                    .__class__
                    .__name__
                )

                target_class = (
                    target_layer
                    .__class__
                    .__name__
                )

                if source_class != target_class:

                    raise RuntimeError(
                        f"{component_name} layer "
                        f"{layer_index} class mismatch: "
                        f"{source_class} vs "
                        f"{target_class}"
                    )

                if same_shapes(
                    target_weights,
                    source_weights,
                ):

                    target_layer.set_weights(
                        source_weights
                    )

                    verification = (
                        target_layer.get_weights()
                    )

                    for src, dst in zip(
                        source_weights,
                        verification,
                    ):

                        if not np.array_equal(
                            src,
                            dst,
                        ):
                            raise RuntimeError(
                                f"Transfer verification failed: "
                                f"{component_name}/"
                                f"{target_layer.name}"
                            )

                    copied[
                        target_class
                    ] += 1

                    logger.info(
                        f"[COPIED] "
                        f"{component_name} "
                        f"{layer_index:03d} "
                        f"{target_class} "
                        f"{target_layer.name}"
                    )

                else:

                    skipped[
                        target_class
                    ] += 1

                    detail = (
                        f"{component_name} "
                        f"{layer_index:03d} "
                        f"{target_class} "
                        f"{target_layer.name}: "
                        f"source="
                        f"{[w.shape for w in source_weights]} "
                        f"target="
                        f"{[w.shape for w in target_weights]}"
                    )

                    skipped_details.append(
                        detail
                    )

                    logger.warning(
                        "[SKIPPED SHAPE] "
                        + detail
                    )

                    if (
                        strict_non_dense
                        and target_class
                        != "Dense"
                    ):

                        raise RuntimeError(
                            "A non-Dense PET backbone layer "
                            "was incompatible:\n"
                            + detail
                        )

            return (
                copied,
                skipped,
                skipped_details,
            )


        # ========================================================
        # LOAD PRETRAINED SOURCE DIRECTLY FROM HDF5
        # ========================================================

        with h5py.File(
            pretrained_path,
            "r",
        ) as h5:

            logger.info(
                f"HDF5 top-level groups: "
                f"{list(h5.keys())}"
            )

            load_component_from_hdf5(
                h5,
                "body",
                source_model.body,
            )

            # ----------------------------------------------------
            # IMPORTANT:
            # Do NOT load the pretrained JetClass classifier head.
            #
            # The target classifier intentionally differs:
            #
            #   JetClass source:
            #       num_jet     = 4
            #       num_classes = 10
            #
            #   custom Q/G target:
            #       num_jet     = 4
            #       num_classes = 2
            #
            # We therefore transfer only the pretrained PET body.
            # The classifier head remains freshly initialized.
            # ----------------------------------------------------

            logger.info(
                "Skipping pretrained JetClass classifier_head "
                "(target uses a custom Q/G classifier head)."
            )



        # ========================================================
        # SOURCE -> TARGET BODY
        # ========================================================

        logger.info("=" * 72)
        logger.info(
            "TRANSFERRING PRETRAINED PET BODY "
            "TO CUSTOM TARGET MODEL"
        )
        logger.info("=" * 72)

        (
            body_copied,
            body_skipped,
            body_skipped_details,
        ) = transfer_compatible(
            source_model.body,
            model.body,
            "body",
            strict_non_dense=True,
        )


        # ========================================================
        # CRITICAL BACKBONE SANITY CHECKS
        # ========================================================

        expected_attention = sum(
            1
            for layer in model.body.layers
            if (
                layer.__class__.__name__
                == "MultiHeadAttention"
                and len(
                    layer.get_weights()
                ) > 0
            )
        )

        expected_groupnorm = sum(
            1
            for layer in model.body.layers
            if (
                layer.__class__.__name__
                == "GroupNormalization"
                and len(
                    layer.get_weights()
                ) > 0
            )
        )

        expected_layerscale = sum(
            1
            for layer in model.body.layers
            if (
                layer.__class__.__name__
                == "LayerScale"
                and len(
                    layer.get_weights()
                ) > 0
            )
        )

        copied_attention = body_copied[
            "MultiHeadAttention"
        ]

        copied_groupnorm = body_copied[
            "GroupNormalization"
        ]

        copied_layerscale = body_copied[
            "LayerScale"
        ]


        if copied_attention != expected_attention:

            raise RuntimeError(
                f"PET attention transfer incomplete: "
                f"{copied_attention}/"
                f"{expected_attention}"
            )


        if copied_groupnorm != expected_groupnorm:

            raise RuntimeError(
                f"PET GroupNormalization transfer incomplete: "
                f"{copied_groupnorm}/"
                f"{expected_groupnorm}"
            )


        if (
            flags.layer_scale
            and copied_layerscale
            != expected_layerscale
        ):

            raise RuntimeError(
                f"PET LayerScale transfer incomplete: "
                f"{copied_layerscale}/"
                f"{expected_layerscale}"
            )


        # ========================================================
        # CLASSIFIER HEAD
        # ========================================================

        logger.info("=" * 72)
        logger.info("CUSTOM CLASSIFIER HEAD")
        logger.info("=" * 72)

        logger.info(
            "Classifier head is intentionally freshly initialized."
        )

        logger.info(
            f"Target classifier input: "
            f"{train_loader.num_jet} jet features"
        )

        logger.info(
            f"Target classifier output: "
            f"{train_loader.num_classes} classes"
        )

        logger.info(
            "Only the compatible pretrained PET backbone is "
            "transferred from JetClass."
        )


        # ========================================================
        # FINAL SUMMARY
        # ========================================================

        logger.info("=" * 72)
        logger.info(
            "PRETRAINED TRANSFER SUMMARY"
        )
        logger.info("=" * 72)

        logger.info(
            f"PET Attention: "
            f"{copied_attention}/"
            f"{expected_attention}"
        )

        logger.info(
            f"PET GroupNormalization: "
            f"{copied_groupnorm}/"
            f"{expected_groupnorm}"
        )

        logger.info(
            f"PET LayerScale: "
            f"{copied_layerscale}/"
            f"{expected_layerscale}"
        )

        logger.info(
            f"PET Dense copied: "
            f"{body_copied['Dense']}"
        )

        logger.info(
            f"PET Dense skipped: "
            f"{body_skipped['Dense']}"
        )

        logger.info(
            "Classifier head: FRESH "
            "(custom jet features -> 2 Q/G classes)"
        )

        if body_skipped_details:

            logger.info(
                "Expected custom-input PET mismatches:"
            )

            for detail in body_skipped_details:
                logger.info(
                    "  " + detail
                )

        logger.info("")
        logger.info(
            "PRETRAINED PET BACKBONE TRANSFER SUCCESSFUL"
        )

        logger.info(
            "Target representation remains "
            f"{train_loader.num_feat} particle features / "
            f"{train_loader.num_jet} jet features / "
            "2 QG classes."
        )

        logger.info("=" * 72)


    optimizer_head = configure_optimizers(
        flags,
        train_loader,
    )

    optimizer_body = configure_optimizers(
        flags,
        train_loader,
        lr_factor=flags.lr_factor if flags.fine_tune else 1.0,
    )

    model.compile(
        optimizer_body,
        optimizer_head,
    )

    callbacks = [
        hvd.callbacks.BroadcastGlobalVariablesCallback(0),
        hvd.callbacks.MetricAverageCallback(),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=flags.stop_epoch,
            restore_best_weights=True,
        ),
    ]
    if hvd.rank() == 0:
        checkpoint_name = utils.get_model_name(
            flags,
            flags.fine_tune,
            add_string="_{}".format(flags.nid) if flags.nid > 0 else "",
        )

        checkpoint_root = os.path.join(flags.folder, "checkpoints")
        epoch_checkpoint_dir = os.path.join(
            checkpoint_root,
            checkpoint_name.replace(".weights.h5", "_epochs"),
        )
        resume_dir = os.path.join(
            checkpoint_root,
            checkpoint_name.replace(".weights.h5", "_resume"),
        )

        os.makedirs(checkpoint_root, exist_ok=True)
        os.makedirs(epoch_checkpoint_dir, exist_ok=True)
        os.makedirs(resume_dir, exist_ok=True)

        callbacks.append(
            keras.callbacks.BackupAndRestore(
                backup_dir=resume_dir,
                save_freq="epoch",
                delete_checkpoint=False,
            )
        )

        epoch_path = os.path.join(
            epoch_checkpoint_dir,
            checkpoint_name.replace(
                ".weights.h5",
                "_epoch_{epoch:03d}_val_loss_{val_loss:.4f}.weights.h5",
            ),
        )

        callbacks.append(
            keras.callbacks.ModelCheckpoint(
                filepath=epoch_path,
                monitor="val_loss",
                save_best_only=False,
                save_weights_only=True,
                save_freq="epoch",
                verbose=1,
            )
        )

        best_path = os.path.join(checkpoint_root, checkpoint_name)

        callbacks.append(
            keras.callbacks.ModelCheckpoint(
                filepath=best_path,
                monitor="val_loss",
                mode="min",
                save_best_only=True,
                save_weights_only=True,
                save_freq="epoch",
                verbose=1,
            )
        )

        logger.info(f"Resume directory: {resume_dir}")
        logger.info(f"Epoch checkpoints: {epoch_checkpoint_dir}")
        logger.info(f"Best checkpoint: {best_path}")
    train_dataset = prepare_train_dataset(
        train_loader.make_tfdata(),
        enabled=(flags.dataset != "aliceqg"),
    )

    val_dataset = val_loader.make_tfdata()
    hist =  model.fit(train_dataset,
                       epochs=flags.epoch,
    		      validation_data=val_dataset,
                      batch_size=flags.batch,
                      callbacks=callbacks,
                      steps_per_epoch=train_loader.steps_per_epoch,
                      validation_steps =val_loader.steps_per_epoch,
                      verbose=hvd.rank() == 0,
                      )
    if hvd.rank() ==0:
        if not os.path.exists(os.path.join(flags.folder,'histories')):
            os.makedirs(os.path.join(flags.folder,'histories'))
        with open(os.path.join(flags.folder,'histories',utils.get_model_name(flags,flags.fine_tune).replace(".weights.h5",".pkl")),"wb") as f:
            pickle.dump(hist.history, f)

if __name__ == "__main__":
    main()
