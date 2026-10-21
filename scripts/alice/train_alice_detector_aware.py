"""Train DetectorAwarePET from scratch on reconstructed ALICE Q/G shards."""

import argparse
import os
import pickle

import numpy as np
from tensorflow import keras

from ..core import utils
from ..core.hvd_compat import hvd
from .alice_npz_loader import AliceNPZDataLoader
from .detector_aware_pet import DetectorAwarePET


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True)
    parser.add_argument("--train-dir", required=True)
    parser.add_argument("--validation-dir", required=True)
    parser.add_argument("--normalization-file", required=True)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--warm-epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--physics-layers", type=int, default=2)
    parser.add_argument("--detector-layers", type=int, default=2)
    parser.add_argument("--fusion-layers", type=int, default=4)
    parser.add_argument("--local-layers", type=int, default=2)
    parser.add_argument("--nid", type=int, default=1)
    return parser.parse_args()


def main():
    flags = parse_arguments()
    utils.setup_gpus()

    train = AliceNPZDataLoader(
        flags.train_dir,
        split="train",
        batch_size=flags.batch,
        rank=hvd.rank(),
        size=hvd.size(),
        balance_classes=True,
        feature_mode="detector16",
        normalization_file=flags.normalization_file,
    )
    validation = AliceNPZDataLoader(
        flags.validation_dir,
        split="validation",
        batch_size=flags.batch,
        rank=hvd.rank(),
        size=hvd.size(),
        feature_mode="detector16",
        normalization_file=flags.normalization_file,
    )

    if train.num_feat != 16:
        raise RuntimeError(f"DetectorAwarePET expects detector16, got {train.num_feat} features")

    warmup_steps = max(1, flags.warm_epochs * train.steps_per_epoch)
    decay_steps = max(warmup_steps + 1, flags.epochs * train.steps_per_epoch)
    schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=flags.lr,
        warmup_target=flags.lr,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
    )
    optimizer = hvd.DistributedOptimizer(
        keras.optimizers.Lion(learning_rate=schedule, weight_decay=flags.weight_decay)
    )

    model = DetectorAwarePET(
        num_jet=train.num_jet,
        num_classes=train.num_classes,
        width=flags.width,
        num_heads=flags.heads,
        physics_layers=flags.physics_layers,
        detector_layers=flags.detector_layers,
        fusion_layers=flags.fusion_layers,
        local_layers=flags.local_layers,
        dropout=flags.dropout,
        name="detector_aware_pet",
    )
    model.compile(optimizer=optimizer)

    # Build variables before Horovod broadcasts and checkpointing.
    sample_inputs, _ = next(iter(train.make_tfdata().take(1)))
    model(sample_inputs, training=False)

    run_name = (
        f"DetectorAwarePET_aliceqg_detector16_w{flags.width}_"
        f"p{flags.physics_layers}_d{flags.detector_layers}_f{flags.fusion_layers}_{flags.nid}"
    )
    checkpoint_root = os.path.join(flags.folder, "checkpoints")
    history_root = os.path.join(flags.folder, "histories")
    epoch_root = os.path.join(checkpoint_root, f"{run_name}_epochs")
    resume_root = os.path.join(checkpoint_root, f"{run_name}_resume")
    os.makedirs(epoch_root, exist_ok=True)
    os.makedirs(history_root, exist_ok=True)

    callbacks = [
        hvd.callbacks.BroadcastGlobalVariablesCallback(0),
        hvd.callbacks.MetricAverageCallback(),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=flags.patience, restore_best_weights=True
        ),
    ]
    if hvd.rank() == 0:
        callbacks.extend(
            [
                keras.callbacks.BackupAndRestore(
                    backup_dir=resume_root, save_freq="epoch", delete_checkpoint=False
                ),
                keras.callbacks.ModelCheckpoint(
                    filepath=os.path.join(
                        epoch_root, "epoch_{epoch:03d}_val_loss_{val_loss:.4f}.weights.h5"
                    ),
                    save_weights_only=True,
                    save_best_only=False,
                    verbose=1,
                ),
                keras.callbacks.ModelCheckpoint(
                    filepath=os.path.join(checkpoint_root, f"{run_name}.weights.h5"),
                    monitor="val_loss",
                    mode="min",
                    save_weights_only=True,
                    save_best_only=True,
                    verbose=1,
                ),
            ]
        )

    history = model.fit(
        train.make_tfdata(),
        validation_data=validation.make_tfdata(),
        epochs=flags.epochs,
        steps_per_epoch=train.steps_per_epoch,
        validation_steps=validation.steps_per_epoch,
        callbacks=callbacks,
        verbose=hvd.rank() == 0,
    )
    if hvd.rank() == 0:
        with open(os.path.join(history_root, f"{run_name}.pkl"), "wb") as handle:
            pickle.dump(history.history, handle)


if __name__ == "__main__":
    main()
