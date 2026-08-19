from .augmentations import (
    RobustnessConfig,
    wrap_training_dataset,
)


def prepare_train_dataset(
    dataset,
    enabled=True,
):
    """
    Single function called from train.py.

    Current conservative configuration for Pythia Q/G:
        - 3% constituent dropout
        - no PID/TOF masking yet
        - no feature-index-dependent smearing yet

    PET's own Feature Drop stays untouched.
    """

    if not enabled:
        return dataset

    config = RobustnessConfig(
        constituent_drop_prob=0.03,

        point_smear_std=0.0,

        feature_smear_std=0.0,
        smear_feature_indices=(),

        missing_feature_prob=0.0,
        missing_feature_indices=(),
    )

    return wrap_training_dataset(
        dataset,
        config,
    )
