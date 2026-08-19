from dataclasses import dataclass
from typing import Tuple

import tensorflow as tf


@dataclass(frozen=True)
class RobustnessConfig:
    """
    Training-time robustness perturbations.

    NOTE:
    PET already has its own built-in Feature Drop.
    We therefore do NOT duplicate generic feature dropout here.

    These augmentations simulate detector / reconstruction effects.
    """

    # Probability of removing an entire constituent.
    constituent_drop_prob: float = 0.03

    # Smearing of input_points.
    point_smear_std: float = 0.0

    # Smearing only selected input_features.
    feature_smear_std: float = 0.0
    smear_feature_indices: Tuple[int, ...] = ()

    # Randomly hide selected detector features,
    # e.g. PID / TOF once their indices are known.
    missing_feature_prob: float = 0.0
    missing_feature_indices: Tuple[int, ...] = ()


def _normalise_mask(mask):
    """
    Convert mask to shape [B, N].
    """

    mask = tf.convert_to_tensor(mask)

    if mask.shape.rank == 3:
        mask = tf.squeeze(mask, axis=-1)

    return mask


def _selector(indices, depth, dtype):
    """
    Create vector such as:
        indices=(1, 4)
        -> [0,1,0,0,1,...]
    """

    if not indices:
        return tf.zeros([depth], dtype=dtype)

    indices = tf.constant(indices, dtype=tf.int32)

    selector = tf.reduce_sum(
        tf.one_hot(
            indices,
            depth=depth,
            dtype=dtype,
        ),
        axis=0,
    )

    return tf.clip_by_value(selector, 0.0, 1.0)


def _constituent_dropout(inputs, probability):
    """
    Remove complete constituents rather than individual features.

    input_features : [B, N, F]
    input_points   : [B, N, P]
    input_mask     : [B, N]

    This approximately simulates missing tracks / particles.
    """

    if probability <= 0:
        return inputs

    if "input_mask" not in inputs:
        return inputs

    mask_original = inputs["input_mask"]

    mask = _normalise_mask(mask_original)

    active = mask > 0

    random_values = tf.random.uniform(
        tf.shape(mask),
        dtype=tf.float32,
    )

    keep = tf.logical_and(
        active,
        random_values >= probability,
    )

    # --------------------------------------------------------
    # Guarantee that a jet with constituents never becomes
    # completely empty.
    # --------------------------------------------------------

    has_original = tf.reduce_any(
        active,
        axis=1,
    )

    has_after = tf.reduce_any(
        keep,
        axis=1,
    )

    first_valid = tf.argmax(
        tf.cast(active, tf.int32),
        axis=1,
        output_type=tf.int32,
    )

    restore = tf.one_hot(
        first_valid,
        depth=tf.shape(mask)[1],
        dtype=tf.float32,
    ) > 0

    need_restore = tf.logical_and(
        has_original,
        tf.logical_not(has_after),
    )

    keep = tf.where(
        need_restore[:, None],
        tf.logical_or(keep, restore),
        keep,
    )

    keep_float = tf.cast(
        keep,
        tf.float32,
    )

    result = dict(inputs)

    # Update mask.
    new_mask = tf.cast(
        keep_float,
        mask_original.dtype,
    )

    if mask_original.shape.rank == 3:
        new_mask = new_mask[..., None]

    result["input_mask"] = new_mask

    # Zero full particle feature vector.
    if "input_features" in result:

        features = result["input_features"]

        result["input_features"] = (
            features
            * tf.cast(
                keep_float[..., None],
                features.dtype,
            )
        )

    # Zero coordinates / points as well.
    if "input_points" in result:

        points = result["input_points"]

        result["input_points"] = (
            points
            * tf.cast(
                keep_float[..., None],
                points.dtype,
            )
        )

    return result


def _smear_points(inputs, std):
    """
    Small Gaussian perturbation of particle coordinates.
    """

    if std <= 0:
        return inputs

    if "input_points" not in inputs:
        return inputs

    result = dict(inputs)

    points = result["input_points"]

    noise = tf.random.normal(
        tf.shape(points),
        stddev=std,
        dtype=points.dtype,
    )

    if "input_mask" in result:

        mask = _normalise_mask(
            result["input_mask"]
        )

        noise *= tf.cast(
            mask[..., None],
            points.dtype,
        )

    result["input_points"] = points + noise

    return result


def _smear_selected_features(
    inputs,
    std,
    indices,
):
    """
    Gaussian smearing only for explicitly selected features.

    This avoids accidentally smearing categorical / PID flags.
    """

    if std <= 0 or not indices:
        return inputs

    if "input_features" not in inputs:
        return inputs

    result = dict(inputs)

    features = result["input_features"]

    depth = tf.shape(features)[-1]

    selector = _selector(
        indices,
        depth,
        features.dtype,
    )

    selector = selector[None, None, :]

    noise = tf.random.normal(
        tf.shape(features),
        stddev=std,
        dtype=features.dtype,
    )

    noise *= selector

    if "input_mask" in result:

        mask = _normalise_mask(
            result["input_mask"]
        )

        noise *= tf.cast(
            mask[..., None],
            features.dtype,
        )

    result["input_features"] = (
        features + noise
    )

    return result


def _mask_selected_features(
    inputs,
    probability,
    indices,
):
    """
    Randomly replace selected detector features with zero.

    Intended later for things such as:
        missing TOF
        missing PID
        missing detector response

    Do NOT use until the correct feature indices are known.
    """

    if probability <= 0 or not indices:
        return inputs

    if "input_features" not in inputs:
        return inputs

    result = dict(inputs)

    features = result["input_features"]

    depth = tf.shape(features)[-1]

    selector = _selector(
        indices,
        depth,
        features.dtype,
    )

    selector = selector[None, None, :]

    random_values = tf.random.uniform(
        tf.shape(features),
        dtype=features.dtype,
    )

    remove = (
        tf.cast(
            random_values < probability,
            features.dtype,
        )
        * selector
    )

    if "input_mask" in result:

        mask = _normalise_mask(
            result["input_mask"]
        )

        remove *= tf.cast(
            mask[..., None],
            features.dtype,
        )

    result["input_features"] = (
        features * (1.0 - remove)
    )

    return result


def augment_inputs(
    inputs,
    config: RobustnessConfig,
):
    """
    Apply all robustness perturbations.

    Works on the input dictionary produced by the
    current PythiaQGDataLoader.
    """

    if not isinstance(inputs, dict):
        return inputs

    result = dict(inputs)

    result = _constituent_dropout(
        result,
        config.constituent_drop_prob,
    )

    result = _smear_points(
        result,
        config.point_smear_std,
    )

    result = _smear_selected_features(
        result,
        config.feature_smear_std,
        config.smear_feature_indices,
    )

    result = _mask_selected_features(
        result,
        config.missing_feature_prob,
        config.missing_feature_indices,
    )

    return result


def _augment_dataset_element(
    *element,
    config,
):
    """
    Preserve whatever structure the tf.data dataset uses:
        (x, y)
    or
        (x, y, sample_weight)
    """

    if len(element) == 2:

        x, y = element

        return (
            augment_inputs(x, config),
            y,
        )

    if len(element) == 3:

        x, y, w = element

        return (
            augment_inputs(x, config),
            y,
            w,
        )

    raise ValueError(
        "Unsupported tf.data element structure."
    )


def wrap_training_dataset(
    dataset,
    config=None,
):
    """
    Add robustness perturbations ONLY to the training dataset.
    """

    if config is None:
        config = RobustnessConfig()

    return dataset.map(
        lambda *element: _augment_dataset_element(
            *element,
            config=config,
        ),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
