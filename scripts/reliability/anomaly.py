"""
Post-hoc OOD / anomaly detector for particle clouds.

This version intentionally does NOT modify PET architecture,
so existing .weights.h5 checkpoints remain compatible.

It builds jet-level summary statistics from the particle cloud
and measures how far an event lies from the clean validation
distribution.

The detector is class-conditional:
    typical quarks are compared with quarks,
    typical gluons are compared with gluons.

At inference we use the PET predicted class to select the
reference distribution.
"""

import pickle
from pathlib import Path

import numpy as np

from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler


EPS = 1e-8


def _to_numpy(x):
    if hasattr(x, "numpy"):
        return x.numpy()

    return np.asarray(x)


def _labels_to_int(y):
    y = _to_numpy(y)

    if y.ndim > 1 and y.shape[-1] > 1:
        return np.argmax(
            y,
            axis=-1,
        ).astype(int)

    return y.reshape(-1).astype(int)


def jet_summary_features(inputs):
    """
    Turn a particle cloud into fixed-dimensional
    jet summary statistics.

    For each constituent feature:
        mean
        std
        min
        max

    Plus:
        multiplicity
        input_jet variables, if available

    No truth information is used.
    """

    if not isinstance(inputs, dict):
        raise ValueError(
            "OOD detector currently expects "
            "dictionary PET inputs."
        )

    if "input_features" not in inputs:
        raise KeyError(
            "input_features not found."
        )

    features = _to_numpy(
        inputs["input_features"]
    ).astype(np.float64)

    if "input_mask" in inputs:

        mask = _to_numpy(
            inputs["input_mask"]
        )

        if mask.ndim == 3:
            mask = np.squeeze(
                mask,
                axis=-1,
            )

        mask = mask > 0

    else:
        mask = np.ones(
            features.shape[:2],
            dtype=bool,
        )

    mask_f = mask[
        ...,
        None
    ].astype(np.float64)

    counts = np.sum(
        mask_f,
        axis=1,
    )

    counts_safe = np.maximum(
        counts,
        1.0,
    )

    means = np.sum(
        features * mask_f,
        axis=1,
    ) / counts_safe

    centered = (
        features
        - means[:, None, :]
    )

    variances = np.sum(
        centered ** 2
        * mask_f,
        axis=1,
    ) / counts_safe

    stds = np.sqrt(
        variances + EPS
    )

    masked_min = np.where(
        mask[..., None],
        features,
        np.inf,
    )

    mins = np.min(
        masked_min,
        axis=1,
    )

    masked_max = np.where(
        mask[..., None],
        features,
        -np.inf,
    )

    maxs = np.max(
        masked_max,
        axis=1,
    )

    empty = (
        np.sum(mask, axis=1)
        == 0
    )

    if np.any(empty):

        mins[empty] = 0.0
        maxs[empty] = 0.0
        means[empty] = 0.0
        stds[empty] = 0.0

    multiplicity = np.sum(
        mask,
        axis=1,
        keepdims=True,
    ).astype(np.float64)

    pieces = [
        multiplicity,
        means,
        stds,
        mins,
        maxs,
    ]

    if "input_jet" in inputs:

        jet = _to_numpy(
            inputs["input_jet"]
        ).astype(np.float64)

        if jet.ndim == 1:
            jet = jet[:, None]

        pieces.append(
            jet
        )

    return np.concatenate(
        pieces,
        axis=1,
    )


class _ClassModel:

    def __init__(self):
        self.scaler = (
            StandardScaler()
        )

        self.covariance = (
            LedoitWolf()
        )

        self.reference_distances = None

    def fit(
        self,
        x,
    ):
        z = self.scaler.fit_transform(
            x
        )

        self.covariance.fit(
            z
        )

        distances = (
            self.covariance.mahalanobis(
                z
            )
        )

        self.reference_distances = (
            np.sort(distances)
        )

        return self

    def distance(
        self,
        x,
    ):
        z = self.scaler.transform(
            x
        )

        return (
            self.covariance.mahalanobis(
                z
            )
        )

    def percentile(
        self,
        x,
    ):
        """
        Return empirical OOD percentile.

        score ~ 0.50:
            ordinary / central event

        score > 0.95:
            unusual relative to clean validation

        score > 0.99:
            strong OOD candidate
        """

        distances = self.distance(
            x
        )

        reference = (
            self.reference_distances
        )

        positions = np.searchsorted(
            reference,
            distances,
            side="right",
        )

        return (
            positions
            / len(reference)
        ).astype(np.float64)


class ClassConditionalOODDetector:

    def __init__(self):
        self.models = {}

    def fit(
        self,
        summary_features,
        labels,
    ):
        x = np.asarray(
            summary_features,
            dtype=np.float64,
        )

        labels = np.asarray(
            labels,
            dtype=int,
        )

        classes = np.unique(
            labels
        )

        for class_id in classes:

            class_x = x[
                labels == class_id
            ]

            if len(class_x) < 20:
                raise ValueError(
                    f"Too few examples for "
                    f"class {class_id}: "
                    f"{len(class_x)}"
                )

            model = _ClassModel()

            model.fit(
                class_x
            )

            self.models[
                int(class_id)
            ] = model

        return self

    def fit_from_dataset(
        self,
        dataset,
        max_batches=500,
    ):
        all_x = []
        all_y = []

        for batch_idx, element in enumerate(
            dataset
        ):

            if (
                max_batches is not None
                and batch_idx >= max_batches
            ):
                break

            inputs = element[0]
            labels = element[1]

            summary = (
                jet_summary_features(
                    inputs
                )
            )

            labels = _labels_to_int(
                labels
            )

            all_x.append(
                summary
            )

            all_y.append(
                labels
            )

        x = np.concatenate(
            all_x,
            axis=0,
        )

        y = np.concatenate(
            all_y,
            axis=0,
        )

        return self.fit(
            x,
            y,
        )

    def score(
        self,
        inputs,
        predicted_classes,
    ):
        """
        Output:
            OOD percentile in [0,1].

        Higher = more unusual.

        This is NOT a probability of new physics.
        """

        x = jet_summary_features(
            inputs
        )

        predicted_classes = np.asarray(
            predicted_classes,
            dtype=int,
        )

        scores = np.zeros(
            len(predicted_classes),
            dtype=np.float64,
        )

        for class_id, model in (
            self.models.items()
        ):

            selection = (
                predicted_classes
                == class_id
            )

            if not np.any(selection):
                continue

            scores[selection] = (
                model.percentile(
                    x[selection]
                )
            )

        return scores

    def save(
        self,
        path,
    ):
        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with open(
            path,
            "wb",
        ) as f:
            pickle.dump(
                self,
                f,
            )

    @classmethod
    def load(
        cls,
        path,
    ):
        with open(
            path,
            "rb",
        ) as f:
            return pickle.load(f)
