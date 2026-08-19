import json
from pathlib import Path
from .model_inputs import prepare_pet_inputs
import numpy as np
from scipy.optimize import minimize_scalar

from .confidence import (
    as_probabilities,
    negative_log_likelihood,
)


EPS = 1e-12


def _labels_to_int(y):
    y = np.asarray(y)

    if y.ndim > 1 and y.shape[-1] > 1:
        return np.argmax(
            y,
            axis=-1,
        ).astype(int)

    return y.reshape(-1).astype(int)


def _extract_classifier_output(output):
    """
    PET classifier mode normally returns one tensor.

    This helper also handles list/tuple/dict outputs.
    """

    if isinstance(output, dict):

        preferred_keys = [
            "classifier",
            "classification",
            "class_output",
            "output",
        ]

        for key in preferred_keys:
            if key in output:
                return output[key]

        return next(
            iter(output.values())
        )

    if isinstance(
        output,
        (list, tuple),
    ):
        return output[0]

    return output


def collect_model_predictions(
    model,
    dataset,
    max_batches=None,
):
    """
    Collect validation/test probabilities and labels.
    """

    all_probs = []
    all_labels = []

    for batch_idx, element in enumerate(
        dataset
    ):

        if max_batches is not None:
            if batch_idx >= max_batches:
                break

        if not isinstance(
            element,
            (tuple, list),
        ):
            raise ValueError(
                "Dataset must return (inputs, labels)."
            )

        inputs = element[0]
        labels = element[1]
        inputs = prepare_pet_inputs(inputs)

        output = model(
            inputs,
            training=False,
        )

        output = _extract_classifier_output(
            output
        )

        if hasattr(output, "numpy"):
            output = output.numpy()

        if hasattr(labels, "numpy"):
            labels = labels.numpy()

        probs = as_probabilities(
            output
        )

        labels = _labels_to_int(
            labels
        )

        all_probs.append(
            probs
        )

        all_labels.append(
            labels
        )

    return (
        np.concatenate(
            all_probs,
            axis=0,
        ),
        np.concatenate(
            all_labels,
            axis=0,
        ),
    )


class TemperatureScaler:
    """
    Post-hoc temperature scaling.

    IMPORTANT:
    This works even if PET currently exposes softmax
    probabilities instead of raw logits.

    Because:

        log(softmax(z))

    differs from z only by an additive constant,
    and softmax is invariant to that constant.

    Therefore:

        softmax(log(p) / T)

    is equivalent to temperature scaling of the logits.
    """

    def __init__(
        self,
        temperature=1.0,
    ):
        self.temperature = float(
            temperature
        )

    def transform(
        self,
        probabilities,
    ):
        p = as_probabilities(
            probabilities
        )

        log_p = np.log(
            np.clip(
                p,
                EPS,
                1.0,
            )
        )

        scaled = (
            log_p
            / self.temperature
        )

        scaled -= np.max(
            scaled,
            axis=1,
            keepdims=True,
        )

        exp_scaled = np.exp(
            scaled
        )

        return (
            exp_scaled
            / exp_scaled.sum(
                axis=1,
                keepdims=True,
            )
        )

    def fit(
        self,
        probabilities,
        y_true,
    ):
        probabilities = as_probabilities(
            probabilities
        )

        y_true = _labels_to_int(
            y_true
        )

        def objective(log_temperature):

            temperature = np.exp(
                log_temperature
            )

            old_temperature = (
                self.temperature
            )

            self.temperature = (
                temperature
            )

            calibrated = self.transform(
                probabilities
            )

            self.temperature = (
                old_temperature
            )

            return negative_log_likelihood(
                y_true,
                calibrated,
            )

        result = minimize_scalar(
            objective,
            bounds=(
                np.log(0.05),
                np.log(20.0),
            ),
            method="bounded",
        )

        self.temperature = float(
            np.exp(result.x)
        )

        return self

    def fit_from_model(
        self,
        model,
        validation_dataset,
        max_batches=None,
    ):
        probs, labels = (
            collect_model_predictions(
                model,
                validation_dataset,
                max_batches=max_batches,
            )
        )

        return self.fit(
            probs,
            labels,
        )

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
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                {
                    "temperature":
                    self.temperature
                },
                f,
                indent=2,
            )

    @classmethod
    def load(
        cls,
        path,
    ):
        with open(
            path,
            "r",
            encoding="utf-8",
        ) as f:
            data = json.load(f)

        return cls(
            temperature=data[
                "temperature"
            ]
        )
