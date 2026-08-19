import numpy as np
from .model_inputs import prepare_pet_inputs
from .confidence import (
    as_probabilities,
    classification_confidence,
    predictive_entropy,
    margin_confidence,
)

from .calibration import (
    _extract_classifier_output,
)


def reliable_predict(
    model,
    inputs,
    temperature_scaler=None,
    ood_detector=None,
):
    """
    Unified inference output:

        class probabilities
        predicted class
        confidence
        entropy
        margin
        anomaly / OOD score
    """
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

    raw_probs = as_probabilities(
        output
    )

    if temperature_scaler is not None:

        calibrated_probs = (
            temperature_scaler.transform(
                raw_probs
            )
        )

    else:
        calibrated_probs = (
            raw_probs
        )

    predicted_class = np.argmax(
        calibrated_probs,
        axis=1,
    )

    confidence = (
        classification_confidence(
            calibrated_probs
        )
    )

    entropy = (
        predictive_entropy(
            calibrated_probs
        )
    )

    margin = (
        margin_confidence(
            calibrated_probs
        )
    )

    if ood_detector is not None:

        anomaly_score = (
            ood_detector.score(
                inputs,
                predicted_class,
            )
        )

    else:

        anomaly_score = np.full(
            len(predicted_class),
            np.nan,
        )

    return {
        "raw_probabilities":
            raw_probs,

        "probabilities":
            calibrated_probs,

        "predicted_class":
            predicted_class,

        "confidence":
            confidence,

        "entropy":
            entropy,

        "margin":
            margin,

        "anomaly_score":
            anomaly_score,
    }
