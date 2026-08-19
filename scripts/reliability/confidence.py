import numpy as np


EPS = 1e-12


def _softmax(x):
    x = np.asarray(
        x,
        dtype=np.float64,
    )

    x = x - np.max(
        x,
        axis=-1,
        keepdims=True,
    )

    exp_x = np.exp(x)

    return (
        exp_x
        / np.sum(
            exp_x,
            axis=-1,
            keepdims=True,
        )
    )


def as_probabilities(output):
    """
    Accept:
        sigmoid output [N]
        sigmoid output [N,1]
        softmax probabilities [N,C]
        logits [N,C]

    Return:
        probabilities [N,C]
    """

    x = np.asarray(output)

    if x.ndim == 1:

        p = np.clip(
            x.astype(np.float64),
            EPS,
            1.0 - EPS,
        )

        return np.stack(
            [1.0 - p, p],
            axis=1,
        )

    if x.shape[-1] == 1:

        p = np.clip(
            x[:, 0].astype(np.float64),
            EPS,
            1.0 - EPS,
        )

        return np.stack(
            [1.0 - p, p],
            axis=1,
        )

    # --------------------------------------------------------
    # Detect whether output already looks like probabilities.
    # --------------------------------------------------------

    x64 = x.astype(np.float64)

    sums = np.sum(
        x64,
        axis=1,
    )

    probability_like = (
        np.all(x64 >= -1e-6)
        and np.all(x64 <= 1.0 + 1e-6)
        and np.allclose(
            sums,
            1.0,
            atol=1e-4,
        )
    )

    if probability_like:

        probs = np.clip(
            x64,
            EPS,
            1.0,
        )

        return (
            probs
            / probs.sum(
                axis=1,
                keepdims=True,
            )
        )

    return _softmax(x64)


def classification_confidence(probs):
    """
    C(x) = max_k P(class_k | x)
    """

    probs = as_probabilities(probs)

    return np.max(
        probs,
        axis=1,
    )


def predictive_entropy(
    probs,
    normalized=True,
):
    """
    H(x) = -sum p log p

    normalized=True:
        entropy is mapped approximately to [0,1].
    """

    probs = as_probabilities(probs)

    entropy = -np.sum(
        probs
        * np.log(
            np.clip(
                probs,
                EPS,
                1.0,
            )
        ),
        axis=1,
    )

    if normalized:

        entropy /= np.log(
            probs.shape[1]
        )

    return entropy


def margin_confidence(probs):
    """
    Difference between largest and second-largest
    class probabilities.
    """

    probs = as_probabilities(probs)

    ordered = np.sort(
        probs,
        axis=1,
    )

    return (
        ordered[:, -1]
        - ordered[:, -2]
    )


def _labels_to_int(labels):
    y = np.asarray(labels)

    if y.ndim > 1 and y.shape[-1] > 1:
        return np.argmax(
            y,
            axis=-1,
        ).astype(int)

    return y.reshape(-1).astype(int)


def expected_calibration_error(
    y_true,
    probs,
    n_bins=15,
):
    """
    Expected Calibration Error (ECE).
    """

    y_true = _labels_to_int(
        y_true
    )

    probs = as_probabilities(
        probs
    )

    predictions = np.argmax(
        probs,
        axis=1,
    )

    confidence = np.max(
        probs,
        axis=1,
    )

    correct = (
        predictions == y_true
    ).astype(np.float64)

    bins = np.linspace(
        0.0,
        1.0,
        n_bins + 1,
    )

    ece = 0.0

    for low, high in zip(
        bins[:-1],
        bins[1:],
    ):

        if high == 1.0:
            in_bin = (
                (confidence >= low)
                & (confidence <= high)
            )
        else:
            in_bin = (
                (confidence >= low)
                & (confidence < high)
            )

        count = np.sum(in_bin)

        if count == 0:
            continue

        bin_accuracy = np.mean(
            correct[in_bin]
        )

        bin_confidence = np.mean(
            confidence[in_bin]
        )

        ece += (
            count / len(y_true)
        ) * abs(
            bin_accuracy
            - bin_confidence
        )

    return float(ece)


def negative_log_likelihood(
    y_true,
    probs,
):
    y_true = _labels_to_int(
        y_true
    )

    probs = as_probabilities(
        probs
    )

    selected = probs[
        np.arange(len(y_true)),
        y_true,
    ]

    return float(
        -np.mean(
            np.log(
                np.clip(
                    selected,
                    EPS,
                    1.0,
                )
            )
        )
    )


def brier_score(
    y_true,
    probs,
):
    y_true = _labels_to_int(
        y_true
    )

    probs = as_probabilities(
        probs
    )

    one_hot = np.eye(
        probs.shape[1]
    )[y_true]

    return float(
        np.mean(
            np.sum(
                (probs - one_hot) ** 2,
                axis=1,
            )
        )
    )


def confidence_report(
    y_true,
    probs,
):
    """
    Basic calibration / confidence report.
    """

    probs = as_probabilities(
        probs
    )

    y_true = _labels_to_int(
        y_true
    )

    pred = np.argmax(
        probs,
        axis=1,
    )

    return {
        "accuracy": float(
            np.mean(
                pred == y_true
            )
        ),

        "mean_confidence": float(
            np.mean(
                classification_confidence(
                    probs
                )
            )
        ),

        "mean_entropy": float(
            np.mean(
                predictive_entropy(
                    probs
                )
            )
        ),

        "ece": expected_calibration_error(
            y_true,
            probs,
        ),

        "nll": negative_log_likelihood(
            y_true,
            probs,
        ),

        "brier": brier_score(
            y_true,
            probs,
        ),
    }
