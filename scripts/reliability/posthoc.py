import json
from pathlib import Path

from .calibration import (
    TemperatureScaler,
    collect_model_predictions,
)

from .confidence import (
    confidence_report,
)

from .anomaly import (
    ClassConditionalOODDetector,
)


def fit_posthoc_tools(
    model,
    validation_dataset,
    output_dir,
    max_prediction_batches=None,
    max_ood_batches=500,
):
    """
    Fit everything that should be learned AFTER PET training:

        1. temperature calibration
        2. class-conditional OOD detector
        3. save raw/calibrated confidence metrics

    PET weights are NOT modified.
    """

    output_dir = Path(
        output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # Collect validation predictions
    # ========================================================

    raw_probs, labels = (
        collect_model_predictions(
            model,
            validation_dataset,
            max_batches=(
                max_prediction_batches
            ),
        )
    )

    raw_report = (
        confidence_report(
            labels,
            raw_probs,
        )
    )

    # ========================================================
    # Temperature scaling
    # ========================================================

    temperature = (
        TemperatureScaler()
    )

    temperature.fit(
        raw_probs,
        labels,
    )

    calibrated_probs = (
        temperature.transform(
            raw_probs
        )
    )

    calibrated_report = (
        confidence_report(
            labels,
            calibrated_probs,
        )
    )

    temperature.save(
        output_dir
        / "temperature.json"
    )

    # ========================================================
    # OOD model
    # ========================================================

    ood = (
        ClassConditionalOODDetector()
    )

    ood.fit_from_dataset(
        validation_dataset,
        max_batches=max_ood_batches,
    )

    ood.save(
        output_dir
        / "ood_detector.pkl"
    )

    # ========================================================
    # Report
    # ========================================================

    report = {
        "temperature":
            temperature.temperature,

        "raw":
            raw_report,

        "calibrated":
            calibrated_report,
    }

    with open(
        output_dir
        / "reliability_report.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            report,
            f,
            indent=2,
        )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "POST-HOC RELIABILITY FIT"
    )

    print(
        "=" * 70
    )

    print(
        f"Temperature : "
        f"{temperature.temperature:.5f}"
    )

    print(
        f"ECE raw     : "
        f"{raw_report['ece']:.6f}"
    )

    print(
        f"ECE calib   : "
        f"{calibrated_report['ece']:.6f}"
    )

    print(
        f"NLL raw     : "
        f"{raw_report['nll']:.6f}"
    )

    print(
        f"NLL calib   : "
        f"{calibrated_report['nll']:.6f}"
    )

    print(
        f"Saved to    : "
        f"{output_dir}"
    )

    print(
        "=" * 70
        + "\n"
    )

    return (
        temperature,
        ood,
        report,
    )
