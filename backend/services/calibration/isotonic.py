import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss


def fit_and_check(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    split_index: int | None = None,
):
    """Fit on earlier observations and evaluate on later ones."""

    if len(scores) != len(labels):
        raise ValueError("Scores and labels must have equal lengths.")

    half = len(scores) // 2 if split_index is None else split_index

    if not 0 < half < len(scores):
        raise ValueError("Invalid calibration split index.")

    model = IsotonicRegression(
        out_of_bounds="clip",
        y_min=0,
        y_max=1,
    )

    model.fit(scores[:half], labels[:half])

    later, truth = scores[half:], labels[half:]
    calibrated = model.predict(later)

    bins = []

    for low, high in [
        (0, 0.001),
        (0.001, 0.01),
        (0.01, 0.1),
        (0.1, 0.5),
        (0.5, 1.01),
    ]:
        chosen = (calibrated >= low) & (calibrated < high)

        if chosen.any():
            bins.append(
                (
                    low,
                    min(high, 1),
                    int(chosen.sum()),
                    float(calibrated[chosen].mean()),
                    float(truth[chosen].mean()),
                )
            )

    brier = (
        float(brier_score_loss(truth, later)),
        float(brier_score_loss(truth, calibrated)),
    )

    return model, brier, bins
