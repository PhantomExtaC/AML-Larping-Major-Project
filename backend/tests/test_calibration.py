import numpy as np

from backend.services.calibration.isotonic import fit_and_check


def test_calibration_improves_overconfident_scores():
    rng = np.random.default_rng(0)
    scores = rng.random(4000)
    labels = (rng.random(4000) < scores * 0.2).astype(int)

    _, (raw, calibrated), bins = fit_and_check(scores, labels)

    assert calibrated < raw
    assert sum(b[2] for b in bins) == 2000


def test_calibration_respects_custom_split():
    rng = np.random.default_rng(42)
    scores = rng.random(100)
    labels = (rng.random(100) < scores * 0.2).astype(int)

    _, _, bins = fit_and_check(
        scores,
        labels,
        split_index=40,
    )

    assert sum(b[2] for b in bins) == 60
