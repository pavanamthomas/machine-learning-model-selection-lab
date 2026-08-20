"""ECE is near 0 for true probabilities and larger for an overconfident map."""

from __future__ import annotations

import numpy as np

from mslab.experiments.calibration_vs_discrimination import run_calibration_vs_discrimination
from mslab.metrics.classification import expected_calibration_error
from mslab.rng import get_rng


def test_perfectly_calibrated_probabilities_have_small_ece() -> None:
    rng = get_rng(2026)
    p = rng.uniform(0.05, 0.95, size=6000)
    y = (rng.random(6000) < p).astype(int)
    ece = expected_calibration_error(y, p, n_bins=10)
    p_over = np.where(p >= 0.5, 0.99, 0.01)
    ece_over = expected_calibration_error(y, p_over, n_bins=10)
    assert ece < 0.04
    assert ece_over > ece
    assert ece_over > 0.15


def test_forest_ece_recorded_separately_from_auc() -> None:
    result = run_calibration_vs_discrimination(seed=2026)
    assert result.naive_score > 0.7
    assert result.correct_score == result.diagnostics["rf_ece"]
    assert result.diagnostics["ece_perfectly_calibrated_draws"] < result.diagnostics["ece_overconfident_map"]
