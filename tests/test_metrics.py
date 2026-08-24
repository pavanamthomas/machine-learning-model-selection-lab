"""Closed-form checks that ranking metrics are not probability metrics."""

from __future__ import annotations

import numpy as np

from mslab.metrics.classification import ranking_and_probability_metrics


def test_perfect_order_has_auc_one_and_known_brier() -> None:
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    metrics = ranking_and_probability_metrics(y, scores)
    assert metrics["roc_auc"] == 1.0
    expected_brier = float(np.mean((scores - y) ** 2))
    assert abs(metrics["brier"] - expected_brier) < 1e-12
    assert abs(metrics["brier"] - 0.025) < 1e-12


def test_same_ranking_can_have_worse_brier_and_log_loss() -> None:
    y = np.array([0, 0, 1, 1])
    ranked_but_miscalibrated = np.array([0.48, 0.49, 0.51, 0.52])
    ranked_and_separated = np.array([0.05, 0.10, 0.90, 0.95])
    weak = ranking_and_probability_metrics(y, ranked_but_miscalibrated)
    strong = ranking_and_probability_metrics(y, ranked_and_separated)
    assert weak["roc_auc"] == 1.0
    assert strong["roc_auc"] == 1.0
    assert weak["pr_auc"] == 1.0
    assert strong["pr_auc"] == 1.0
    assert weak["brier"] > strong["brier"]
    assert weak["log_loss"] > strong["log_loss"]


def test_constant_score_has_auc_half() -> None:
    y = np.array([0, 0, 0, 1])
    scores = np.full(4, 0.25)
    metrics = ranking_and_probability_metrics(y, scores)
    assert abs(metrics["roc_auc"] - 0.5) < 1e-12
    expected_brier = float(np.mean((scores - y) ** 2))
    assert abs(metrics["brier"] - expected_brier) < 1e-12
