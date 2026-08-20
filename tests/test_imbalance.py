"""Majority classifier on a rare class: accuracy high, recall zero."""

from __future__ import annotations

from mslab.dgp.imbalanced import imbalanced_dgp
from mslab.experiments.class_imbalance import run_class_imbalance
from mslab.metrics.classification import majority_classifier_metrics


def test_majority_accuracy_high_recall_zero_on_imbalanced_dgp() -> None:
    bundle = imbalanced_dgp(n=2500, prevalence=0.05, seed=2026)
    metrics = majority_classifier_metrics(bundle.y)
    assert metrics["accuracy"] >= 0.90
    assert metrics["recall"] == 0.0
    assert abs(metrics["accuracy"] - (1.0 - bundle.y.mean())) < 1e-12


def test_imbalance_experiment_reports_that_contrast() -> None:
    result = run_class_imbalance(seed=2026)
    assert result.naive_score >= 0.90
    assert result.correct_score == 0.0
    assert result.diagnostics["majority_recall"] == 0.0
