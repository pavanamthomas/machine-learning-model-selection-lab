"""High ROC-AUC with poor probability calibration.

The error is located at the *metric choice*: ROC-AUC is a ranking
functional. It does not say that predicted probabilities match event
rates. An unregularised forest can rank well and still be overconfident.
ECE / Brier / a reliability curve are the matching probability checks.

Justified models: logistic (typically better calibrated on this DGP) and
random forest (flexible, often overconfident).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from mslab.dgp.noise_features import noise_features_dgp
from mslab.experiments._scores import positive_scores
from mslab.experiments.result import ExperimentResult
from mslab.metrics.classification import (
    cox_calibration,
    expected_calibration_error,
    ranking_and_probability_metrics,
)
from mslab.models.catalogue import estimators_for, make_estimator
from mslab.rng import DEFAULT_SEED, get_rng
from mslab.validation.designs import holdout_indices


def run_calibration_vs_discrimination(
    n: int = 800,
    seed: int = DEFAULT_SEED,
) -> ExperimentResult:
    if estimators_for("calibration_vs_discrimination") != ("logistic", "random_forest"):
        raise RuntimeError("this experiment is specified for logistic and random_forest")
    bundle = noise_features_dgp(
        n=n,
        n_informative=4,
        n_noise=6,
        signal_scale=1.3,
        seed=seed,
    )
    y = np.asarray(bundle.y, dtype=int)
    X = bundle.numeric_matrix()
    train_idx, test_idx = holdout_indices(bundle.n, test_size=0.35, stratify=y, seed=seed)

    logistic = make_estimator("logistic", seed=seed)
    forest = make_estimator("random_forest", seed=seed)
    logistic.fit(X[train_idx], y[train_idx])
    forest.fit(X[train_idx], y[train_idx])
    p_log = positive_scores(logistic, X[test_idx])
    p_rf = positive_scores(forest, X[test_idx])
    y_test = y[test_idx]

    auc_rf = float(roc_auc_score(y_test, p_rf))
    auc_log = float(roc_auc_score(y_test, p_log))
    ece_rf = expected_calibration_error(y_test, p_rf, n_bins=10)
    ece_log = expected_calibration_error(y_test, p_log, n_bins=10)
    rf_prob = ranking_and_probability_metrics(y_test, p_rf)
    cox_rf = cox_calibration(y_test, p_rf)

    rng = get_rng(seed + 17)
    p_true = rng.uniform(0.05, 0.95, size=4000)
    y_true = (rng.random(4000) < p_true).astype(int)
    ece_perfect = expected_calibration_error(y_true, p_true, n_bins=10)
    p_over = np.where(p_true >= 0.5, 0.99, 0.01)
    ece_over = expected_calibration_error(y_true, p_over, n_bins=10)

    return ExperimentResult(
        experiment="calibration_vs_discrimination",
        naive_score=auc_rf,
        correct_score=ece_rf,
        metric="roc_auc_vs_ece_random_forest",
        what_failed=(
            "ROC-AUC of the forest looks strong, so the probabilities were "
            "treated as usable. ECE and Brier ask a different question and "
            "are larger for an overconfident predictor. Perfectly calibrated "
            "Bernoulli probabilities have ECE near 0; a hard 0.01/0.99 map "
            "of the same probabilities does not."
        ),
        diagnostics={
            "rf_roc_auc": auc_rf,
            "logistic_roc_auc": auc_log,
            "rf_ece": ece_rf,
            "logistic_ece": ece_log,
            "rf_brier": rf_prob["brier"],
            "rf_log_loss": rf_prob["log_loss"],
            "rf_cox_slope": cox_rf["slope"],
            "rf_cox_intercept": cox_rf["intercept"],
            "ece_perfectly_calibrated_draws": ece_perfect,
            "ece_overconfident_map": ece_over,
        },
        seed=seed,
    )
