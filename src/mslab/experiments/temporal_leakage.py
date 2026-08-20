"""Shuffled holdout plus a post-outcome sentinel versus forward splits without it.

Two error locations:
1. Column ``post_outcome_score`` is a noisy copy of y, available only after
   the outcome. Using it as a feature is target leakage.
2. ``holdout_indices`` shuffles time. That estimates interpolation risk,
   not forward risk.

The matching design drops future-sentinel columns and uses TimeSeriesSplit.

Justified model: L2-logistic (ridge_classifier) on the legitimate features.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from mslab.dgp.base import FUTURE_SENTINEL
from mslab.dgp.temporal import temporal_dgp
from mslab.experiments._scores import positive_scores
from mslab.experiments.result import ExperimentResult
from mslab.models.catalogue import estimators_for, make_estimator
from mslab.rng import DEFAULT_SEED
from mslab.validation.designs import (
    assert_temporal_order,
    holdout_indices,
    time_series_splits,
)


def run_temporal_leakage(
    n: int = 240,
    seed: int = DEFAULT_SEED,
) -> ExperimentResult:
    if estimators_for("temporal_leakage") != ("ridge_classifier",):
        raise RuntimeError("this experiment is specified for ridge_classifier only")
    bundle = temporal_dgp(n=n, ar=0.8, trend=0.02, beta=0.7, seed=seed)
    y = np.asarray(bundle.y, dtype=int)

    naive_cols = ["x", FUTURE_SENTINEL]
    train_idx, test_idx = holdout_indices(bundle.n, test_size=0.25, seed=seed)
    clf_naive = make_estimator("ridge_classifier", seed=seed)
    clf_naive.fit(bundle.X.loc[train_idx, naive_cols], y[train_idx])
    naive_auc = float(
        roc_auc_score(y[test_idx], positive_scores(clf_naive, bundle.X.loc[test_idx, naive_cols]))
    )

    correct_bundle = bundle.drop_roles("future_sentinel")
    correct_cols = [c for c in correct_bundle.X.columns if c != "t"]
    # keep t as a numeric feature of calendar time; it is known at t
    correct_cols = ["t", "x"]
    fold_scores = []
    last_train_max = []
    last_test_min = []
    for train, test in time_series_splits(bundle.n, n_splits=5):
        assert_temporal_order(bundle.time, train, test)
        clf = make_estimator("ridge_classifier", seed=seed)
        clf.fit(bundle.X.loc[train, correct_cols], y[train])
        if np.unique(y[test]).size < 2:
            continue
        fold_scores.append(
            float(roc_auc_score(y[test], positive_scores(clf, bundle.X.loc[test, correct_cols])))
        )
        last_train_max.append(float(bundle.time[train].max()))
        last_test_min.append(float(bundle.time[test].min()))

    correct_auc = float(np.mean(fold_scores)) if fold_scores else float("nan")
    return ExperimentResult(
        experiment="temporal_leakage",
        naive_score=naive_auc,
        correct_score=correct_auc,
        metric="roc_auc",
        what_failed=(
            "The shuffled holdout included post_outcome_score, a noisy copy of "
            "the label that is not known at prediction time, and it ignored "
            "temporal order. TimeSeriesSplit trains only on earlier times and "
            "the sentinel is dropped. Future-data sentinels must not enter the "
            "correct feature set."
        ),
        diagnostics={
            "n_forward_folds_scored": float(len(fold_scores)),
            "mean_train_time_max": float(np.mean(last_train_max)) if last_train_max else float("nan"),
            "mean_test_time_min": float(np.mean(last_test_min)) if last_test_min else float("nan"),
            "sentinel_in_naive": 1.0,
            "sentinel_in_correct": 0.0,
        },
        seed=seed,
    )
