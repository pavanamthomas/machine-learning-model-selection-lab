"""A flexible model on noise versus a majority dummy.

The error is located at *complexity without a confirmed signal*: an
unregularised forest's in-sample accuracy looks like skill. On this DGP
labels are independent of x. The matching comparison is a held-out score
against DummyClassifier(most_frequent). Training accuracy is not the
estimand.

Justified models: random forest and dummy majority.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

from mslab.dgp.noise_features import noise_features_dgp
from mslab.experiments._scores import positive_scores
from mslab.experiments.result import ExperimentResult
from mslab.models.catalogue import estimators_for, make_estimator
from mslab.rng import DEFAULT_SEED, get_rng
from mslab.validation.designs import holdout_indices


def run_complexity_vs_naive_benchmark(
    n: int = 280,
    n_noise: int = 25,
    seed: int = DEFAULT_SEED,
) -> ExperimentResult:
    if estimators_for("complexity_vs_naive_benchmark") != ("random_forest", "dummy_majority"):
        raise RuntimeError("this experiment is specified for random_forest and dummy_majority")
    bundle = noise_features_dgp(
        n=n,
        n_informative=4,
        n_noise=n_noise,
        signal_scale=1.0,
        seed=seed,
    )
    rng = get_rng(seed + 99)
    y = rng.integers(0, 2, size=bundle.n, dtype=int)
    X = bundle.numeric_matrix()
    train_idx, test_idx = holdout_indices(bundle.n, test_size=0.3, stratify=y, seed=seed)

    forest = make_estimator("random_forest", seed=seed)
    dummy = make_estimator("dummy_majority", seed=seed)
    forest.fit(X[train_idx], y[train_idx])
    dummy.fit(X[train_idx], y[train_idx])

    train_acc = float(accuracy_score(y[train_idx], forest.predict(X[train_idx])))
    test_acc = float(accuracy_score(y[test_idx], forest.predict(X[test_idx])))
    dummy_acc = float(accuracy_score(y[test_idx], dummy.predict(X[test_idx])))
    try:
        test_auc = float(roc_auc_score(y[test_idx], positive_scores(forest, X[test_idx])))
    except ValueError:
        test_auc = float("nan")

    return ExperimentResult(
        experiment="complexity_vs_naive_benchmark",
        naive_score=train_acc,
        correct_score=test_acc,
        metric="accuracy",
        what_failed=(
            "y was drawn independently of x. The forest's training accuracy "
            "is a memorisation diagnostic, not skill. Held-out accuracy sits "
            "with the majority dummy. Complexity is not evidence of a signal."
        ),
        diagnostics={
            "forest_test_accuracy": test_acc,
            "dummy_test_accuracy": dummy_acc,
            "forest_test_roc_auc": test_auc,
            "forest_minus_dummy": test_acc - dummy_acc,
        },
        seed=seed,
    )
