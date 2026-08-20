"""Accuracy of a majority classifier versus recall / PR-AUC on a rare class.

The error is located at the *metric*: accuracy on prevalence 5% equals
0.95 for a classifier that never predicts the rare class. Recall is 0.
The matching report is recall (and PR-AUC) of a model that actually uses
the feature, plus the majority numbers as a baseline.

Justified models: dummy majority and logistic.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from mslab.dgp.imbalanced import imbalanced_dgp
from mslab.experiments._scores import positive_scores
from mslab.experiments.result import ExperimentResult
from mslab.metrics.classification import majority_classifier_metrics
from mslab.models.catalogue import estimators_for, make_estimator
from mslab.rng import DEFAULT_SEED
from mslab.validation.designs import holdout_indices


def run_class_imbalance(
    n: int = 2500,
    prevalence: float = 0.05,
    seed: int = DEFAULT_SEED,
) -> ExperimentResult:
    if estimators_for("class_imbalance") != ("logistic", "dummy_majority"):
        raise RuntimeError("this experiment is specified for logistic and dummy_majority")
    bundle = imbalanced_dgp(n=n, prevalence=prevalence, separation=0.9, seed=seed)
    y = np.asarray(bundle.y, dtype=int)
    train_idx, test_idx = holdout_indices(bundle.n, test_size=0.3, stratify=y, seed=seed)
    X_train = bundle.numeric_matrix()[train_idx]
    X_test = bundle.numeric_matrix()[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    dummy = make_estimator("dummy_majority", seed=seed)
    dummy.fit(X_train, y_train)
    maj = majority_classifier_metrics(y_test)

    logistic = make_estimator("logistic", seed=seed)
    logistic.fit(X_train, y_train)
    scores = positive_scores(logistic, X_test)
    pred = (scores >= 0.5).astype(int)
    tp = int(np.sum((y_test == 1) & (pred == 1)))
    fn = int(np.sum((y_test == 1) & (pred == 0)))
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    pr_auc = float(average_precision_score(y_test, scores))
    roc = float(roc_auc_score(y_test, scores))

    return ExperimentResult(
        experiment="class_imbalance",
        naive_score=float(maj["accuracy"]),
        correct_score=float(maj["recall"]),
        metric="accuracy_vs_recall_majority",
        what_failed=(
            "Accuracy of the majority classifier equals one minus prevalence "
            "in expectation and looks excellent. Recall of the rare class is "
            "identically zero. Discrimination of logistic on the same holdout "
            "is a different object (ROC-AUC / PR-AUC) and does not repair a "
            "default 0.5 threshold on a rare event."
        ),
        diagnostics={
            "majority_recall": float(maj["recall"]),
            "majority_precision": float(maj["precision"]) if maj["precision"] == maj["precision"] else float("nan"),
            "logistic_recall_at_0.5": float(recall),
            "logistic_pr_auc": pr_auc,
            "logistic_roc_auc": roc,
            "prevalence": float(y.mean()),
            "test_prevalence": float(y_test.mean()),
        },
        seed=seed,
    )
