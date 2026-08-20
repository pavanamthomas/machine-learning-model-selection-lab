"""Source-distribution holdout versus target-distribution risk under covariate shift.

The error is located at the *population*: an iid holdout from the source
estimates source risk. The DGP changes only P(x); P(y|x) is shared. The
matching number for deployment on the target world is the score on
target rows, which the model did not train on.

Justified model: a shallow decision tree. It partitions the source support.
Target mass that falls into a single source leaf is scored as a near-constant,
so source holdout ranking is not target ranking. A well-specified logistic
can travel under this DGP; using it would hide the population mismatch.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from mslab.dgp.shift import covariate_shift_dgp
from mslab.experiments._scores import positive_scores
from mslab.experiments.result import ExperimentResult
from mslab.models.catalogue import estimators_for
from mslab.rng import DEFAULT_SEED
from mslab.validation.designs import holdout_indices


def run_distribution_shift(
    seed: int = DEFAULT_SEED,
) -> ExperimentResult:
    if estimators_for("distribution_shift") != ("decision_tree",):
        raise RuntimeError("this experiment is specified for decision_tree only")
    pair = covariate_shift_dgp(n_source=400, n_target=400, p=3, shift=3.2, seed=seed)
    y_s = np.asarray(pair.source.y, dtype=int)
    X_s = pair.source.numeric_matrix()
    X_t = pair.target.numeric_matrix()
    y_t = np.asarray(pair.target.y, dtype=int)
    train_idx, test_idx = holdout_indices(pair.source.n, test_size=0.3, stratify=y_s, seed=seed)

    clf = DecisionTreeClassifier(max_depth=3, min_samples_leaf=25, random_state=seed)
    clf.fit(X_s[train_idx], y_s[train_idx])
    source_auc = float(roc_auc_score(y_s[test_idx], positive_scores(clf, X_s[test_idx])))
    target_auc = float(roc_auc_score(y_t, positive_scores(clf, X_t)))
    n_unique_target_scores = float(np.unique(np.round(positive_scores(clf, X_t), 6)).size)
    return ExperimentResult(
        experiment="distribution_shift",
        naive_score=source_auc,
        correct_score=target_auc,
        metric="roc_auc",
        what_failed=(
            "The iid source holdout estimates risk under P_source(x). The "
            "target world shifts the first coordinate of x while leaving "
            "P(y|x) unchanged (covariate shift, not concept drift). A shallow "
            "tree's leaves live on the source support; target rows collapse "
            "into a few source leaves. Source holdout is the wrong estimand "
            "for target risk."
        ),
        diagnostics={
            "source_mean_x0": float(X_s[:, 0].mean()),
            "target_mean_x0": float(X_t[:, 0].mean()),
            "source_prevalence": float(y_s.mean()),
            "target_prevalence": float(y_t.mean()),
            "n_unique_target_scores": n_unique_target_scores,
        },
        seed=seed,
    )
