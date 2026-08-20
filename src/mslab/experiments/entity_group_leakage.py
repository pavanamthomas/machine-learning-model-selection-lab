"""Random KFold with entity identifiers as features versus GroupKFold.

The leak is located at the splitter: ``KFold(shuffle=True)`` places rows
from the same ``entity_id`` on both sides of the cut. A one-hot entity
code then predicts the held-out row of a *seen* entity. The matching
estimand for a new entity is ``GroupKFold``.

Justified model: logistic regression with one-hot entity codes.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from mslab.dgp.grouped_entities import grouped_entities_dgp
from mslab.experiments._scores import positive_scores
from mslab.experiments.result import ExperimentResult
from mslab.models.catalogue import estimators_for, make_estimator
from mslab.preprocess.pipelines import make_preprocess_pipeline
from mslab.rng import DEFAULT_SEED
from mslab.validation.designs import (
    assert_group_isolation,
    group_kfold_splits,
    kfold_splits,
)


def _fold_auc(pipe: Pipeline, X, y, train, test) -> float:
    model = clone(pipe)
    model.fit(X.iloc[train], y[train])
    scores = positive_scores(model, X.iloc[test])
    if np.unique(y[test]).size < 2:
        return float("nan")
    return float(roc_auc_score(y[test], scores))


def run_entity_group_leakage(
    n_groups: int = 16,
    n_per_group: int = 12,
    seed: int = DEFAULT_SEED,
) -> ExperimentResult:
    if estimators_for("entity_group_leakage") != ("logistic",):
        raise RuntimeError("this experiment is specified for logistic only")
    bundle = grouped_entities_dgp(
        n_groups=n_groups,
        n_per_group=n_per_group,
        intercept_sd=2.2,
        beta=0.85,
        seed=seed,
    )
    y = np.asarray(bundle.y, dtype=int)
    X = bundle.X
    pipe = Pipeline(
        [
            ("pre", make_preprocess_pipeline(X)),
            ("clf", make_estimator("logistic", seed=seed)),
        ]
    )

    naive_scores = []
    shared_group_folds = 0
    for train, test in kfold_splits(bundle.n, n_splits=5, seed=seed):
        naive_scores.append(_fold_auc(pipe, X, y, train, test))
        shared = set(bundle.groups[train]) & set(bundle.groups[test])
        if shared:
            shared_group_folds += 1

    correct_scores = []
    for train, test in group_kfold_splits(bundle.groups, n_splits=4):
        assert_group_isolation(bundle.groups, train, test)
        correct_scores.append(_fold_auc(pipe, X, y, train, test))

    naive = float(np.nanmean(naive_scores))
    correct = float(np.nanmean(correct_scores))
    return ExperimentResult(
        experiment="entity_group_leakage",
        naive_score=naive,
        correct_score=correct,
        metric="roc_auc",
        what_failed=(
            "Shuffled KFold estimates risk for a new *row* from a possibly "
            "already-seen entity. One-hot entity codes then act as a lookup "
            "table. GroupKFold estimates risk for a new entity; those codes "
            "are unknown at test time (OneHotEncoder handle_unknown='ignore')."
        ),
        diagnostics={
            "kfold_folds_sharing_a_group": float(shared_group_folds),
            "n_groups": float(n_groups),
            "intercept_sd": float(bundle.truth["intercept_sd"]),
        },
        seed=seed,
    )
