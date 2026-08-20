"""Report GridSearchCV.best_score_ as generalisation versus nested CV.

The error is located at the *reporting* step: ``gs.best_score_`` is the
inner-loop CV score of a configuration chosen to maximise that same
score. Nested CV's outer mean is the laboratory estimate of the
selection procedure's risk.

Justified model: a decision tree, because a depth grid is a high-capacity
search on a small noisy sample.
"""

from __future__ import annotations

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from mslab.dgp.noise_features import noise_features_dgp
from mslab.experiments.result import ExperimentResult
from mslab.models.catalogue import estimators_for
from mslab.rng import DEFAULT_SEED
from mslab.selection.search import grid_search, nested_cv_evaluate


def run_hyperparameter_overfitting(
    n: int = 110,
    n_informative: int = 2,
    n_noise: int = 18,
    seed: int = DEFAULT_SEED,
) -> ExperimentResult:
    if estimators_for("hyperparameter_overfitting") != ("decision_tree",):
        raise RuntimeError("this experiment is specified for decision_tree only")
    bundle = noise_features_dgp(
        n=n,
        n_informative=n_informative,
        n_noise=n_noise,
        signal_scale=0.55,
        seed=seed,
    )
    X = bundle.numeric_matrix()
    y = bundle.y
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("tree", DecisionTreeClassifier(random_state=seed)),
        ]
    )
    param_grid: dict[str, list[object]] = {
        "tree__max_depth": [1, 2, 3, 4, 6, 10, None],
        "tree__min_samples_leaf": [1, 2, 5, 10],
    }
    inner = grid_search(pipe, param_grid, X, y, cv=4, scoring="accuracy", seed=seed)
    nested = nested_cv_evaluate(
        pipe,
        param_grid,
        X,
        y,
        outer_splits=4,
        inner_splits=3,
        scoring="accuracy",
        seed=seed,
    )
    return ExperimentResult(
        experiment="hyperparameter_overfitting",
        naive_score=inner.best_score,
        correct_score=nested.mean_outer_score,
        metric="accuracy",
        what_failed=(
            "GridSearchCV.best_score_ was quoted as generalisation. That number "
            "is the inner CV score of the winner of a search that maximised "
            "the same inner score. Nested CV reports only the outer-fold "
            "scores of the whole procedure. The inner mean is retained as a "
            "diagnostic and is not the answer."
        ),
        diagnostics={
            "mean_inner_best_score": nested.mean_inner_best_score,
            "inner_minus_outer": nested.inner_minus_outer,
            "n_outer_folds": float(len(nested.outer_scores)),
            "n_param_cells": float(len(param_grid["tree__max_depth"]) * len(param_grid["tree__min_samples_leaf"])),
        },
        seed=seed,
    )
