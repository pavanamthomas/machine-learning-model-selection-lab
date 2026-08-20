"""Hyperparameter search that does not report the inner score as generalisation.

Problem
    ``GridSearchCV.best_score_`` is a *selected* inner-loop estimate. Using
    it as the reported performance of the winning configuration is
    optimistic for the selection procedure.
Assumptions
    Inner folds estimate the risk of a *fixed* configuration. Outer folds
    estimate the risk of the procedure that includes the search. Rows are
    iid unless the caller passes a grouped/time splitter.
Why this method
    sklearn's ``GridSearchCV`` / ``RandomizedSearchCV`` are the objects
    people actually call. Wrapping them in an outer loop keeps the inner
    number visible as a diagnostic without returning it as the answer.
Alternative
    Hold out a final test set after a single inner search. That estimates
    the selected model's risk, not the procedure's risk; it is valid if
    the test set is untouched.
What can go wrong
    Nested CV is expensive, so people skip the outer loop. A small inner
    grid reduces the optimism; a large grid on a small n increases it.
Independent check
    ``tests/test_nested_cv.py``: outer test indices never appear in the
    inner training set of the same outer fold. The hyperparameter
    experiment compares inner ``best_score_`` with the outer mean.
Can conclude
    The outer mean is the laboratory's estimate of the selection
    procedure's risk under the splitter's sampling model.
Cannot conclude
    That the selected hyperparameters are optimal, unique, or stable, or
    that the outer mean has a causal reading.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import get_scorer
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold

from mslab.rng import DEFAULT_SEED
from mslab.validation.designs import NestedFoldAudit


@dataclass(frozen=True)
class SearchResult:
    """Inner-loop search. ``best_score`` is not a generalisation claim."""

    best_score: float
    best_params: dict[str, object]
    cv_results: dict[str, object]


@dataclass(frozen=True)
class NestedCVResult:
    """Outer-loop scores of a search procedure.

    ``mean_outer_score`` is the reported estimate. ``mean_inner_best_score``
    is stored only to show the optimistic gap. It is not the answer.
    """

    outer_scores: NDArray[np.float64]
    mean_outer_score: float
    inner_best_scores: NDArray[np.float64]
    mean_inner_best_score: float
    selected_params: list[dict[str, object]]
    audits: list[NestedFoldAudit] = field(default_factory=list)

    @property
    def inner_minus_outer(self) -> float:
        return float(self.mean_inner_best_score - self.mean_outer_score)


def grid_search(
    estimator: BaseEstimator,
    param_grid: dict[str, list[object]],
    X,
    y,
    *,
    cv: int = 5,
    scoring: str = "roc_auc",
    seed: int = DEFAULT_SEED,
) -> SearchResult:
    """Fit ``GridSearchCV``.

    Estimand of ``best_score``
        Inner-loop CV estimate of risk for the *winning* configuration,
        computed on the same rows that were used to pick it. This is not
        the risk of the selection procedure on new rows.
    """
    inner = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
    gs = GridSearchCV(
        clone(estimator),
        param_grid,
        cv=inner,
        scoring=scoring,
        n_jobs=1,
        refit=True,
    )
    gs.fit(X, y)
    return SearchResult(
        best_score=float(gs.best_score_),
        best_params=dict(gs.best_params_),
        cv_results=dict(gs.cv_results_),
    )


def randomized_search(
    estimator: BaseEstimator,
    param_distributions: dict[str, list[object]],
    X,
    y,
    *,
    n_iter: int = 12,
    cv: int = 4,
    scoring: str = "roc_auc",
    seed: int = DEFAULT_SEED,
) -> SearchResult:
    """Fit ``RandomizedSearchCV``.

    Estimand of ``best_score``
        Same object as ``grid_search``: an inner-loop score of a selected
        configuration, not a nested estimate of procedure risk.
    """
    inner = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
    rs = RandomizedSearchCV(
        clone(estimator),
        param_distributions,
        n_iter=n_iter,
        cv=inner,
        scoring=scoring,
        n_jobs=1,
        random_state=seed,
        refit=True,
    )
    rs.fit(X, y)
    return SearchResult(
        best_score=float(rs.best_score_),
        best_params=dict(rs.best_params_),
        cv_results=dict(rs.cv_results_),
    )


def nested_cv_evaluate(
    estimator: BaseEstimator,
    param_grid: dict[str, list[object]],
    X,
    y,
    *,
    outer_splits: int = 4,
    inner_splits: int = 3,
    scoring: str = "roc_auc",
    seed: int = DEFAULT_SEED,
) -> NestedCVResult:
    """Nested cross-validation of a grid search.

    Estimand
        Expected risk of the *model-selection procedure* (search + refit)
        on a new sample from the same distribution as the outer folds.
        Inner ``best_score_`` values are recorded as a diagnostic and are
        never returned as the generalisation estimate.

    The outer test indices of a fold are disjoint from every inner training
    set constructed inside that fold.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    outer = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=seed)
    scorer = get_scorer(scoring)
    outer_scores: list[float] = []
    inner_best: list[float] = []
    selected: list[dict[str, object]] = []
    audits: list[NestedFoldAudit] = []

    dummy = np.zeros(len(y))
    for fold, (outer_train, outer_test) in enumerate(outer.split(dummy, y)):
        inner = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed + fold + 1)
        gs = GridSearchCV(
            clone(estimator),
            param_grid,
            cv=inner,
            scoring=scoring,
            n_jobs=1,
            refit=True,
        )
        gs.fit(X[outer_train], y[outer_train])
        outer_scores.append(float(scorer(gs.best_estimator_, X[outer_test], y[outer_test])))
        inner_best.append(float(gs.best_score_))
        selected.append(dict(gs.best_params_))
        for inner_train, inner_test in inner.split(dummy[outer_train], y[outer_train]):
            mapped_inner_train = outer_train[inner_train]
            mapped_inner_test = outer_train[inner_test]
            audit = NestedFoldAudit(
                outer_train=np.asarray(outer_train, dtype=int),
                outer_test=np.asarray(outer_test, dtype=int),
                inner_train=np.asarray(mapped_inner_train, dtype=int),
                inner_test=np.asarray(mapped_inner_test, dtype=int),
            )
            if not audit.outer_test_disjoint_from_inner_train():
                raise RuntimeError("nested CV leaked outer test rows into inner training")
            if set(mapped_inner_test) & set(outer_test):
                raise RuntimeError("nested CV leaked outer test rows into inner test")
            audits.append(audit)

    outer_arr = np.asarray(outer_scores, dtype=float)
    inner_arr = np.asarray(inner_best, dtype=float)
    return NestedCVResult(
        outer_scores=outer_arr,
        mean_outer_score=float(outer_arr.mean()),
        inner_best_scores=inner_arr,
        mean_inner_best_score=float(inner_arr.mean()),
        selected_params=selected,
        audits=audits,
    )
