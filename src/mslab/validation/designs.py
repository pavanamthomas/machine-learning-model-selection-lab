"""Validation designs. Each public splitter names the estimand it targets.

Problem
    Cross-validation is often treated as a single ritual. Different splitters
    estimate different risks. Using the wrong splitter answers the wrong
    question with a confident number.
Assumptions
    Unless a DGP says otherwise, rows are the sampling units. Grouped and
    temporal designs replace that unit with entities or time.
Why this method
    Thin wrappers around sklearn splitters keep the estimand in the
    docstring, next to the call that people copy.
Alternative
    Block bootstraps, purged/embargoed time splits, or conformal splits.
    Those are not implemented here.
What can go wrong
    Shuffling a time series, ignoring groups, or reporting the inner search
    score as generalisation. Nested CV is the design that estimates the
    risk of the *selection procedure*, not of a model whose hyperparameters
    were treated as known.
Independent check
    ``tests/test_splits.py`` and ``tests/test_nested_cv.py``: disjoint
    indices, group isolation, temporal order, inner/outer separation.
Can conclude
    A named splitter, used as documented, targets the estimand in its
    docstring under the DGP's sampling model.
Cannot conclude
    That the numeric CV average equals the risk of a deployed system.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    RepeatedKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)

from mslab.rng import DEFAULT_SEED


def _as_n(n: int) -> NDArray[np.int_]:
    if n <= 1:
        raise ValueError("n must be at least 2")
    return np.arange(n, dtype=int)


def holdout_indices(
    n: int,
    *,
    test_size: float = 0.3,
    stratify: NDArray[np.int_] | None = None,
    seed: int | np.random.Generator | None = DEFAULT_SEED,
) -> tuple[NDArray[np.int_], NDArray[np.int_]]:
    """Single train/test cut.

    Estimand
        Risk on one fresh sample of relative size ``test_size`` drawn from
        the same distribution as the training rows (iid, optionally
        stratified on the label).
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must lie in (0, 1)")
    idx = _as_n(n)
    random_state = None if seed is None or isinstance(seed, np.random.Generator) else int(seed)
    if isinstance(seed, np.random.Generator):
        random_state = int(seed.integers(0, 2**31 - 1))
    train, test = train_test_split(
        idx,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
        stratify=stratify,
    )
    train_i = np.asarray(train, dtype=int)
    test_i = np.asarray(test, dtype=int)
    if set(train_i) & set(test_i):
        raise RuntimeError("holdout produced overlapping indices")
    return train_i, test_i


def kfold_splits(
    n: int,
    *,
    n_splits: int = 5,
    seed: int | np.random.Generator | None = DEFAULT_SEED,
) -> list[tuple[NDArray[np.int_], NDArray[np.int_]]]:
    """Shuffled K-fold.

    Estimand
        Average prediction risk under iid exchangeable folds: each row is
        held out once, and training rows are treated as draws from the same
        distribution as the held-out rows.
    """
    idx = _as_n(n)
    random_state = 0 if seed is None or isinstance(seed, np.random.Generator) else int(seed)
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return [(np.asarray(tr, dtype=int), np.asarray(te, dtype=int)) for tr, te in cv.split(idx)]


def stratified_kfold_splits(
    y: NDArray[np.int_],
    *,
    n_splits: int = 5,
    seed: int | np.random.Generator | None = DEFAULT_SEED,
) -> list[tuple[NDArray[np.int_], NDArray[np.int_]]]:
    """Stratified K-fold.

    Estimand
        Average prediction risk under iid folds *conditional on preserving
        class proportions* in each fold. The sampling unit is still the row.
    """
    yv = np.asarray(y, dtype=int).reshape(-1)
    random_state = 0 if seed is None or isinstance(seed, np.random.Generator) else int(seed)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    dummy = np.zeros(len(yv))
    return [(np.asarray(tr, dtype=int), np.asarray(te, dtype=int)) for tr, te in cv.split(dummy, yv)]


def group_kfold_splits(
    groups: NDArray[np.int_],
    *,
    n_splits: int = 4,
) -> list[tuple[NDArray[np.int_], NDArray[np.int_]]]:
    """Group K-fold.

    Estimand
        Prediction risk for an *unseen group*: every entity identifier that
        appears in a test fold is absent from the corresponding training
        fold. This is not the risk for a new row from a seen entity.
    """
    g = np.asarray(groups).reshape(-1)
    if np.unique(g).size < n_splits:
        raise ValueError("need at least as many groups as n_splits")
    cv = GroupKFold(n_splits=n_splits)
    dummy = np.zeros(len(g))
    return [(np.asarray(tr, dtype=int), np.asarray(te, dtype=int)) for tr, te in cv.split(dummy, groups=g)]


def repeated_kfold_splits(
    n: int,
    *,
    n_splits: int = 5,
    n_repeats: int = 2,
    seed: int | np.random.Generator | None = DEFAULT_SEED,
) -> list[tuple[NDArray[np.int_], NDArray[np.int_]]]:
    """Repeated shuffled K-fold.

    Estimand
        A lower-variance estimate of the same iid K-fold risk, obtained by
        repeating the partition. It does not change the sampling unit and
        does not repair group or temporal dependence.
    """
    idx = _as_n(n)
    random_state = 0 if seed is None or isinstance(seed, np.random.Generator) else int(seed)
    cv = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    return [(np.asarray(tr, dtype=int), np.asarray(te, dtype=int)) for tr, te in cv.split(idx)]


def time_series_splits(
    n: int,
    *,
    n_splits: int = 5,
    gap: int = 0,
) -> list[tuple[NDArray[np.int_], NDArray[np.int_]]]:
    """Forward-chaining splits on a row order that *is* time.

    Estimand
        Block-ahead predictive risk: every training index is strictly
        earlier than every test index of the same split (optional ``gap``
        embargo). This is not interpolation risk, and it is not iid risk.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    cv = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    dummy = np.zeros(n)
    splits = []
    for tr, te in cv.split(dummy):
        train = np.asarray(tr, dtype=int)
        test = np.asarray(te, dtype=int)
        if train.size == 0 or test.size == 0:
            raise ValueError("empty time-series fold")
        if train.max() >= test.min() and gap == 0:
            raise RuntimeError("TimeSeriesSplit violated temporal order")
        splits.append((train, test))
    return splits


def assert_group_isolation(groups: NDArray[np.int_], train: NDArray[np.int_], test: NDArray[np.int_]) -> None:
    """Raise if any group identifier appears on both sides of the cut."""
    shared = set(np.asarray(groups)[train]) & set(np.asarray(groups)[test])
    if shared:
        raise ValueError(f"groups present on both sides of the cut: {sorted(shared)[:8]}")


def assert_temporal_order(time: NDArray[np.int_], train: NDArray[np.int_], test: NDArray[np.int_]) -> None:
    """Raise if any training time is not strictly before every test time."""
    t = np.asarray(time)
    if t[train].max() >= t[test].min():
        raise ValueError("training times are not strictly before test times")


@dataclass(frozen=True)
class NestedFoldAudit:
    """Index sets for one outer fold and one inner fold inside it."""

    outer_train: NDArray[np.int_]
    outer_test: NDArray[np.int_]
    inner_train: NDArray[np.int_]
    inner_test: NDArray[np.int_]

    def outer_test_disjoint_from_inner_train(self) -> bool:
        return set(self.outer_test).isdisjoint(set(self.inner_train))


def nested_stratified_splits(
    y: NDArray[np.int_],
    *,
    outer_splits: int = 4,
    inner_splits: int = 3,
    seed: int | np.random.Generator | None = DEFAULT_SEED,
) -> list[NestedFoldAudit]:
    """Nested stratified index sets, without fitting a model.

    Estimand
        Outer test rows estimate the risk of a *selection procedure* that
        is trained on the corresponding outer training rows. Inner splits
        are subsets of those outer training rows and exist only to pick a
        configuration. They are not a generalisation estimate.
    """
    yv = np.asarray(y, dtype=int).reshape(-1)
    random_state = 0 if seed is None or isinstance(seed, np.random.Generator) else int(seed)
    outer = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=random_state)
    dummy = np.zeros(len(yv))
    audits: list[NestedFoldAudit] = []
    for fold, (outer_train, outer_test) in enumerate(outer.split(dummy, yv)):
        inner = StratifiedKFold(
            n_splits=inner_splits,
            shuffle=True,
            random_state=random_state + fold + 1,
        )
        for inner_train, inner_test in inner.split(dummy[outer_train], yv[outer_train]):
            audit = NestedFoldAudit(
                outer_train=np.asarray(outer_train, dtype=int),
                outer_test=np.asarray(outer_test, dtype=int),
                inner_train=np.asarray(outer_train[inner_train], dtype=int),
                inner_test=np.asarray(outer_train[inner_test], dtype=int),
            )
            if not audit.outer_test_disjoint_from_inner_train():
                raise RuntimeError("nested split leaked outer test rows into inner training")
            audits.append(audit)
    return audits
