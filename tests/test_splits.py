"""Train/test separation, temporal order, and group isolation."""

from __future__ import annotations

import numpy as np

from sklearn.metrics import roc_auc_score

from mslab.dgp.base import FUTURE_SENTINEL
from mslab.dgp.grouped_entities import grouped_entities_dgp
from mslab.dgp.temporal import temporal_dgp
from mslab.experiments.temporal_leakage import run_temporal_leakage
from mslab.validation.designs import (
    assert_group_isolation,
    assert_temporal_order,
    group_kfold_splits,
    holdout_indices,
    kfold_splits,
    time_series_splits,
)


def test_holdout_indices_are_a_partition() -> None:
    train, test = holdout_indices(120, test_size=0.25, seed=2026)
    assert set(train).isdisjoint(set(test))
    assert len(train) + len(test) == 120
    assert set(train).union(set(test)) == set(range(120))


def test_holdout_with_stratify_keeps_both_classes_on_each_side() -> None:
    y = np.array([0] * 80 + [1] * 40)
    train, test = holdout_indices(120, test_size=0.3, stratify=y, seed=2026)
    assert set(y[train]) == {0, 1}
    assert set(y[test]) == {0, 1}
    assert set(train).isdisjoint(set(test))


def test_timeseries_split_never_trains_on_future_times() -> None:
    bundle = temporal_dgp(n=80, seed=2026)
    for train, test in time_series_splits(bundle.n, n_splits=5):
        assert_temporal_order(bundle.time, train, test)
        assert bundle.time[train].max() < bundle.time[test].min()
        assert set(train).isdisjoint(set(test))


def test_future_sentinel_is_present_in_raw_dgp_and_dropped_on_correct_path() -> None:
    bundle = temporal_dgp(n=80, seed=2026)
    assert FUTURE_SENTINEL in bundle.X.columns
    assert bundle.roles[FUTURE_SENTINEL] == "future_sentinel"
    dropped = bundle.drop_roles("future_sentinel")
    assert FUTURE_SENTINEL not in dropped.X.columns
    result = run_temporal_leakage(n=120, seed=2026)
    assert result.diagnostics["sentinel_in_naive"] == 1.0
    assert result.diagnostics["sentinel_in_correct"] == 0.0
    assert result.naive_score > result.correct_score


def test_post_outcome_column_is_target_leakage_not_a_contemporaneous_feature() -> None:
    bundle = temporal_dgp(n=160, seed=2026)
    y = np.asarray(bundle.y, dtype=float)
    sentinel = np.asarray(bundle.X[FUTURE_SENTINEL], dtype=float)
    residual = sentinel - y
    assert np.corrcoef(y, sentinel)[0, 1] > 0.95
    assert float(np.max(np.abs(residual))) < 0.25
    auc_sentinel = float(roc_auc_score(y.astype(int), sentinel))
    auc_x = float(roc_auc_score(y.astype(int), np.asarray(bundle.X["x"], dtype=float)))
    assert auc_sentinel > auc_x
    assert auc_sentinel > 0.9


def test_group_kfold_never_shares_an_entity() -> None:
    bundle = grouped_entities_dgp(n_groups=12, n_per_group=6, seed=2026)
    for train, test in group_kfold_splits(bundle.groups, n_splits=4):
        assert_group_isolation(bundle.groups, train, test)
        assert set(bundle.groups[train]).isdisjoint(set(bundle.groups[test]))
        assert set(train).isdisjoint(set(test))


def test_shuffled_kfold_does_share_entities_on_this_dgp() -> None:
    bundle = grouped_entities_dgp(n_groups=12, n_per_group=8, seed=2026)
    shared_folds = 0
    for train, test in kfold_splits(bundle.n, n_splits=5, seed=2026):
        if set(bundle.groups[train]) & set(bundle.groups[test]):
            shared_folds += 1
    assert shared_folds == 5
