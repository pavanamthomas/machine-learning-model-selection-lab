"""Each experiment keeps an invalid number next to the matching design."""

from __future__ import annotations

from mslab.experiments.class_imbalance import run_class_imbalance
from mslab.experiments.complexity_vs_naive_benchmark import run_complexity_vs_naive_benchmark
from mslab.experiments.data_snooping import run_data_snooping
from mslab.experiments.distribution_shift import run_distribution_shift
from mslab.experiments.entity_group_leakage import run_entity_group_leakage
from mslab.experiments.unstable_importance import run_unstable_importance


def test_entity_group_random_kfold_beats_group_kfold() -> None:
    result = run_entity_group_leakage(seed=2026)
    assert result.diagnostics["kfold_folds_sharing_a_group"] >= 1
    assert result.naive_score > result.correct_score


def test_data_snooping_same_rows_beats_held_out() -> None:
    result = run_data_snooping(seed=2026)
    assert result.naive_score > result.correct_score
    assert result.diagnostics["test_tuned_auc"] >= result.correct_score - 1e-12


def test_distribution_shift_source_holdout_is_not_target_risk() -> None:
    result = run_distribution_shift(seed=2026)
    assert result.diagnostics["target_mean_x0"] > result.diagnostics["source_mean_x0"] + 1.0
    assert result.naive_score > result.correct_score


def test_complexity_without_signal_train_beats_test_and_dummy_is_competitive() -> None:
    result = run_complexity_vs_naive_benchmark(seed=2026)
    assert result.naive_score > result.correct_score
    assert result.naive_score > 0.85
    assert abs(result.diagnostics["forest_minus_dummy"]) < 0.15


def test_proxy_impurity_is_not_a_causal_rank() -> None:
    result = run_unstable_importance(seed=2026)
    assert result.diagnostics["structural_beta_x2"] == 0.0
    assert result.diagnostics["rank_sd_x1"] > 0.0 or result.diagnostics["rank_sd_x2"] > 0.0
    assert "causal" in result.what_failed.lower() or "intervention" in result.what_failed.lower()


def test_class_imbalance_what_failed_names_the_metric() -> None:
    result = run_class_imbalance(seed=2026)
    assert "Accuracy" in result.what_failed
    assert result.what_failed
