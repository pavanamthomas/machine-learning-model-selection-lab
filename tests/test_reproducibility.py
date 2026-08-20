"""The same seed must reproduce experiment scores."""

from __future__ import annotations

from mslab.experiments.class_imbalance import run_class_imbalance
from mslab.experiments.preprocessing_leakage import run_preprocessing_leakage
from mslab.experiments.temporal_leakage import run_temporal_leakage
from mslab.rng import get_rng


def test_generator_seed_2026_is_deterministic() -> None:
    a = get_rng(2026).normal(size=8)
    b = get_rng(2026).normal(size=8)
    assert (a == b).all()


def test_experiments_reproduce_under_seed_2026() -> None:
    first = run_preprocessing_leakage(seed=2026)
    second = run_preprocessing_leakage(seed=2026)
    assert first.naive_score == second.naive_score
    assert first.correct_score == second.correct_score

    t1 = run_temporal_leakage(n=120, seed=2026)
    t2 = run_temporal_leakage(n=120, seed=2026)
    assert t1.naive_score == t2.naive_score
    assert t1.correct_score == t2.correct_score

    i1 = run_class_imbalance(n=800, seed=2026)
    i2 = run_class_imbalance(n=800, seed=2026)
    assert i1.naive_score == i2.naive_score
    assert i1.correct_score == i2.correct_score
