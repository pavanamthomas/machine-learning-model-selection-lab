"""Ten laboratory experiments. Each returns ``ExperimentResult``."""

from mslab.experiments.calibration_vs_discrimination import run_calibration_vs_discrimination
from mslab.experiments.class_imbalance import run_class_imbalance
from mslab.experiments.complexity_vs_naive_benchmark import run_complexity_vs_naive_benchmark
from mslab.experiments.data_snooping import run_data_snooping
from mslab.experiments.distribution_shift import run_distribution_shift
from mslab.experiments.entity_group_leakage import run_entity_group_leakage
from mslab.experiments.hyperparameter_overfitting import run_hyperparameter_overfitting
from mslab.experiments.preprocessing_leakage import run_preprocessing_leakage
from mslab.experiments.result import ExperimentResult
from mslab.experiments.temporal_leakage import run_temporal_leakage
from mslab.experiments.unstable_importance import run_unstable_importance

EXPERIMENT_RUNNERS = (
    run_preprocessing_leakage,
    run_entity_group_leakage,
    run_temporal_leakage,
    run_hyperparameter_overfitting,
    run_class_imbalance,
    run_data_snooping,
    run_unstable_importance,
    run_calibration_vs_discrimination,
    run_distribution_shift,
    run_complexity_vs_naive_benchmark,
)


def run_all_experiments(seed: int = 2026) -> list[ExperimentResult]:
    return [runner(seed=seed) for runner in EXPERIMENT_RUNNERS]


__all__ = [
    "EXPERIMENT_RUNNERS",
    "ExperimentResult",
    "run_all_experiments",
    "run_calibration_vs_discrimination",
    "run_class_imbalance",
    "run_complexity_vs_naive_benchmark",
    "run_data_snooping",
    "run_distribution_shift",
    "run_entity_group_leakage",
    "run_hyperparameter_overfitting",
    "run_preprocessing_leakage",
    "run_temporal_leakage",
    "run_unstable_importance",
]
