"""Synthetic data-generating processes with documented ground truth.

Every generator returns a ``SupervisedBundle`` (or a ``ShiftPair``). The
bundle is a simulation, not an observational sample.
"""

from mslab.dgp.base import FUTURE_SENTINEL, GROUP_COL, TIME_COL, SupervisedBundle
from mslab.dgp.correlated_predictors import correlated_predictors_dgp
from mslab.dgp.grouped_entities import grouped_entities_dgp
from mslab.dgp.imbalanced import imbalanced_dgp
from mslab.dgp.interactions_nonlinear import interactions_nonlinear_dgp
from mslab.dgp.noise_features import noise_features_dgp
from mslab.dgp.shift import ShiftPair, covariate_shift_dgp
from mslab.dgp.temporal import temporal_dgp

__all__ = [
    "FUTURE_SENTINEL",
    "GROUP_COL",
    "TIME_COL",
    "ShiftPair",
    "SupervisedBundle",
    "correlated_predictors_dgp",
    "covariate_shift_dgp",
    "grouped_entities_dgp",
    "imbalanced_dgp",
    "interactions_nonlinear_dgp",
    "noise_features_dgp",
    "temporal_dgp",
]
