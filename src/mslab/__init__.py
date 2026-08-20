"""Model-selection and validation laboratory.

The public surface is small on purpose: named DGPs, named splitters,
named metrics, and ten experiments that keep an invalid workflow's score
next to the matching design. Nothing here is an observational finding.
"""

from mslab.experiments import ExperimentResult, run_all_experiments
from mslab.rng import DEFAULT_SEED, get_rng

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_SEED",
    "ExperimentResult",
    "get_rng",
    "run_all_experiments",
]
