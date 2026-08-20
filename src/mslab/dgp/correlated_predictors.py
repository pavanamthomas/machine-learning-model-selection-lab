"""Correlated predictors, including a proxy that is not in the structural equation.

Problem
    Impurity and coefficient ranks treat correlated columns as if they were
    separately identified. A DGP with a known structural feature and a
    highly correlated proxy makes that confusion visible.
Assumptions
    Rows are iid. ``x2`` is a noisy copy of ``x1``. The label depends on
    ``x1`` and an independent ``x3``, not on ``x2``.
Why this method
    Correlation near 0.95 is strong enough that tree splits and L2
    coefficients become unstable, while remaining numerically invertible.
Alternative
    A factor model with several proxies, or an exact duplicate column.
What can go wrong
    If correlation is 1.0, some solvers fail. If it is weak, ranks look
    stable and the demonstration does not bite.
Independent check
    ``experiments/unstable_importance.py`` and the corresponding tests:
    importance ranks of the correlated pair flip across resamples.
Can conclude
    ``x2`` is not in the structural index. High importance for ``x2`` is
    not a causal finding.
Cannot conclude
    Which of two correlated observational variables is “the” predictor
    in a real dataset. Permutation importance does not identify causes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mslab.dgp.base import SupervisedBundle
from mslab.rng import DEFAULT_SEED, get_rng


def correlated_predictors_dgp(
    n: int = 400,
    rho: float = 0.95,
    seed: int | np.random.Generator | None = DEFAULT_SEED,
) -> SupervisedBundle:
    """``x2`` is a proxy for structural ``x1``; ``x3`` is independent signal.

    Ground truth
        ``x1, x3, x_noise ~ N(0,1)`` independent.
        ``x2 = rho * x1 + sqrt(1-rho^2) * eps``.
        ``P(y=1|x) = sigmoid(1.4*x1 + 1.1*x3)``.
        ``x2`` does not enter the index.
    """
    if n <= 1:
        raise ValueError("n must be at least 2")
    if not 0.0 <= rho < 1.0:
        raise ValueError("rho must lie in [0, 1)")
    rng = get_rng(seed)
    x1 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    x_noise = rng.normal(size=n)
    eps = rng.normal(size=n)
    x2 = rho * x1 + np.sqrt(1.0 - rho**2) * eps
    logits = 1.4 * x1 + 1.1 * x3
    prob = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n) < prob).astype(int)
    frame = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x_noise": x_noise})
    return SupervisedBundle(
        X=frame,
        y=y,
        roles={"x1": "informative", "x2": "proxy", "x3": "informative", "x_noise": "noise"},
        truth={"rho": float(rho), "beta_x1": 1.4, "beta_x2": 0.0, "beta_x3": 1.1},
    )
