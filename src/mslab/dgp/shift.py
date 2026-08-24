"""Covariate shift: training and deployment distributions of X differ.

An iid holdout from the source estimates source-distribution risk. That number is not
the risk under a shifted input distribution, even when ``P(y|x)`` is unchanged."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from mslab.dgp.base import SupervisedBundle
from mslab.rng import DEFAULT_SEED, get_rng


@dataclass(frozen=True)
class ShiftPair:
    source: SupervisedBundle
    target: SupervisedBundle


def _draw_world(
    n: int,
    mean: NDArray[np.float64],
    beta: NDArray[np.float64],
    rng: np.random.Generator,
    world: str,
) -> SupervisedBundle:
    x = rng.normal(size=(n, mean.size)) + mean
    logits = x @ beta
    prob = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n) < prob).astype(int)
    names = [f"x{j}" for j in range(mean.size)]
    frame = pd.DataFrame(x, columns=names)
    roles = {name: "informative" for name in names}
    return SupervisedBundle(
        X=frame,
        y=y,
        roles=roles,
        truth={
            "world": world,
            "mean0": float(mean[0]),
            "beta0": float(beta[0]),
        },
    )


def covariate_shift_dgp(
    n_source: int = 280,
    n_target: int = 280,
    p: int = 3,
    shift: float = 2.4,
    seed: int | np.random.Generator | None = DEFAULT_SEED,
) -> ShiftPair:
    """Shared logistic index; target x is shifted in the first coordinate.

    Ground truth
        ``P(y=1|x) = sigmoid(x @ beta)`` with ``beta = (1.1, 0.4, 0, ...)``.
        Source: ``x ~ N(0, I)``. Target: first coordinate mean equals ``shift``.
        This is covariate shift, not concept drift. A shallow tree fitted on
        the source partitions a region that need not contain the target mass.
    """
    if n_source <= 1 or n_target <= 1:
        raise ValueError("n_source and n_target must be at least 2")
    if p < 2:
        raise ValueError("p must be at least 2")
    rng = get_rng(seed)
    beta = np.zeros(p)
    beta[0] = 1.1
    beta[1] = 0.4
    mean_source = np.zeros(p)
    mean_target = np.zeros(p)
    mean_target[0] = float(shift)
    source = _draw_world(n_source, mean_source, beta, rng, world="source")
    target = _draw_world(n_target, mean_target, beta, rng, world="target")
    return ShiftPair(source=source, target=target)
