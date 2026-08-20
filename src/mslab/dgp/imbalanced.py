"""Low-prevalence binary labels.

Problem
    Accuracy equals 1 minus prevalence for a majority classifier. On a rare
    class that number looks excellent while recall is identically zero.
Assumptions
    Rows are iid. Labels are Bernoulli(prevalence). A weak one-dimensional
    mean shift distinguishes the rare class.
Why this method
    Prevalence is a known scalar, so majority accuracy has a closed form
    in expectation: ``1 - prevalence``.
Alternative
    A cost-sensitive DGP with an explicit loss, or a ranking DGP.
What can go wrong
    If prevalence is not small, accuracy is no longer a trap. If the
    mean shift is huge, even a default 0.5 logistic recovers recall.
Independent check
    ``tests/test_imbalance.py``: majority accuracy is high and recall is 0.
Can conclude
    Under this DGP, quoting accuracy without recall (or PR-AUC) conceals
    a classifier that never predicts the rare class.
Cannot conclude
    A medically or operationally correct threshold. That requires costs
    this laboratory does not supply.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mslab.dgp.base import SupervisedBundle
from mslab.rng import DEFAULT_SEED, get_rng


def imbalanced_dgp(
    n: int = 2500,
    prevalence: float = 0.05,
    separation: float = 0.9,
    n_noise: int = 3,
    seed: int | np.random.Generator | None = DEFAULT_SEED,
) -> SupervisedBundle:
    """Rare-event labels with a modest shift on one informative coordinate.

    Ground truth
        ``y ~ Bernoulli(prevalence)`` (not generated from x; x is shifted
        given y). This is a class-conditional Gaussian, not a logistic
        index. Expected majority-class accuracy is ``1 - prevalence``.
    """
    if n <= 1:
        raise ValueError("n must be at least 2")
    if not 0.0 < prevalence < 1.0:
        raise ValueError("prevalence must lie in (0, 1)")
    rng = get_rng(seed)
    y = (rng.random(n) < prevalence).astype(int)
    x = rng.normal(loc=separation * y, scale=1.0, size=n)
    noise = rng.normal(size=(n, n_noise))
    data = {"x": x}
    roles = {"x": "informative"}
    for j in range(n_noise):
        name = f"x_noise_{j}"
        data[name] = noise[:, j]
        roles[name] = "noise"
    return SupervisedBundle(
        X=pd.DataFrame(data),
        y=y,
        roles=roles,
        truth={"prevalence": float(prevalence), "separation": float(separation)},
    )
