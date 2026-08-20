"""Interaction and quadratic terms in the index.

Problem
    A main-effects linear model is misspecified when the DGP is an
    interaction. The generator exists so a later check can name that
    misspecification rather than calling a linear fit “the model”.
Assumptions
    Rows are iid. The index is ``x1*x2 + 0.8*x3^2``. Remaining columns
    are independent noise.
Why this method
    A known polynomial keeps the Bayes rule simple without requiring a
    large simulation to describe the regression function.
Alternative
    A XOR-like two-cluster DGP, or a Gaussian process draw.
What can go wrong
    Linear models can still predict better than chance if marginals of
    ``x3^2`` correlate with y. That is approximation, not recovery of
    the interaction.
Independent check
    The ``truth`` field records the structural terms. Tests that need a
    nonlinear DGP should read those terms rather than inferring them.
Can conclude
    Under this DGP, the interaction ``x1*x2`` is in the index.
Cannot conclude
    That a tree that predicts well has recovered that interaction as a
    scientific object.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mslab.dgp.base import SupervisedBundle
from mslab.rng import DEFAULT_SEED, get_rng


def interactions_nonlinear_dgp(
    n: int = 360,
    n_noise: int = 6,
    seed: int | np.random.Generator | None = DEFAULT_SEED,
) -> SupervisedBundle:
    """Binary labels from an interaction plus a quadratic term.

    Ground truth
        ``P(y=1|x) = sigmoid(1.3*x1*x2 + 0.8*x3^2 - 0.4)``.
        Columns ``x_noise_*`` are independent of the index.
    """
    if n <= 1:
        raise ValueError("n must be at least 2")
    rng = get_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    noise = rng.normal(size=(n, n_noise))
    logits = 1.3 * x1 * x2 + 0.8 * (x3**2) - 0.4
    prob = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n) < prob).astype(int)
    data = {"x1": x1, "x2": x2, "x3": x3}
    roles = {"x1": "informative", "x2": "informative", "x3": "informative"}
    for j in range(n_noise):
        name = f"x_noise_{j}"
        data[name] = noise[:, j]
        roles[name] = "noise"
    return SupervisedBundle(
        X=pd.DataFrame(data),
        y=y,
        roles=roles,
        truth={"interaction": "x1*x2", "quadratic": "x3^2"},
    )
