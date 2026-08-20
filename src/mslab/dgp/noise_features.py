"""Informative features mixed with irrelevant noise.

Problem
    A selector or model can look skilful by fitting chance correlations in
    noise columns. A controlled DGP with known signal columns is required
    before importance or selection claims are checked.
Assumptions
    Rows are iid. Labels are Bernoulli given a linear predictor on the
    informative block only. Noise columns are independent of y.
Why this method
    A logistic-index DGP makes the Bayes-optimal rule a logistic of the
    informative coordinates, so linear models are correctly specified for
    the signal block.
Alternative
    A sparse tree DGP, or a Gaussian-mixture class-conditional model.
What can go wrong
    If n is tiny and p is huge, even the informative coefficients are
    poorly estimated. If noise columns are accidentally correlated with
    the informative block, they are no longer irrelevant.
Independent check
    ``tests/test_informative_vs_noise.py``: permutation importance of the
    informative block exceeds that of the noise block.
Can conclude
    Under this DGP, columns labelled ``noise`` are independent of y given
    the informative block (they are generated independently).
Cannot conclude
    Real covariates labelled “noise” by a procedure are not thereby
    causally irrelevant.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mslab.dgp.base import SupervisedBundle
from mslab.rng import DEFAULT_SEED, get_rng


def noise_features_dgp(
    n: int = 240,
    n_informative: int = 4,
    n_noise: int = 24,
    signal_scale: float = 1.15,
    seed: int | np.random.Generator | None = DEFAULT_SEED,
) -> SupervisedBundle:
    """Draw binary labels from a sparse logistic index plus Gaussian noise features.

    Ground truth
        ``y | X ~ Bernoulli(sigmoid(X_inf @ beta))`` with ``beta`` equal to
        ``signal_scale`` on every informative coordinate. Noise columns are
        i.i.d. N(0, 1), independent of y and of the informative block.
    """
    if n <= 1:
        raise ValueError("n must be at least 2")
    if n_informative < 1:
        raise ValueError("n_informative must be at least 1")
    if n_noise < 1:
        raise ValueError("n_noise must be at least 1")
    rng = get_rng(seed)
    inf = rng.normal(size=(n, n_informative))
    noise = rng.normal(size=(n, n_noise))
    beta = np.full(n_informative, float(signal_scale))
    logits = inf @ beta
    prob = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n) < prob).astype(int)
    names_inf = [f"x_inf_{j}" for j in range(n_informative)]
    names_noise = [f"x_noise_{j}" for j in range(n_noise)]
    frame = pd.DataFrame(
        np.hstack([inf, noise]),
        columns=names_inf + names_noise,
    )
    roles = {name: "informative" for name in names_inf}
    roles.update({name: "noise" for name in names_noise})
    return SupervisedBundle(
        X=frame,
        y=y,
        roles=roles,
        truth={
            "n_informative": n_informative,
            "n_noise": n_noise,
            "signal_scale": float(signal_scale),
            "mean_prob": float(prob.mean()),
        },
    )
