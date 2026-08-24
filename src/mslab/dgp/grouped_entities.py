"""Repeated measures: rows share an entity, so iid KFold is the wrong estimand.

When several rows belong to the same entity, a random split places that entity on both
sides of the cut. A model that has seen the entity can look as if it generalises to new
entities.

``tests/test_splits.py``: GroupKFold never shares a group across the cut."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mslab.dgp.base import GROUP_COL, SupervisedBundle
from mslab.rng import DEFAULT_SEED, get_rng


def grouped_entities_dgp(
    n_groups: int = 16,
    n_per_group: int = 12,
    intercept_sd: float = 2.2,
    beta: float = 0.45,
    seed: int | np.random.Generator | None = DEFAULT_SEED,
) -> SupervisedBundle:
    """Repeated measures with a large group intercept and a weak row-level signal.

    Ground truth
        ``alpha_g ~ N(0, intercept_sd^2)``.
        ``x_{ig} ~ N(0,1)``.
        ``P(y=1 | g, x) = sigmoid(alpha_g + beta * x)``.
        ``entity_id`` is a categorical column. It identifies the group; it
        is not a causal variable.
    """
    if n_groups < 4:
        raise ValueError("n_groups must be at least 4 so GroupKFold is defined")
    if n_per_group < 2:
        raise ValueError("n_per_group must be at least 2")
    rng = get_rng(seed)
    groups = np.repeat(np.arange(n_groups, dtype=int), n_per_group)
    n = int(groups.size)
    alpha = rng.normal(loc=0.0, scale=intercept_sd, size=n_groups)
    x = rng.normal(size=n)
    logits = alpha[groups] + beta * x
    prob = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n) < prob).astype(int)
    frame = pd.DataFrame({GROUP_COL: groups.astype(str), "x": x})
    return SupervisedBundle(
        X=frame,
        y=y,
        roles={GROUP_COL: "group", "x": "informative"},
        groups=groups,
        truth={
            "n_groups": n_groups,
            "n_per_group": n_per_group,
            "intercept_sd": float(intercept_sd),
            "beta": float(beta),
        },
    )
