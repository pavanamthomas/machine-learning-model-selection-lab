"""Repeated measures: rows share an entity, so iid KFold is the wrong estimand.

Problem
    When several rows belong to the same entity, a random split places that
    entity on both sides of the cut. A model that has seen the entity can
    look as if it generalises to new entities.
Assumptions
    Groups are exchangeable. Within a group, rows share a random intercept.
    The scientific target is prediction for an unseen entity.
Why this method
    A Gaussian random intercept plus a weak individual-level feature is
    enough for one-hot entity codes (or flexible models) to memorise groups.
Alternative
    A hierarchical GLM draw, or a spatial cluster DGP.
What can go wrong
    If the random intercept is weak, random KFold and GroupKFold scores
    nearly agree and the demonstration does not bite. If group is omitted
    from the feature set and the model is linear in x only, leakage is
    smaller.
Independent check
    ``tests/test_splits.py``: GroupKFold never shares a group across the
    cut. The entity-leakage experiment reports a score gap.
Can conclude
    Under this DGP, iid KFold estimates a different estimand (risk for a
    new row from a possibly seen entity) than GroupKFold (risk for a new
    entity).
Cannot conclude
    That GroupKFold is the right split for every clustered dataset. The
    estimand has to be named first.
"""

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
