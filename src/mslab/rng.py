"""Shared random-number construction.

Monte Carlo experiments need a single, inspectable source of randomness.

``tests/test_reproducibility.py``: the same integer seed yields identical experiment
scores."""

from __future__ import annotations

import numpy as np

DEFAULT_SEED = 2026


def get_rng(seed: int | np.random.Generator | None = DEFAULT_SEED) -> np.random.Generator:
    """Return a NumPy Generator.

    Parameters
    ----------
    seed
        Integer seed, an existing Generator, or ``None`` for draws from the
        OS entropy pool (not used in tests).
    """
    if isinstance(seed, np.random.Generator):
        return seed
    if seed is None:
        return np.random.default_rng()
    return np.random.default_rng(int(seed))
