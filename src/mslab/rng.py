"""Shared random-number construction.

Problem
    Monte Carlo experiments need a single, inspectable source of randomness.
Assumptions
    Callers either pass an integer seed, an existing Generator, or None.
Why this method
    ``numpy.random.Generator`` is the current NumPy bit-generator API and
    avoids hidden global state from ``np.random.seed``.
Alternative
    A global RandomState, or passing seeds into every leaf function.
What can go wrong
    Re-using one Generator across two arms that were meant to be independent
    couples their draws. Using ``None`` in a test makes the test non-deterministic.
Independent check
    ``tests/test_reproducibility.py``: the same integer seed yields identical
    experiment scores.
Can conclude
    A seed uniquely determines the draw sequence of a freshly built Generator.
Cannot conclude
    Bit-for-bit identity across NumPy versions is not guaranteed by this helper.
"""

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
