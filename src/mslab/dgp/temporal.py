"""Time-indexed series with a trend, serial dependence, and a future sentinel.

Problem
    A shuffled split estimates interpolation risk, not forward risk. A
    column that is only known after the outcome is realised is not a
    legitimate feature at prediction time.
Assumptions
    Rows are ordered by ``t``. The sentinel ``post_outcome_score`` is a
    noisy copy of ``y`` and is labelled ``future_sentinel``.
Why this method
    A linear trend plus AR(1) in x makes random splits look better than
    a forward split, because the test rows are interpolated rather than
    extrapolated. The sentinel makes target leakage a named column.
Alternative
    A seasonal DGP, or a structural break at a known date.
What can go wrong
    If the trend is tiny and the sentinel is dropped, random and forward
    scores can agree. If the sentinel is left in, even TimeSeriesSplit
    leaks, because the column equals the current label.
Independent check
    ``tests/test_splits.py``: TimeSeriesSplit trains only on earlier times.
    The temporal-leakage experiment drops the sentinel on the correct path.
Can conclude
    The sentinel is not available at prediction time by construction.
Cannot conclude
    That TimeSeriesSplit is the right scheme for every horizon or for
    randomly sampled cross sections that happen to have a date column.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mslab.dgp.base import FUTURE_SENTINEL, TIME_COL, SupervisedBundle
from mslab.rng import DEFAULT_SEED, get_rng


def temporal_dgp(
    n: int = 220,
    ar: float = 0.75,
    trend: float = 0.018,
    beta: float = 0.9,
    shift_after: int | None = None,
    shift_size: float = 1.6,
    seed: int | np.random.Generator | None = DEFAULT_SEED,
) -> SupervisedBundle:
    """Ordered sample with AR(1) feature, linear trend in the index, optional level shift.

    Ground truth
        ``x_t = ar * x_{t-1} + e_t``.
        ``P(y_t=1) = sigmoid(beta * x_t + trend * t + shift * 1{t >= shift_after})``.
        ``post_outcome_score = y_t + N(0, 0.05^2)`` — known only after y is
        observed. It must not be used as a feature at time t.
    """
    if n <= 10:
        raise ValueError("n must be large enough for TimeSeriesSplit")
    if not 0.0 <= abs(ar) < 1.0:
        raise ValueError("ar must be a stationary AR(1) coefficient")
    rng = get_rng(seed)
    t = np.arange(n, dtype=int)
    x = np.zeros(n)
    x[0] = rng.normal()
    for i in range(1, n):
        x[i] = ar * x[i - 1] + rng.normal()
    shift = np.zeros(n)
    if shift_after is not None:
        if not 0 < shift_after < n:
            raise ValueError("shift_after must be an interior index")
        shift[t >= shift_after] = shift_size
    logits = beta * x + trend * t + shift
    prob = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n) < prob).astype(int)
    sentinel = y.astype(float) + rng.normal(scale=0.05, size=n)
    frame = pd.DataFrame(
        {
            TIME_COL: t,
            "x": x,
            FUTURE_SENTINEL: sentinel,
        }
    )
    return SupervisedBundle(
        X=frame,
        y=y,
        roles={TIME_COL: "time", "x": "informative", FUTURE_SENTINEL: "future_sentinel"},
        time=t,
        truth={
            "ar": float(ar),
            "trend": float(trend),
            "beta": float(beta),
            "shift_after": -1 if shift_after is None else int(shift_after),
            "shift_size": float(shift_size) if shift_after is not None else 0.0,
        },
    )
