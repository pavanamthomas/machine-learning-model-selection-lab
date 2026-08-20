"""Common container for a supervised draw from a documented DGP.

The bundle carries the design matrix, the label, and the ground-truth roles
of each column. Roles exist so a correct experiment can drop sentinels and
so tests can name which columns are informative.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray

Role = str


@dataclass(frozen=True)
class SupervisedBundle:
    """A finite sample from a known data-generating process.

    Parameters
    ----------
    X
        Feature frame. Column names are stable identifiers.
    y
        Binary labels in {0, 1} unless a DGP documents otherwise.
    roles
        Map from column name to one of: ``informative``, ``noise``,
        ``proxy``, ``group``, ``time``, ``categorical``, ``future_sentinel``.
    groups
        Entity identifiers aligned with rows, or None.
    time
        Time index aligned with rows, or None. Larger means later.
    truth
        Scalar parameters of the DGP (coefficients, prevalence, shift, ...).
    """

    X: pd.DataFrame
    y: NDArray[np.int_]
    roles: dict[str, Role]
    groups: NDArray[np.int_] | None = None
    time: NDArray[np.int_] | None = None
    truth: dict[str, float | int | str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.X)
        if self.y.shape[0] != n:
            raise ValueError("y must have one entry per row of X")
        if self.groups is not None and self.groups.shape[0] != n:
            raise ValueError("groups must have one entry per row of X")
        if self.time is not None and self.time.shape[0] != n:
            raise ValueError("time must have one entry per row of X")
        missing = set(self.X.columns) - set(self.roles)
        if missing:
            raise ValueError(f"roles missing for columns: {sorted(missing)}")

    @property
    def n(self) -> int:
        return int(len(self.X))

    def columns_with_role(self, role: Role) -> list[str]:
        return [name for name, value in self.roles.items() if value == role]

    def drop_roles(self, *drop: Role) -> SupervisedBundle:
        keep = [c for c in self.X.columns if self.roles[c] not in drop]
        return SupervisedBundle(
            X=self.X.loc[:, keep].copy(),
            y=np.asarray(self.y, dtype=int),
            roles={k: v for k, v in self.roles.items() if k in keep},
            groups=None if self.groups is None else np.asarray(self.groups, dtype=int),
            time=None if self.time is None else np.asarray(self.time, dtype=int),
            truth=dict(self.truth),
        )

    def numeric_matrix(self, columns: list[str] | None = None) -> NDArray[np.float64]:
        cols = columns if columns is not None else list(self.X.columns)
        return self.X.loc[:, cols].to_numpy(dtype=float)


FUTURE_SENTINEL = "post_outcome_score"
GROUP_COL = "entity_id"
TIME_COL = "t"
