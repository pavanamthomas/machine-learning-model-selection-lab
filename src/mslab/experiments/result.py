"""Shared result container for laboratory experiments."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ExperimentResult:
    """Naive versus scientifically matched evaluation of the same DGP.

    ``naive_score`` is the number an invalid workflow would quote.
    ``correct_score`` is the number under the matching design. They need
    not use the same metric; ``metric`` names the pair. Extra scalars
    live in ``diagnostics``. ``what_failed`` is one short prose paragraph.
    """

    experiment: str
    naive_score: float
    correct_score: float
    metric: str
    what_failed: str
    diagnostics: dict[str, float] = field(default_factory=dict)
    seed: int = 2026
