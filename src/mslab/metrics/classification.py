"""Binary classification metrics, including calibration.

Problem
    Accuracy, ranking metrics, and probability metrics answer different
    questions. Quoting one as if it were the others is a common source of
    apparently excellent performance.
Assumptions
    Labels are in {0, 1}. Scores are in [0, 1] when a probability metric
    is requested. Undefined ratios (zero denominator) return NaN.
Why this method
    Confusion-matrix denominators are written out so recall is not confused
    with accuracy. ECE is the weighted absolute gap between bin confidence
    and bin accuracy. Statsmodels supplies a logistic calibration slope
    (Cox recalibration) as a second check.
Alternative
    Proper scoring rules beyond Brier and log loss; kernel calibration
    estimators; decision-theoretic costs.
What can go wrong
    ROC-AUC can be high while probabilities are unusable. PR-AUC is
    prevalence-dependent. ECE depends on the binning.
Independent check
    Known confusion tables; majority classifier on the imbalanced DGP;
    ECE near 0 for true Bernoulli probabilities and larger for an
    overconfident map of those probabilities.
Can conclude
    The numbers are the named functionals of (y, scores) on the supplied
    arrays.
Cannot conclude
    Causal effect, operational value, or that a calibrated model is
    correctly specified.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.calibration import calibration_curve


@dataclass(frozen=True)
class ConfusionCounts:
    tn: int
    fp: int
    fn: int
    tp: int

    @property
    def n(self) -> int:
        return self.tn + self.fp + self.fn + self.tp


def confusion_counts(y_true: ArrayLike, y_pred: ArrayLike) -> ConfusionCounts:
    y = np.asarray(y_true, dtype=int).reshape(-1)
    p = np.asarray(y_pred, dtype=int).reshape(-1)
    if y.size != p.size:
        raise ValueError("y_true and y_pred must have the same length")
    if set(np.unique(y)).difference({0, 1}) or set(np.unique(p)).difference({0, 1}):
        raise ValueError("labels must be in {0, 1}")
    tn = int(np.sum((y == 0) & (p == 0)))
    fp = int(np.sum((y == 0) & (p == 1)))
    fn = int(np.sum((y == 1) & (p == 0)))
    tp = int(np.sum((y == 1) & (p == 1)))
    return ConfusionCounts(tn=tn, fp=fp, fn=fn, tp=tp)


def metrics_from_counts(counts: ConfusionCounts) -> dict[str, float]:
    """Accuracy, precision, recall, specificity, F1. Zero denominators are NaN."""
    n = counts.n
    predicted_pos = counts.tp + counts.fp
    actual_pos = counts.tp + counts.fn
    actual_neg = counts.tn + counts.fp
    precision = counts.tp / predicted_pos if predicted_pos else float("nan")
    recall = counts.tp / actual_pos if actual_pos else float("nan")
    specificity = counts.tn / actual_neg if actual_neg else float("nan")
    if np.isnan(precision) or np.isnan(recall) or (precision + recall) == 0:
        f1 = float("nan")
    else:
        f1 = 2.0 * precision * recall / (precision + recall)
    return {
        "accuracy": (counts.tp + counts.tn) / n if n else float("nan"),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "prevalence": actual_pos / n if n else float("nan"),
    }


def binary_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    return metrics_from_counts(confusion_counts(y_true, y_pred))


def predict_at_threshold(scores: ArrayLike, threshold: float = 0.5) -> NDArray[np.int_]:
    s = np.asarray(scores, dtype=float).reshape(-1)
    return (s >= threshold).astype(int)


def ranking_and_probability_metrics(y_true: ArrayLike, scores: ArrayLike) -> dict[str, float]:
    """ROC-AUC, PR-AUC, log loss, Brier. Scores are treated as probabilities."""
    y = np.asarray(y_true, dtype=int).reshape(-1)
    s = np.asarray(scores, dtype=float).reshape(-1)
    if y.size != s.size:
        raise ValueError("y_true and scores must have the same length")
    if y.min() == y.max():
        roc = float("nan")
        pr = float("nan")
    else:
        roc = float(roc_auc_score(y, s))
        pr = float(average_precision_score(y, s))
    # clip for log loss numerical safety; this is a scoring convention, not calibration
    s_clip = np.clip(s, 1e-15, 1.0 - 1e-15)
    return {
        "roc_auc": roc,
        "pr_auc": pr,
        "log_loss": float(log_loss(y, s_clip, labels=[0, 1])),
        "brier": float(brier_score_loss(y, s_clip)),
    }


def reliability_table(
    y_true: ArrayLike,
    scores: ArrayLike,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Binned mean predicted probability versus observed positive rate."""
    y = np.asarray(y_true, dtype=float).reshape(-1)
    s = np.asarray(scores, dtype=float).reshape(-1)
    if y.size != s.size:
        raise ValueError("y_true and scores must have the same length")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_id = np.clip(np.digitize(s, edges, right=True) - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = bin_id == b
        if not np.any(mask):
            continue
        rows.append(
            {
                "bin": b,
                "left": float(edges[b]),
                "right": float(edges[b + 1]),
                "n": int(mask.sum()),
                "mean_score": float(s[mask].mean()),
                "observed_rate": float(y[mask].mean()),
            }
        )
    return pd.DataFrame(rows)


def expected_calibration_error(
    y_true: ArrayLike,
    scores: ArrayLike,
    n_bins: int = 10,
) -> float:
    """ECE: sum over bins of (n_bin / n) * |accuracy - confidence|."""
    table = reliability_table(y_true, scores, n_bins=n_bins)
    y = np.asarray(y_true).reshape(-1)
    if table.empty:
        return float("nan")
    n = float(y.size)
    gaps = (table["n"] / n) * (table["mean_score"] - table["observed_rate"]).abs()
    return float(gaps.sum())


def calibration_curve_points(
    y_true: ArrayLike,
    scores: ArrayLike,
    n_bins: int = 10,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """sklearn calibration_curve: (mean predicted, fraction positive)."""
    y = np.asarray(y_true, dtype=int).reshape(-1)
    s = np.asarray(scores, dtype=float).reshape(-1)
    frac, mean_pred = calibration_curve(y, s, n_bins=n_bins, strategy="uniform")
    return np.asarray(mean_pred, dtype=float), np.asarray(frac, dtype=float)


def cox_calibration(y_true: ArrayLike, scores: ArrayLike) -> dict[str, float]:
    """Logistic recalibration: y ~ intercept + logit(score).

    Slope 1 and intercept 0 is the perfectly calibrated case in this
    parametric check. It is not a nonparametric guarantee.
    """
    y = np.asarray(y_true, dtype=float).reshape(-1)
    s = np.clip(np.asarray(scores, dtype=float).reshape(-1), 1e-6, 1.0 - 1e-6)
    logit = np.log(s / (1.0 - s))
    design = sm.add_constant(logit, has_constant="add")
    fit = sm.Logit(y, design).fit(disp=False)
    return {
        "intercept": float(fit.params[0]),
        "slope": float(fit.params[1]),
    }


def majority_classifier_metrics(y_true: ArrayLike) -> dict[str, float]:
    """Predict the majority class everywhere. Recall of the rare class is 0 if 1 is rare."""
    y = np.asarray(y_true, dtype=int).reshape(-1)
    if y.size == 0:
        raise ValueError("y_true is empty")
    majority = 1 if y.mean() >= 0.5 else 0
    pred = np.full_like(y, majority)
    return binary_metrics(y, pred)
