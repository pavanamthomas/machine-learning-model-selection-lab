"""Coefficient / impurity ranks versus permutation importance.

Problem
    Model-internal ranks (absolute coefficients, mean impurity decrease)
    are often read as “which variables matter”. Under correlation those
    ranks are unstable, and neither they nor permutation importance are
    causal effects.
Assumptions
    The fitted estimator has either ``coef_``, ``feature_importances_``,
    or both. Permutation shuffles one column at a time on a held-out
    array and measures the drop in a scoring function.
Why this method
    Permutation importance is model-agnostic and uses a named metric.
    It is enough to show that internal ranks and permutation ranks
    disagree, and that both move when a correlated proxy is present.
    SHAP is not used: it would add a stack without repairing the
    identification problem.
Alternative
    Conditional permutation, leave-one-covariate-out refits, or a
    structural probe on a DGP where the coefficient is known.
What can go wrong
    Unconditional permutation attributes shared signal to whichever
    correlated column is shuffled first. Impurity importance prefers
    high-cardinality numeric splits. Coefficient signs flip under
    collinearity.
Independent check
    On the noise-features DGP, mean permutation importance of informative
    columns exceeds that of noise columns. On the correlated DGP, ranks
    of the proxy pair are unstable across resamples.
Can conclude
    A large permutation drop means the *fitted predictor* uses that
    column, on the chosen metric and sample. That is not a causal
    effect of intervening on the column.
Cannot conclude
    Causal importance, unique attribution under correlation, or that a
    low-importance column is irrelevant in the DGP.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

from mslab.rng import DEFAULT_SEED, get_rng


def _predict_score(estimator: BaseEstimator, X: NDArray[np.float64]) -> NDArray[np.float64]:
    if hasattr(estimator, "predict_proba"):
        return np.asarray(estimator.predict_proba(X)[:, 1], dtype=float)
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(X), dtype=float)
    return np.asarray(estimator.predict(X), dtype=float)


def internal_ranks(estimator: BaseEstimator, feature_names: list[str]) -> pd.DataFrame:
    """Absolute coefficient or impurity decrease. Not a causal ranking."""
    rows: list[dict[str, object]] = []
    if hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=float).reshape(-1)
        if coef.size != len(feature_names):
            raise ValueError("coef_ length does not match feature names")
        for name, value in zip(feature_names, coef):
            rows.append({"feature": name, "kind": "abs_coef", "value": float(abs(value))})
    if hasattr(estimator, "feature_importances_"):
        imp = np.asarray(estimator.feature_importances_, dtype=float).reshape(-1)
        if imp.size != len(feature_names):
            raise ValueError("feature_importances_ length does not match feature names")
        for name, value in zip(feature_names, imp):
            rows.append({"feature": name, "kind": "impurity", "value": float(value)})
    if not rows:
        raise ValueError("estimator has neither coef_ nor feature_importances_")
    frame = pd.DataFrame(rows)
    frame["rank"] = frame.groupby("kind")["value"].rank(ascending=False, method="first")
    return frame


def permutation_ranks(
    estimator: BaseEstimator,
    X: NDArray[np.float64],
    y: NDArray[np.int_],
    feature_names: list[str],
    *,
    n_repeats: int = 8,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Unconditional permutation importance on the supplied arrays.

    This is not a causal effect. Under correlated columns the drop is
    not uniquely attributed.
    """
    result = permutation_importance(
        estimator,
        X,
        y,
        n_repeats=n_repeats,
        random_state=seed,
        scoring="roc_auc",
        n_jobs=1,
    )
    frame = pd.DataFrame(
        {
            "feature": feature_names,
            "kind": "permutation",
            "value": result.importances_mean,
            "std": result.importances_std,
        }
    )
    frame["rank"] = frame["value"].rank(ascending=False, method="first")
    return frame


@dataclass(frozen=True)
class ImportanceComparison:
    internal: pd.DataFrame
    permutation: pd.DataFrame
    rank_correlation_internal_vs_permutation: float


def compare_internal_and_permutation(
    estimator: BaseEstimator,
    X: NDArray[np.float64],
    y: NDArray[np.int_],
    feature_names: list[str],
    *,
    seed: int = DEFAULT_SEED,
) -> ImportanceComparison:
    internal = internal_ranks(estimator, feature_names)
    perm = permutation_ranks(estimator, X, y, feature_names, seed=seed)
    # Compare impurity or coef against permutation on the shared features
    kind = "impurity" if "impurity" in set(internal["kind"]) else "abs_coef"
    left = internal.loc[internal["kind"] == kind, ["feature", "rank"]].set_index("feature")["rank"]
    right = perm.set_index("feature")["rank"]
    aligned = pd.concat([left, right], axis=1).dropna()
    aligned.columns = ["internal_rank", "perm_rank"]
    if len(aligned) < 3:
        corr = float("nan")
    else:
        corr = float(aligned["internal_rank"].corr(aligned["perm_rank"], method="spearman"))
    return ImportanceComparison(
        internal=internal,
        permutation=perm,
        rank_correlation_internal_vs_permutation=corr,
    )


def permutation_rank_stability(
    estimator: BaseEstimator,
    X: NDArray[np.float64],
    y: NDArray[np.int_],
    feature_names: list[str],
    *,
    n_resamples: int = 8,
    sample_frac: float = 0.8,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Permutation ranks on bootstrap-like subsamples. Instability is the point."""
    rng = get_rng(seed)
    n = X.shape[0]
    take = max(20, int(sample_frac * n))
    rows = []
    for r in range(n_resamples):
        idx = rng.choice(n, size=take, replace=True)
        fitted = clone(estimator)
        fitted.fit(X[idx], y[idx])
        # score on the out-of-bag-ish complement when possible
        unused = np.setdiff1d(np.arange(n), np.unique(idx), assume_unique=False)
        eval_idx = unused if unused.size >= 20 else idx
        perm = permutation_ranks(
            fitted,
            X[eval_idx],
            y[eval_idx],
            feature_names,
            n_repeats=4,
            seed=seed + r,
        )
        for _, row in perm.iterrows():
            rows.append(
                {
                    "resample": r,
                    "feature": row["feature"],
                    "rank": float(row["rank"]),
                    "value": float(row["value"]),
                }
            )
    return pd.DataFrame(rows)


def roc_auc_or_nan(y: NDArray[np.int_], scores: NDArray[np.float64]) -> float:
    if np.unique(y).size < 2:
        return float("nan")
    return float(roc_auc_score(y, scores))
