"""Impurity ranks versus permutation ranks under a correlated proxy.

The error is located at the *interpretation*: mean impurity decrease (or
a coefficient) is read as identifying which variable matters. On this DGP
``x2`` is a proxy and is not in the structural index. Permutation
importance is model-agnostic and still does not identify a cause; under
correlation it is unstable across resamples.

Justified model: random forest (impurity ranks are defined; the capacity
is enough to split on either of the correlated pair).
"""

from __future__ import annotations

import numpy as np

from mslab.dgp.correlated_predictors import correlated_predictors_dgp
from mslab.experiments.result import ExperimentResult
from mslab.importance.permutation import (
    compare_internal_and_permutation,
    permutation_rank_stability,
)
from mslab.models.catalogue import estimators_for, make_estimator
from mslab.rng import DEFAULT_SEED
from mslab.validation.designs import holdout_indices


def run_unstable_importance(
    n: int = 420,
    seed: int = DEFAULT_SEED,
) -> ExperimentResult:
    if estimators_for("unstable_importance") != ("random_forest",):
        raise RuntimeError("this experiment is specified for random_forest only")
    bundle = correlated_predictors_dgp(n=n, rho=0.95, seed=seed)
    names = list(bundle.X.columns)
    X = bundle.numeric_matrix()
    y = np.asarray(bundle.y, dtype=int)
    train_idx, test_idx = holdout_indices(bundle.n, test_size=0.3, stratify=y, seed=seed)

    forest = make_estimator("random_forest", seed=seed)
    forest.fit(X[train_idx], y[train_idx])
    comparison = compare_internal_and_permutation(
        forest, X[test_idx], y[test_idx], names, seed=seed
    )
    impurity = comparison.internal.loc[comparison.internal["kind"] == "impurity"]
    imp_map = {row["feature"]: float(row["value"]) for _, row in impurity.iterrows()}
    perm_map = {
        row["feature"]: float(row["value"]) for _, row in comparison.permutation.iterrows()
    }
    pair = imp_map["x1"] + imp_map["x2"]
    naive_share_proxy = imp_map["x2"] / pair if pair > 0 else float("nan")

    stability = permutation_rank_stability(
        forest, X, y, names, n_resamples=8, sample_frac=0.75, seed=seed
    )
    pivot = stability.pivot(index="resample", columns="feature", values="rank")
    flips = float((pivot["x2"] < pivot["x1"]).mean())
    rank_sd_x1 = float(pivot["x1"].std(ddof=1))
    rank_sd_x2 = float(pivot["x2"].std(ddof=1))

    what_failed = (
        "Impurity decrease assigned a large share of the correlated pair "
        f"to x2 ({naive_share_proxy:.2f} of the x1+x2 impurity), a proxy "
        "that is not in the structural index (beta_x2=0). Permutation "
        "importance is not a causal effect either"
        + (
            f": in {flips:.0%} of resamples the proxy outranked structural x1"
            if flips > 0
            else ", and it still does not recover a unique attribution under correlation"
        )
        + ". Neither ranking identifies an intervention effect."
    )
    return ExperimentResult(
        experiment="unstable_importance",
        naive_score=naive_share_proxy,
        correct_score=float(1.0 - flips),
        metric="proxy_impurity_share_vs_structural_rank_stability",
        what_failed=what_failed,
        diagnostics={
            "impurity_x1": imp_map["x1"],
            "impurity_x2": imp_map["x2"],
            "impurity_x3": imp_map["x3"],
            "impurity_x_noise": imp_map["x_noise"],
            "perm_x1": perm_map["x1"],
            "perm_x2": perm_map["x2"],
            "perm_x3": perm_map["x3"],
            "perm_x_noise": perm_map["x_noise"],
            "share_resamples_proxy_outranks_x1": flips,
            "rank_sd_x1": rank_sd_x1,
            "rank_sd_x2": rank_sd_x2,
            "internal_vs_perm_spearman": comparison.rank_correlation_internal_vs_permutation,
            "structural_beta_x2": 0.0,
        },
        seed=seed,
    )
