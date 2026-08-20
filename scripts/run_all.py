"""Run the laboratory demonstrations and write figures and a summary table.

All numerical results printed here are simulations under known DGPs.
They are not empirical findings about a real population.

Usage, from the repository root::

    python scripts/run_all.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mslab.dgp.correlated_predictors import correlated_predictors_dgp
from mslab.dgp.imbalanced import imbalanced_dgp
from mslab.dgp.noise_features import noise_features_dgp
from mslab.experiments import run_all_experiments
from mslab.experiments._scores import positive_scores
from mslab.importance.permutation import permutation_rank_stability
from mslab.models.catalogue import make_estimator
from mslab.plots import (
    plot_imbalance_bars,
    plot_importance_stability,
    plot_naive_vs_correct,
    plot_reliability,
)
from mslab.rng import DEFAULT_SEED
from mslab.validation.designs import holdout_indices


def _print_header(title: str) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def main() -> None:
    fig_dir = ROOT / "outputs" / "figures"
    tab_dir = ROOT / "outputs" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    _print_header("Closed-form identities (not Monte Carlo)")
    prevalence = 0.05
    print(f"Majority classifier, prevalence={prevalence}: expected accuracy = {1.0 - prevalence:.2f}, recall = 0.")
    print("That identity is why accuracy is the wrong headline metric on the imbalanced DGP.")

    _print_header("Ten experiments (seed 2026)")
    results = run_all_experiments(seed=DEFAULT_SEED)
    rows: list[dict[str, object]] = []
    for result in results:
        print()
        print(f"{result.experiment}")
        print(f"  invalid workflow : {result.naive_score:.4f}")
        print(f"  matching design  : {result.correct_score:.4f}")
        print(f"  metric           : {result.metric}")
        print(f"  what failed      : {result.what_failed}")
        row: dict[str, object] = {
            "experiment": result.experiment,
            "naive_score": result.naive_score,
            "correct_score": result.correct_score,
            "metric": result.metric,
            "seed": result.seed,
        }
        for key, value in result.diagnostics.items():
            row[key] = value
        rows.append(row)

    plot_naive_vs_correct(results, fig_dir / "naive_vs_correct.png")

    imb = next(r for r in results if r.experiment == "class_imbalance")
    plot_imbalance_bars(
        majority_accuracy=imb.naive_score,
        majority_recall=float(imb.diagnostics["majority_recall"]),
        logistic_pr_auc=float(imb.diagnostics["logistic_pr_auc"]),
        path=fig_dir / "imbalance_metrics.png",
    )

    cal = next(r for r in results if r.experiment == "calibration_vs_discrimination")
    bundle = noise_features_dgp(n=800, n_informative=4, n_noise=6, signal_scale=1.3, seed=DEFAULT_SEED)
    y = bundle.y
    X = bundle.numeric_matrix()
    train_idx, test_idx = holdout_indices(bundle.n, test_size=0.35, stratify=y, seed=DEFAULT_SEED)
    forest = make_estimator("random_forest", seed=DEFAULT_SEED)
    forest.fit(X[train_idx], y[train_idx])
    plot_reliability(
        y[test_idx],
        positive_scores(forest, X[test_idx]),
        path=fig_dir / "reliability_forest.png",
        title="Random forest reliability (holdout). Ranking skill is not calibration.",
    )
    print()
    print(
        "Calibration diagnostics (forest): "
        f"ROC-AUC={cal.diagnostics['rf_roc_auc']:.3f}, "
        f"ECE={cal.diagnostics['rf_ece']:.3f}, "
        f"Brier={cal.diagnostics['rf_brier']:.3f}. "
        f"ECE of true Bernoulli probabilities={cal.diagnostics['ece_perfectly_calibrated_draws']:.3f}; "
        f"overconfident 0.01/0.99 map={cal.diagnostics['ece_overconfident_map']:.3f}."
    )

    correlated = correlated_predictors_dgp(n=420, rho=0.95, seed=DEFAULT_SEED)
    forest_i = make_estimator("random_forest", seed=DEFAULT_SEED)
    forest_i.fit(correlated.numeric_matrix(), correlated.y)
    stability = permutation_rank_stability(
        forest_i,
        correlated.numeric_matrix(),
        correlated.y,
        list(correlated.X.columns),
        n_resamples=8,
        sample_frac=0.75,
        seed=DEFAULT_SEED,
    )
    plot_importance_stability(stability, fig_dir / "importance_stability.png")

    _print_header("Imbalanced DGP: majority classifier identity on a draw")
    rare = imbalanced_dgp(n=2500, prevalence=0.05, seed=DEFAULT_SEED)
    print(f"Draw prevalence = {rare.y.mean():.4f} (design prevalence = 0.05)")
    print(f"Majority accuracy on the experiment holdout = {imb.naive_score:.4f}")
    print(f"Majority recall on the experiment holdout  = {imb.diagnostics['majority_recall']:.4f}")

    summary = pd.DataFrame(rows)
    out_csv = tab_dir / "run_summary.csv"
    summary.to_csv(out_csv, index=False)
    print()
    print(f"Wrote {out_csv.relative_to(ROOT)}")
    print(f"Wrote figures under {fig_dir.relative_to(ROOT)}")
    print("Done.")


if __name__ == "__main__":
    main()
