"""Tune and screen using the same rows that are later called the test set.

Two error locations, both data snooping:
1. Absolute correlations with y are computed on the full sample; the top
   columns are kept; logistic is scored on those same rows.
2. A regularisation grid is scored on the holdout and the best holdout
   number is reported (test-set tuning).

The matching procedure splits first, screens and tunes on training rows
only, and reports the untouched holdout once.

Justified model: logistic.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from mslab.dgp.noise_features import noise_features_dgp
from mslab.experiments._scores import positive_scores
from mslab.experiments.result import ExperimentResult
from mslab.models.catalogue import estimators_for
from mslab.rng import DEFAULT_SEED
from mslab.validation.designs import holdout_indices


def _column_abs_corr(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    yv = y.astype(float)
    yv = yv - yv.mean()
    xc = X - X.mean(axis=0, keepdims=True)
    denom = np.sqrt((xc**2).sum(axis=0) * (yv @ yv))
    denom = np.where(denom == 0.0, np.nan, denom)
    return np.abs(xc.T @ yv) / denom


def run_data_snooping(
    n: int = 180,
    n_informative: int = 3,
    n_noise: int = 36,
    k_keep: int = 8,
    seed: int = DEFAULT_SEED,
) -> ExperimentResult:
    if estimators_for("data_snooping") != ("logistic",):
        raise RuntimeError("this experiment is specified for logistic only")
    bundle = noise_features_dgp(
        n=n,
        n_informative=n_informative,
        n_noise=n_noise,
        signal_scale=0.7,
        seed=seed,
    )
    X = bundle.numeric_matrix()
    y = np.asarray(bundle.y, dtype=int)

    corr_all = _column_abs_corr(X, y)
    top_all = np.argsort(np.nan_to_num(corr_all, nan=-1.0))[-k_keep:]
    scaler_all = StandardScaler().fit(X[:, top_all])
    Xs_all = scaler_all.transform(X[:, top_all])
    clf_all = LogisticRegression(max_iter=2000, solver="lbfgs", random_state=seed)
    clf_all.fit(Xs_all, y)
    naive_same_rows = float(roc_auc_score(y, positive_scores(clf_all, Xs_all)))

    train_idx, test_idx = holdout_indices(bundle.n, test_size=0.3, stratify=y, seed=seed)
    # invalid: peek at full-sample correlations, then score the test rows
    clf_peek = LogisticRegression(max_iter=2000, solver="lbfgs", random_state=seed)
    scaler_peek = StandardScaler().fit(X[train_idx][:, top_all])
    clf_peek.fit(scaler_peek.transform(X[train_idx][:, top_all]), y[train_idx])
    peek_test = float(
        roc_auc_score(
            y[test_idx],
            positive_scores(clf_peek, scaler_peek.transform(X[test_idx][:, top_all])),
        )
    )

    # correct feature set: correlations on train only
    corr_train = _column_abs_corr(X[train_idx], y[train_idx])
    top_train = np.argsort(np.nan_to_num(corr_train, nan=-1.0))[-k_keep:]

    # invalid: tune C on the test set, using columns chosen on the training rows
    C_grid = np.logspace(-2, 2, 9)
    test_tuned = []
    for C in C_grid:
        clf = LogisticRegression(C=float(C), max_iter=2000, solver="lbfgs", random_state=seed)
        scaler = StandardScaler().fit(X[train_idx][:, top_train])
        clf.fit(scaler.transform(X[train_idx][:, top_train]), y[train_idx])
        test_tuned.append(
            float(
                roc_auc_score(
                    y[test_idx],
                    positive_scores(clf, scaler.transform(X[test_idx][:, top_train])),
                )
            )
        )
    naive_test_tuned = float(np.max(test_tuned))
    scaler_ok = StandardScaler().fit(X[train_idx][:, top_train])
    clf_ok = LogisticRegression(max_iter=2000, solver="lbfgs", random_state=seed)
    clf_ok.fit(scaler_ok.transform(X[train_idx][:, top_train]), y[train_idx])
    correct = float(
        roc_auc_score(
            y[test_idx],
            positive_scores(clf_ok, scaler_ok.transform(X[test_idx][:, top_train])),
        )
    )

    return ExperimentResult(
        experiment="data_snooping",
        naive_score=naive_same_rows,
        correct_score=correct,
        metric="roc_auc",
        what_failed=(
            "Features were ranked by full-sample correlation with y and the "
            "model was scored on the same rows. A second invalid path tuned C "
            "on the holdout and kept the best holdout AUC. The matching path "
            "ranks columns on the training rows only and reports one untouched "
            "holdout score."
        ),
        diagnostics={
            "peek_then_holdout_auc": peek_test,
            "test_tuned_auc": naive_test_tuned,
            "n_noise_selected_full_sample": float(
                sum(1 for i in top_all if bundle.X.columns[i].startswith("x_noise_"))
            ),
            "n_noise_selected_train": float(
                sum(1 for i in top_train if bundle.X.columns[i].startswith("x_noise_"))
            ),
        },
        seed=seed,
    )
