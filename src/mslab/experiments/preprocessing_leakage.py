"""Fit the preprocessor on all rows, then split. Supervised selection sees test labels.

The leak is located at ``SelectKBest.fit`` / ``StandardScaler.fit`` on the
full design matrix, *before* ``holdout_indices``. The matching procedure
splits first and fits the same pipeline on the training rows only.

Justified model: logistic regression (correctly specified on the signal
block of ``noise_features_dgp``).
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from mslab.dgp.noise_features import noise_features_dgp
from mslab.experiments.result import ExperimentResult
from mslab.experiments._scores import positive_scores
from mslab.models.catalogue import estimators_for
from mslab.preprocess.pipelines import (
    fit_preprocessor_on_full_frame,
    fit_preprocessor_on_train,
    punch_missing,
)
from mslab.rng import DEFAULT_SEED
from mslab.validation.designs import holdout_indices


def run_preprocessing_leakage(
    n: int = 200,
    n_informative: int = 3,
    n_noise: int = 40,
    k_best: int = 8,
    seed: int = DEFAULT_SEED,
) -> ExperimentResult:
    if estimators_for("preprocessing_leakage") != ("logistic",):
        raise RuntimeError("this experiment is specified for logistic only")
    bundle = noise_features_dgp(
        n=n,
        n_informative=n_informative,
        n_noise=n_noise,
        signal_scale=0.85,
        seed=seed,
    )
    frame = punch_missing(bundle.X, fraction=0.1, seed=seed)
    y = np.asarray(bundle.y, dtype=int)
    train_idx, test_idx = holdout_indices(bundle.n, test_size=0.3, stratify=y, seed=seed)

    leaky = fit_preprocessor_on_full_frame(frame, y, k_best=k_best)
    X_leaky = leaky.pipeline.transform(frame)
    clf_naive = LogisticRegression(max_iter=2000, solver="lbfgs", random_state=seed)
    clf_naive.fit(X_leaky[train_idx], y[train_idx])
    naive_auc = float(roc_auc_score(y[test_idx], positive_scores(clf_naive, X_leaky[test_idx])))

    correct_pre = fit_preprocessor_on_train(frame.iloc[train_idx], y[train_idx], k_best=k_best)
    X_train = correct_pre.pipeline.transform(frame.iloc[train_idx])
    X_test = correct_pre.pipeline.transform(frame.iloc[test_idx])
    clf_ok = LogisticRegression(max_iter=2000, solver="lbfgs", random_state=seed)
    clf_ok.fit(X_train, y[train_idx])
    correct_auc = float(roc_auc_score(y[test_idx], positive_scores(clf_ok, X_test)))

    full_mean0 = float(np.nanmean(frame.iloc[:, 0].to_numpy(dtype=float)))
    train_mean0 = float(np.nanmean(frame.iloc[train_idx, 0].to_numpy(dtype=float)))
    leaky_scaler = float(leaky.scaler_means[0]) if leaky.scaler_means is not None else float("nan")
    train_scaler = (
        float(correct_pre.scaler_means[0]) if correct_pre.scaler_means is not None else float("nan")
    )

    return ExperimentResult(
        experiment="preprocessing_leakage",
        naive_score=naive_auc,
        correct_score=correct_auc,
        metric="roc_auc",
        what_failed=(
            "StandardScaler and SelectKBest were fitted on all rows, including "
            "the rows later called 'test' and their labels. The holdout AUC "
            "therefore uses a feature set chosen with test-label information. "
            "The matching procedure splits first; the same transformer chain "
            "sees only training rows."
        ),
        diagnostics={
            "leaky_scaler_mean0": leaky_scaler,
            "train_scaler_mean0": train_scaler,
            "full_data_mean0": full_mean0,
            "train_data_mean0": train_mean0,
            "n_train": float(len(train_idx)),
            "n_test": float(len(test_idx)),
            "k_best": float(k_best),
        },
        seed=seed,
    )
