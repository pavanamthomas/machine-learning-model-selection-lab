"""Preprocessing must be fitted on training rows, not on the full frame."""

from __future__ import annotations

import numpy as np

from mslab.dgp.noise_features import noise_features_dgp
from mslab.experiments.preprocessing_leakage import run_preprocessing_leakage
from mslab.preprocess.pipelines import (
    fit_preprocessor_on_full_frame,
    fit_preprocessor_on_train,
    punch_missing,
)
from mslab.validation.designs import holdout_indices


def test_leaky_scaler_matches_full_sample_not_training_fold() -> None:
    bundle = noise_features_dgp(n=160, n_informative=3, n_noise=8, seed=2026)
    frame = punch_missing(bundle.X, fraction=0.15, seed=2026)
    y = bundle.y
    train_idx, test_idx = holdout_indices(bundle.n, test_size=0.3, stratify=y, seed=2026)
    leaky = fit_preprocessor_on_full_frame(frame, y, k_best=4)
    train_only = fit_preprocessor_on_train(frame.iloc[train_idx], y[train_idx], k_best=4)
    assert leaky.scaler_means is not None
    assert train_only.scaler_means is not None
    assert leaky.scaler_means.shape == train_only.scaler_means.shape
    assert not np.allclose(leaky.scaler_means, train_only.scaler_means)
    # The leaky scaler is a function of every row, including test_idx.
    assert test_idx.size > 0
    full_again = fit_preprocessor_on_full_frame(frame, y, k_best=4)
    np.testing.assert_allclose(leaky.scaler_means, full_again.scaler_means)


def test_leaky_selectkbest_f_scores_equal_full_sample_f_classif() -> None:
    """The leak is test labels entering SelectKBest, not merely a larger AUC.

    Leaky F-scores equal ``f_classif`` on the full transformed matrix.
    Train-only F-scores equal ``f_classif`` on the training fold. Those
    two score vectors are not the same object. Holdout AUC can move by a
    small amount on this DGP; this identity does not.
    """
    from sklearn.feature_selection import f_classif

    bundle = noise_features_dgp(n=160, n_informative=3, n_noise=8, seed=2026)
    frame = punch_missing(bundle.X, fraction=0.15, seed=2026)
    y = bundle.y
    train_idx, _ = holdout_indices(bundle.n, test_size=0.3, stratify=y, seed=2026)
    leaky = fit_preprocessor_on_full_frame(frame, y, k_best=4)
    train_only = fit_preprocessor_on_train(frame.iloc[train_idx], y[train_idx], k_best=4)
    x_full = leaky.pipeline.named_steps["pre"].transform(frame)
    scores_full, _ = f_classif(x_full, y)
    np.testing.assert_allclose(leaky.pipeline.named_steps["select"].scores_, scores_full)
    x_train = train_only.pipeline.named_steps["pre"].transform(frame.iloc[train_idx])
    scores_train, _ = f_classif(x_train, y[train_idx])
    np.testing.assert_allclose(train_only.pipeline.named_steps["select"].scores_, scores_train)
    assert not np.allclose(scores_full, scores_train)


def test_preprocessing_leakage_inflates_holdout_auc() -> None:
    result = run_preprocessing_leakage(seed=2026)
    assert result.naive_score > result.correct_score
    assert result.diagnostics["leaky_scaler_mean0"] != result.diagnostics["train_scaler_mean0"]
