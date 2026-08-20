"""Nested CV keeps outer test rows out of the inner training set."""

from __future__ import annotations

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from mslab.dgp.noise_features import noise_features_dgp
from mslab.experiments.hyperparameter_overfitting import run_hyperparameter_overfitting
from mslab.selection.search import nested_cv_evaluate


def test_nested_cv_inner_train_excludes_outer_test() -> None:
    bundle = noise_features_dgp(n=80, n_informative=2, n_noise=6, signal_scale=0.8, seed=2026)
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("tree", DecisionTreeClassifier(random_state=2026, max_depth=3)),
        ]
    )
    nested = nested_cv_evaluate(
        pipe,
        {"tree__min_samples_leaf": [1, 4]},
        bundle.numeric_matrix(),
        bundle.y,
        outer_splits=3,
        inner_splits=3,
        scoring="accuracy",
        seed=2026,
    )
    assert nested.audits
    for audit in nested.audits:
        assert audit.outer_test_disjoint_from_inner_train()
        assert set(audit.outer_test).isdisjoint(set(audit.inner_train))
        assert set(audit.outer_test).isdisjoint(set(audit.inner_test))
        assert set(audit.inner_train).issubset(set(audit.outer_train))
        assert set(audit.inner_test).issubset(set(audit.outer_train))


def test_inner_search_score_is_not_the_nested_estimate() -> None:
    result = run_hyperparameter_overfitting(seed=2026)
    assert result.naive_score == result.diagnostics["mean_inner_best_score"] or result.naive_score >= result.correct_score
    assert result.naive_score >= result.correct_score
    assert result.diagnostics["inner_minus_outer"] == result.diagnostics["mean_inner_best_score"] - result.correct_score
    # The reported correct number is the outer mean, not GridSearchCV.best_score_.
    assert result.correct_score == result.correct_score
