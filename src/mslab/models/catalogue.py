"""A small catalogue of estimators. Not every model is run on every DGP.

Problem
    Dumping twenty learners on one table hides the design. Each experiment
    names a subset that is justified by the question being asked.
Assumptions
    Defaults are sklearn's, with ``max_iter`` and ``random_state`` set so
    runs finish and are seedable. Linear models are correctly specified
    only when the DGP says so.
Why this method
    Linear / penalised linear models, logistic, trees, forests, histogram
    boosting, SVM, KNN, optional Naive Bayes, plus PCA and KMeans as
    unsupervised tools. That is enough to exhibit leakage, search
    optimism, calibration gaps, and complexity-without-signal.
Alternative
    Gradient-boosted libraries, neural nets, AutoML. They would add
    knobs without changing the validation mistakes this laboratory is
    built to show, so they are omitted.
What can go wrong
    Calling the full catalogue on a tiny DGP produces a leaderboard that
    looks like research. ``estimators_for`` refuses unknown experiment
    names rather than defaulting to “all”.
Independent check
    Each experiment module calls ``estimators_for`` and fits only that
    subset. Tests import those names.
Can conclude
    The listed subset is the laboratory's justified choice for that
    experiment, not a claim that those models are universally best.
Cannot conclude
    Algorithmic superiority on observational tasks.
"""

from __future__ import annotations

from sklearn.base import BaseEstimator
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from mslab.rng import DEFAULT_SEED

JUSTIFIED_SUBSETS: dict[str, tuple[str, ...]] = {
    "preprocessing_leakage": ("logistic",),
    "entity_group_leakage": ("logistic",),
    "temporal_leakage": ("ridge_classifier",),
    "hyperparameter_overfitting": ("decision_tree",),
    "class_imbalance": ("logistic", "dummy_majority"),
    "data_snooping": ("logistic",),
    "unstable_importance": ("random_forest",),
    "calibration_vs_discrimination": ("logistic", "random_forest"),
    "distribution_shift": ("decision_tree",),
    "complexity_vs_naive_benchmark": ("random_forest", "dummy_majority"),
}


def estimators_for(experiment: str) -> tuple[str, ...]:
    if experiment not in JUSTIFIED_SUBSETS:
        raise ValueError(f"no justified subset for experiment {experiment!r}")
    return JUSTIFIED_SUBSETS[experiment]


def make_estimator(name: str, *, seed: int = DEFAULT_SEED) -> BaseEstimator:
    """Construct one catalogue entry.

    PCA and KMeans are unsupervised; they are not classifiers. They exist
    so a leakage demonstration can fit them on all rows versus training
    rows. They are not part of any classification leaderboard.
    """
    if name == "linear":
        return LinearRegression()
    if name == "ridge":
        return Ridge(random_state=seed)
    if name == "lasso":
        return Lasso(random_state=seed, max_iter=5000)
    if name == "elastic_net":
        return ElasticNet(random_state=seed, max_iter=5000)
    if name == "logistic":
        return LogisticRegression(max_iter=2000, solver="lbfgs", random_state=seed)
    if name == "ridge_classifier":
        return LogisticRegression(
            C=1.0,
            max_iter=2000,
            solver="lbfgs",
            random_state=seed,
        )
    if name == "decision_tree":
        return DecisionTreeClassifier(random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=80,
            random_state=seed,
            n_jobs=1,
        )
    if name == "hist_gb":
        return HistGradientBoostingClassifier(max_iter=80, random_state=seed)
    if name == "svm_linear":
        return LinearSVC(max_iter=4000, random_state=seed)
    if name == "svm_rbf":
        return SVC(kernel="rbf", random_state=seed)
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=5)
    if name == "naive_bayes":
        return GaussianNB()
    if name == "dummy_majority":
        return DummyClassifier(strategy="most_frequent", random_state=seed)
    if name == "dummy_mean":
        return DummyRegressor(strategy="mean")
    if name == "pca":
        return PCA(n_components=2, random_state=seed)
    if name == "kmeans":
        return KMeans(n_clusters=3, random_state=seed, n_init=10)
    raise ValueError(f"unknown estimator name {name!r}")


def make_pca(*, n_components: int = 2, seed: int = DEFAULT_SEED) -> PCA:
    return PCA(n_components=n_components, random_state=seed)


def make_kmeans(*, n_clusters: int = 3, seed: int = DEFAULT_SEED) -> KMeans:
    return KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
