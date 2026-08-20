"""Known informative columns beat noise under permutation importance."""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression

from mslab.dgp.noise_features import noise_features_dgp
from mslab.importance.permutation import permutation_ranks


def test_informative_features_beat_noise_on_controlled_dgp() -> None:
    bundle = noise_features_dgp(
        n=500,
        n_informative=4,
        n_noise=12,
        signal_scale=1.7,
        seed=2026,
    )
    names = list(bundle.X.columns)
    X = bundle.numeric_matrix()
    y = bundle.y
    clf = LogisticRegression(max_iter=2000, solver="lbfgs", random_state=2026)
    clf.fit(X, y)
    ranks = permutation_ranks(clf, X, y, names, n_repeats=6, seed=2026)
    inf = ranks.loc[ranks["feature"].str.startswith("x_inf_"), "value"].mean()
    noise = ranks.loc[ranks["feature"].str.startswith("x_noise_"), "value"].mean()
    assert inf > noise
    assert ranks.loc[ranks["feature"].str.startswith("x_inf_"), "rank"].max() <= 6
