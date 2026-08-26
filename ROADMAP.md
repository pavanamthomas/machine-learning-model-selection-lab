# Left undone

The ranking-versus-probability and post-outcome tests are in. Still missing:

Purged/embargoed time splits beyond `TimeSeriesSplit(gap=...)`.

Importance-weighted estimation of target risk under covariate shift.

Cost-sensitive thresholds for the rare-class DGP — I have not chosen them from an explicit loss.

On the current noise DGP the holdout-AUC gap from a leaky scaler plus `SelectKBest` can be small. The locked object is the F-score identity in `tests/test_preprocessing.py`, not a large leaderboard delta.

No SHAP. Permutation importance is enough to show the identification failure. I am not fitting the full catalogue on every DGP.

`docs/failures_and_corrections.md`.
