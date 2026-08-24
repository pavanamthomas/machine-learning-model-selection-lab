# Roadmap

Validation-design limits that remain after the ranking-versus-probability and post-outcome tests (August 2026).

## In scope now

- Named validation designs (holdout, KFold, StratifiedKFold, GroupKFold, RepeatedKFold, TimeSeriesSplit, nested CV) with the estimand in the docstring.
- Ten experiments that keep an invalid workflow's number next to the matching design.
- Metrics: confusion-matrix denominators, ranking scores, Brier, log loss, ECE, Cox calibration slope.
- Permutation importance as a model-agnostic diagnostic. It is not a causal effect.

## Failures that are part of the design

- Preprocessing and supervised selection fitted on all rows inflate holdout AUC.
- Shuffled KFold with entity codes overstates risk for a new entity.
- A post-outcome sentinel plus a shuffled split overstates forward risk.
- `GridSearchCV.best_score_` sits above nested outer scores.
- Majority accuracy is high and recall is zero on a 5% prevalence DGP.
- Full-sample correlation screening scored on the same rows overstates AUC.
- Impurity ranks of a correlated proxy are not structural coefficients.
- ROC-AUC can look strong while ECE does not.
- Source holdout is not target risk under covariate shift.
- An unregularised forest's training accuracy on noise is not skill.

Details: `docs/failures_and_corrections.md`.

## Open (issues)

1. Purged/embargoed time splits beyond `TimeSeriesSplit(gap=...)` are not implemented.
2. Importance-weighted estimation of target risk under covariate shift is not implemented.
3. Cost-sensitive thresholds for the rare-class DGP are not chosen from an explicit loss.
4. On the current noise DGP the holdout-AUC gap from a leaky scaler plus `SelectKBest` can be small. The locked object is the F-score identity (`tests/test_preprocessing.py`), not a large leaderboard delta.

## Explicitly not in scope

- SHAP or other attribution libraries. Permutation importance is enough to show the identification failure.
- Fitting the full model catalogue on every DGP.
- Treating a simulated score gap as an observational finding.
- Causal claims from predictive metrics.

Close an issue only with a test or a catalogue/limitation sentence.
