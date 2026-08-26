# Failures and corrections

Invalid workflows stay in the tree. A passing test often means the wrong
procedure still misbehaves on a known DGP.

The ten below were planted with the experiments (20 Aug). Ranking-versus-probability
and the post-outcome sentinel were locked more tightly on 24 Aug.

**Leaky preprocessor.** `StandardScaler` + `SelectKBest` fitted on all
rows, then a holdout. Holdout AUC uses features chosen with test labels;
the AUC gap can be small. Locked object is the F-score identity: leaky
`SelectKBest.scores_` equals `f_classif` on all rows; train-only scores
equal `f_classif` on the training fold. Split first; fit the pipeline on
training rows only. `tests/test_preprocessing.py`. Size of the AUC leak
on a given observational table is not estimated here.

**Shuffled `KFold` with one-hot `entity_id`.** Estimates risk for a new
row of a seen entity. Folds share group identifiers. `GroupKFold`;
estimand is a new entity. `tests/test_splits.py`, `tests/test_experiments.py`.
Spatial or network clusters are a different structure.

**Shuffled holdout plus `post_outcome_score`.** Uses a noisy copy of y
and interpolates time. Drop future sentinels; forward split.
`tests/test_splits.py`. Horizon-specific embargoes are not implemented.

**Quote `GridSearchCV.best_score_`.** Inner score of a selected
configuration. Nested CV; report outer scores only.
`tests/test_nested_cv.py`. Stability of the selected hyperparameters is
not a result here.

**Accuracy on prevalence 5%.** Majority recall is 0. Confusion-matrix
denominators. Recall, PR-AUC, an explicit threshold rule.
`tests/test_imbalance.py`. Costs of FP vs FN in an application are not
chosen here.

**Full-sample correlation screening, scored on the same rows.** In-sample
AUC after snooping. Split, then screen on train only.
`tests/test_experiments.py`. How much peeking a paper actually did is
not recoverable from this DGP.

**Impurity rank of a correlated proxy.** `x2` is not in the structural
index. Rank flips across resamples. State non-identification;
permutation is not causal. Conditional permutation is not implemented.

**ROC-AUC as if probabilities were calibrated.** ECE can be large while
AUC is high. Reliability table; Cox slope. Brier, log loss, ECE.
`tests/test_calibration.py`. Which binning, isotonic vs Platt: open.

**Source iid holdout under covariate shift.** Wrong population: a shallow
tree's leaves do not cover the shifted mass. Mean of x0 differs by
design; few unique target scores. Score the target world.
`tests/test_experiments.py`. Importance-weighted target risk is not
implemented.

**Unregularised forest training accuracy on noise.** Memorisation, not
skill. Dummy majority on the holdout. Compare to a naive benchmark on
untouched rows. How large a forest is “too large” in general is not a
theorem here.

Process: `docs/lab_process.md`.
