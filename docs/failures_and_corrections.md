# Failures and corrections

The laboratory keeps invalid workflows visible. A “successful” test here often means the **wrong procedure still misbehaves** under a known DGP.

| What was tried | How it failed | Diagnostic | Correction | Locked by | What remains unknown |
| --- | --- | --- | --- | --- | --- |
| `StandardScaler` + `SelectKBest` fitted on all rows, then a holdout | Holdout AUC uses features chosen with test labels; AUC gap can be small | Leaky `SelectKBest.scores_` equals `f_classif` on all rows; train-only scores equal `f_classif` on the training fold | Split first; fit the pipeline on training rows only | `tests/test_preprocessing.py` | Size of the AUC leak on a given observational table |
| Shuffled `KFold` with one-hot `entity_id` | Estimates risk for a new row of a seen entity | Folds share group identifiers | `GroupKFold`; estimand is a new entity | `tests/test_splits.py`, `tests/test_experiments.py` | Other cluster structures (spatial, network) |
| Shuffled holdout plus `post_outcome_score` | Uses a noisy copy of y and interpolates time | Sentinel role; `TimeSeriesSplit` order | Drop future sentinels; forward split | `tests/test_splits.py` | Horizon-specific embargoes |
| Quote `GridSearchCV.best_score_` | Inner score of a selected configuration | Inner mean minus outer mean | Nested CV; report outer scores only | `tests/test_nested_cv.py` | Stability of the selected hyperparameters |
| Quote accuracy on prevalence 5% | Majority recall is 0 | Confusion-matrix denominators | Recall, PR-AUC, an explicit threshold rule | `tests/test_imbalance.py` | Costs of FP vs FN in an application |
| Rank columns by full-sample correlation, score the same rows | In-sample AUC after snooping | Noise columns selected on the full sample | Split, then screen on train only | `tests/test_experiments.py` | How much peeking a paper actually did |
| Read impurity rank of a correlated proxy as structure | `x2` is not in the index | Rank flips across resamples | State non-identification; permutation is not causal | `tests/test_experiments.py` | Conditional permutation |
| Quote ROC-AUC as if probabilities were calibrated | ECE can be large while AUC is high | Reliability table; Cox slope | Brier, log loss, ECE | `tests/test_calibration.py` | Which binning; isotonic vs Platt |
| Source iid holdout under covariate shift | Wrong population: a shallow tree's leaves do not cover the shifted mass | Mean of x0 differs by design; few unique target scores | Score the target world | `tests/test_experiments.py` | Importance-weighted target risk |
| Unregularised forest training accuracy on noise | Memorisation, not skill | Dummy majority on the holdout | Compare to a naive benchmark on untouched rows | `tests/test_experiments.py` | How large a forest is “too large” in general |

Process: `docs/lab_process.md`.
