# Validation design

A splitter is not a ritual. It is an estimator of a named risk. If the sampling unit in the DGP is not the sampling unit in the splitter, the number answers a different question.

## Estimands implemented in `mslab.validation.designs`

| Design | Estimand |
| --- | --- |
| Holdout | Risk on one fresh sample from the same distribution (iid, optionally stratified). |
| KFold | Average iid fold risk; each row is held out once. |
| StratifiedKFold | The same, conditional on class proportions in each fold. |
| RepeatedKFold | A lower-variance estimate of iid K-fold risk. It does not repair dependence. |
| GroupKFold | Risk for an unseen group. Entities do not appear on both sides of a cut. |
| TimeSeriesSplit | Block-ahead risk: training times are strictly before test times. |
| Nested CV | Risk of the *selection procedure* (inner search + refit), estimated on outer folds. |

Inner `best_score_` is not in this table as a generalisation estimate. It is the inner-loop score of a configuration chosen to maximise that score.

## Matching the DGP to the splitter

- `noise_features_dgp`, `imbalanced_dgp`, `correlated_predictors_dgp`: rows are iid. Holdout or stratified KFold is the matching iid design. It is still wrong if you fit the preprocessor on all rows first.
- `grouped_entities_dgp`: the scientific target in the experiment is a new entity. GroupKFold matches. Shuffled KFold matches a different target (a new row from a possibly seen entity).
- `temporal_dgp`: order is time. TimeSeriesSplit matches forward risk. A shuffled holdout matches interpolation risk. A future sentinel is not a feature at time t even if the split is forward.
- `covariate_shift_dgp`: iid source holdout matches source risk. It does not match target risk.

## Nested versus non-nested search

Let \(\mathcal{A}\) be the algorithm that, given a training sample, runs a grid search and refits the winner. Nested CV estimates the risk of \(\mathcal{A}\). A single `GridSearchCV` fit estimates, for each configuration, an inner risk, then reports the inner risk of the argmax. That second number is biased as an estimate of the risk of \(\mathcal{A}\).

The outer test indices of a fold must be disjoint from every inner training set inside that fold. That property is checked in `tests/test_nested_cv.py`.

## What this does not buy

A correct splitter does not identify a causal effect. It does not repair a misspecified metric. It does not make a simulated DGP into an observational study.
