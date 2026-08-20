# Model interpretation limits

Predictive use of a column is not an effect of intervening on that column.

## What is implemented

- Absolute coefficients for linear / logistic models.
- Mean impurity decrease for trees and forests.
- Unconditional permutation importance (sklearn) on a named metric, here ROC-AUC.

SHAP is not used. It would add a dependency without changing the identification problem: attributions of a fitted predictor are still not causal effects, and they are still unstable under correlation.

## Designed failure

`correlated_predictors_dgp` generates x2 as a noisy copy of structural x1. The label depends on x1 and on independent x3. x2 has coefficient 0 in the index. Impurity can still assign a large share of the correlated pair to x2. Permutation importance splits credit between x1 and x2 and, across resamples, their ranks flip.

That is the point of `experiments/unstable_importance.py`.

## Statements that are allowed

- “The fitted forest's ROC-AUC on this holdout drops when column j is shuffled.”
- “Impurity decrease ranks x2 above x_noise on this fit.”

## Statements that are not allowed

- “x2 causes y.”
- “x2 is more important than x1 in the DGP.”
- “Permutation importance identified the structural equation.”

Conditional permutation, leave-one-covariate-out refits, and do-calculus are different objects. They are not this module.
