# Calibration

Discrimination and calibration are different properties of a predictor.

Let p(x) be a predicted probability of y = 1. Calibration in the population sense is E[y | p(x) = q] = q. ROC-AUC can be large while that equality fails: any strictly monotone map of a well-ranked score preserves AUC and can wreck probabilities.

## Checks in this laboratory

1. **Reliability table** — bin predicted probabilities, compare mean p to the observed rate.
2. **ECE** — size-weighted mean absolute gap across bins.
3. **Brier and log loss** — proper scores; they punish both ranking errors and probability errors.
4. **Cox slope** — logistic regression of y on logit(p). Implemented with statsmodels.

## Designed contrasts

- Draw p uniformly in (0.05, 0.95) and y ~ Bernoulli(p). ECE of p is near 0 up to binning and Monte Carlo error.
- Replace p by 0.99 on the event side of 0.5 and 0.01 otherwise. ECE rises. The map is overconfident.
- Fit an unregularised random forest on a logistic-index DGP. AUC can remain high while ECE is larger than that of logistic regression on the same holdout.

## What calibration is not

A calibrated predictor is not a causal model. Recalibration (Platt, isotonic) is not implemented as a product feature here; the laboratory's job is to show that quoting AUC is not a calibration statement.

Isotonic recalibration fitted on the test set would itself be a leak. If it is ever added, it belongs inside the training fold.
