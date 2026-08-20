# Metric selection

A metric is a functional of (labels, scores). Changing the functional changes the question. The laboratory refuses to treat “the score” as unique.

## Confusion-matrix metrics

Let TN, FP, FN, TP be the four counts.

- Accuracy = (TP + TN) / n
- Precision = TP / (TP + FP)
- Recall (sensitivity) = TP / (TP + FN)
- Specificity = TN / (TN + FP)
- F1 = harmonic mean of precision and recall

Zero denominators return NaN, not a silent 0. A majority classifier on a rare class has recall 0 and accuracy ≈ 1 − prevalence. That is an identity, not a modelling triumph.

## Ranking metrics

- ROC-AUC: probability that a random positive is scored above a random negative. Prevalence-independent in the population sense of the Mann–Whitney functional. Silent about probability quality and about the operating point.
- PR-AUC (average precision): area under precision–recall. Sensitive to prevalence. More relevant when the rare class is the class of interest.

## Probability metrics

- Log loss and Brier are proper scoring rules for predicted probabilities.
- ECE is a binned absolute calibration error. It depends on the bins.
- A reliability curve is the corresponding picture.
- Cox recalibration (statsmodels logistic of y on logit(p)) summarises intercept and slope. Slope 1 and intercept 0 is a parametric calibration check, not a nonparametric proof.

## What to quote

| Question | Metric |
| --- | --- |
| How often is the hard label right? | Accuracy, with the prevalence next to it |
| Does the rare class ever get found? | Recall, at a named threshold |
| Ranking quality | ROC-AUC or PR-AUC |
| Are the numbers probabilities? | Brier, log loss, ECE |

Do not quote ROC-AUC as evidence that a probability is calibrated. Do not quote accuracy as evidence that a rare class is recovered.

Numbers in the README are not hard-coded from a remembered run. `python scripts/run_all.py` prints the current draw.
