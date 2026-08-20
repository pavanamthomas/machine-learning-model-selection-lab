# Leakage taxonomy

Leakage is information that would not be available at prediction time, or a split that estimates the wrong sampling unit, entering the reported score. The laboratory names the location rather than using “leakage” as a mood.

## 1. Preprocessing fitted on the evaluation rows

**Location.** `StandardScaler.fit`, `SimpleImputer.fit`, or `PCA.fit` on the full design matrix before the cut.

**What moves.** Test-set moments (means, scales, missingness rates, principal axes) enter the transformation of the training rows and of the test rows.

**Matching rule.** The transformer chain is a function of the training fold only. `Pipeline` + `ColumnTransformer` fitted inside the split implements that rule. See `mslab.preprocess.pipelines`.

By itself, scaling leakage is often small. It is still the wrong object.

## 2. Supervised selection fitted on the evaluation labels

**Location.** `SelectKBest.fit` (or any screen that uses y) on all rows.

**What moves.** Test labels choose which columns exist. The holdout is then scored on a feature set that already saw those labels.

**Matching rule.** Selection lives inside the pipeline and is fitted on training rows only.

This is the large leak in `experiments/preprocessing_leakage.py`.

## 3. Entity leakage

**Location.** `KFold(shuffle=True)` when several rows share `entity_id`, especially if that identifier is one-hot encoded.

**What moves.** The model sees other rows of the same entity. The estimand quietly becomes “new row, seen entity”.

**Matching rule.** Name the estimand. If it is a new entity, use `GroupKFold` and treat unknown entity codes as unknown (`handle_unknown="ignore"`).

## 4. Temporal leakage

**Location.** A shuffled split of an ordered series, or a column that is only known after the outcome (`post_outcome_score` in `temporal_dgp`).

**What moves.** Future values of x, or the label itself, enter training or enter the feature set at time t.

**Matching rule.** Drop columns with role `future_sentinel`. Split with `TimeSeriesSplit` (and an embargo if the horizon requires it). Tests check that training times are strictly before test times.

## 5. Search leakage / snooping

**Location.** Reporting `GridSearchCV.best_score_`; ranking columns by full-sample correlation; choosing `C` to maximise the holdout.

**What moves.** The evaluation number is used to pick the procedure that is being evaluated.

**Matching rule.** Nested CV, or a single untouched test set after all screens and searches are frozen.

## 6. Metric leakage of meaning (not of data)

Accuracy on a rare class, or ROC-AUC quoted as calibration, does not move rows across a cut. It still manufactures an excellent headline that does not answer the stated question. It is listed here so it is not missed.

## What is not leakage

A low score under the matching design is not a leak. A shallow tree that ranks well on a source holdout and collapses on a shifted input distribution is a change of population, not a split bug.
