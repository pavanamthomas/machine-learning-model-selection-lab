# Hyperparameter search

Search is part of the estimator. Treating the winning configuration as known in advance, and quoting the score that was maximised, is the standard optimism.

## Inner score

`GridSearchCV.best_score_` (and the analogue on `RandomizedSearchCV`) is the cross-validated score of the configuration that won the search. The search used that score as the objective. Using the objective's winning value as a report of generalisation is circular.

This is not a sklearn bug. It is the definition of an inner loop.

## Nested evaluation

`mslab.selection.search.nested_cv_evaluate` runs an outer splitter. On each outer training set it runs `GridSearchCV` with an inner splitter, then scores the refitted winner on the outer test set. It returns the outer scores. Inner `best_score_` values are stored only as a diagnostic (`mean_inner_best_score`). They are never the returned generalisation estimate.

Index audits record, for every inner fold, the mapped inner training indices. Outer test indices are required to be disjoint from those inner training indices.

## Why a tree grid

The hyperparameter experiment uses a decision tree and a depth × leaf-size grid on a small noisy DGP. A deep tree can win the inner loop by fitting chance patterns. Nested outer accuracy is the laboratory's estimate of that procedure. Logistic regression with a short C grid would show a smaller gap; that would be a weaker teaching design, not a better one.

## What nested CV does not do

It does not make the selected hyperparameters unique. Different outer folds may select different depths. That instability is information. It is not repaired by quoting the inner winner's depth as “the” model.
