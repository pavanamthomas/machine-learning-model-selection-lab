"""sklearn pipelines that scale, impute, and encode — and the leaky alternative.

Problem
    Transformers that see the test rows (or the test labels) move information
    across the train/test cut. The resulting score is not an estimate of
    risk on unseen rows.
Assumptions
    The legitimate estimand is risk after fitting the *entire* preprocessing
    chain on training rows only. Numeric columns are scaled; categoricals
    are one-hot encoded with unknown levels ignored; missing values are
    imputed with training statistics.
Why this method
    ``Pipeline`` + ``ColumnTransformer`` is the composition that sklearn
    cross-validation actually fits per fold. Writing the leaky path as an
    explicit ``fit`` on the full frame makes the error location a line of
    code rather than a story.
Alternative
    Manual split-then-transform without a Pipeline, or a recipe library.
    Those can be correct; they are also easier to get wrong.
What can go wrong
    Fitting the scaler on all rows is a mild leak by itself. Fitting
    ``SelectKBest`` (or any supervised selector) on all rows is a severe
    leak because test labels enter the selected column set.
Independent check
    ``tests/test_preprocessing.py`` compares scaler means: the leaky scaler
    matches the full-sample mean; the pipeline scaler matches the training
    mean.
Can conclude
    Under the laboratory DGP, a preprocessor fitted on all rows is not the
    same object as a preprocessor fitted on the training fold.
Cannot conclude
    The numerical size of leakage in an observational pipeline. That depends
    on the selector, p/n, and the metric.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mslab.rng import DEFAULT_SEED


def numeric_categorical_split(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric: list[str] = []
    categorical: list[str] = []
    for col in frame.columns:
        if pd.api.types.is_numeric_dtype(frame[col]) and not pd.api.types.is_bool_dtype(frame[col]):
            numeric.append(col)
        else:
            categorical.append(col)
    return numeric, categorical


def make_column_transformer(
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> ColumnTransformer:
    """Impute and scale numerics; impute and one-hot encode categoricals."""
    transformers = []
    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            )
        )
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical_cols,
            )
        )
    if not transformers:
        raise ValueError("need at least one numeric or categorical column")
    return ColumnTransformer(transformers, remainder="drop")


def make_preprocess_pipeline(
    frame: pd.DataFrame,
    *,
    k_best: int | None = None,
) -> Pipeline:
    """Unsupervised preprocessing, optionally followed by supervised SelectKBest.

    ``k_best`` is applied to the transformed matrix. It must be fitted on
    training rows only. Fitting it on the full labelled frame is leakage.
    """
    numeric_cols, categorical_cols = numeric_categorical_split(frame)
    steps: list[tuple[str, object]] = [
        ("pre", make_column_transformer(numeric_cols, categorical_cols)),
    ]
    if k_best is not None:
        if k_best < 1:
            raise ValueError("k_best must be at least 1")
        steps.append(("select", SelectKBest(f_classif, k=k_best)))
    return Pipeline(steps)


@dataclass(frozen=True)
class PreprocessorFit:
    pipeline: Pipeline
    scaler_means: NDArray[np.float64] | None


def _scaler_means(pipeline: Pipeline) -> NDArray[np.float64] | None:
    pre = pipeline.named_steps["pre"]
    if "num" not in pre.named_transformers_:
        return None
    scaler = pre.named_transformers_["num"].named_steps["scaler"]
    return np.asarray(scaler.mean_, dtype=float)


def fit_preprocessor_on_full_frame(
    frame: pd.DataFrame,
    y: NDArray[np.int_],
    *,
    k_best: int | None = None,
) -> PreprocessorFit:
    """Invalid path: transformers (and optional selector) see every row.

    The returned scaler means equal the full-sample means of the numeric
    columns, not the training-fold means. If ``k_best`` is set, the
    selector has also seen every label.
    """
    pipe = make_preprocess_pipeline(frame, k_best=k_best)
    pipe.fit(frame, y)
    return PreprocessorFit(pipeline=pipe, scaler_means=_scaler_means(pipe))


def fit_preprocessor_on_train(
    frame_train: pd.DataFrame,
    y_train: NDArray[np.int_],
    *,
    k_best: int | None = None,
) -> PreprocessorFit:
    """Valid path: transformers see only training rows."""
    pipe = make_preprocess_pipeline(frame_train, k_best=k_best)
    pipe.fit(frame_train, y_train)
    return PreprocessorFit(pipeline=pipe, scaler_means=_scaler_means(pipe))


def punch_missing(
    frame: pd.DataFrame,
    *,
    fraction: float = 0.12,
    column: str | None = None,
    seed: int | np.random.Generator | None = DEFAULT_SEED,
) -> pd.DataFrame:
    """Insert MCAR missing values so the imputer is a non-trivial step."""
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must lie in (0, 1)")
    out = frame.copy()
    numeric_cols, _ = numeric_categorical_split(out)
    if not numeric_cols:
        raise ValueError("need a numeric column to punch missing values")
    col = column if column is not None else numeric_cols[0]
    rng = np.random.default_rng(seed if not isinstance(seed, np.random.Generator) else None)
    if isinstance(seed, np.random.Generator):
        rng = seed
    elif seed is None:
        rng = np.random.default_rng()
    else:
        rng = np.random.default_rng(int(seed))
    mask = rng.random(len(out)) < fraction
    out.loc[mask, col] = np.nan
    return out
