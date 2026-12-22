"""Reductions of a training table that let a model fit it: fewer features, or a sample of the rows."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def top_features_by_f_score(X: pd.DataFrame, y, n_keep: int, *, classification: bool) -> list:
    """The `n_keep` columns of `X` with the highest univariate F-score against `y`, in their order in `X`.

    Non-numeric columns are factorized and missing values take the column median (a constant column scores 0),
    so the ranking runs on any frame. All columns when `X` has at most `n_keep`.
    """
    if X.shape[1] <= n_keep:
        return list(X.columns)
    from sklearn.feature_selection import f_classif, f_regression

    encoded = np.empty(X.shape, dtype=np.float64)
    for j in range(X.shape[1]):
        column = X.iloc[:, j]
        if isinstance(column.dtype, pd.CategoricalDtype) or not pd.api.types.is_numeric_dtype(column.dtype):
            codes = pd.factorize(column, use_na_sentinel=True)[0].astype(np.float64)
            values = np.where(codes < 0, np.nan, codes)
        else:
            values = column.to_numpy(dtype=np.float64, na_value=np.nan)
        finite = np.isfinite(values)
        encoded[:, j] = np.where(finite, values, np.median(values[finite]) if finite.any() else 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a constant column warns and scores nan, a perfect one scores inf
        scores = (f_classif if classification else f_regression)(encoded, np.asarray(y))[0]
    scores = np.nan_to_num(scores, nan=0.0, posinf=np.finfo(np.float64).max, neginf=0.0)
    keep = np.sort(np.argsort(-scores, kind="stable")[:n_keep])
    return [X.columns[i] for i in keep]


def subsample_positions(
    n_rows: int, n_keep: int, *, y=None, groups=None, classification: bool = False, random_state: int = 0
) -> np.ndarray:
    """At most `n_keep` of `range(n_rows)`, sorted: whole groups, else rows stratified by class.

    With `groups`, whole groups are taken in a random order while they fit, so no group is split and the sample can
    hold fewer than `n_keep` rows (part of the smallest group when no group fits). Without groups, a classification
    task keeps each class's share of the rows (largest remainder), any other task random rows.
    """
    if n_keep >= n_rows:
        return np.arange(n_rows)
    rng = np.random.default_rng(random_state)
    if groups is not None:
        codes = pd.factorize(np.asarray(groups), use_na_sentinel=False)[0]
        sizes = np.bincount(codes)
        taken, room = [], n_keep
        for group in rng.permutation(len(sizes)):
            if sizes[group] <= room:
                taken.append(group)
                room -= sizes[group]
        if not taken:
            smallest = np.flatnonzero(codes == int(np.argmin(sizes)))
            return np.sort(rng.choice(smallest, size=n_keep, replace=False))
        return np.flatnonzero(np.isin(codes, taken))
    if not classification or y is None:
        return np.sort(rng.choice(n_rows, size=n_keep, replace=False))
    codes = pd.factorize(np.asarray(y), use_na_sentinel=False)[0]
    counts = np.bincount(codes)
    take, remainder = np.divmod(n_keep * counts, n_rows)
    take[np.argsort(-remainder, kind="stable")[: n_keep - take.sum()]] += 1
    rows = [rng.permutation(np.flatnonzero(codes == c))[:k] for c, k in enumerate(take)]
    return np.sort(np.concatenate(rows))
