from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    BaseCrossValidator,
    KFold,
    LeaveOneGroupOut,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    StratifiedKFold,
)
from sklearn.preprocessing import KBinsDiscretizer

from .warning_filter import warning_filter

logger = logging.getLogger(__name__)


# TODO: Add binned stratification support for regression in train/val split (non CV)
class CVSplitter:
    def __init__(
        self,
        splitter_cls=None,
        n_splits: int = 5,
        n_repeats: int = 1,
        random_state: int | None = 0,
        stratify: bool = False,
        shuffle: bool = False,
        bin: bool = False,
        n_bins: int | None = None,
        groups: pd.Series = None,
        custom_splits: list[tuple[np.ndarray, np.ndarray]] | None = None,
    ):
        """
        Wrapper around splitter objects to perform KFold splits.
        Supports regression stratification via the `bin` and `n_bins` argument.

        Parameters
        ----------
        splitter_cls, default None
            The class to use for splitting.
            If None, will automatically be determined based off of `stratify`, `groups`, and `n_repeats`.
        n_splits : int, default 5
            The number of splits to perform.
            Ignored if `groups` is specified.
        n_repeats: int, default 1
            The number of repeated splits to perform.
            Ignored if `groups` is specified.
        random_state : int, default 0
            The seed to use when splitting the data.
        stratify : bool, default False
            If True, will stratify the splits on `y`.
        bin : bool, default False
            If True and `stratify` is True, will bin `y` into `n_bins` bins for stratification.
            Should only be used for regression and quantile tasks.
        n_bins : int, default None
            The number of bins to use when `bin` is True.
            If None, defaults to `np.floor(n_samples / n_splits)`.
        groups : pd.Series, default None
            If specified, splitter_cls will default to LeaveOneGroupOut.
        custom_splits: sklearn-like splits or None, default None
            If specified, these splits will be used instead of any other.
                The splits are passed as list of tuples of train/test indices (as np.ndarrays).
            The number of folds and repeats must be align with the values passed
            in `n_splits` and `n_repeats` for consistency.
        """
        self.n_splits = n_splits
        self.n_repeats = n_repeats
        self.random_state = random_state
        self.stratify = stratify
        self.shuffle = shuffle
        self.bin = bin
        self.n_bins = n_bins
        self.groups = groups
        if splitter_cls is None:
            splitter_cls = self._get_splitter_cls()
        self._splitter = self._get_splitter(splitter_cls)

        # Experimental support for custom splits
        self.custom_splits = custom_splits

    def _get_splitter_cls(self):
        if self.groups is not None:
            num_groups = len(self.groups.unique())
            if self.n_repeats != 1:
                raise AssertionError(
                    f"n_repeats must be 1 when split groups are specified. (n_repeats={self.n_repeats})"
                )
            self.n_splits = num_groups
            splitter_cls = LeaveOneGroupOut
            # pass
        elif self.stratify:
            splitter_cls = RepeatedStratifiedKFold
        else:
            splitter_cls = RepeatedKFold
        return splitter_cls

    def _get_splitter(self, splitter_cls) -> BaseCrossValidator:
        if splitter_cls == LeaveOneGroupOut:
            return splitter_cls()
        elif splitter_cls in [RepeatedKFold, RepeatedStratifiedKFold]:
            return splitter_cls(n_splits=self.n_splits, n_repeats=self.n_repeats, random_state=self.random_state)
        elif splitter_cls in [KFold, StratifiedKFold]:
            assert self.n_repeats == 1
            return splitter_cls(n_splits=self.n_splits, shuffle=self.shuffle, random_state=self.random_state)
        else:
            raise AssertionError(f"{splitter_cls} is not supported as a valid `splitter_cls` input to CVSplitter.")

    def split(self, X: pd.DataFrame | None, y: pd.Series | np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        if not isinstance(y, pd.Series):
            y = pd.Series(y)
        if X is None:
            X = pd.DataFrame(index=y.index)

        if self.custom_splits is not None:
            logger.warning("Using custom splits, ignoring splitter_cls and all related arguments!")
            n_samples = len(y)
            n_expected = self.n_splits * self.n_repeats
            assert len(self.custom_splits) == n_expected, (
                f"len(custom_splits) = {len(self.custom_splits)} does not match "
                f"n_splits * n_repeats = {self.n_splits} * {self.n_repeats} = {n_expected}."
            )
            for i, split in enumerate(self.custom_splits):
                assert len(split) == 2, (
                    f"custom_splits[{i}] must be a 2-element (train_indices, test_indices) "
                    f"sequence, but has {len(split)} element(s)."
                )
                train_idx, test_idx = split
                assert len(train_idx) > 0, f"custom_splits[{i}] has an empty training set."
                assert len(test_idx) > 0, f"custom_splits[{i}] has an empty test set."
                train_set, test_set = set(train_idx), set(test_idx)
                assert len(train_set & test_set) == 0, (
                    f"custom_splits[{i}]: train and test indices overlap "
                    f"({len(train_set & test_set)} shared positional index(es))."
                )
                all_indices = train_set | test_set
                assert min(all_indices) >= 0 and max(all_indices) < n_samples, (
                    f"custom_splits[{i}]: indices must be positional (0..{n_samples - 1}), "
                    f"but found range [{min(all_indices)}, {max(all_indices)}]."
                )
            if all(isinstance(idx, np.ndarray) for split in self.custom_splits for idx in split):
                return self.custom_splits
            # other sequences (e.g. lists) as index arrays, like the splitters' folds
            return [(np.asarray(train_idx), np.asarray(test_idx)) for train_idx, test_idx in self.custom_splits]

        splitter = self._splitter
        if isinstance(splitter, (RepeatedStratifiedKFold, StratifiedKFold)):
            if self.bin:
                if self.n_bins is None:
                    n_splits = splitter.get_n_splits()
                    n_samples = len(y)

                    # ensure at least n_splits samples per bin
                    n_bins = int(np.floor(n_samples / n_splits))
                else:
                    n_bins = self.n_bins

                if n_bins > 1:
                    k_bins_discretizer = KBinsDiscretizer(
                        n_bins=n_bins, encode="ordinal", random_state=self.random_state
                    )
                    y_bin = k_bins_discretizer.fit_transform(y.to_frame())[:, 0]
                    y = pd.Series(data=y_bin, index=y.index, name=y.name)
                else:
                    if isinstance(splitter, StratifiedKFold):
                        splitter_cls = KFold
                    else:
                        splitter_cls = RepeatedKFold
                    # Don't stratify, can't bin!
                    splitter = self._get_splitter(splitter_cls=splitter_cls)

            # FIXME: There is a bug in sklearn that causes an incorrect ValueError if performing stratification and all classes have fewer than n_splits samples.
            #  This is hacked by adding a dummy class with n_splits samples, performing the kfold split, then removing the dummy samples from all resulting indices.
            #  This is very inefficient and complicated and ideally should be fixed in sklearn.
            with warning_filter():
                try:
                    out = [[train_index, test_index] for train_index, test_index in splitter.split(X, y)]
                except ValueError:
                    # Only apply the dummy-class workaround when every class has fewer than
                    # n_splits samples, so other errors (e.g. NaN labels, n_samples < n_splits,
                    # mismatched X/y lengths) still propagate.
                    n_samples = len(y)
                    if (
                        len(X) != n_samples
                        or n_samples < self.n_splits
                        or y.isna().any()
                        or y.value_counts().max() >= self.n_splits
                    ):
                        raise
                    # Factorize y to non-negative integer codes so the -1 dummy class never mixes
                    # types (e.g. string/category labels) or collides with a real -1 class label.
                    y_codes, _ = pd.factorize(y, sort=True, use_na_sentinel=False)
                    y_dummy = np.concatenate([y_codes, np.full(self.n_splits, -1)])
                    X_dummy = np.zeros(len(y_dummy))
                    out = [
                        [train_index[train_index < n_samples], test_index[test_index < n_samples]]
                        for train_index, test_index in splitter.split(X_dummy, y_dummy)
                    ]
            return out
        else:
            return [[train_index, test_index] for train_index, test_index in splitter.split(X, y, groups=self.groups)]
