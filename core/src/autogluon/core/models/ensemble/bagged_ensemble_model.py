from __future__ import annotations

import copy
import inspect
import logging
import os
import shutil
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from statistics import mean
from typing import Type

import numpy as np
import pandas as pd

from autogluon.common.utils.cv_splitter import CVSplitter
from autogluon.common.utils.distribute_utils import DistributedContext
from autogluon.common.utils.log_utils import DuplicateFilter
from autogluon.common.utils.try_import import try_import_ray
from autogluon.features.utils import get_smallest_valid_dtype_int

from ...constants import BINARY, MULTICLASS, QUANTILE, REFIT_FULL_SUFFIX, REGRESSION, SOFTCLASS
from ...hpo.exceptions import EmptySearchSpace
from ...hpo.executors import HpoExecutor
from ...pseudolabeling.pseudolabeling import assert_pseudo_column_match
from ...utils.exceptions import TimeLimitExceeded
from ...utils.loaders import load_pkl
from ...utils.savers import save_pkl
from ...utils.utils import _compute_fi_with_stddev
from ..abstract.abstract_model import AbstractModel
from ..abstract.model_trial import model_trial, skip_hpo
from .fold_fitting_strategy import (
    FoldFittingStrategy,
    ParallelDistributedFoldFittingStrategy,
    ParallelFoldFittingStrategy,
    ParallelLocalFoldFittingStrategy,
    SequentialLocalFoldFittingStrategy,
)

logger = logging.getLogger(__name__)
dup_filter = DuplicateFilter()
logger.addFilter(dup_filter)


# TODO: Add metadata object with info like score on each model, train time on each model, etc.
class BaggedEnsembleModel(AbstractModel):
    """
    Bagged ensemble meta-model which fits a given model multiple times across different splits of the training data.

    For certain child models such as KNN, this may only train a single model and instead rely on the child model to generate out-of-fold predictions.

    Parameters
    ----------
    model_base : AbstractModel | Type[AbstractModel]
        The base model to repeatedly fit during bagging.
        If a AbstractModel class, then also provide model_base_kwargs which will be used to initialize the model via model_base(**model_base_kwargs).
    model_base_kwargs : dict[str, any], default = None
        kwargs used to initialize model_base if model_base is a class.
    random_state : int, default = 0
        Random state used to split the data into cross-validation folds during fit.
    **kwargs
        Refer to AbstractModel documentation
    """

    _oof_filename = "oof.pkl"
    _oof_per_fold_dirname = "oof_per_fold"
    seed_name = "model_random_seed"
    uses_groups = True  # `_fit` splits the folds by `groups`

    _default_auxiliary_params_extra = dict(
        drop_unique=False,  # TODO: Get the value from child instead
    )

    def __init__(
        self,
        model_base: AbstractModel | Type[AbstractModel],
        model_base_kwargs: dict[str, any] = None,
        random_state: int = 0,
        **kwargs,
    ):
        if inspect.isclass(model_base):
            if model_base_kwargs is None:
                model_base_kwargs = dict()
            self.model_base: AbstractModel = model_base(**model_base_kwargs)
        elif model_base_kwargs is not None:
            raise AssertionError(
                f"model_base_kwargs must be None if model_base was passed as an object! "
                f"(model_base: {model_base}, model_base_kwargs: {model_base_kwargs})"
            )
        else:
            self.model_base: AbstractModel = model_base
        self._child_type = type(self.model_base)
        self.models = []
        self._oof_pred_proba = None
        self._oof_pred_model_repeats = None
        # With `oof_per_fold`: each fold model's predictions on its own validation rows, in child order, kept flat as
        # {"rows", "pred", "offsets", "n_rows"}: fold i's validation row positions are rows[offsets[i]:offsets[i + 1]]
        # (in the smallest unsigned integer type for the bag's `n_rows` rows) and its predictions the same slice of
        # pred. They are the only out-of-fold predictions saved, as part files in `utils/oof_per_fold/` (one per save
        # that added folds): the pooled arrays above are derived from them (`_pooled_oof`), in memory after each fit
        # and when loaded.
        self._oof_per_fold: dict[str, np.ndarray] | None = None
        # Where the per-fold predictions were last saved or read from, and how many folds that holds: a save there
        # writes only the folds added since as a new part file; a save anywhere else writes them all again.
        self._oof_per_fold_saved: tuple[str, int] | None = None
        self._n_repeats = (
            0  # Number of n_repeats with at least 1 model fit, if kfold=5 and 8 models have been fit, _n_repeats is 2
        )
        self._n_repeats_finished = (
            0  # Number of n_repeats finished, if kfold=5 and 8 models have been fit, _n_repeats_finished is 1
        )
        self._k_fold_end = 0  # Number of models fit in current n_repeat (0 if completed), if kfold=5 and 8 models have been fit, _k_fold_end is 3
        self._k = None  # k models per n_repeat, equivalent to kfold value
        self._k_per_n_repeat = []  # k-fold used for each n_repeat. == [5, 10, 3] if first kfold was 5, second was 10, and third was 3
        self._random_state = random_state
        #: When True (the default), fold models live on disk under ``path`` and ``models`` holds their names; a
        #: trainer that does not save to disk sets it to False before fitting so the folds stay in memory.
        self.low_memory = True
        self._bagged_mode = None
        # FIXME: Avoid unnecessary refit during refit_full on `_child_oof=True` models, just reuse the original model.
        # Where this model's OOF predictions came from. Exactly one of these, `_bagged_mode`
        # included, holds for a fitted model with OOF; see `has_oof` / `can_infer_oof`.
        self._child_oof = False  # A single child produced them itself, without bagging (KNN LOO, RF OOB).
        self._refit_oof = False  # Inherited from the folds a `refit_folds` fit discarded.
        self._cv_splitters = []  # Keeps track of the CV splitter used for each bagged repeat.
        # Validation indices of the folds that produced `_oof_pred_proba`, one array per child.
        # Only populated when the OOF predictions outlive the folds that made them
        # (`refit_folds`), where `_cv_splitters` describes the refit's single child instead.
        self._oof_fold_val_idx = None
        self._params_aux_child = None  # aux params of child model
        # Whether fit forced fold-saving on despite `save_bag_folds=False` (children that
        # cannot refit_full must keep a fold model to copy); see `save_bag_folds`.
        self._save_bag_folds_forced = False
        # `refit_folds="after_ensemble"`: the folds were fit for their out-of-fold predictions
        # only and not kept; the trainer refits this bag on all rows once the ensemble has chosen
        # it, so a bag the ensemble leaves out is never refit. See `TabularPredictor._post_fit`.
        # Nothing of the folds is written to disk: `self.models` holds their names for the
        # counts, and `_params_trained_children` what the refit template reads from them.
        self._refit_folds_pending = False
        self._params_trained_children: dict | None = None
        # The bag fit only the first `_k_fold_end` folds of its set (`k_fold_end < k_fold`, e.g. the trainer's
        # `validation_folds`): it predicts from those folds and has no out-of-fold prediction for the rows of the
        # others, and a later fit with `k_fold_start=_k_fold_end` fits the rest.
        self._folds_pending = False
        # A partial set (`validation_folds`) of a `refit_folds` bag whose time-limited refit did not fit: the bag
        # predicts from those folds, and is neither refit nor completed.
        self._refit_folds_fallback = False

        self._predict_n_size_lst = None  # A list of the predict row count for each child, useful to calculate the expected inference throughput of the bag.

        self._child_num_cpus = None
        self._child_num_gpus = None

        super().__init__(problem_type=self.model_base.problem_type, eval_metric=self.model_base.eval_metric, **kwargs)

    def _set_default_params(self):
        default_params = {
            # 'use_child_oof': False,  # [Advanced] Whether to defer to child model for OOF preds and only train a single child.
            "save_bag_folds": True,
            # 'refit_folds': False,  # [Advanced, Experimental] Whether to refit bags immediately to a refit_full model in a single .fit call.
            #   "after_ensemble" defers the refit to the trainer, which refits only the bags the final ensemble uses.
            # 'num_folds' None,  # Number of bagged folds per set. If specified, overrides .fit `k_fold` value.
            # 'max_sets': None,  # Maximum bagged repeats to allow, if specified, will set `self.can_fit()` to `self._n_repeats_finished < max_repeats`
            "stratify": "auto",
            "bin": "auto",
            "n_bins": None,
            # If True, the seed used for each fold will be varied across folds. This is the default for a
            # child model that declares nothing; AutoGluon's models declare it themselves, True for trained
            # (or fine-tuned) models and False for pretrained in-context ones
            # (`AbstractModel._get_default_ag_args_ensemble`).
            "vary_seed_across_folds": False,
            "model_random_seed": 0,
            "custom_splits": None,
            # If True, keep each fold model's out-of-fold predictions on its validation rows apart
            # (`predict_proba_oof_per_fold`), next to the pooled ones (`predict_proba_oof`, unchanged).
            "oof_per_fold": False,
        }
        for param, val in default_params.items():
            self._set_default_param_value(param, val)
        super()._set_default_params()

    def is_valid(self) -> bool:
        return self.is_fit() and (self._n_repeats == self._n_repeats_finished or self._folds_pending)

    @property
    def save_bag_folds(self) -> bool:
        """Effective fold-saving setting: the configured `save_bag_folds` hyperparameter,
        unless fit forced fold-saving on (see `_save_bag_folds_forced`).
        """
        if self._save_bag_folds_forced:
            return True
        if self._refit_folds_pending:
            return False
        return self.params.get("save_bag_folds", True)

    def can_infer(self) -> bool:
        return self.is_fit() and self.save_bag_folds

    def is_stratified(self) -> bool:
        """
        Returns whether to stratify on the label during KFold splits
        """
        stratify = self.params.get("stratify", "auto")
        if isinstance(stratify, str) and stratify == "auto":
            return self.problem_type in [
                BINARY,
                MULTICLASS,
                # Commented out due to inconclusive results on whether this is helpful when combined with binning
                # REGRESSION,
                # QUANTILE,
            ]
        else:
            return stratify

    def is_binned(self) -> bool:
        """
        Returns whether to bin the label during stratified KFold splits
        """
        bin = self.params.get("bin", "auto")
        if isinstance(bin, str) and bin == "auto":
            return self.problem_type in [REGRESSION, QUANTILE]
        else:
            return bin

    def is_fit(self) -> bool:
        return self.n_children != 0

    def can_fit(self) -> bool:
        if not self.is_fit():
            return True
        if not self._bagged_mode:
            return False
        # If max_sets is specified and the model has already fit >=max_sets, return False
        return (
            self._get_model_params().get("max_sets", None) is None
            or self._get_model_params().get("max_sets") > self._n_repeats_finished
        )

    def can_estimate_memory_usage_static_child(self) -> bool:
        """
        Returns True if `get_memory_estimate_static` is implemented for this model's child.
        If False, calling `get_memory_estimate_static_child` will raise a NotImplementedError.
        """
        return self._get_model_base().can_estimate_memory_usage_static()

    @property
    def n_children(self) -> int:
        """Returns the count of fitted children"""
        return len(self.models)

    @property
    def has_oof(self) -> bool:
        """Whether this model carries out-of-fold predictions over the training data.

        Structural rather than a check on `_oof_pred_proba`: `save(save_oof=True)` moves the
        predictions to a side file and leaves the attribute None.
        """
        return self._bagged_mode or self._child_oof or self._refit_oof

    @property
    def can_infer_oof(self) -> bool:
        """Whether OOF predictions can be *recomputed*, e.g. on permuted features.

        Requires the per-fold models that produced the OOF, so this is False for both cases
        where they are unavailable: `_child_oof`, where the OOF is internal to one model and
        has no per-fold models to re-predict with, and `_refit_oof`, where `refit_folds`
        discarded them. OOF permutation feature importance needs this.
        """
        return self.is_fit() and not (self._child_oof or self._refit_oof)

    def is_valid_oof(self) -> bool:
        return self.is_fit() and self.has_oof

    def predict_proba_oof(self, **kwargs) -> np.array:
        # TODO: Require is_valid == True (add option param to ignore is_valid)
        return self._predict_proba_oof(self._oof_pred_proba, self._oof_pred_model_repeats)

    def predict_proba_oof_per_fold(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Each fold model's out-of-fold predictions, in child order: (positions of its validation rows as int64, its
        predictions on them, a view into one array of every fold's predictions). The folds are those of
        `get_oof_fold_val_idx`, and `predict_proba_oof` is the per-row average of these predictions. A bag with a
        single child has one entry over every row.

        Only kept when the bag was fit with `oof_per_fold=True`.
        """
        if not self.params.get("oof_per_fold", False):
            raise AssertionError(
                f"{self.name} keeps no per-fold out-of-fold predictions: fit it with `oof_per_fold=True`."
            )
        self._load_oof_per_fold()
        return [(rows.astype(np.int64), pred) for rows, pred in self._oof_folds(self._oof_per_fold)]

    @staticmethod
    def _oof_folds(per_fold: dict[str, np.ndarray], start: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
        """(row positions, predictions) of each fold of `per_fold` (`_oof_per_fold`'s layout) from fold `start` on,
        as views."""
        rows, pred, offsets = per_fold["rows"], per_fold["pred"], per_fold["offsets"]
        return [(rows[begin:end], pred[begin:end]) for begin, end in zip(offsets[start:-1], offsets[start + 1 :])]

    @staticmethod
    def _append_oof_folds(
        per_fold: dict[str, np.ndarray] | None, folds: list[tuple[np.ndarray, np.ndarray]], n_rows: int
    ) -> dict:
        """`per_fold` (`_oof_per_fold`'s flat layout, or None) with `folds`, (row positions, predictions) per fold,
        appended, for a bag of `n_rows` rows."""
        sizes = np.array([len(rows) for rows, _ in folds], dtype=np.int64)
        offsets = np.zeros(1, dtype=np.int64) if per_fold is None else per_fold["offsets"]
        previous = [] if per_fold is None else [per_fold]
        return {
            "rows": np.concatenate([p["rows"] for p in previous] + [rows for rows, _ in folds]),
            "pred": np.concatenate([p["pred"] for p in previous] + [pred for _, pred in folds]),
            "offsets": np.concatenate([offsets, offsets[-1] + np.cumsum(sizes)]),
            "n_rows": n_rows,
        }

    @staticmethod
    def _pooled_oof(per_fold: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """The pooled out-of-fold arrays (per-row sum of the predictions and number of folds) of `per_fold`
        (`_oof_per_fold`'s layout), summed in child order."""
        oof_pred_proba = np.zeros((per_fold["n_rows"], *per_fold["pred"].shape[1:]), dtype=np.float64)
        oof_pred_model_repeats = np.zeros(per_fold["n_rows"], dtype=np.uint8)
        for rows, pred in BaggedEnsembleModel._oof_folds(per_fold):  # a fold's rows are unique; folds share rows
            oof_pred_proba[rows] += pred
            oof_pred_model_repeats[rows] += 1
        return oof_pred_proba, oof_pred_model_repeats

    @classmethod
    def _oof_per_fold_dir(cls, path: str) -> str:
        return os.path.join(path, "utils", cls._oof_per_fold_dirname)

    @classmethod
    def _read_oof_per_fold(cls, path: str, verbose: bool = True) -> dict[str, np.ndarray]:
        """The per-fold out-of-fold predictions saved under the bag at `path`: its part files, in order, as one."""
        directory = cls._oof_per_fold_dir(path)
        names = sorted((f for f in os.listdir(directory) if f.startswith("part-")), key=lambda f: int(f[5:-4]))
        parts = [load_pkl.load(path=os.path.join(directory, name), verbose=verbose) for name in names]
        folds = [fold for part in parts for fold in cls._oof_folds(part)]
        return cls._append_oof_folds(None, folds, n_rows=parts[-1]["n_rows"])

    def _save_oof_per_fold(self, path: str):
        """Save the per-fold predictions under the bag at `path`: the folds added since they were last saved or read
        there as a new part file, or, if they were last saved elsewhere or not at all, all of them, replacing any
        part files there."""
        directory = self._oof_per_fold_dir(path)
        n_folds = len(self._oof_per_fold["offsets"]) - 1
        if self._oof_per_fold_saved is not None and self._oof_per_fold_saved[0] == path:
            start = self._oof_per_fold_saved[1]
        else:
            start = 0
            shutil.rmtree(directory, ignore_errors=True)
        if start < n_folds:
            os.makedirs(directory, exist_ok=True)
            part_index = len([f for f in os.listdir(directory) if f.startswith("part-")])
            begin = self._oof_per_fold["offsets"][start]
            part = {
                "rows": self._oof_per_fold["rows"][begin:],
                "pred": self._oof_per_fold["pred"][begin:],
                "offsets": self._oof_per_fold["offsets"][start:] - begin,
                "n_rows": self._oof_per_fold["n_rows"],
            }
            save_pkl.save(path=os.path.join(directory, f"part-{part_index:03d}.pkl"), object=part)
        self._oof_per_fold_saved = (path, n_folds)

    @staticmethod
    def _predict_proba_oof(oof_pred_proba, oof_pred_model_repeats, return_type=np.float32) -> np.array:
        """Average each row's fold predictions, emitting NaN for rows no fold validated.

        A row with ``oof_pred_model_repeats == 0`` was never in a validation fold, so it has no
        out-of-fold prediction. The accumulator still holds its initial 0 for that row, so
        returning it as-is would present a fabricated prediction of 0 as a real one -- silently
        wrong for anything that consumes out-of-fold predictions as features (a stacker) or as a
        score (the weighted ensemble). NaN says "missing" instead, which consumers can detect;
        ``score_with_oof`` masks these rows out via the same ``repeats`` array.

        Partial coverage arises when folds are fit incrementally (``k_fold_start`` /
        ``k_fold_end``) and when the validation scheme deliberately leaves rows unvalidated, as
        forward-chaining temporal splits do with the earliest time block.
        """
        uncovered = oof_pred_model_repeats == 0
        oof_pred_model_repeats_without_0 = np.where(uncovered, 1, oof_pred_model_repeats)
        if oof_pred_proba.ndim == 2:
            oof_pred_model_repeats_without_0 = oof_pred_model_repeats_without_0[:, None]
        oof_pred_proba = (oof_pred_proba / oof_pred_model_repeats_without_0).astype(return_type)
        if uncovered.any():
            oof_pred_proba[uncovered] = np.nan
        return oof_pred_proba

    def _init_misc(self, **kwargs):
        child = self._get_model_base().convert_to_template()
        child.initialize(**kwargs)
        self.eval_metric = child.eval_metric
        self.stopping_metric = child.stopping_metric
        self.quantile_levels = child.quantile_levels
        self.normalize_pred_probas = child.normalize_pred_probas
        self._params_aux_child = child.params_aux

    def preprocess(self, X: pd.DataFrame, preprocess_nonadaptive: bool = True, model: AbstractModel = None, **kwargs):
        if preprocess_nonadaptive:
            if model is None:
                if not self.models:
                    return X
                model = self.models[0]
            model = self.load_child(model)
            return model.preprocess(X, preprocess_stateful=False)
        else:
            return X

    def _get_cv_splitter(self, n_splits: int, n_repeats: int, groups=None) -> CVSplitter:
        return CVSplitter(
            n_splits=n_splits,
            n_repeats=n_repeats,
            groups=groups,
            stratify=self.is_stratified(),
            bin=self.is_binned(),
            n_bins=self.params.get("n_bins", None),
            custom_splits=self.params.get("custom_splits", None),
            random_state=self._random_state,
        )

    def _fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: pd.DataFrame = None,
        y_val: pd.Series = None,
        X_pseudo: pd.DataFrame = None,
        y_pseudo: pd.Series = None,
        k_fold: int = None,
        k_fold_start: int = 0,
        k_fold_end: int = None,
        n_repeats: int = 1,
        n_repeat_start: int = 0,
        groups: pd.Series = None,
        _skip_oof: bool = False,
        fold_time_floor: float | None = None,
        **kwargs,
    ):
        """

        Parameters
        ----------
        X : pd.DataFrame
            The training data features.
        y : pd.Series
            The training data ground truth labels.
        X_val : pd.DataFrame, default None
            The validation data features.
            Ignored by BaggedEnsembleModel.
        y_val : pd.Series, default None
            The validation data ground truth labels.
            Ignored by BaggedEnsembleModel.
        X_pseudo : pd.DataFrame, default None
            Pseudo data features.
            If specified, this data is added to each fold model's training data.
        y_pseudo : pd.Series, default None
            Pseudo data ground truth labels.
            If specified, this data is added to each fold model's training data.
        k_fold : int | None, default None
            If int, must be a value >=1. Passing 0 will result in an exception.
            If >1, will fit with `k_fold` folds per n_repeat.
                This splits X and y into `k_fold` chunks to fit `k_fold` models, each with `k-1` chunks used for training and the remaining used for validation.
            If 1, will only fit 1 model using all the training data.
                This is generally reserved for models which are refits of previously trained bags (along with specifying `_skip_oof=True`).
                This can also be used for models which support child oof generation (Random Forest, Extra Trees, KNN).
            If None, defaults to 5 if `groups` is None. Else it will be set based on `groups`.
        k_fold_start : int, default 0
            The fold to start fitting on.
            This allows for fitting only a subset of the bagged ensemble's folds per fit call, if desired.
        k_fold_end : int, default None
            The fold to stop fitting on.
            This allows for fitting only a subset of the bagged ensemble's folds per fit call, if desired.
            If None, will be set to `k_fold`.
        n_repeats : int, default 1
            The number of bagging sets (aka repeats).
            If 1, will only fit `k_fold` models.
            If >1, will fit `n_repeats * k_fold` models.
            For each repeat, will split X and y with an incrementing random seed.
        n_repeat_start : int, default 0
            The repeat to start on.
            This allows for fitting only a subset of the bagged ensemble's repeats per fit call, if desired.
        groups : pd.Series, default None
            If specified, will split X and y based on `groups`, with each sample going to a specific group.
            Overrides `k_fold` and disables `n_repeats>1` if specified.
        _skip_oof : bool, default False
            If True, will not calculate the out-of-fold predictions from the fold models.
            This should be set to True when performing a bagged refit.
        fold_time_floor : float, default None
            When continuing a set (`k_fold_start > 0`, e.g. the trainer's `complete_bags`), each fold's time limit is at
            least this multiple of the mean fit time of the folds already fit (more for a fold fit with fewer CPUs),
            so the remaining folds train as long as those did. None keeps the usual per-fold limits.
        kwargs : dict,
            Arguments passed downstream to the fold models.

        Returns
        -------
        BaggedEnsembleModel
            The fitted bagged ensemble model.
            In most cases this is `self`.
            If `refit_folds=True`, then instead the refit version of the bagged ensemble is returned.

        """
        use_child_oof = self.params.get("use_child_oof", False)
        if use_child_oof and groups is not None:
            logger.log(20, f"\tForcing `use_child_oof=False` because `groups` is specified")
            use_child_oof = False
        if use_child_oof and self.params.get("custom_splits", None) is not None:
            # `use_child_oof` replaces cross-validation with the child model's own internal
            # estimate (e.g. a random forest's out-of-bag predictions), which is built by
            # resampling rows independently. Explicit splits are supplied precisely when rows are
            # NOT independent -- group-disjoint or forward-in-time validation -- so that estimate
            # would leak across the boundary the splits exist to enforce, and score far better
            # than an honest one. Same reasoning as the `groups` case above; this covers the
            # channel that grouped / temporal validation actually arrives through (`custom_splits`
            # from `ag_args_ensemble`, or resolved from a `validation_structure`).
            logger.log(20, "\tForcing `use_child_oof=False` because `custom_splits` is specified")
            use_child_oof = False
        if use_child_oof:
            if self.is_fit():
                # TODO: We may want to throw an exception instead and avoid calling fit more than once
                return self
            k_fold = 1
            k_fold_end = None
            groups = None
        else:
            k_fold, k_fold_end = self._update_k_fold(k_fold=k_fold, k_fold_end=k_fold_end)
        if k_fold is None and groups is None:
            k_fold = 5
        if k_fold is None or k_fold > 1:
            k_fold = self._get_cv_splitter(n_splits=k_fold, n_repeats=n_repeats, groups=groups).n_splits
        max_sets = self._get_model_params().get("max_sets", None)
        if max_sets is not None:
            if n_repeats > max_sets:
                n_repeats = max_sets
        self._validate_bag_kwargs(
            k_fold=k_fold,
            k_fold_start=k_fold_start,
            k_fold_end=k_fold_end,
            n_repeats=n_repeats,
            n_repeat_start=n_repeat_start,
            groups=groups,
            use_child_oof=use_child_oof,
            skip_oof=_skip_oof,
        )
        if k_fold_end is None:
            k_fold_end = k_fold

        model_base = self._get_model_base()
        model_base.rename(name="")
        kwargs["feature_metadata"] = self.feature_metadata
        kwargs["num_classes"] = self.num_classes  # TODO: maybe don't pass num_classes to children

        if self.model_base is not None and self.low_memory:
            self.save_model_base(self.model_base)
            self.model_base = None

        if self._oof_pred_proba is None and self.is_fit():
            self._load_oof()

        can_refit_full = self._get_tags_child().get("can_refit_full", False)

        if (not can_refit_full or k_fold == 1) and not self.params.get("save_bag_folds", True):
            # TODO: This is a hack to avoid a very challenging situation:
            #  in high_quality preset we don't save fold models, but for models that don't support refit_full,
            #  they must copy the first fold model instead of fitting again.
            #  Therefore we must override save_bag_folds for these unsupported models so that the refit versions have a fold model to copy.
            #  This could be implemented better by only keeping the first fold model artifact and avoid saving the other fold model artifacts (lower disk usage)
            #  However, this is complex to code accounting for the fitting strategies and would be prone to difficult to diagnose bugs.
            self._save_bag_folds_forced = True
            if k_fold != 1:
                # Only log in the situation where functionality is currently suboptimal
                logger.log(20, "\tForcing `save_bag_folds=True` because child model does not support `refit_full`.")

        refit_folds = self.params.get("refit_folds", False)
        if refit_folds == "after_ensemble":
            # A child that cannot refit_full keeps its folds (forced above) and is copied by the
            # refit instead, so nothing is pending for it.
            self._refit_folds_pending = can_refit_full and k_fold != 1
            refit_folds = False
        save_bag_folds = self.save_bag_folds
        if k_fold == 1:
            self._fit_single(
                X=X,
                y=y,
                X_pseudo=X_pseudo,
                y_pseudo=y_pseudo,
                model_base=model_base,
                use_child_oof=use_child_oof,
                skip_oof=_skip_oof,
                **kwargs,
            )
            return self
        else:
            if refit_folds:
                if n_repeat_start != 0 or k_fold_start != 0:
                    raise AssertionError(
                        f"n_repeat_start and k_fold_start must be 0 with refit_folds=True, values: ({n_repeat_start}, {k_fold_start})"
                    )
                # A first set fit only up to `k_fold_end` (the trainer's `validation_folds`) refits from the folds
                # it has: they provide the out-of-fold predictions of their rows, the refit the predictions.
                save_bag_folds = False
                # Only a partial set's refit (`validation_folds`) is time-limited, with its folds kept as the fallback.
                time_limit_refit_folds = kwargs.get("time_limit", None) if k_fold_end < k_fold else None
                time_start_refit_folds = time.time()
                if kwargs.get("time_limit", None) is not None:
                    fold_start = n_repeat_start * k_fold + k_fold_start
                    fold_end = (n_repeats - 1) * k_fold + k_fold_end
                    folds_to_fit = fold_end - fold_start
                    # Reserve time for final refit model: its estimate when the child has one, else 1.2 folds' share
                    refit_time = self._estimate_refit_time(X=X, y=y, num_gpus=kwargs.get("num_gpus"))
                    if refit_time is None:
                        kwargs["time_limit"] = kwargs["time_limit"] * folds_to_fit / (folds_to_fit + 1.2)
                    else:
                        kwargs["time_limit"] = kwargs["time_limit"] - refit_time
                    # The refit gets the time the folds leave and may not fit in it: the folds are kept until it has,
                    # so a bag whose refit runs out of time predicts from its folds.
                    save_bag_folds = time_limit_refit_folds is not None
            self._fit_folds(
                X=X,
                y=y,
                model_base=model_base,
                X_pseudo=X_pseudo,
                y_pseudo=y_pseudo,
                k_fold=k_fold,
                k_fold_start=k_fold_start,
                k_fold_end=k_fold_end,
                n_repeats=n_repeats,
                n_repeat_start=n_repeat_start,
                save_folds=save_bag_folds,
                groups=groups,
                fold_time_floor=fold_time_floor,
                refit=bool(refit_folds) or self._refit_folds_pending,
                **kwargs,
            )
            # FIXME: Cleanup self
            # FIXME: Support `can_refit_full=False` models
            if refit_folds:
                refit_template = self.convert_to_refit_full_template(name_suffix=None)
                refit_template.params["use_child_oof"] = False
                if time_limit_refit_folds is None:
                    kwargs["time_limit"] = None
                else:
                    kwargs["time_limit"] = time_limit_refit_folds - (time.time() - time_start_refit_folds)
                try:
                    if kwargs["time_limit"] is not None and kwargs["time_limit"] <= 0:
                        raise TimeLimitExceeded
                    # _skip_oof=True to avoid inferring on training data needlessly.
                    refit_template.fit(X=X, y=y, k_fold=1, _skip_oof=True, **kwargs)
                except TimeLimitExceeded:
                    logger.log(
                        20,
                        f"\tNo time left to refit {self.name} on all rows: it predicts from its {self.n_children} fold(s).",
                    )
                    self._refit_folds_fallback = True
                    return self
                if save_bag_folds:
                    # the refit replaces the folds kept for the fallback
                    refit_children = set(refit_template.models)
                    for child in self.models:
                        name = child if isinstance(child, str) else child.name
                        if name not in refit_children:
                            shutil.rmtree(os.path.join(self.path, name), ignore_errors=True)
                refit_template._oof_pred_proba = self._oof_pred_proba
                refit_template._oof_pred_model_repeats = self._oof_pred_model_repeats
                refit_template._oof_per_fold = self._oof_per_fold
                # These OOF predictions were made by the folds fit just above, not by the refit's
                # single child, and `refit_template`'s own splitter knows nothing about them.
                # Record the provenance, and carry the folds' validation indices over so each OOF
                # row can still be attributed to the fold that produced it.
                refit_template._refit_oof = True
                refit_template._oof_fold_val_idx = self._get_oof_fold_val_idx_from_splitters(X=X, y=y)
                refit_template.fit_time += self.fit_time + self.predict_time
                refit_template.predict_time = self.predict_time
                return refit_template
            else:
                return self

    def _estimate_refit_time(self, X: pd.DataFrame, y: pd.Series, num_gpus=None) -> float | None:
        """Seconds the refit on all of `X` (`refit_folds`) is estimated to take, None when the child defines no
        fit-time estimate (see `AbstractModel.estimate_fit_time`). The refit predicts nothing during its fit."""
        model_base = self._get_model_base()
        if not model_base.can_estimate_fit_time_static():
            return None
        hyperparameters = copy.deepcopy(model_base.get_params()["hyperparameters"])
        model_base._apply_refit_hyperparameters(hyperparameters)
        return model_base.estimate_fit_time_static(
            X=X,
            y=y,
            hyperparameters=hyperparameters,
            problem_type=self.problem_type,
            num_classes=self.num_classes,
            num_gpus=num_gpus,
        )

    def get_oof_fold_val_idx(self, X: pd.DataFrame, y: pd.Series) -> list[np.ndarray]:
        """Validation rows behind this model's OOF predictions, one entry per child.

        Entries are positions into `X`, uniformly across the cases below.

        Covers all three ways a model can come to have OOF, so callers do not have to branch on
        the provenance flags themselves:

        - bagged: each fold's validation rows, from the splitters that produced them.
        - `_refit_oof`: the indices carried over from the folds the refit discarded.
        - `_child_oof`: one entry spanning every row, since a single child produced the OOF for
          all of them.

        Raises if the model has no OOF to describe.
        """
        if not self.has_oof:
            raise AssertionError(f"Model has no out-of-fold predictions (model={self.name})")
        if self._refit_oof:
            if self._oof_fold_val_idx is None:
                raise AssertionError(
                    f"Fold validation indices were dropped with the OOF predictions (model={self.name})"
                )
            return self._oof_fold_val_idx
        if self._child_oof:
            return [np.arange(len(X))]
        return self._get_oof_fold_val_idx_from_splitters(X=X, y=y)

    def _get_oof_fold_val_idx_from_splitters(self, X: pd.DataFrame, y: pd.Series) -> list[np.ndarray]:
        """Validation indices of each fitted fold, in child order, as positions into `X`."""
        all_kfolds = []
        for n_repeat, k in enumerate(self._k_per_n_repeat):
            kfolds = self._cv_splitters[n_repeat].split(X=X, y=y)
            all_kfolds += kfolds[n_repeat * k : (n_repeat + 1) * k]
        if self._k_fold_end:  # the fitted first folds of a set that is not complete
            n_repeat = len(self._k_per_n_repeat)
            kfolds = self._cv_splitters[n_repeat].split(X=X, y=y)
            all_kfolds += kfolds[n_repeat * self._k : n_repeat * self._k + self._k_fold_end]
        return [val_idx for _train_idx, val_idx in all_kfolds]

    def validate_fit_args(self, X: pd.DataFrame, **kwargs):
        super().validate_fit_args(X=X, feature_metadata=self._feature_metadata, **kwargs)
        model_base = self._get_model_base()
        model_base.validate_fit_args(X=X, feature_metadata=self._feature_metadata, **kwargs)

    def _update_k_fold(self, k_fold: int, k_fold_end: int = None, verbose: bool = True) -> tuple[int, int]:
        """Update k_fold and k_fold_end in case num_folds was specified"""
        k_fold_override = self.params.get("num_folds", None)
        if k_fold_override is not None:
            if k_fold is not None:
                if k_fold != k_fold_override and verbose:
                    logger.log(
                        20,
                        f"\tSetting folds to {k_fold_override}. Ignoring `k_fold={k_fold}` because `num_folds={k_fold_override}` overrides.",
                    )
                if k_fold_end is not None and k_fold_end == k_fold:
                    k_fold_end = k_fold_override
            k_fold = k_fold_override
        return k_fold, k_fold_end

    def _get_child_aux_val(self, key: str, default=None):
        assert self.is_initialized(), "Model must be initialized before calling self._get_child_aux_val!"
        return self._params_aux_child.get(key, default)

    def _validate_bag_kwargs(
        self,
        *,
        k_fold: int,
        k_fold_start: int,
        k_fold_end: int,
        n_repeats: int,
        n_repeat_start: int,
        groups: pd.Series | None,
        use_child_oof: bool,
        skip_oof: bool,
    ):
        if groups is not None:
            if self._n_repeats_finished != 0:
                raise AssertionError(
                    "Bagged models cannot call fit with `groups` specified when a full k-fold set has already been fit."
                )
            if n_repeats > 1:
                raise AssertionError("Cannot perform repeated bagging with `groups` specified.")
            return

        if k_fold_end is None:
            k_fold_end = k_fold
        if k_fold is None:
            raise ValueError("k_fold cannot be None.")
        if k_fold < 1:
            raise ValueError(f"k_fold must be equal or greater than 1, value: {k_fold}")
        if n_repeat_start != self._n_repeats_finished:
            raise ValueError(
                f"n_repeat_start must equal self._n_repeats_finished, values: ({n_repeat_start}, {self._n_repeats_finished})"
            )
        if n_repeats <= n_repeat_start:
            raise ValueError(f"n_repeats must be greater than n_repeat_start, values: ({n_repeats}, {n_repeat_start})")
        if k_fold_start != self._k_fold_end:
            raise ValueError(
                f"k_fold_start must equal previous k_fold_end, values: ({k_fold_start}, {self._k_fold_end})"
            )
        if k_fold_start >= k_fold_end:
            # TODO: Remove this limitation if n_repeats > 1
            raise ValueError(f"k_fold_end must be greater than k_fold_start, values: ({k_fold_end}, {k_fold_start})")
        if (n_repeats - n_repeat_start) > 1 and k_fold_end != k_fold:
            # TODO: Remove this limitation
            raise ValueError(
                f"k_fold_end must equal k_fold when (n_repeats - n_repeat_start) > 1, values: ({k_fold_end}, {k_fold})"
            )
        if self._k is not None and self._k != k_fold:
            raise ValueError(
                f"k_fold must equal previously fit k_fold value for the current n_repeat, values: ({k_fold}, {self._k})"
            )
        if use_child_oof and not self._get_tags_child().get("valid_oof", False):
            raise AssertionError(
                f"`use_child_oof=True` was specified, "
                f"but the model {self._child_type.__name__} does not support this option. (valid_oof=False)\n"
                f"\tTo enable this logic, `{self._child_type.__name__}._predict_proba_oof` must be implemented "
                f"and `tags['valid_oof'] = True` must be set in `{self._child_type.__name__}._more_tags`."
            )
        if (
            k_fold == 1
            and not skip_oof
            and not use_child_oof
            and not self._get_tags().get("can_get_oof_from_train", False)
        ):
            logger.log(
                30,
                f"\tWARNING: Fitting bagged model with `k_fold=1`, "
                f"but this model doesn't support getting out-of-fold predictions from training data!\n"
                f"\t\tThe model will be fit on 100% of the training data without any validation split.\n"
                f"\t\tIt will then predict on the same data used to train for generating out-of-fold predictions. "
                f"This will likely be EXTREMELY overfit and produce terrible results.\n"
                f"\t\tWe strongly recommend not forcing bagged models to use `k_fold=1`. "
                f"Instead, specify `use_child_oof=True` if the model supports this option.",
            )

    def predict_proba_children(
        self,
        X: pd.DataFrame,
        children_idx: list[int] = None,
        normalize=None,
        preprocess_nonadaptive: bool = True,
        **kwargs,
    ) -> list[np.ndarray]:
        """
        Returns the prediction probabilities for each child model

        Runs the same per-child pass as `predict_proba`, keeping every child's array instead of
        summing them; `predict_proba_from_children` turns the list into the bag's own output, so a
        caller who needs both gets them from one pass over the children. Unlike `predict_proba`, the
        bag's `ag.max_batch_size` is not applied here (each child's `predict_proba` still chunks by
        its own value).

        Parameters
        ----------
        X : pd.DataFrame
            The input data to predict on
        children_idx : list[int], default = None
            The list of child indices to get results from, based on position in `self.models`.
            The returned list will be in the order specified in `children_idx`.
            If None, will predict with all children in `self.models` order.
        normalize: bool, default = None
            Whether to normalize the output.
            If None, uses the model default.
        preprocess_nonadaptive : bool, default = True
            [Advanced] If False, assumes `X` has already been preprocessed in the non-adaptive stage and skips this preprocessing.
        **kwargs :
            Data preprocessing kwargs

        Returns
        -------
        List of prediction probabilities for each child model.
        """
        return list(
            self._iter_child_outputs(
                X,
                method="predict_proba",
                children_idx=children_idx,
                normalize=normalize,
                preprocess_nonadaptive=preprocess_nonadaptive,
                **kwargs,
            )
        )

    def predict_children(
        self,
        X: pd.DataFrame,
        children_idx: list[int] = None,
        normalize=None,
        preprocess_nonadaptive: bool = True,
        **kwargs,
    ) -> list[np.ndarray]:
        """
        Returns the predictions for each child model

        Parameters
        ----------
        X : pd.DataFrame
            The input data to predict on
        children_idx : list[int], default = None
            The list of child indices to get results from, based on position in `self.models`.
            The returned list will be in the order specified in `children_idx`.
            If None, will predict with all children in `self.models` order.
        normalize: bool, default = None
            Whether to normalize the output.
            If None, uses the model default.
        preprocess_nonadaptive : bool, default = True
            [Advanced] If False, assumes `X` has already been preprocessed in the non-adaptive stage and skips this preprocessing.
        **kwargs :
            Data preprocessing kwargs

        Returns
        -------
        List of predictions for each child model.
        """
        return list(
            self._iter_child_outputs(
                X,
                method="predict",
                children_idx=children_idx,
                normalize=normalize,
                preprocess_nonadaptive=preprocess_nonadaptive,
                **kwargs,
            )
        )

    def _iter_child_outputs(
        self,
        X: pd.DataFrame,
        *,
        method: str,
        children_idx: list[int] | None = None,
        normalize=None,
        preprocess_nonadaptive: bool = True,
        **kwargs,
    ) -> Iterator[np.ndarray]:
        """Each requested child's `method` (`"predict_proba"` or `"predict"`) on `X`, one array at a time.

        The one per-child pass behind `predict_proba`, `predict_proba_children` and `predict_children`:
        `X` is preprocessed once through the first child (unless `preprocess_nonadaptive` is False), then
        every child is loaded and run in `children_idx` order (all children in `self.models` order by
        default). A generator, so a consumer that only sums the arrays never holds more than one of them.
        """
        if children_idx is None:
            children_idx = list(range(self.n_children))
        children = [self.models[index] for index in children_idx]
        model = self.load_child(children[0])
        if preprocess_nonadaptive:
            X = self.preprocess(X, model=model, **kwargs)
        yield getattr(model, method)(X=X, preprocess_nonadaptive=False, normalize=normalize)
        for model in children[1:]:
            model = self.load_child(model)
            yield getattr(model, method)(X=X, preprocess_nonadaptive=False, normalize=normalize)

    @staticmethod
    def mean_pred_proba_children(
        pred_proba_children: Iterable[np.ndarray], *, n_children: int | None = None, in_place: bool = False
    ) -> np.ndarray:
        """The bag's mean of its children's `predict_proba` outputs, formed the way `predict_proba` forms it.

        The first array is the accumulator, the others are added to it one at a time and the sum is
        divided by their count, so dtype, accumulation order and therefore the result are those of
        `predict_proba` on the same rows. The first array is copied unless `in_place` (the bag's own
        `predict_proba` passes arrays nobody else holds and skips the copy). `n_children`, when given,
        must equal the number of arrays: the mean of a subset of the children is not the bag's output.
        """
        iterator = iter(pred_proba_children)
        try:
            y_pred_proba = next(iterator)
        except StopIteration:
            raise ValueError("mean_pred_proba_children needs the predictions of at least one child") from None
        if not in_place:
            y_pred_proba = y_pred_proba.copy()
        count = 1
        for y_pred_proba_child in iterator:
            y_pred_proba += y_pred_proba_child
            count += 1
        if n_children is not None and count != n_children:
            raise ValueError(f"expected the predictions of {n_children} children, got {count}")
        return y_pred_proba / count

    def predict_proba_from_children(self, pred_proba_children: Sequence[np.ndarray]) -> np.ndarray:
        """`predict_proba`'s output for the rows whose per-child arrays `predict_proba_children` returned.

        The mean of the arrays (`mean_pred_proba_children`), then the bag's post-hoc calibration
        (temperature scaling or conformalization, when fitted), exactly what `predict_proba` does after
        its per-child pass; the arrays are left untouched. A caller who needs the bag's output and every
        child's on the same rows runs `predict_proba_children` once and derives the bag's output here.
        Every child must be present (`predict_proba_children` with its default `children_idx`).
        """
        y_pred_proba = self.mean_pred_proba_children(pred_proba_children, n_children=self.n_children)
        return self._apply_calibration(y_pred_proba)

    def _predict_proba_internal(self, X, *, normalize: bool | None = None, **kwargs):
        return self.mean_pred_proba_children(
            self._iter_child_outputs(X, method="predict_proba", normalize=normalize, **kwargs),
            n_children=self.n_children,
            in_place=True,
        )

    def _predict_proba(self, X, normalize=False, **kwargs) -> np.ndarray:
        return self.predict_proba(X=X, normalize=normalize, **kwargs)

    def score_with_oof(self, y, sample_weight=None):
        self._load_oof()
        valid_indices = self._oof_pred_model_repeats > 0
        y = y[valid_indices]
        y_pred_proba = self.predict_proba_oof()[valid_indices]
        if sample_weight is not None:
            sample_weight = sample_weight[valid_indices]
        return self.score_with_y_pred_proba(y=y, y_pred_proba=y_pred_proba, sample_weight=sample_weight)

    def _fit_single(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        model_base: AbstractModel,
        use_child_oof: bool,
        time_limit: float = None,
        skip_oof: bool = False,
        X_pseudo: pd.DataFrame = None,
        y_pseudo: pd.Series = None,
        sample_weight_pseudo: np.ndarray = None,
        **kwargs,
    ):
        if self.is_fit():
            raise AssertionError("Model is already fit.")
        if self._n_repeats != 0:
            raise ValueError(
                f"n_repeats must equal 0 when fitting a single model with k_fold == 1, value: {self._n_repeats}"
            )
        model_base.name = f"{model_base.name}S1F1"
        model_base.set_contexts(path_context=os.path.join(self.path, model_base.name))
        time_start_fit = time.time()

        is_pseudo = X_pseudo is not None and y_pseudo is not None
        # FIXME: This can lead to poor performance. Probably not bugged, but rather all pseudolabels can come from the same class...
        #  Consider pseudolabelling to respect the original distribution
        if is_pseudo:
            # FIXME: Consider use_child_oof with pseudo labels! Need to keep track of indices
            logger.log(15, f"{len(X_pseudo)} extra rows of pseudolabeled data added to training set for {self.name}")
            assert_pseudo_column_match(X=X, X_pseudo=X_pseudo)
            # Needs .astype(X.dtypes) because pd.concat will convert categorical features to int/float unexpectedly. Need to convert them back to original.
            X_fit = pd.concat([X, X_pseudo], axis=0, ignore_index=True).astype(X.dtypes)
            y_fit = pd.concat([y, y_pseudo], axis=0, ignore_index=True)
            if sample_weight_pseudo is not None:
                kwargs["sample_weight"] = np.concatenate([kwargs["sample_weight"], sample_weight_pseudo])
        else:
            X_fit = X
            y_fit = y
        log_resources_prefix = f"Fitting 1 model on all data"
        if use_child_oof:
            log_resources_prefix += f" (use_child_oof={use_child_oof})"
        log_resources_prefix += " | "

        model_base.fit(
            X=X_fit,
            y=y_fit,
            time_limit=time_limit,
            random_seed=self.random_seed,
            log_resources=True,
            log_resources_prefix=log_resources_prefix,
            **kwargs,
        )
        model_base.fit_time = time.time() - time_start_fit
        model_base.predict_time = None
        if not skip_oof:
            X_len = len(X)
            # Check if pred_proba is going to take too long
            if time_limit is not None and X_len >= 10000:
                max_allowed_time = time_limit * 1.3  # allow some buffer
                time_left = max(
                    max_allowed_time - model_base.fit_time,
                    time_limit * 0.1,  # At least 10% of time_limit
                    10,  # At least 10 seconds
                )
                # Sample at most 500 rows to estimate prediction time of all rows
                # TODO: Consider moving this into end of abstract model fit for all models.
                #  Currently this only fixes problem when in bagged mode, if not bagging, then inference could still be problematic
                n_sample = min(500, round(X_len * 0.1))
                frac = n_sample / X_len
                X_sample = X.sample(n=n_sample)
                time_start_predict = time.time()
                model_base.predict_proba(X_sample)
                time_predict_frac = time.time() - time_start_predict
                time_predict_estimate = time_predict_frac / frac
                logger.log(15, f"\t{round(time_predict_estimate, 2)}s\t= Estimated out-of-fold prediction time...")
                if time_predict_estimate > time_left:
                    logger.warning(
                        f"\tNot enough time to generate out-of-fold predictions for model. Estimated time required was {round(time_predict_estimate, 2)}s compared to {round(time_left, 2)}s of available time."
                    )
                    raise TimeLimitExceeded

            if use_child_oof:
                logger.log(
                    15,
                    "\t`use_child_oof` was specified for this model. It will function similarly to a bagged model, but will only fit one child model.",
                )
                time_start_predict = time.time()
                if model_base._get_tags().get("valid_oof", False):
                    # For models with the ability to produce their own OOF, such as RandomForest OOB and KNN-LOO,
                    # we get their OOF predictions on the full data, then limit to the original training data.
                    self._oof_pred_proba = model_base.predict_proba_oof(X=X_fit, y=y_fit)[: len(X)]
                else:
                    logger.warning(
                        "\tWARNING: `use_child_oof` was specified but child model does not have a dedicated `predict_proba_oof` method. This model may have heavily overfit validation scores."
                    )
                    self._oof_pred_proba = model_base.predict_proba(X=X)
                self._child_oof = True
                model_base.predict_time = time.time() - time_start_predict
                model_base.val_score = model_base.score_with_y_pred_proba(y=y, y_pred_proba=self._oof_pred_proba)
            else:
                can_get_oof_from_train = self._get_tags().get("can_get_oof_from_train", False)
                if not can_get_oof_from_train:
                    # TODO: Consider raising an exception in v1.0 release, we don't want this happening when not intended.
                    logger.log(
                        30,
                        f"\tWARNING: Setting `self._oof_pred_proba` by predicting on train directly! "
                        f"This is probably a bug or the user specified `num_folds=1` "
                        f"as an `ag_args_ensemble` hyperparameter... Results may be very poor.\n"
                        f'\t\tIf this is intended, set the model tag "can_get_oof_from_train" to True '
                        f"in `{self.__class__.__name__}._more_tags` to avoid this warning.",
                    )
                self._oof_pred_proba = model_base.predict_proba(
                    X=X
                )  # TODO: Cheater value, will be overfit to valid set
            self._oof_pred_model_repeats = np.ones(shape=len(X), dtype=np.uint8)
            if self.params.get("oof_per_fold", False):  # the single child is the one fold, over every row
                row_dtype = get_smallest_valid_dtype_int(min_val=0, max_val=max(len(X) - 1, 0))
                self._oof_per_fold = self._append_oof_folds(
                    None, [(np.arange(len(X), dtype=row_dtype), self._oof_pred_proba)], n_rows=len(X)
                )
                self._oof_pred_proba, self._oof_pred_model_repeats = self._pooled_oof(self._oof_per_fold)
        model_base.record_predict_info(X=X)
        model_base.reduce_memory_size(remove_fit=True, remove_info=False, requires_save=True)
        if not self.save_bag_folds:
            model_base.model = None
        if self.low_memory:
            self.save_child(model_base)
        self.add_child(model=model_base, add_child_times=True, add_child_resources=True)
        self._set_n_repeat_single()

    def _set_n_repeat_single(self):
        """Sets variables that track `n_repeats` to values that represent having only 1 child in the bag."""
        self._n_repeats = 1
        self._n_repeats_finished = 1
        self._k_per_n_repeat = [1]
        self._bagged_mode = False

    def _get_default_fold_fitting_strategy(self):
        try:
            try_import_ray()
            fold_fitting_strategy = (
                "parallel_distributed" if DistributedContext.is_distributed_mode() else "parallel_local"
            )
        except Exception as e:
            warning_msg = f"Will use sequential fold fitting strategy because import of ray failed. Reason: {str(e)}"
            dup_filter.attach_filter_targets(warning_msg)
            logger.warning(warning_msg)
            fold_fitting_strategy = "sequential_local"
        assert fold_fitting_strategy in ["parallel_distributed", "parallel_local", "sequential_local"]
        return fold_fitting_strategy

    def _get_fold_fitting_strategy(self, model_base, num_gpus):
        fold_fitting_strategy = self.params.get("fold_fitting_strategy", "auto")
        if num_gpus is not None and not isinstance(num_gpus, str):
            # Use a specialized fitting strategy for CPU or GPU models if specified.
            if num_gpus > 0:
                fold_fitting_strategy = self.params.get("fold_fitting_strategy_gpu", fold_fitting_strategy)
            else:
                fold_fitting_strategy = self.params.get("fold_fitting_strategy_cpu", fold_fitting_strategy)
        if fold_fitting_strategy == "auto":
            fold_fitting_strategy = self._get_default_fold_fitting_strategy()
        if not self.low_memory and fold_fitting_strategy in ["parallel_local", "parallel_distributed"]:
            # Parallel workers hand their fold models (and the data) back through files; an in-memory bag fits its
            # folds in this process so that nothing is written.
            logger.log(20, "	Using sequential fold fitting because the bagged model is kept in memory.")
            fold_fitting_strategy = "sequential_local"
        disable_parallel_fitting = self.params.get("_disable_parallel_fitting", False)
        if fold_fitting_strategy in ["parallel_local", "parallel_distributed"]:
            if fold_fitting_strategy == "parallel_local":
                fold_fitting_strategy = ParallelLocalFoldFittingStrategy
            else:
                fold_fitting_strategy = ParallelDistributedFoldFittingStrategy
            if disable_parallel_fitting:
                fold_fitting_strategy = SequentialLocalFoldFittingStrategy
                logger.log(
                    20,
                    f"\t{model_base.__class__.__name__} does not support parallel folding yet. Will use sequential folding instead",
                )
        elif fold_fitting_strategy == "sequential_local":
            fold_fitting_strategy = SequentialLocalFoldFittingStrategy
        else:
            raise ValueError(
                f"{fold_fitting_strategy} is not a valid option for fold_fitting_strategy. Valid options are: parallel_local and sequential_local"
            )
        return fold_fitting_strategy

    def _fit_folds(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        model_base: AbstractModel,
        X_pseudo: pd.DataFrame = None,
        y_pseudo: pd.Series = None,
        k_fold: int = None,
        k_fold_start: int = 0,
        k_fold_end: int = None,
        n_repeats: int = 1,
        n_repeat_start: int = 0,
        time_limit: float = None,
        sample_weight=None,
        save_folds: bool = True,
        groups=None,
        num_cpus: int = None,
        num_gpus: float = None,
        fold_time_floor: float | None = None,
        refit: bool = False,
        **kwargs,
    ):
        # This bag's `validate_fit_args` already validated the fit constraints against the full
        # training data, for itself and for the child template. Every fold model is a deepcopy of
        # `model_base` fit on a (k-1)/k slice, so re-validating there would reject models the bag
        # correctly accepted (e.g. `ag.min_rows` satisfied by the full split but not by a slice).
        model_base._fit_constraints_validated_upstream = True
        fold_fitting_strategy_cls = self._get_fold_fitting_strategy(model_base=model_base, num_gpus=num_gpus)
        # TODO: Preprocess data here instead of repeatedly
        # FIXME: Raise exception if multiclass/binary and a single val fold contains all instances of a class. (Can happen if custom groups is specified)
        time_start = time.time()
        if k_fold_start != 0:
            cv_splitter = self._cv_splitters[n_repeat_start]
        else:
            cv_splitter = self._get_cv_splitter(n_splits=k_fold, n_repeats=n_repeats, groups=groups)
        if k_fold != cv_splitter.n_splits:
            k_fold = cv_splitter.n_splits
        if k_fold_end is None:
            k_fold_end = k_fold
        if cv_splitter.n_repeats < n_repeats:
            # If current cv_splitter doesn't have enough n_repeats for all folds, then create a new one.
            cv_splitter = self._get_cv_splitter(n_splits=k_fold, n_repeats=n_repeats, groups=groups)

        fold_fit_args_list, n_repeats_started, n_repeats_finished = self._generate_fold_configs(
            X=X,
            y=y,
            cv_splitter=cv_splitter,
            k_fold_start=k_fold_start,
            k_fold_end=k_fold_end,
            n_repeat_start=n_repeat_start,
            n_repeat_end=n_repeats,
            vary_seed_across_folds=self.params["vary_seed_across_folds"],
            random_seed_offset=self.params["model_random_seed"],
        )

        fold_fit_args_list = [dict(fold_ctx=fold_ctx) for fold_ctx in fold_fit_args_list]

        oof_pred_proba, oof_pred_model_repeats = self._construct_empty_oof(X=X, y=y)
        # With `oof_per_fold`, the strategy files each fold's predictions here by fold name, as folds can finish in
        # any order; they join `_oof_per_fold` in child order below.
        oof_per_fold = {} if self.params.get("oof_per_fold", False) else None
        models = []

        num_folds = len(fold_fit_args_list)
        num_folds_parallel = self.params.get("num_folds_parallel", "auto")
        if num_folds_parallel == "auto":
            num_folds_parallel = num_folds
        fold_fitting_strategy_args = dict(
            model_base=model_base,
            model_base_kwargs=kwargs,
            bagged_ensemble_model=self,
            X=X,
            y=y,
            X_pseudo=X_pseudo,
            y_pseudo=y_pseudo,
            sample_weight=sample_weight,
            time_limit=time_limit,
            time_start=time_start,
            models=models,
            oof_pred_proba=oof_pred_proba,
            oof_pred_model_repeats=oof_pred_model_repeats,
            oof_per_fold=oof_per_fold,
            save_folds=save_folds,
            num_cpus=num_cpus,
            num_gpus=num_gpus,
            groups=groups,
        )
        if fold_time_floor is not None and self.n_children and self.fit_time:
            fold_fitting_strategy_args["time_limit_fold_min"] = fold_time_floor * self.fit_time / self.n_children
            fold_fitting_strategy_args["time_limit_fold_min_num_cpus"] = self.fit_num_cpus_child
        # noinspection PyCallingNonCallable
        if issubclass(fold_fitting_strategy_cls, ParallelFoldFittingStrategy):
            fold_fitting_strategy_args["num_jobs"] = num_folds
            fold_fitting_strategy_args["num_folds_parallel"] = num_folds_parallel
        fold_fitting_strategy: FoldFittingStrategy = fold_fitting_strategy_cls(**fold_fitting_strategy_args)
        if refit:
            # the bag refits on all rows after its folds (`refit_folds`): a refit that cannot fit skips the model now
            fold_fitting_strategy.validate_refit_gpu_memory_usage()

        if isinstance(fold_fitting_strategy, ParallelFoldFittingStrategy):
            num_parallel_jobs = fold_fitting_strategy.num_parallel_jobs
            num_cpus_per = fold_fitting_strategy.resources_model["num_cpus"]
            num_gpus_per = fold_fitting_strategy.resources_model["num_gpus"]
            mem_est_proportion_per_fold = fold_fitting_strategy.mem_est_proportion_per_fold()
            extra_log = (
                f" ({num_parallel_jobs} workers, "
                f"per: cpus={num_cpus_per}, gpus={num_gpus_per}, "
                f"memory={(100 * mem_est_proportion_per_fold):.2f}%)"
            )
        elif isinstance(fold_fitting_strategy, SequentialLocalFoldFittingStrategy):
            num_cpus_per = fold_fitting_strategy.resources["num_cpus"]
            num_gpus_per = fold_fitting_strategy.resources["num_gpus"]
            extra_log = f" (sequential: cpus={num_cpus_per}, gpus={num_gpus_per})"
        else:
            extra_log = ""

        logger.log(
            20,
            f"\tFitting {len(fold_fit_args_list)} child models "
            f"({fold_fit_args_list[0]['fold_ctx']['model_name_suffix']} - {fold_fit_args_list[-1]['fold_ctx']['model_name_suffix']}) | "
            f"Fitting with {fold_fitting_strategy.__class__.__name__}"
            f"{extra_log}",
        )

        # noinspection PyCallingNonCallable
        for fold_fit_args in fold_fit_args_list:
            fold_fitting_strategy.schedule_fold_model_fit(**fold_fit_args)
        fold_fitting_strategy.after_all_folds_scheduled()
        if self._refit_folds_pending:
            # The refit needs nothing of the folds but their trained parameters (their times went
            # into the bag as they finished, their predictions into the OOF arrays), so those are
            # taken now and the fold models are not kept: the strategies hand them back as
            # weightless objects, or as `_UnsavedFold` records from Ray workers, never as files.
            self._params_trained_children = self._get_compressed_params(
                model_params_list=[child.params_trained for child in models]
            )

        # Do this to maintain model name order based on kfold split regardless of which model finished first in parallel mode
        # An in-memory bag (`low_memory=False`) gets the fitted fold objects back from the strategy and keeps those;
        # otherwise the children are on disk and only their names are kept.
        fitted_children = {child.name: child for child in models if isinstance(child, AbstractModel)}
        for fold_fit_args in fold_fit_args_list:
            model_name = fold_fit_args["fold_ctx"]["model_name_suffix"]
            # No need to add child times or save child here as this already occurred in the fold_fitting_strategy
            self.add_child(
                model=fitted_children.get(model_name, model_name), add_child_times=False, add_child_resources=False
            )
        self._bagged_mode = True

        if oof_per_fold is not None:  # the pooled arrays derive from the folds, in child order
            self._oof_per_fold = self._append_oof_folds(
                self._oof_per_fold,
                [oof_per_fold[fold_fit_args["fold_ctx"]["model_name_suffix"]] for fold_fit_args in fold_fit_args_list],
                n_rows=len(X),
            )
            self._oof_pred_proba, self._oof_pred_model_repeats = self._pooled_oof(self._oof_per_fold)
        elif self._oof_pred_proba is None:
            self._oof_pred_proba = oof_pred_proba
            self._oof_pred_model_repeats = oof_pred_model_repeats
        else:
            self._oof_pred_proba += oof_pred_proba
            self._oof_pred_model_repeats += oof_pred_model_repeats

        self._cv_splitters += [cv_splitter for _ in range(n_repeats_started)]
        self._k_per_n_repeat += [k_fold for _ in range(n_repeats_finished)]
        self._n_repeats = n_repeats
        if k_fold == k_fold_end:
            self._k = None
            self._k_fold_end = 0
            self._n_repeats_finished = self._n_repeats
        else:
            self._k = k_fold
            self._k_fold_end = k_fold_end
            self._n_repeats_finished = self._n_repeats - 1
        self._folds_pending = k_fold != k_fold_end

    @staticmethod
    def _generate_fold_configs(
        *,
        X: pd.DataFrame,
        y: pd.Series,
        cv_splitter: CVSplitter,
        k_fold_start: int,
        k_fold_end: int,
        n_repeat_start: int,
        n_repeat_end: int,
        vary_seed_across_folds: bool,
        random_seed_offset: int,
    ) -> (list, int, int):
        """
        Generates fold configs given a cv_splitter, k_fold start-end and n_repeat start-end.
        Fold configs are used by inheritors of FoldFittingStrategy when fitting fold models.

        Returns a list of fold configs, the number of started repeats, and the number of finished repeats.
        """
        k_fold = cv_splitter.n_splits
        kfolds = cv_splitter.split(X=X, y=y)

        fold_start = n_repeat_start * k_fold + k_fold_start
        fold_end = (n_repeat_end - 1) * k_fold + k_fold_end
        folds_to_fit = fold_end - fold_start

        fold_fit_args_list = []
        n_repeats_started = 0
        n_repeats_finished = 0
        for repeat in range(n_repeat_start, n_repeat_end):  # For each repeat
            is_first_set = repeat == n_repeat_start
            is_last_set = repeat == (n_repeat_end - 1)
            if (not is_first_set) or (k_fold_start == 0):
                n_repeats_started += 1

            fold_in_set_start = k_fold_start if repeat == n_repeat_start else 0
            fold_in_set_end = k_fold_end if is_last_set else k_fold

            for fold_in_set in range(fold_in_set_start, fold_in_set_end):  # For each fold
                fold = fold_in_set + (repeat * k_fold)
                fold_ctx = dict(
                    model_name_suffix=f"S{repeat + 1}F{fold_in_set + 1}",  # S5F3 = 3rd fold of the 5th repeat set
                    fold=kfolds[fold],
                    is_last_fold=fold == (fold_end - 1),
                    folds_to_fit=folds_to_fit,
                    folds_finished=fold - fold_start,
                    folds_left=fold_end - fold,
                    random_seed=random_seed_offset + fold if vary_seed_across_folds else random_seed_offset,
                )

                fold_fit_args_list.append(fold_ctx)

            if fold_in_set_end == k_fold:
                n_repeats_finished += 1

        assert len(fold_fit_args_list) == folds_to_fit, "fold_fit_args_list is not the expected length!"

        return fold_fit_args_list, n_repeats_started, n_repeats_finished

    def estimate_memory_usage_child(self, **kwargs) -> int:
        """
        Estimates the memory usage of the child model while training.
        Returns
        -------
            int: number of bytes will be used during training
        """
        assert self.is_initialized(), "Only estimate memory usage after the model is initialized."
        return self._get_model_base().estimate_memory_usage(**kwargs)

    def estimate_memory_usage_static_child(self, **kwargs) -> int:
        """
        Estimates the memory usage of the child model while training.
        Returns
        -------
            int: number of bytes will be used during training
        """
        return self._get_model_base().estimate_memory_usage_static(**kwargs)

    # TODO: Augment to generate OOF after shuffling each column in X (Batching), this is the fastest way.
    # TODO: Reduce logging clutter during OOF importance calculation (Currently logs separately for each child)
    # Generates OOF predictions from pre-trained bagged models, assuming X and y are in the same row order as used in .fit(X, y)
    def compute_feature_importance(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        features: list[str] = None,
        silent: bool = False,
        time_limit: float = None,
        is_oof: bool = False,
        from_children: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        """

        Parameters
        ----------
        X: pd.DataFrame
            The data to use for calculating feature importance.
        y: pd.Series
            The ground truth to use for calculating feature importance.
        features: list[str], default = None,
            The list of features to compute feature importances for.
            If None, all features are computed.
        silent: bool, default = False
            If True, silences logs.
        time_limit: float, default = None
            If specified, will early stop shuffle set repeats when time limit would be exceeded.
            If is_oof or from_children is True, the individual child models are processed one by one and early stopped if time limit would be exceeded.
        is_oof: bool, default = False
            If True, calculates feature importance for each child model on the out-of-fold indices, treating X as the original training data.
        from_children: bool, default = False
            If True, calculates feature importance for each child model without averaging child predictions.
            If False, calculates feature importance for the bagged ensemble via averaging of the child predictions.
        kwargs

        Returns
        -------
        A pandas DataFrame of feature importances.
        """
        if features is None:
            # FIXME: use FULL features (children can have different features)
            features = self.load_child(model=self.models[0]).features
        if not is_oof and not from_children:
            return super().compute_feature_importance(
                X, y, features=features, time_limit=time_limit, silent=silent, **kwargs
            )
        fi_fold_list = []
        model_index = 0
        if time_limit is not None:
            time_limit_per_child = time_limit / self.n_children
        else:
            time_limit_per_child = None
        if not silent:
            logging_message = f"Computing feature importance via permutation shuffling for {len(features)} features using out-of-fold (OOF) data aggregated across {self.n_children} child models..."
            if time_limit is not None:
                logging_message = f"{logging_message} Time limit: {time_limit}s..."
            logger.log(20, logging_message)

        time_start = time.time()
        early_stop = False
        children_completed = 0
        log_final_suffix = ""
        for n_repeat, k in enumerate(self._k_per_n_repeat):
            if is_oof:
                if not self.can_infer_oof:
                    raise AssertionError(
                        "Model trained with no validation data cannot get feature importance on training data, please specify new test data to compute feature importances (model=%s)"
                        % self.name
                    )
                kfolds = self._cv_splitters[n_repeat].split(X=X, y=y)
                cur_kfolds = kfolds[n_repeat * k : (n_repeat + 1) * k]
            else:
                cur_kfolds = [(None, list(range(len(X))))] * k
            for i, fold in enumerate(cur_kfolds):
                _, test_index = fold
                model = self.load_child(self.models[model_index + i])
                fi_fold = model.compute_feature_importance(
                    X=X.iloc[test_index, :],
                    y=y.iloc[test_index],
                    features=features,
                    time_limit=time_limit_per_child,
                    silent=silent,
                    log_prefix="\t",
                    importance_as_list=True,
                    **kwargs,
                )
                fi_fold_list.append(fi_fold)

                children_completed += 1
                if time_limit is not None and children_completed != self.n_children:
                    time_now = time.time()
                    time_left = time_limit - (time_now - time_start)
                    time_child_average = (time_now - time_start) / children_completed
                    if time_left < (time_child_average * 1.1):
                        log_final_suffix = f" (Early stopping due to lack of time...)"
                        early_stop = True
                        break
            if early_stop:
                break
            model_index += k
        # TODO: DON'T THROW AWAY SAMPLES! USE LARGER N
        fi_list_dict = dict()
        for val in fi_fold_list:
            val = val["importance"].to_dict()  # TODO: Don't throw away stddev information of children
            for key in val:
                if key not in fi_list_dict:
                    fi_list_dict[key] = []
                fi_list_dict[key] += val[key]
        fi_df = _compute_fi_with_stddev(fi_list_dict)

        if not silent:
            logger.log(
                20,
                f"\t{round(time.time() - time_start, 2)}s\t= Actual runtime (Completed {children_completed} of {self.n_children} children){log_final_suffix}",
            )

        return fi_df

    def get_features(self) -> list[str]:
        assert self.is_fit(), "The model must be fit before calling the get_features method."
        return self.load_child(self.models[0]).get_features()

    def load_child(self, model: AbstractModel | str, verbose: bool = False) -> AbstractModel:
        if isinstance(model, str):
            if self._refit_folds_pending:
                raise AssertionError(
                    f"{self.name} was fit with refit_folds='after_ensemble' and kept no fold models; "
                    "refit it (`refit_full`) before using it."
                )
            return self._load_child_from_disk(model, verbose=verbose)
        else:
            return model

    def _load_child_from_disk(self, model_name: str, verbose: bool = False) -> AbstractModel:
        child_path = self.create_contexts(os.path.join(self.path, model_name))
        return self._child_type.load(path=child_path, verbose=verbose)

    def add_child(self, model: AbstractModel | str, add_child_times: bool = False, add_child_resources: bool = False):
        """
        Add a new fit child model to `self.models`

        Parameters
        ----------
        model : AbstractModel | str
            The child model to add. If str, it is the name of the model.
        add_child_times : bool, default = False
            Whether to add child metadata on times to the bag times.
            This includes fit_time, predict_time, and predict_1_time.
        """
        if self.models is None:
            self.models = []
        if isinstance(model, str):
            model_name = model
            model = None
        else:
            model_name = model.name
        if self.low_memory:
            self.models.append(model_name)
        else:
            if model is None:
                model = self.load_child(model=model_name, verbose=False)
            self.models.append(model)
        if add_child_times:
            if model is None:
                model = self.load_child(model=model_name, verbose=False)
            self._add_child_times_to_bag(model=model)
        if add_child_resources:
            if model is None:
                model = self.load_child(model=model_name, verbose=False)
            self._add_child_num_cpus(num_cpus=model.fit_num_cpus)
            self._add_child_num_gpus(num_gpus=model.fit_num_gpus)

    def save_child(self, model: AbstractModel | str, path: str | None = None, verbose: bool = False):
        """Save child model to disk."""
        if path is None:
            path = self.path
        child = self.load_child(model)
        child.set_contexts(os.path.join(path, child.name))
        child.save(verbose=verbose)

    def can_compile(self, compiler_configs=None):
        """Check if child models can compile"""
        if not self.is_fit():
            return False
        return self.load_child(self.models[0]).can_compile(compiler_configs=compiler_configs)

    def compile(self, compiler_configs=None):
        """Compile all child models"""
        assert self.is_fit(), "The model must be fit before calling the compile method."
        for child in self.models:
            child = self.load_child(child)
            child.compile(compiler_configs=compiler_configs)
            self.save_child(child)

    def get_compiler_name(self) -> str:
        assert self.is_fit(), "The model must be fit before calling the get_compiler_name method."
        return self.load_child(self.models[0]).get_compiler_name()

    # TODO: Multiply epochs/n_iterations by some value (such as 1.1) to account for having more training data than bagged models
    def convert_to_refit_full_template(self, name_suffix: str = REFIT_FULL_SUFFIX) -> AbstractModel:
        """
        After calling this function, returned model should be able to be fit without X_val, y_val using the iterations trained by the original model.

        Parameters
        ----------
        name_suffix : str, default = '_FULL'
            If name_suffix is not None, will append name_suffix to self.name when creating the template model's name.
            Be careful of setting to None or empty string, as this will lead to the template overwriting self on disk when saved.

        Returns
        -------
        model_full_template : AbstractModel
            Unfit model capable of being fit without X_val, y_val. Hyperparameters are based on post-fit self hyperparameters.
        """
        init_args = self.get_params()
        init_args["hyperparameters"]["save_bag_folds"] = True  # refit full models must save folds
        init_args["model_base"] = self.convert_to_refit_full_template_child()
        if name_suffix:
            init_args["name"] = init_args["name"] + name_suffix
        model_full_template = self.__class__(**init_args)
        return model_full_template

    def declared_refit_hyperparameters(self) -> dict:
        """Declared on the child: the bag wrapper has no hyperparameters of its own to override."""
        return self._get_model_base().declared_refit_hyperparameters()

    def convert_to_refit_full_template_child(self) -> AbstractModel:
        model_base = self._get_model_base()
        refit_params_trained = self._get_compressed_params_trained()
        refit_params = copy.deepcopy(model_base.get_params())
        self._update_hyperparameters_with_params_trained(refit_params["hyperparameters"], refit_params_trained)
        # `ag.refit_hyperparameters` is declared on the child, since it names the child's
        # hyperparameters -- the bag wrapper has none of its own to override.
        self._apply_refit_hyperparameters(refit_params["hyperparameters"])
        refit_child_template = self._child_type(**refit_params)

        return refit_child_template

    def convert_to_refit_full_via_copy(self) -> AbstractModel:
        """
        Creates a new refit_full variant of the model, but instead of training it simply copies `self` while keeping only the first fold model.
        This method is for compatibility with models that have not implemented refit_full support as a fallback.
        """
        if not self.save_bag_folds:
            raise AssertionError("Cannot perform copy-based refit_full when save_bag_folds is False!")
        __models = self.models
        self.models = []
        model_full = copy.deepcopy(self)
        self.models = __models
        child_0 = self.load_child(self.models[0])
        model_full.fit_time = None
        model_full.predict_time = None
        model_full.predict_1_time = None
        model_full.val_score = None
        model_full.rename(model_full.name + REFIT_FULL_SUFFIX)
        if model_full.low_memory:
            model_full.save_child(child_0)
        model_full.add_child(model=child_0, add_child_times=True)
        model_full._set_n_repeat_single()
        return model_full

    def get_params(self) -> dict:
        init_args = dict(
            model_base=self._get_model_base(),
            random_state=self._random_state,
        )
        init_args.update(super().get_params())
        init_args.pop("eval_metric")
        init_args.pop("problem_type")
        return init_args

    def get_hyperparameters_init_child(
        self, include_ag_args_ensemble: bool = False, child_model: AbstractModel = None
    ) -> dict:
        """

        Returns
        -------
        hyperparameters: dict
            The dictionary of user specified hyperparameters for the model.

        """
        if child_model is None:
            if self.n_children > 0:
                child_model = self.load_child(self.models[0])
            else:
                child_model = self._get_model_base()
        hyperparameters_child = child_model.get_hyperparameters_init()
        if include_ag_args_ensemble:
            hyperparameters_self = self.get_hyperparameters_init()
            if hyperparameters_self:
                hyperparameters_child["ag_args_ensemble"] = hyperparameters_self

        return hyperparameters_child

    def convert_to_template_child(self):
        return self._get_model_base().convert_to_template()

    def _get_compressed_params(self, model_params_list=None) -> dict:
        if model_params_list is None:
            model_params_list = [self.load_child(child).get_trained_params() for child in self.models]

        if len(model_params_list) == 0:
            return dict()
        model_params_compressed = dict()
        for param in model_params_list[0].keys():
            model_param_vals = [model_params[param] for model_params in model_params_list]
            if all(isinstance(val, bool) for val in model_param_vals):
                counter = Counter(model_param_vals)
                compressed_val = counter.most_common(1)[0][0]
            elif all(isinstance(val, int) for val in model_param_vals):
                compressed_val = round(mean(model_param_vals))
            elif all(isinstance(val, float) for val in model_param_vals):
                compressed_val = mean(model_param_vals)
            else:
                try:
                    counter = Counter(model_param_vals)
                    compressed_val = counter.most_common(1)[0][0]
                except TypeError:
                    compressed_val = model_param_vals[0]
            model_params_compressed[param] = compressed_val
        return model_params_compressed

    def _get_compressed_params_trained(self):
        if self._params_trained_children is not None:
            return dict(self._params_trained_children)
        model_params_list = [self.load_child(child).params_trained for child in self.models]
        return self._get_compressed_params(model_params_list=model_params_list)

    def _get_model_base(self) -> AbstractModel:
        if self.model_base is None:
            return self.load_model_base()
        else:
            return self.model_base

    def _uses_group_key(self) -> bool:
        # The bag passes its features on to its children, so it keeps the group key exactly when they read it.
        return self._child_type.uses_group_key

    def _add_child_times_to_bag(self, model: AbstractModel):
        self._add_parallel_child_times(
            fit_time=model.fit_time, predict_time=model.predict_time, predict_1_time=model.predict_1_time
        )
        assert model.predict_n_size is not None
        self._add_predict_n_size(predict_n_size_lst=[model.predict_n_size])

    def _add_parallel_child_times(self, fit_time: float, predict_time: float, predict_1_time: float):
        if self.fit_time is None:
            self.fit_time = fit_time
        else:
            self.fit_time += fit_time

        if self.predict_time is None:
            self.predict_time = predict_time
        else:
            self.predict_time += predict_time

        if self.predict_1_time is None:
            self.predict_1_time = predict_1_time
        else:
            self.predict_1_time += predict_1_time

    def _add_predict_n_size(self, predict_n_size_lst: list[float]):
        if self._predict_n_size_lst is None:
            self._predict_n_size_lst = []
        self._predict_n_size_lst += predict_n_size_lst

    def _add_child_num_cpus(self, num_cpus: int):
        if self._child_num_cpus is None:
            self._child_num_cpus = []
        self._child_num_cpus.append(num_cpus)

    def _add_child_num_gpus(self, num_gpus: float):
        if self._child_num_gpus is None:
            self._child_num_gpus = []
        self._child_num_gpus.append(num_gpus)

    @property
    def fit_num_cpus_child(self) -> int:
        """Number of CPUs used for fitting one model (i.e. a child model)"""
        if self._child_num_cpus:
            return min(self._child_num_cpus)
        else:
            return self.fit_num_cpus

    @property
    def fit_num_gpus_child(self) -> float:
        """Number of GPUs used for fitting one model (i.e. a child model)"""
        if self._child_num_gpus:
            return min(self._child_num_gpus)
        else:
            return self.fit_num_gpus

    @property
    def predict_n_size(self) -> float | None:
        if self._predict_n_size is not None:
            return self._predict_n_size
        if not self._predict_n_size_lst:
            return None
        return np.ceil(np.mean(self._predict_n_size_lst))

    @classmethod
    def load(
        cls, path: str, reset_paths: bool = True, low_memory: bool = True, load_oof: bool = False, verbose: bool = True
    ):
        model = super().load(path=path, reset_paths=reset_paths, verbose=verbose)
        if not low_memory:
            model.persist_child_models(reset_paths=reset_paths)
        if load_oof:
            model._load_oof()
        return model

    @classmethod
    def load_oof(cls, path: str, verbose: bool = True) -> np.array:
        if os.path.isdir(cls._oof_per_fold_dir(path)):  # an `oof_per_fold` bag saves only its folds' predictions
            oof_pred_proba, oof_pred_model_repeats = cls._pooled_oof(cls._read_oof_per_fold(path, verbose=verbose))
            return cls._predict_proba_oof(oof_pred_proba=oof_pred_proba, oof_pred_model_repeats=oof_pred_model_repeats)
        try:
            oof = load_pkl.load(path=os.path.join(path, "utils", cls._oof_filename), verbose=verbose)
            oof_pred_proba = oof["_oof_pred_proba"]
            oof_pred_model_repeats = oof["_oof_pred_model_repeats"]
        except FileNotFoundError:
            model = cls.load(path=path, reset_paths=True, verbose=verbose)
            model._load_oof()
            oof_pred_proba = model._oof_pred_proba
            oof_pred_model_repeats = model._oof_pred_model_repeats
        return cls._predict_proba_oof(oof_pred_proba=oof_pred_proba, oof_pred_model_repeats=oof_pred_model_repeats)

    def _load_oof(self):
        if self._oof_pred_proba is not None:
            pass
        elif self.params.get("oof_per_fold", False):
            self._load_oof_per_fold()
            self._oof_pred_proba, self._oof_pred_model_repeats = self._pooled_oof(self._oof_per_fold)
        else:
            oof = load_pkl.load(path=os.path.join(self.path, "utils", self._oof_filename))
            self._oof_pred_proba = oof["_oof_pred_proba"]
            self._oof_pred_model_repeats = oof["_oof_pred_model_repeats"]

    def _load_oof_per_fold(self):
        """Read the per-fold out-of-fold predictions (`oof_per_fold`) from their part files, unless they are in
        memory."""
        if self._oof_per_fold is None:
            self._oof_per_fold = self._read_oof_per_fold(self.path)
            self._oof_per_fold_saved = (self.path, len(self._oof_per_fold["offsets"]) - 1)

    def prepare_for_inference(self) -> None:
        """Run ``prepare_for_inference`` on every child held in memory, isolating a failing child.

        Children held as names are not loaded for this; they are prepared once a persist loads them.
        A child that raises is logged and skipped, so one child cannot keep the rest from being
        prepared.
        """
        for child in self.models:
            if isinstance(child, str):
                continue
            try:
                child.prepare_for_inference()
            except Exception as exc:
                logger.log(
                    30, f"\tprepare_for_inference failed for {child.name} ({type(exc).__name__}: {exc}); skipping."
                )

    def persist_child_models(self, reset_paths: bool = True):
        for i, model_name in enumerate(self.models):
            if isinstance(model_name, str):
                child_path = self.create_contexts(os.path.join(self.path, model_name))
                child_model = self._child_type.load(path=child_path, reset_paths=reset_paths, verbose=True)
                self.models[i] = child_model

    def unpersist_child_models(self):
        self.models = self._get_child_model_names(models=self.models)

    def _get_child_model_names(self, models: list[str | AbstractModel]) -> list[str]:
        model_names = []
        for model in models:
            if isinstance(model, str):
                model_names.append(model)
            else:
                model_names.append(model.name)
        return model_names

    def load_model_base(self) -> AbstractModel:
        return load_pkl.load(path=os.path.join(self.path, "utils", "model_template.pkl"))

    def save_model_base(self, model_base: AbstractModel):
        save_pkl.save(path=os.path.join(self.path, "utils", "model_template.pkl"), object=model_base)

    def save(self, path: str = None, verbose: bool = True, save_oof: bool = True, save_children: bool = False) -> str:
        if path is None:
            path = self.path

        if save_children:
            for child in self.models:
                self.save_child(model=child, path=path, verbose=False)

        if save_oof and self._oof_pred_proba is not None and self.params.get("oof_per_fold", False):
            self._oof_pred_proba = None  # derived from the per-fold predictions, saved below
            self._oof_pred_model_repeats = None
        elif save_oof and self._oof_pred_proba is not None:
            save_pkl.save(
                path=os.path.join(path, "utils", self._oof_filename),
                object={
                    "_oof_pred_proba": self._oof_pred_proba,
                    "_oof_pred_model_repeats": self._oof_pred_model_repeats,
                },
            )
            self._oof_pred_proba = None
            self._oof_pred_model_repeats = None
        if save_oof and self._oof_per_fold is not None:
            self._save_oof_per_fold(path)
            self._oof_per_fold = None

        _models = self.models
        if self.low_memory:
            self.models = self._get_child_model_names(self.models)
        path = super().save(path=path, verbose=verbose)
        self.models = _models
        return path

    # If `remove_fit_stack=True`, variables will be removed that are required to fit more folds and to fit new stacker models which use this model as a base model.
    #  This includes OOF variables.
    def reduce_memory_size(
        self,
        remove_fit_stack=False,
        remove_fit=True,
        remove_info=False,
        requires_save=True,
        reduce_children=False,
        **kwargs,
    ):
        super().reduce_memory_size(
            remove_fit=remove_fit, remove_info=remove_info, requires_save=requires_save, **kwargs
        )
        if remove_fit_stack:
            try:
                os.remove(os.path.join(self.path, "utils", self._oof_filename))
            except FileNotFoundError:
                pass
            shutil.rmtree(self._oof_per_fold_dir(self.path), ignore_errors=True)
            self._oof_per_fold_saved = None
            if requires_save:
                self._oof_pred_proba = None
                self._oof_pred_model_repeats = None
                self._oof_per_fold = None
                # Describes the OOF predictions just discarded, so it is dead weight without them.
                self._oof_fold_val_idx = None
            try:
                os.remove(os.path.join(self.path, "utils", "model_template.pkl"))
            except FileNotFoundError:
                pass
            if requires_save:
                self.model_base = None
            try:
                os.rmdir(os.path.join(self.path, "utils"))
            except OSError:
                pass
        if reduce_children and not self._refit_folds_pending:
            for model in self.models:
                model = self.load_child(model)
                model.reduce_memory_size(
                    remove_fit=remove_fit, remove_info=remove_info, requires_save=requires_save, **kwargs
                )
                if requires_save and self.low_memory:
                    self.save_child(model=model)

    def _model_names(self) -> list[str]:
        return self._get_child_model_names(models=self.models)

    def get_info(self, include_feature_metadata: bool = True):
        info = super().get_info(include_feature_metadata=include_feature_metadata)
        # Everything reported about the children is read in one pass, loading each child once: a child held
        # as a name is deserialized from disk, which for a model that carries large weights dominates this call.
        # Only the first child's hyperparameters are kept, so at most one loaded child is alive at a time.
        children_info = dict()
        children_params_trained = []
        child_hyperparameters_info = None
        for model in [] if self._refit_folds_pending else self.models:
            child = self.load_child(model)
            children_info[child.name] = child.get_info(include_feature_metadata=include_feature_metadata)
            children_params_trained.append(child.params_trained)
            if child_hyperparameters_info is None:
                child_hyperparameters_info = self._get_child_hyperparameters_info(child_model=child)
        if child_hyperparameters_info is None:
            # No fitted child to read from. A fitted child is preferred over the template whenever one
            # exists because `save_space` deletes `model_base`.
            child_hyperparameters_info = self._get_child_hyperparameters_info(child_model=self._get_model_base())
        child_hyperparameters, child_ag_args_fit, child_hyperparameters_user = child_hyperparameters_info
        # A child's ``memory_size`` is ``get_memory_size(allow_exception=True)`` and so ``None`` when its
        # pickle failed; such a child is left out of the sums, and the totals are ``None`` when the
        # bag's own size is unknown.
        child_memory_sizes = [
            child["memory_size"] for child in children_info.values() if child["memory_size"] is not None
        ]
        sum_memory_size_child = sum(child_memory_sizes)
        max_memory_size_child = max(child_memory_sizes) if child_memory_sizes else 0
        if info["memory_size"] is None:
            max_memory_size = None
            min_memory_size = None
        elif self.low_memory:
            max_memory_size = info["memory_size"] + sum_memory_size_child
            min_memory_size = info["memory_size"] + max_memory_size_child
        else:
            max_memory_size = info["memory_size"]
            min_memory_size = info["memory_size"] - sum_memory_size_child + max_memory_size_child

        bagged_info = dict(
            child_model_type=self._child_type.__name__,
            num_child_models=self.n_children,
            child_model_names=self._model_names(),
            _n_repeats=self._n_repeats,
            # _n_repeats_finished=self._n_repeats_finished,  # commented out because these are too technical
            # _k_fold_end=self._k_fold_end,
            # _k=self._k,
            _k_per_n_repeat=self._k_per_n_repeat,
            _random_state=self._random_state,
            low_memory=self.low_memory,  # If True, then model will attempt to use at most min_memory_size memory by having at most one child in memory. If False, model will use max_memory_size memory.
            bagged_mode=self._bagged_mode,
            max_memory_size=max_memory_size,  # Memory used when all children are loaded into memory at once.
            min_memory_size=min_memory_size,  # Memory used when only the largest child is loaded into memory.
            child_hyperparameters=child_hyperparameters,
            child_hyperparameters_user=child_hyperparameters_user,
            child_hyperparameters_fit=self._get_compressed_params(model_params_list=children_params_trained),
            child_ag_args_fit=child_ag_args_fit,
        )
        info["bagged_info"] = bagged_info
        info["children_info"] = children_info

        child_features_full = list(set().union(*[child["features"] for child in children_info.values()]))
        info["features"] = child_features_full
        info["num_features"] = len(child_features_full)

        return info

    def get_memory_size(self, allow_exception: bool = False) -> int | None:
        """The bag's own size, without its children (each child reports its own)."""
        models = self.models
        self.models = None
        try:
            return super().get_memory_size(allow_exception=allow_exception)
        finally:
            self.models = models

    def validate_fit_resources(self, **kwargs):
        self._get_model_base().validate_fit_resources(**kwargs)

    def get_minimum_resources(self, **kwargs) -> dict[str, int]:
        return self._get_model_base().get_minimum_resources(**kwargs)

    def _get_default_resources(self):
        return self._get_model_base()._get_default_resources()

    def _validate_fit_memory_usage(self, **kwargs) -> tuple[int | None, int | None]:
        # memory is checked downstream on the child model
        return None, None

    def _get_child_hyperparameters_info(self, child_model: AbstractModel) -> tuple[dict, dict, dict]:
        """A child's hyperparameters as `get_info` reports them: full, `ag_args_fit`, and user-specified."""
        child_hyperparameters_user = self.get_hyperparameters_init_child(
            include_ag_args_ensemble=False, child_model=child_model
        )
        return child_model.params, child_model.params_aux, child_hyperparameters_user

    def _construct_empty_oof(self, X: pd.DataFrame, y: pd.Series) -> tuple[np.array, np.array]:
        if self.problem_type == MULTICLASS:
            oof_pred_proba = np.zeros(shape=(len(X), len(y.unique())), dtype=np.float64)
        elif self.problem_type == SOFTCLASS:
            oof_pred_proba = np.zeros(shape=y.shape, dtype=np.float64)
        elif self.problem_type == QUANTILE:
            oof_pred_proba = np.zeros(shape=(len(X), len(self.quantile_levels)), dtype=np.float64)
        else:
            oof_pred_proba = np.zeros(shape=len(X), dtype=np.float64)
        oof_pred_model_repeats = np.zeros(shape=len(X), dtype=np.uint8)
        return oof_pred_proba, oof_pred_model_repeats

    def _hyperparameter_tune(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        hpo_executor: HpoExecutor,
        k_fold: int = None,
        k_fold_end: int = None,
        **kwargs,
    ):
        time_start = time.time()
        logger.log(15, "Starting generic AbstractModel hyperparameter tuning for %s model..." % self.name)
        k_fold, k_fold_end = self._update_k_fold(k_fold=k_fold, k_fold_end=k_fold_end)
        # initialize the model base to get necessary info for search space and estimating memory usage
        initialized_model_base = copy.deepcopy(self.model_base)
        model_init_args = self.model_base.get_params()
        model_init_args["feature_metadata"] = self.feature_metadata
        model_init_args["num_classes"] = self.num_classes
        initialized_model_base.initialize(X=X, y=y, **model_init_args)
        search_space = initialized_model_base._get_search_space()

        try:
            hpo_executor.validate_search_space(search_space, self.name)
        except EmptySearchSpace:
            return skip_hpo(X=X, y=y, X_val=X_val, y_val=y_val, **kwargs)

        directory = self.path
        os.makedirs(directory, exist_ok=True)
        train_path, val_path = hpo_executor.prepare_data(X=X, y=y, X_val=X_val, y_val=y_val, path_prefix=directory)

        model_cls = self.__class__
        init_params = copy.deepcopy(self.get_params())
        model_base = self._get_model_base()

        if not inspect.isclass(model_base):
            init_params["model_base"] = init_params["model_base"].__class__
            init_params["model_base_kwargs"] = model_base.get_params()
        # Here the hyperparameters are unprocessed search space.
        # HPO Executor will handle passing in the correct parameters.
        # But we need to keep the ag_args_fit being passed to the base model
        if "hyperparameters" in init_params["model_base_kwargs"]:
            model_base_ag_args_fit = init_params["model_base_kwargs"]["hyperparameters"].get("ag_args_fit", {})
            init_params["model_base_kwargs"]["hyperparameters"] = {"ag_args_fit": model_base_ag_args_fit}
        # We set soft time limit to avoid trials being terminated directly by ray tune
        trial_soft_time_limit = None
        if hpo_executor.time_limit is not None:
            trial_soft_time_limit = max(
                hpo_executor.time_limit * 0.9, hpo_executor.time_limit - 5
            )  # 5 seconds max for buffer

        fit_kwargs = copy.deepcopy(kwargs)
        fit_kwargs["k_fold"] = k_fold
        fit_kwargs["k_fold_end"] = k_fold_end
        fit_kwargs["feature_metadata"] = self.feature_metadata
        fit_kwargs["num_classes"] = self.num_classes
        fit_kwargs["sample_weight"] = kwargs.get("sample_weight", None)
        fit_kwargs["sample_weight_val"] = kwargs.get("sample_weight_val", None)
        fit_kwargs["verbosity"] = kwargs.get("verbosity", 2)
        fit_kwargs.pop("time_limit", None)  # time_limit already set in hpo_executor
        train_fn_kwargs = dict(
            model_cls=model_cls,
            init_params=init_params,
            time_start=time_start,
            time_limit=trial_soft_time_limit,
            fit_kwargs=fit_kwargs,
            train_path=train_path,
            val_path=val_path,
            hpo_executor=hpo_executor,
            is_bagged_model=True,
        )

        minimum_resources_per_fold = self.get_minimum_resources(
            is_gpu_available=(hpo_executor.resources.get("num_gpus", 0) > 0)
        )
        minimum_cpu_per_fold = minimum_resources_per_fold.get("num_cpus", 1)
        minimum_gpu_per_fold = minimum_resources_per_fold.get("num_gpus", 0)

        # This explicitly tells ray.Tune to not change the working directory
        # to the trial directory, giving access to paths relative to
        # the original working directory.
        os.environ["RAY_CHDIR_TO_TRIAL_DIR"] = "0"
        hpo_executor.execute(
            model_trial=model_trial,
            train_fn_kwargs=train_fn_kwargs,
            directory=directory,
            minimum_cpu_per_trial=minimum_cpu_per_fold,
            minimum_gpu_per_trial=minimum_gpu_per_fold,
            model_estimate_memory_usage=None,  # Not needed as we've already calculated it above
            adapter_type="tabular",
            trainable_is_parallel=True,
        )

        hpo_results = hpo_executor.get_hpo_results(
            model_name=self.name,
            model_path_root=self.path_root,
            time_start=time_start,
        )

        return hpo_results

    def _more_tags(self) -> dict:
        return {
            "valid_oof": True,
            "can_refit_full": True,
        }

    def _get_tags_child(self) -> dict:
        """Gets the tags of the child model."""
        return self._get_model_base()._get_tags()
