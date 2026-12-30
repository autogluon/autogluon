from __future__ import annotations

import copy
import json
import logging
import math
import os
import pickle
import time
import traceback
from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Tuple, Type, Union

import pandas as pd
from numpy import ndarray
from pandas import DataFrame, Series

from autogluon.common.utils.log_utils import reset_logger_for_remote_call
from autogluon.common.utils.pandas_utils import get_approximate_df_mem_usage
from autogluon.common.utils.resource_utils import ResourceManager
from autogluon.common.utils.try_import import try_import_ray
from autogluon.features.utils import get_smallest_valid_dtype_int

from ...pseudolabeling.pseudolabeling import assert_pseudo_column_match
from ...ray.resources_calculator import ResourceCalculatorFactory
from ...utils.exceptions import (
    AutoGluonException,
    InsufficientTime,
    NoGPUError,
    NoStackFeatures,
    NotEnoughCudaMemoryError,
    NotEnoughMemoryError,
    NotValidStacker,
    NoValidFeatures,
    TimeLimitExceeded,
)
from ..abstract.abstract_model import AbstractModel

if TYPE_CHECKING:
    from .bagged_ensemble_model import BaggedEnsembleModel

logger = logging.getLogger(__name__)

TEXT_MODEL = "TextPredictorModel"
IMAGE_MODEL = "ImagePredictorModel"
TABULAR_TORCH_MODEL = "TabularNeuralNetModel"
TABULAR_FASTAI_MODEL = "NNFastAiTabularModel"


class AbstractFoldFittingStrategy:
    def _add_fold_groups(self, kwargs_fold: dict, train_index) -> None:
        """Give the fit of a fold the groups of its train rows (`ag.subsample_rows` and `uses_groups` read them)."""
        if getattr(self, "groups", None) is not None:
            kwargs_fold["groups"] = pd.Series(self.groups).iloc[train_index]

    @abstractmethod
    def schedule_fold_model_fit(self, fold_ctx):
        """
        Schedule fold model training.
        By design this part is supposed to be 'lazy' evaluator,
        no actual training is performed here.
        Distributed fitters will handle jobs scheduling here.
        """

    @abstractmethod
    def after_all_folds_scheduled(self):
        """
        Method is called when all the folds are scheduled.
        Local fitters will perform training here.
        Distributed fitters will handle job handles and results retrieval here.
        """

    @abstractmethod
    def _fit(self, model_base, time_start_fold, time_limit_fold, fold_ctx, kwargs):
        """
        Method is called when a fold is ready to be fit
        """


class FoldFittingStrategy(AbstractFoldFittingStrategy):
    """
    Provides some default implementation for AbstractFoldFittingStrategy

    Parameters
    ----------
        model_base: AbstractModel
            The template for the folds of model to be trained on.
        model_base_kwargs: dict
            kwargs required to initialize the model base when training the model.
        bagged_ensemble_model : BaggedEnsembleModel
            The ensemble model that holds all the trained folds.
        X : DataFrame
            The training data the model will be trained on.
        y: Series
            The labels of the training data.
        sample_weight:
            The sample weight of the training data.
        time_limit: float
            Approximately how long(in seconds) the fold fitting should be run for.
            If None, no time-constraint will be enforced allowing the folds to fully train.
        time_start: float
            Time starts to fit the BaggedEnsembleModel.
        models: list
            List of models that will be trained.
        oof_pred_proba: ndarray
            Out of folds predict probabilities that are already calculated.
        oof_pred_model_repeats: ndarray,
            Number of repeats the out of folds predict probabilities has been done.
        save_folds: bool,
            Whether to save the folds to disk.
        oof_per_fold: dict, default=None
            With the bag's `oof_per_fold`, where each fold's (validation row positions, predictions) go, by fold name.
        groups: Series, default=None
            The group of each training row. The fit of a fold gets the groups of its train rows, so that
            `ag.subsample_rows` keeps groups whole and a model that reads them (`uses_groups`) gets them in `_fit`.
        time_limit_fold_ratio: float, default=0.8
            The ratio of max time limit for each fold.
            If the estimated time required exceeds this ratio, will raise TimeLimitExceed error
        time_limit_fold_min: float, default=None
            A floor on each fold's time limit, in seconds, for a fold fit with `time_limit_fold_min_num_cpus` CPUs: a
            fold fit with fewer CPUs gets proportionally more. The limit never exceeds the time left.
        time_limit_fold_min_num_cpus: int, default=None
            The CPUs `time_limit_fold_min` is given for; None leaves the floor unscaled.
    Attributes
    ----------
        X : DataFrame
            The training data the model will be trained on.
        y: Series
            The labels of the training data.
        sample_weight:
            The sample weight of the training data.
        time_limit: float
            Approximately how long(in seconds) the fold fitting should be run for.
            If None, no time-constraint will be enforced allowing the folds to fully train.
        time_start: float
            Time starts to fit the BaggedEnsembleModel.
        models: list
            List of models that will be trained.
        oof_pred_proba: ndarray
            Out of folds predict probabilities that are already calculated.
        oof_pred_model_repeats: ndarray,
            Number of repeats the out of folds predict probabilities has been done.
        jobs: list
            List of jobs that will be scheduled.
        save_folds: bool,
            Whether to save the folds to disk.
        time_limit_fold_ratio: float
            The ratio of max time limit for each fold.
    """

    def __init__(
        self,
        model_base,
        model_base_kwargs,
        bagged_ensemble_model: "BaggedEnsembleModel",
        X: DataFrame,
        y: Series,
        X_pseudo: DataFrame,
        y_pseudo: Series,
        sample_weight,
        time_limit: float,
        time_start: float,
        models: list,
        oof_pred_proba: ndarray,
        oof_pred_model_repeats: ndarray,
        save_folds: bool,
        num_cpus: int,
        num_gpus: Union[int, float],
        time_limit_fold_ratio=0.8,
        time_limit_fold_min: float | None = None,
        time_limit_fold_min_num_cpus: int | None = None,
        oof_per_fold: dict[str, tuple[ndarray, ndarray]] | None = None,
        groups: Series | None = None,
        **kwargs,
    ):
        self.model_base = model_base
        self.groups = groups
        self.model_base_kwargs = model_base_kwargs
        self.X = X
        self.y = y
        self.X_pseudo = X_pseudo
        self.y_pseudo = y_pseudo
        self.sample_weight = sample_weight
        self.time_limit = time_limit
        self.time_start = time_start
        self.models = models
        self.oof_pred_proba = oof_pred_proba
        self.oof_pred_model_repeats = oof_pred_model_repeats
        self.oof_per_fold = oof_per_fold
        # Row positions of the folds kept per fold, in the smallest unsigned integer type for the bag's rows
        self._oof_row_dtype = get_smallest_valid_dtype_int(min_val=0, max_val=max(len(X) - 1, 0))
        self.bagged_ensemble_model = bagged_ensemble_model
        self.jobs = []
        self.save_folds = save_folds
        self.time_limit_fold_ratio = time_limit_fold_ratio
        self.time_limit_fold_min = time_limit_fold_min
        self.time_limit_fold_min_num_cpus = time_limit_fold_min_num_cpus
        self.num_cpus = num_cpus
        self.num_gpus = num_gpus
        logger.debug(f"Upper level total_num_cpus, num_gpus {self.num_cpus} | {self.num_gpus}")
        self._validate_user_specified_resources()
        if not isinstance(self.num_cpus, int):
            raise TypeError(f"`num_cpus` must be an int! Found: {type(num_cpus)} | Value: {self.num_cpus}")

    def schedule_fold_model_fit(self, fold_ctx):
        raise NotImplementedError

    def _floored_fold_time_limit(self, time_limit_fold: float, time_left: float, num_cpus: int | None) -> float:
        """`time_limit_fold` raised to `time_limit_fold_min` (scaled up for a fold fit with fewer CPUs), at most
        `time_left`."""
        if self.time_limit_fold_min is None:
            return time_limit_fold
        floor = self.time_limit_fold_min
        if self.time_limit_fold_min_num_cpus and num_cpus:
            floor *= max(1.0, self.time_limit_fold_min_num_cpus / num_cpus)
        return min(max(time_limit_fold, floor), time_left)

    def after_all_folds_scheduled(self):
        raise NotImplementedError

    def _add_fold_oof(self, pred_proba: ndarray, fold_ctx: dict):
        """Add a fold's predictions on its validation rows to the out-of-fold totals, and keep them apart by fold
        when the bag keeps them per fold."""
        _, val_index = fold_ctx["fold"]
        self.oof_pred_proba[val_index] += pred_proba
        self.oof_pred_model_repeats[val_index] += 1
        if self.oof_per_fold is not None:
            self.oof_per_fold[fold_ctx["model_name_suffix"]] = (val_index.astype(self._oof_row_dtype), pred_proba)

    @property
    def _fold_time_limit_ratio(self) -> float:
        """The share of a fold's time its model is given to fit, the rest left for its out-of-fold predictions.

        A model with a fit-time estimate is checked on its fit and its out-of-fold predictions together
        (`AbstractModel._validate_fit_time`), so it is given the whole share.
        """
        return 1.0 if self.model_base.can_estimate_fit_time_static() else self.time_limit_fold_ratio

    def validate_refit_gpu_memory_usage(self):
        """The GPU memory check of the bag's refit on all rows, before any fold is fit.

        Each fold model checks its own (k-1)/k slice, so a bag that refits on all rows would
        otherwise fit every fold and only then skip the model, when the refit fails its check.
        Raises NotEnoughCudaMemoryError like the refit's own check.
        """
        self._initialized_model_base._validate_fit_gpu_memory_usage(X=self.X, num_gpus=self.num_gpus)

    def _validate_user_specified_resources(self):
        # User specified value through ag_args_fit means they want this individual model to use this amount of resources
        user_ensemble_resources = None
        user_resources_per_job = None
        # initialize the model base to get necessary info for estimating memory usage and getting resources
        self._initialized_model_base = copy.deepcopy(self.model_base)
        self._initialized_model_base.initialize(X=self.X, y=self.y, **self.model_base_kwargs)
        user_cpu_per_job = self._initialized_model_base._get_child_aux_val(key="num_cpus", default=None)
        user_gpu_per_job = self._initialized_model_base._get_child_aux_val(key="num_gpus", default=None)
        minimum_model_resources = self._initialized_model_base.get_minimum_resources(
            is_gpu_available=(self.num_gpus > 0),
        )
        minimum_model_num_cpus = minimum_model_resources.get("num_cpus", 1)
        minimum_model_num_gpus = minimum_model_resources.get("num_gpus", 0)
        logger.debug(f"minimum_model_resources: {minimum_model_resources}")
        logger.debug(f"user_cpu_per_job, user_gpu_per_job {user_cpu_per_job} | {user_gpu_per_job}")
        user_ensemble_cpu = self.bagged_ensemble_model._user_params_aux.get("num_cpus", None)
        user_ensemble_gpu = self.bagged_ensemble_model._user_params_aux.get("num_gpus", None)
        logger.debug(f"user_ensemble_cpu, user_ensemble_gpu {user_ensemble_cpu} | {user_ensemble_gpu}")
        if user_ensemble_cpu is not None or user_ensemble_gpu is not None:
            user_ensemble_resources = dict()
        if user_ensemble_cpu is not None:
            assert user_ensemble_cpu <= self.num_cpus, (
                f"Detected ensemble cpu requirement = {user_ensemble_cpu} > total cpu granted = {self.num_cpus}"
            )
            assert user_ensemble_cpu >= minimum_model_num_cpus, (
                f"Detected ensenble cpu requirement = {user_ensemble_cpu} < minimum cpu required by the model = {minimum_model_num_cpus}"
            )
            user_ensemble_resources["num_cpus"] = user_ensemble_cpu
            self.num_cpus = user_ensemble_cpu
        if user_ensemble_gpu is not None:
            assert user_ensemble_gpu <= self.num_gpus, (
                f"Detected ensemble gpu requirement = {user_ensemble_gpu} > total gpu granted = {self.num_gpus}"
            )
            assert user_ensemble_gpu >= minimum_model_num_gpus, (
                f"Detected ensenble gpu requirement = {user_ensemble_cpu} < minimum gpu required by the model = {minimum_model_num_gpus}"
            )
            user_ensemble_resources["num_gpus"] = user_ensemble_gpu
            self.num_gpus = user_ensemble_gpu
        if user_cpu_per_job is not None or user_gpu_per_job is not None:
            user_resources_per_job = dict()
        if user_cpu_per_job is not None:
            assert user_cpu_per_job <= self.num_cpus, (
                f"Detected model level cpu requirement = {user_cpu_per_job} > total cpu granted to the bagged model = {self.num_cpus}"
            )
            assert user_cpu_per_job >= minimum_model_num_cpus, (
                f"Detected model level cpu requirement = {user_cpu_per_job} < minimum cpu required by the model = {minimum_model_num_cpus}"
            )
            user_resources_per_job["num_cpus"] = user_cpu_per_job
        if user_gpu_per_job is not None:
            assert user_gpu_per_job <= self.num_gpus, (
                f"Detected model level gpu requirement = {user_gpu_per_job} > total gpu granted to the bagged model = {self.num_gpus}"
            )
            assert user_gpu_per_job >= minimum_model_num_gpus, (
                f"Detected model level gpu requirement = {user_gpu_per_job} < minimum gpu required by the model = {minimum_model_num_gpus}"
            )
            user_resources_per_job["num_gpus"] = user_gpu_per_job
        self.user_ensemble_resources = user_ensemble_resources
        self.user_resources_per_job = user_resources_per_job

    def _get_fold_time_limit(self, fold_ctx):
        _, folds_finished, folds_left, folds_to_fit, _, _, _ = self._get_fold_properties(fold_ctx)
        time_elapsed = time.time() - self.time_start
        if self.time_limit is not None:
            time_left = self.time_limit - time_elapsed
            required_time_per_fold = time_left / folds_left
            time_limit_fold = required_time_per_fold * self._fold_time_limit_ratio
            if folds_finished > 0:
                expected_time_required = time_elapsed * folds_to_fit / folds_finished
                expected_remaining_time_required = expected_time_required * folds_left / folds_to_fit
                if expected_remaining_time_required > time_left:
                    raise TimeLimitExceeded
            if time_left <= 0:
                raise TimeLimitExceeded
            time_limit_fold = self._floored_fold_time_limit(time_limit_fold, time_left, self.resources["num_cpus"])
        else:
            time_limit_fold = None
        return time_limit_fold

    def _update_bagged_ensemble(self, fold_model, pred_proba, fold_ctx):
        model_to_append = fold_model
        if not self.save_folds:
            fold_model.model = None
        # A bag awaiting its refit keeps the (now weightless) fold model in memory: nothing of the
        # folds goes to disk, and the bag reads what the refit needs from it before dropping it.
        if self.bagged_ensemble_model.low_memory and not self.bagged_ensemble_model._refit_folds_pending:
            self.bagged_ensemble_model.save_child(fold_model, verbose=False)
            model_to_append = fold_model.name
        self.models.append(model_to_append)
        self._add_fold_oof(pred_proba=pred_proba, fold_ctx=fold_ctx)
        self.bagged_ensemble_model._add_child_times_to_bag(model=fold_model)
        self.bagged_ensemble_model._add_child_num_cpus(num_cpus=fold_model.fit_num_cpus)
        self.bagged_ensemble_model._add_child_num_gpus(num_gpus=fold_model.fit_num_gpus)

    def _predict_oof(self, fold_model: AbstractModel, fold_ctx) -> Tuple[AbstractModel, ndarray]:
        fold, folds_finished, folds_left, folds_to_fit, is_last_fold, model_name_suffix, _ = self._get_fold_properties(
            fold_ctx
        )
        _, val_index = fold
        X_val_fold = self.X.iloc[val_index, :]
        y_val_fold = self.y.iloc[val_index]
        # Check to avoid unnecessarily predicting and saving a model
        # when an Exception is going to be raised later
        if self.time_limit is not None:
            if not is_last_fold:
                time_elapsed = time.time() - self.time_start
                time_left = self.time_limit - time_elapsed
                expected_time_required = time_elapsed * folds_to_fit / (folds_finished + 1)
                expected_remaining_time_required = expected_time_required * (folds_left - 1) / folds_to_fit
                if expected_remaining_time_required > time_left:
                    raise TimeLimitExceeded
        y_pred_proba = fold_model.predict_proba(X_val_fold, record_time=True)
        fold_model.val_score = fold_model.score_with_y_pred_proba(y=y_val_fold, y_pred_proba=y_pred_proba)
        fold_model.reduce_memory_size(remove_fit=True, remove_info=False, requires_save=True)
        if not self.bagged_ensemble_model.save_bag_folds:
            fold_model.model = None
        return fold_model, y_pred_proba

    @staticmethod
    def _get_fold_properties(fold_ctx):
        fold, folds_finished, folds_left, folds_to_fit, is_last_fold, model_name_suffix, random_seed = [
            fold_ctx[f]
            for f in [
                "fold",
                "folds_finished",
                "folds_left",
                "folds_to_fit",
                "is_last_fold",
                "model_name_suffix",
                "random_seed",
            ]
        ]
        return fold, folds_finished, folds_left, folds_to_fit, is_last_fold, model_name_suffix, random_seed


class SequentialLocalFoldFittingStrategy(FoldFittingStrategy):
    """
    This strategy fits the folds locally in a sequence.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        total_num_cpus = self.num_cpus
        total_num_gpus = self.num_gpus

        default_num_cpus, default_num_gpus = self._initialized_model_base._get_default_resources()
        if self.user_resources_per_job is None:
            fit_num_cpus, fit_num_gpus = default_num_cpus, default_num_gpus
        else:
            fit_num_cpus = self.user_resources_per_job.get("num_cpus", default_num_cpus)
            fit_num_gpus = self.user_resources_per_job.get("num_gpus", default_num_gpus)

        # ensure that we never use more resources than the total system resources provided
        fit_num_cpus = min(fit_num_cpus, total_num_cpus)
        fit_num_gpus = min(fit_num_gpus, total_num_gpus)

        assert fit_num_cpus >= 1
        assert fit_num_gpus >= 0

        # TODO: v1.5: Fix the below, need to consistently define what `get_minimum_resources` and `get_default_resources` mean.
        #  Currently SequentialLocal will use default resources to define the resources to fit the model
        #  But this differs from ParallelLocal which can use more than default resources if num_jobs=1 (pseudo sequential)
        #  This means ParallelLocal can use all logical cores to fit 1 model even if the model's default specifies only physical cores.
        #  Currently I think that the above code is the more correct code, as it respects `get_default_resources`
        #  TL;DR: Align logic between parallel and sequential so when num_jobs=1, they both do the same thing in terms of num_cpus and num_gpus during fit.
        # model_min_resources = self._initialized_model_base.get_minimum_resources(is_gpu_available=(self.num_gpus > 0))
        # resources_calculator = ResourceCalculatorFactory.get_resource_calculator(calculator_type="cpu" if self.num_gpus == 0 else "gpu")
        # # use minimum resource to control number of jobs running in parallel
        # min_cpu_based_on_model = model_min_resources.get("num_cpus", 1)
        # min_gpu_based_on_model = model_min_resources.get("num_gpus", 0)
        #
        # get_resources_per_job_args = dict(
        #     total_num_cpus=self.num_cpus,
        #     total_num_gpus=self.num_gpus,
        #     num_jobs=1,
        #     minimum_cpu_per_job=max(self.num_cpus, min_cpu_based_on_model),
        #     minimum_gpu_per_job=max(self.num_gpus, min_gpu_based_on_model),
        #     user_resources_per_job=self.user_resources_per_job,
        # )
        # if self.user_resources_per_job is not None:
        #     get_resources_per_job_args["minimum_cpu_per_job"] = min_cpu_based_on_model
        #     get_resources_per_job_args["minimum_gpu_per_job"] = min_gpu_based_on_model
        #
        # resources_info = resources_calculator.get_resources_per_job(**get_resources_per_job_args)

        self.resources = {"num_cpus": fit_num_cpus, "num_gpus": fit_num_gpus}

    def schedule_fold_model_fit(self, fold_ctx):
        self.jobs.append(fold_ctx)

    def after_all_folds_scheduled(self):
        for job in self.jobs:
            self._fit_fold_model(job)

    def _fit_fold_model(self, fold_ctx):
        time_start_fold = time.time()
        time_limit_fold = self._get_fold_time_limit(fold_ctx)
        fold_model = self._fit(self.model_base, time_start_fold, time_limit_fold, fold_ctx, self.model_base_kwargs)
        fold_model, pred_proba = self._predict_oof(fold_model, fold_ctx)
        self._update_bagged_ensemble(fold_model, pred_proba, fold_ctx)

    def _fit(self, model_base, time_start_fold, time_limit_fold, fold_ctx, kwargs):
        fold, folds_finished, folds_left, folds_to_fit, is_last_fold, model_name_suffix, random_seed = (
            self._get_fold_properties(fold_ctx)
        )
        train_index, val_index = fold
        X_fold, X_val_fold = self.X.iloc[train_index, :], self.X.iloc[val_index, :]
        y_fold, y_val_fold = self.y.iloc[train_index], self.y.iloc[val_index]
        fold_model = copy.deepcopy(model_base)
        fold_model.name = f"{fold_model.name}{model_name_suffix}"
        fold_model.set_contexts(os.path.join(self.bagged_ensemble_model.path, fold_model.name))
        kwargs_fold = kwargs.copy()
        is_pseudo = self.X_pseudo is not None and self.y_pseudo is not None
        if self.sample_weight is not None:
            kwargs_fold["sample_weight"] = self.sample_weight[train_index]
            kwargs_fold["sample_weight_val"] = self.sample_weight[val_index]

            if is_pseudo:
                # TODO: Add support for sample_weight when pseudo is present
                raise Exception("Sample weights given, but not used due to pseudo labelled data being given.")
            else:
                kwargs_fold["sample_weight"] = self.sample_weight[train_index]
                kwargs_fold["sample_weight_val"] = self.sample_weight[val_index]

        if random_seed is not None:
            kwargs_fold["random_seed"] = random_seed
        self._add_fold_groups(kwargs_fold, train_index)

        if is_pseudo:
            logger.log(
                15,
                f"{len(self.X_pseudo)} extra rows of pseudolabeled data added to training set for {fold_model.name}",
            )
            assert_pseudo_column_match(X=X_fold, X_pseudo=self.X_pseudo)
            X_fold = pd.concat([X_fold, self.X_pseudo], axis=0, ignore_index=True)
            y_fold = pd.concat([y_fold, self.y_pseudo], axis=0, ignore_index=True)

        num_cpus = self.num_cpus
        num_gpus = self.num_gpus
        if self.user_resources_per_job is not None:
            num_cpus = min(self.num_cpus, self.user_resources_per_job.get("num_cpus", math.inf))
            num_gpus = min(self.num_gpus, self.user_resources_per_job.get("num_gpus", math.inf))
        fold_model.fit(
            X=X_fold,
            y=y_fold,
            X_val=X_val_fold,
            y_val=y_val_fold,
            time_limit=time_limit_fold,
            num_cpus=num_cpus,
            num_gpus=num_gpus,
            **kwargs_fold,
        )
        fold_model.fit_time = time.time() - time_start_fold
        return fold_model


def plan_gpu_assignments(
    requests: List[Union[int, float]],
    total_gpus: int,
    per_device_vram: Optional[List[float]] = None,
    vram_est_per_task: Optional[float] = None,
) -> List[List[int]]:
    """Assign each GPU request to device(s), packing devices toward full utilization.

    Requests are processed in order; each holds its assignment for as long as it runs, so
    the plan describes concurrent load. A request is a GPU fraction (< 1, one device) or a
    whole-device count (int >= 1). Device selection sorts candidates on two priorities:

    1. progress toward 1.0 utilization -- the device whose assigned fraction is already
       highest (and still fits this request) is filled first, so one device reaches exactly
       1.0 before the next is touched. E.g. requests ``[0.5, 1, 0.25, 0.5]`` on 4 GPUs go to
       devices ``0, 1, 0, 2``, leaving utilizations ``0.75, 1.0, 0.5, 0``.
    2. available VRAM -- among equally-utilized devices, the most VRAM headroom, which is
       spent by ``vram_est_per_task`` as requests are placed (when both are known).

    A request that fits nowhere by these constraints falls back to the least-utilized
    device(s): the fraction/VRAM budgets upstream should prevent that, but assignment must
    never fail where round-robin would have produced something.
    """
    fraction_used = [0.0] * total_gpus
    vram_used = [0.0] * total_gpus

    def headroom(device: int) -> float:
        if not per_device_vram or device >= len(per_device_vram):
            return 0.0
        return per_device_vram[device] - vram_used[device]

    def vram_fits(device: int) -> bool:
        if not per_device_vram or not vram_est_per_task or device >= len(per_device_vram):
            return True
        return vram_used[device] + vram_est_per_task <= per_device_vram[device]

    plan: List[List[int]] = []
    for request in requests:
        if request >= 1:
            # whole devices: idle ones first, preferring the most VRAM headroom
            order = sorted(range(total_gpus), key=lambda d: (fraction_used[d], -headroom(d)))
            chosen = sorted(order[: int(request)])
            fraction_per_device = 1.0
        else:
            candidates = [
                device
                for device in range(total_gpus)
                if fraction_used[device] + request <= 1.0 + 1e-9 and vram_fits(device)
            ]
            if candidates:
                # priority 1: closest to reaching 1.0 utilization; priority 2: most VRAM
                chosen = [max(candidates, key=lambda d: (fraction_used[d], headroom(d)))]
            else:
                chosen = [min(range(total_gpus), key=lambda d: fraction_used[d])]
            fraction_per_device = request
        for device in chosen:
            fraction_used[device] += fraction_per_device
            if vram_est_per_task:
                vram_used[device] += vram_est_per_task
        plan.append(chosen)
    return plan


@dataclass
class _UnsavedFold:
    """A fold a worker fit and did not save: what a bag awaiting its refit keeps of it."""

    name: str
    params_trained: dict


# Bytes of memory of its own that a Ray worker may bring into a fold fit and still be kept for the next bag.
# A worker that is reused keeps part of what each fold fit allocated: the libraries hold on to memory, and
# neither a garbage collection nor trimming the heap gives it back. A worker with nothing but its imports
# holds a few hundred megabytes.
REUSED_WORKER_MEMORY_LIMIT = 1024**3


def _own_memory() -> int:
    """The bytes only this process holds: its resident memory without the pages it shares with other
    processes (the Ray object store, library code)."""
    process = ResourceManager.get_process()
    info = process.memory_info()
    if hasattr(info, "shared"):  # Linux
        return info.rss - info.shared
    return process.memory_full_info().uss


def _ray_fit(
    *,
    model_base: AbstractModel,
    bagged_ensemble_model_path: str,
    X: Union[str, pd.DataFrame],
    y: Union[str, pd.DataFrame],
    X_pseudo: Union[str, pd.DataFrame],
    y_pseudo: Union[str, pd.DataFrame],
    task_id: int,
    fold_ctx: Dict[str, Any],
    task_gpu_ids: List[int],
    time_limit_fold: float,
    save_bag_folds: bool,
    resources: Dict[str, Any],
    kwargs_fold: Dict[str, Any],
    head_node_id: str,
    keep_fold: bool = True,
):
    """Fit one fold on a Ray worker.

    With `keep_fold`, the fold model is saved under the bag's path and handed back by name. Without
    it (a bag awaiting its refit), nothing is written and its trained parameters come back instead.
    The last element of the result is the memory of its own the worker brought into this fit, by which
    the next bag decides whether to reuse the workers (`_make_ray_fit`).
    """
    import ray  # ray must be present

    carried_memory = _own_memory()

    if task_gpu_ids:
        # Set CUDA_VISIBLE_DEVICES to the assigned GPU IDs
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, task_gpu_ids))
        logger.debug(f"Set CUDA_VISIBLE_DEVICES to {task_gpu_ids}")

    reset_logger_for_remote_call(verbosity=kwargs_fold.get("verbosity", 2))

    node_id = ray.get_runtime_context().get_node_id()
    is_head_node = node_id == head_node_id
    logger.debug(f"head node: {is_head_node}")
    logger.debug(f"executing fold on node {node_id}")
    logger.log(10, "ray worker training")

    # Optional: Debug logging for GPU assignments
    if kwargs_fold.get("debug_gpu_assignment", False):
        try:
            import torch

            visible_gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "not set")
            num_gpus = torch.cuda.device_count()
            current_gpu = torch.cuda.current_device() if torch.cuda.is_available() else "N/A"
            print(
                f"[GPU DEBUG] CUDA_VISIBLE_DEVICES={visible_gpus}, Torch sees {num_gpus} GPUs, Using GPU {current_gpu}",
                flush=True,
            )
        except ImportError:
            pass
        except Exception as e:
            print(f"[GPU DEBUG] Could not get GPU info: {e}", flush=True)
    time_start_fold = time.time()
    fold, folds_finished, folds_left, folds_to_fit, is_last_fold, model_name_suffix, _ = (
        FoldFittingStrategy._get_fold_properties(fold_ctx)
    )
    train_index, val_index = fold
    fold_model = copy.deepcopy(model_base)
    fold_model.name = f"{fold_model.name}{model_name_suffix}"
    fold_model_local_save_path = os.path.join(bagged_ensemble_model_path, fold_model.name)
    fold_model.set_contexts(fold_model_local_save_path)
    if isinstance(X, str) and isinstance(y, str):
        logger.warning(
            "Loading pickle data from file paths. Pickle deserialization can execute arbitrary code. "
            "Only use file paths from trusted sources. Paths: X=%s, y=%s", X, y
        )
        with open(X, "rb") as X_f, open(y, "rb") as y_f:
            X = pickle.load(X_f)
            y = pickle.load(y_f)
    is_pseudo = False
    if X_pseudo is not None and y_pseudo is not None:
        if isinstance(X_pseudo, str) and isinstance(y_pseudo, str):
            logger.warning(
                "Loading pickle pseudo data from file paths. Pickle deserialization can execute arbitrary code. "
                "Only use file paths from trusted sources. Paths: X_pseudo=%s, y_pseudo=%s", X_pseudo, y_pseudo
            )
            with open(X_pseudo, "rb") as X_pseudo_f, open(y_pseudo, "rb") as y_pseudo_f:
                X_pseudo = pickle.load(X_pseudo_f)
                y_pseudo = pickle.load(y_pseudo_f)
        is_pseudo = True

    X_fold, X_val_fold = X.iloc[train_index, :], X.iloc[val_index, :]
    y_fold, y_val_fold = y.iloc[train_index], y.iloc[val_index]
    if is_pseudo:
        logger.log(15, f"{len(X_pseudo)} extra rows of pseudolabeled data added to training set for {fold_model.name}")
        X_fold = pd.concat([X_fold, X_pseudo], axis=0, ignore_index=True)
        y_fold = pd.concat([y_fold, y_pseudo], axis=0, ignore_index=True)
    try:
        fold_model.fit(
            X=X_fold,
            y=y_fold,
            X_val=X_val_fold,
            y_val=y_val_fold,
            time_limit=time_limit_fold,
            **resources,
            **kwargs_fold,
        )

        time_train_end_fold = time.time()
        fold_model.fit_time = time_train_end_fold - time_start_fold
        fold_model, pred_proba = _ray_predict_oof(
            fold_model=fold_model,
            X_val_fold=X_val_fold,
            y_val_fold=y_val_fold,
            num_cpus=resources["num_cpus"],
            save_bag_folds=save_bag_folds,
        )
        if keep_fold:
            fold_model.save()
    except (AutoGluonException, ImportError, MemoryError) as e:
        e = encode_exception(e)
        return {
            "status": "expected_error",
            "error": e,
        }

    return (
        fold_model.name,
        pred_proba,
        time_start_fold,
        time_train_end_fold,
        fold_model.predict_time,
        fold_model.predict_1_time,
        fold_model.predict_n_size,
        fold_model.fit_num_cpus,
        fold_model.fit_num_gpus,
        None if keep_fold else dict(fold_model.params_trained),
        carried_memory,
    )


def _ray_predict_oof(
    fold_model: AbstractModel,
    X_val_fold: pd.DataFrame,
    y_val_fold: pd.Series,
    num_cpus: int = -1,
    save_bag_folds: bool = True,
) -> tuple[AbstractModel, ndarray]:
    y_pred_proba = fold_model.predict_proba(X_val_fold, record_time=True, num_cpus=num_cpus)
    fold_model.val_score = fold_model.score_with_y_pred_proba(y=y_val_fold, y_pred_proba=y_pred_proba)
    fold_model.reduce_memory_size(remove_fit=True, remove_info=False, requires_save=True)
    if not save_bag_folds:
        fold_model.model = None
    return fold_model, y_pred_proba


class ParallelFoldFittingStrategy(FoldFittingStrategy):
    """
    An implementation of FoldFittingStrategy to train multiple folds in parallel.
    Folds are spread to cpu/gpu cores by ray tasks.
    Large data are stored in ray object store, which minimizes memory usage and unessary serializations.
    Trained models are saved to disk within each ray task.

    Parameters
    ----------
        num_folds_parallel: int
            Number of folds to train in parallel at once.
            Consider lower this parameter if encounter out of memory issue.
        max_memory_usage_ratio: float, default=0.8
            The ratio of max memory usage for parallel folding.
            If the estimated usage exceeds this ratio, will fall back to sequential folding.
    Attributes
    ----------
        num_cpus: int
            Number of cpu cores available.
        num_gpus: int
            Number of gpus available.
        num_parallel_jobs: int
            Number of parallel jobs to be executed once.
        max_memory_usage_ratio: float
            The ratio of max memory usage for parallel folding.
        time_start_fit: float
            The time of the first model starts training.
        time_end_fit: float
            The time of the last model finishes training.
        fit_time: float
            The amount of time used to fit all folds.
        predict_time: float
            The amount of time used to do out of folds predictions for all folds.
    """

    # The most memory of its own that a worker brought into a fold of the last bag that reused its workers and
    # returned a fold; zero once every fold of a bag returned whose workers exit after their fold. One value
    # for the bags this process fits in parallel, as they share the workers.
    _carried_by_workers: int = 0

    def __init__(
        self,
        *,
        num_jobs: int,
        num_folds_parallel: int,
        max_memory_usage_ratio: float = 0.8,
        debug_gpu_assignment: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.ray = try_import_ray()
        self.max_memory_usage_ratio = max_memory_usage_ratio
        self.debug_gpu_assignment = debug_gpu_assignment
        self.time_start_fit = None
        self.time_end_fit = None
        self.fit_time = 0
        self.predict_time = 0
        self.predict_1_time = None
        self.predict_n_size_lst = None
        self.fit_num_cpus = None
        self.fit_num_gpus = None
        # a fold is fit with no more CPUs than the bag has
        self.mem_est_model = self._initialized_model_base.estimate_memory_usage(
            X=self.X, y=self.y, num_cpus=self.num_cpus
        )
        self.mem_est_data = self._estimate_data_memory_usage()
        self.mem_available = ResourceManager.get_available_virtual_mem()
        num_folds_parallel = self.folds_to_fit_in_parallel_with_mem(
            user_specified_num_folds_parallel=num_folds_parallel
        )
        self._pseudo_sequential: bool = num_folds_parallel == 1
        self.resources, self.resources_model, self.batches, self.num_parallel_jobs = self._get_resource_suggestions(
            num_jobs=num_jobs,
            user_specified_num_folds_parallel=num_folds_parallel,
            user_resources_per_job=self.user_resources_per_job,
        )
        self._ray_fit = self._make_ray_fit()
        self._carried_memory = 0  # the most a worker brought into a fold of this bag

    def _make_ray_fit(self):
        """The Ray remote function that fits one fold, with the worker recycling policy of this bag.

        Ray exits a worker after it has run `max_calls` tasks; 0 (Ray's default) keeps the worker for
        the next task. A fresh process per fold is kept where a reused one would carry state into the
        next fold: a fold holding a GPU (any `num_gpus` in the per-task resources) leaves a CUDA context
        and the `CUDA_VISIBLE_DEVICES` set in `_ray_fit` behind, and the pseudo sequential runner relies
        on a clean process per fold for its memory hygiene (see `_run_pseudo_sequential`). CPU folds fit
        in parallel reuse their workers, so ray, autogluon and the model library are imported once per
        worker instead of inside every timed fold fit.

        Reuse ends where the workers have grown. A worker keeps part of the memory of every fold it
        fitted, so over the bags of a long fit the workers fill the machine while each fold is small.
        When a worker brought more than `REUSED_WORKER_MEMORY_LIMIT` into a fold of the last bag, the
        folds of this bag exit the workers they run on, and the bag after it starts on new ones and reuses
        them. A worker that got no fold of this bag stays, and reports what it carries in a later bag.

        What the workers carry is known to the process that fits the bags. With `fit_strategy="parallel"`
        every bag is fitted by a process of its own, so there the fold workers are reused throughout.
        """
        carried = ParallelFoldFittingStrategy._carried_by_workers
        heavy_workers = carried > REUSED_WORKER_MEMORY_LIMIT
        if heavy_workers:
            logger.log(
                15, f"\tFold workers carry {carried / 1024**3:.1f} GB from earlier fits: they exit after their fold."
            )
        fresh_worker_per_fold = self.resources["num_gpus"] > 0 or self._pseudo_sequential or heavy_workers
        self._workers_exit = fresh_worker_per_fold
        ray_remote_kwargs = {"max_calls": 1 if fresh_worker_per_fold else 0}
        if os.getenv("RAY_DISABLE_RETRIES") == "1":
            ray_remote_kwargs["max_retries"] = 0
        return self.ray.remote(**ray_remote_kwargs)(_ray_fit)

    def mem_est_proportion_per_fold(self):
        return (self.mem_est_model + self.mem_est_data) / self.mem_available

    def folds_to_fit_in_parallel_with_mem(self, user_specified_num_folds_parallel: int) -> int:
        """Check if the memory is sufficient to do parallel training"""
        mem_available = self.mem_available
        # Train 1 fold at least as the estimation might be off
        mem_est_total = self.mem_est_model + self.mem_est_data
        mem_proportion_per_fold = mem_est_total / mem_available

        model_max_memory_usage_ratio = self._initialized_model_base.params_aux.get("max_memory_usage_ratio", 1)
        max_memory_usage_ratio = self.max_memory_usage_ratio * model_max_memory_usage_ratio

        folds_to_train_with_mem_valid = mem_available / mem_est_total * max_memory_usage_ratio
        max_folds_to_train_with_mem = max(1, int(folds_to_train_with_mem_valid))
        if max_folds_to_train_with_mem == 1:
            self._initialized_model_base._validate_fit_memory_usage(
                approx_mem_size_req=mem_est_total, available_mem=mem_available
            )
        num_folds_parallel = user_specified_num_folds_parallel
        max_folds_to_train_with_mem = min(
            max_folds_to_train_with_mem, self._max_folds_in_parallel_with_vram(max_memory_usage_ratio)
        )
        if max_folds_to_train_with_mem < user_specified_num_folds_parallel:
            # If memory is not sufficient to train num_folds_parallel, reduce to max power of 2 folds that's smaller than folds_can_be_fit_in_parallel.
            num_folds_parallel = int(
                math.pow(2, math.floor((math.log10(max_folds_to_train_with_mem) / math.log10(2))))
            )
            logger.log(
                30,
                f"\tMemory not enough to fit {user_specified_num_folds_parallel} folds in parallel. "
                f"Will train {num_folds_parallel} folds in parallel instead (Estimated {mem_proportion_per_fold * 100:.2f}% memory usage per fold, "
                f"{num_folds_parallel * mem_proportion_per_fold * 100:.2f}%/{max_memory_usage_ratio * 100:.2f}% total).",
            )
        return num_folds_parallel

    def _max_folds_in_parallel_with_vram(self, max_memory_usage_ratio: float) -> float:
        """Folds that fit on the GPU at once, or ``inf`` when VRAM cannot constrain them.

        Parallel folds share one device, so co-scheduling them multiplies VRAM use while the
        RAM budget above sees nothing: only a fraction of the GPU is reserved per fold, and a
        model's memory estimate is compared against host memory. On a RAM-rich node that lets
        every fold land on one card and exhaust it, which surfaces as a CUDA OOM mid-fit
        rather than as a scheduling decision.

        Returns ``inf`` -- leaving the RAM budget to decide alone -- when no GPU is used, when
        the model cannot estimate its GPU memory (most cannot; the estimate is opt-in per
        model), or when free VRAM cannot be read. Those are the pre-existing behaviour.
        """
        if not self.num_gpus:
            return math.inf
        model = self._initialized_model_base
        if not model.can_estimate_gpu_memory_usage_static():
            return math.inf
        vram_est_model = model.estimate_gpu_memory_usage(X=self.X)
        if not vram_est_model:
            return math.inf
        per_device_vram = self._per_device_available_vram()
        if not per_device_vram:
            return math.inf
        self._vram_est_per_fold = vram_est_model

        # Folds only contend with folds on the *same* device, so capacity is summed per
        # device rather than read off one card -- and per device, because with mixed cards
        # the smallest device bounds what a fold assigned there can use.
        max_folds = sum(int(vram / vram_est_model * max_memory_usage_ratio) for vram in per_device_vram)
        if max_folds <= 1:
            # The cap bottoming out is ambiguous on its own: it means either "run folds one at a
            # time" or "not even one fold fits". Ask the model's VRAM check to tell them apart, as
            # the host-memory path does -- it raises NotEnoughCudaMemoryError, which the trainer
            # turns into a graceful skip, instead of letting the fit reach a CUDA OOM. Checked
            # against the largest device, since a single fold would be placed there.
            model._validate_fit_gpu_memory_usage(
                approx_mem_size_req=vram_est_model,
                available_mem=max(per_device_vram),
                num_gpus=self.num_gpus,
            )
            max_folds = 1
        logger.log(
            15,
            f"\tGPU memory allows {max_folds} fold(s) in parallel "
            f"(estimated {vram_est_model / 1e9:.2f} GB per fold over {len(per_device_vram)} device(s)).",
        )
        return max_folds

    def _per_device_available_vram(self) -> list[float]:
        """Available VRAM in bytes per device this bag may use; empty when undetectable.

        Devices are the logical ids ``0..num_gpus-1``, matching the ids
        ``_calculate_gpu_assignment`` hands to workers as ``CUDA_VISIBLE_DEVICES``.
        """
        n_devices = max(1, int(self.num_gpus))
        per_device = []
        for device in range(n_devices):
            vram = ResourceManager.get_available_vram(device=device)
            if not vram:
                return []
            per_device.append(float(vram))
        return per_device

    def _estimate_data_memory_usage(self):
        X_mem = get_approximate_df_mem_usage(self.X).sum()
        y_mem = get_approximate_df_mem_usage(self.y.to_frame()).sum()
        return X_mem + y_mem

    def schedule_fold_model_fit(self, fold_ctx):
        self.jobs.append(fold_ctx)

    def _get_ray_init_args(self) -> Dict[str, Any]:
        """
        Get the arguments needed to init ray runtime.
        This could differ in different context, i.e. distributed vs local
        """
        return dict(address="auto", logging_level=logging.ERROR, log_to_driver=False)

    def _process_fold_results(self, finished, unfinished, fold_ctx):
        try:
            out = self.ray.get(finished)
            if isinstance(out, dict):
                # TODO: Improve the structure of this logic for better logging
                # TODO: Also do this for HPO w/ Ray
                assert "status" in out
                assert out["status"] == "expected_error"
                err_dict = out["error"]
                err = decode_exception(err_dict)
                raise err
            else:
                (
                    fold_model,
                    pred_proba,
                    time_start_fit,
                    time_end_fit,
                    predict_time,
                    predict_1_time,
                    predict_n_size,
                    fit_num_cpus,
                    fit_num_gpus,
                    params_trained,
                    carried_memory,
                ) = out
                self._carried_memory = max(self._carried_memory, carried_memory)
                if not self._workers_exit:
                    ParallelFoldFittingStrategy._carried_by_workers = self._carried_memory
                if params_trained is not None:
                    fold_model = _UnsavedFold(name=fold_model, params_trained=params_trained)
            assert fold_ctx is not None
            self._update_bagged_ensemble(
                fold_model=fold_model,
                pred_proba=pred_proba,
                time_start_fit=time_start_fit,
                time_end_fit=time_end_fit,
                predict_time=predict_time,
                predict_1_time=predict_1_time,
                predict_n_size=predict_n_size,
                fit_num_cpus=fit_num_cpus,
                fit_num_gpus=fit_num_gpus,
                fold_ctx=fold_ctx,
            )
        except TimeLimitExceeded:
            # Terminate all ray tasks because a fold failed
            self.terminate_all_unfinished_tasks(unfinished)
            raise TimeLimitExceeded
        # NotEnoughMemoryError is an autogluon custom error,
        # it predict memory usage before hand
        # MemoryError is the actual python memory error if the process failed
        except (NotEnoughMemoryError, MemoryError):
            error_msg = "Consider decreasing folds trained in parallel by passing num_folds_parallel to ag_args_ensemble when calling `predictor.fit`."
            logger.warning(error_msg)
            # Terminate all ray tasks because a fold failed
            self.terminate_all_unfinished_tasks(unfinished)
            raise NotEnoughMemoryError
        except Exception as e:
            processed_exception = self._parse_ray_error(e)
            # Terminate all ray tasks because a fold failed
            self.terminate_all_unfinished_tasks(unfinished)
            raise processed_exception

    def _update_bagged_ensemble_times(self):
        self.fit_time = 0
        if self.time_start_fit and self.time_end_fit:
            self.fit_time = self.time_end_fit - self.time_start_fit
        self.bagged_ensemble_model._add_parallel_child_times(
            fit_time=self.fit_time, predict_time=self.predict_time, predict_1_time=self.predict_1_time
        )
        self.bagged_ensemble_model._add_predict_n_size(predict_n_size_lst=self.predict_n_size_lst)

    def _update_bagged_ensemble_child_resources(self):
        for child_num_cpus in self.fit_num_cpus:
            self.bagged_ensemble_model._add_child_num_cpus(num_cpus=child_num_cpus)
        for child_num_gpus in self.fit_num_gpus:
            self.bagged_ensemble_model._add_child_num_gpus(num_gpus=child_num_gpus)

    def _run_parallel(self, X, y, X_pseudo, y_pseudo, model_base_ref, time_limit_fold, head_node_id):
        """Fit the folds, `num_parallel_jobs` at a time.

        Ray gets a fold when one of the folds before it returned, so the folds that fit at one time are the
        ones memory, the time limit of a fold and the GPU slots were planned for. Handing Ray every fold at
        once leaves that number to the CPUs Ray counts: a Ray with more CPUs than the bag was given (one that
        was running before the fit, a cluster) fits more folds at a time than the plan.
        """
        job_fold_map = {}
        job_slot_map = {}
        gpu_assignments = {}
        pending = list(enumerate(self.jobs))
        free_slots = list(range(max(1, int(self.num_parallel_jobs))))
        unfinished = []

        while pending or unfinished:
            # spread the tasks over the free slots
            while pending and free_slots:
                task_id, fold_ctx = pending.pop(0)
                slot = free_slots.pop(0)
                ref = self._fit(
                    model_base_ref=model_base_ref,
                    X_ref=X,
                    y_ref=y,
                    X_pseudo_ref=X_pseudo,
                    y_pseudo_ref=y_pseudo,
                    time_limit_fold=time_limit_fold,
                    task_id=task_id,
                    fold_ctx=fold_ctx,
                    gpu_assignments=gpu_assignments,
                    resources=self.resources,
                    resources_model=self.resources_model,
                    head_node_id=head_node_id,
                    kwargs=self.model_base_kwargs,
                    slot=slot,
                )
                job_fold_map[ref] = fold_ctx
                job_slot_map[ref] = slot
                unfinished.append(ref)

            # update ensemble whenever a model return
            finished, unfinished = self.ray.wait(unfinished, num_returns=1)
            finished = finished[0]
            fold_ctx = job_fold_map.get(finished, None)
            self._process_fold_results(finished, unfinished, fold_ctx)
            free_slots.append(job_slot_map[finished])

        self._update_bagged_ensemble_child_resources()
        self._update_bagged_ensemble_times()

    def _run_pseudo_sequential(self, X, y, X_pseudo, y_pseudo, model_base_ref, time_limit_fold, head_node_id):
        """
        A pseudo sequential runner using ray. The advantage of this is related to memory management in Python.
        As each fold is executed in its own subprocess, the memory state of the main process is clean and does
        not rely on the unreliable garbage collector of Python. In contrast to `SequentialLocalFoldFittingStrategy`,
        this fold fitting strategy will not leak memory across fits.

        Moreover, compared to just running the default `_run_parallel`, this code also has a lower worst case memory
        overhead. Here, at most, we have the overhead of one fold. In the case of `_run_parallel` the asynchronous
        processing of the fold results can result in having up to k-1 fold overhead at the same time. Furthermore,
        a job could start fitting a model while the results are processed; resulting in the fit running out of memory
        due to the overhead of processing and storing the result.
        """
        gpu_assignments = {}

        for task_id, job in enumerate(self.jobs):
            fold_ctx = job
            ref = self._fit(
                model_base_ref=model_base_ref,
                X_ref=X,
                y_ref=y,
                X_pseudo_ref=X_pseudo,
                y_pseudo_ref=y_pseudo,
                time_limit_fold=time_limit_fold,
                task_id=task_id,
                fold_ctx=fold_ctx,
                gpu_assignments=gpu_assignments,
                resources=self.resources,
                resources_model=self.resources_model,
                head_node_id=head_node_id,
                kwargs=self.model_base_kwargs,
            )

            finished, unfinished = self.ray.wait([ref], num_returns=1)
            self._process_fold_results(finished[0], unfinished, fold_ctx)

        self._update_bagged_ensemble_times()

    def _calculate_gpu_assignment(self, task_id: int, gpus_per_task: int | float, total_gpus: int):
        assert total_gpus >= 0, f"total_gpus must be non-negative, got {total_gpus}"
        assert gpus_per_task >= 0, f"gpus_per_task must be non-negative, got {gpus_per_task}"
        assert task_id >= 0, f"task_id must be non-negative, got {task_id}"
        if gpus_per_task >= 1:
            assert isinstance(gpus_per_task, int), (
                f"When gpus_per_task >= 1, it must be an int, got {type(gpus_per_task).__name__}"
            )
        if total_gpus == 0:
            logger.debug(f"No GPUs available, CPU-only mode for task {task_id}")
            return []
        plan = self._gpu_slot_plan(gpus_per_task=gpus_per_task, total_gpus=total_gpus)
        return plan[task_id % len(plan)]

    def _gpu_slot_plan(self, gpus_per_task: int | float, total_gpus: int) -> list[list[int]]:
        """Device assignment per concurrent slot, packing GPUs toward full utilization.

        One slot per concurrently running task (``num_parallel_jobs``); tasks reuse slots as
        earlier ones finish, so the plan describes the steady-state concurrent load. Each slot
        picks device(s) by sorting candidates on two priorities:

        1. progress toward 1.0 utilization -- the device whose assigned GPU fraction is
           already highest (but still fits this task) is filled first, so one device reaches
           exactly 1.0 (e.g. two 0.5-GPU folds) before the next is touched;
        2. available VRAM -- among equally-utilized devices, the one with the most VRAM
           headroom, which also spends the per-fold VRAM estimate as slots are placed.

        A slot that fits on no device by these constraints falls back to the least-utilized
        device: the fraction/VRAM budgets upstream should prevent that, but assignment must
        never fail where the old round-robin would have produced something.
        """
        cache_key = (gpus_per_task, total_gpus, self.num_parallel_jobs)
        cached = getattr(self, "_gpu_slot_plan_cache", None)
        if cached is not None and cached[0] == cache_key:
            return cached[1]

        num_slots = max(1, int(self.num_parallel_jobs))
        vram_est = getattr(self, "_vram_est_per_fold", None)
        plan = plan_gpu_assignments(
            requests=[gpus_per_task] * num_slots,
            total_gpus=total_gpus,
            per_device_vram=self._per_device_available_vram() if vram_est else None,
            vram_est_per_task=vram_est,
        )
        self._gpu_slot_plan_cache = (cache_key, plan)
        return plan

    def after_all_folds_scheduled(self):
        if not self.ray.is_initialized():
            ray_init_args = self._get_ray_init_args()
            self.ray.init(**ray_init_args)
        # See what the ray args are
        head_node_id = self.ray.get_runtime_context().get_node_id()
        logger.debug(f"Dispatching folds on node {head_node_id}")

        # prepare shared data
        X, y, X_pseudo, y_pseudo = self._prepare_data()
        model_base_ref = self.ray.put(self.model_base)
        time_limit_fold = self._get_fold_time_limit()

        if self._pseudo_sequential:
            logger.log(
                30,
                "\t\tSwitching to pseudo sequential ParallelFoldFittingStrategy to avoid Python memory leakage.\n"
                "\t\tOverrule this behavior by setting fold_fitting_strategy to 'sequential_local' in ag_args_ensemble when when calling `predictor.fit`",
            )
            self._run_pseudo_sequential(X, y, X_pseudo, y_pseudo, model_base_ref, time_limit_fold, head_node_id)
        else:
            self._run_parallel(X, y, X_pseudo, y_pseudo, model_base_ref, time_limit_fold, head_node_id)
        self._all_folds_returned()

    def _all_folds_returned(self) -> None:
        """Every fold of the bag returned. Where the workers exit after their fold, the ones the folds ran
        on are gone with what they carried. A bag that stops early leaves the value of the bag before it."""
        if self._workers_exit:
            ParallelFoldFittingStrategy._carried_by_workers = 0

    def terminate_all_unfinished_tasks(self, unfinished_tasks):
        # Cancel everyone else, forcefully, and drain to observe their cancellations
        for task in unfinished_tasks:
            try:
                self.ray.cancel(task, force=True)
            except Exception:
                pass

        for task in unfinished_tasks:
            try:
                _ = self.ray.get(task)
            except self.ray.exceptions.TaskCancelledError:
                pass
            except Exception:
                # If something else failed while we were cancelling, ignore here
                pass

    def _fit(
        self,
        *,
        model_base_ref,
        X_ref,
        y_ref,
        X_pseudo_ref,
        y_pseudo_ref,
        time_limit_fold: float,
        task_id: int,
        fold_ctx: dict,
        gpu_assignments: dict,
        resources: dict,
        head_node_id: str,
        kwargs: dict,
        resources_model: dict = None,
        slot: int | None = None,
    ):
        """Hand one fold to Ray.

        `slot` is the one of the `num_parallel_jobs` slots the fold runs in, for the caller that knows which
        slot is free: it decides the GPUs of the fold. Without it the slots go around by `task_id`.
        """
        if resources_model is None:
            resources_model = resources
        fold, folds_finished, folds_left, folds_to_fit, is_last_fold, model_name_suffix, random_seed = (
            self._get_fold_properties(fold_ctx)
        )
        train_index, val_index = fold
        fold_ctx_ref = self.ray.put(fold_ctx)
        save_bag_folds = self.save_folds
        kwargs_fold = kwargs.copy()
        kwargs_fold["debug_gpu_assignment"] = self.debug_gpu_assignment
        # The estimate made on the full training data (`mem_est_model`) stands in for the fold's own: a
        # fold is a subset of that data, so the estimate is at least as large, and the fold skips the
        # estimation (for some models as costly as preprocessing the whole fold).
        kwargs_fold["approx_mem_size_req"] = self.mem_est_model
        is_pseudo = X_pseudo_ref is not None and y_pseudo_ref is not None
        if self.sample_weight is not None:
            if is_pseudo:
                # TODO: Add support for sample_weight when pseudo is present
                raise Exception("Sample weights given, but not used due to pseudo labelled data being given.")
            else:
                kwargs_fold["sample_weight"] = self.sample_weight[train_index]
                kwargs_fold["sample_weight_val"] = self.sample_weight[val_index]
        if random_seed is not None:
            kwargs_fold["random_seed"] = random_seed
        self._add_fold_groups(kwargs_fold, train_index)
        pg = self.ray.util.get_current_placement_group()
        gpus_per_task = resources["num_gpus"]
        if gpus_per_task >= 1:
            gpus_per_task = int(gpus_per_task)
        gpu_assignments[task_id] = self._calculate_gpu_assignment(
            task_id=task_id if slot is None else slot, gpus_per_task=gpus_per_task, total_gpus=self.num_gpus
        )
        return self._ray_fit.options(
            **resources,
            scheduling_strategy=self.ray.util.scheduling_strategies.PlacementGroupSchedulingStrategy(
                placement_group=pg
            ),
        ).remote(
            model_base=model_base_ref,
            bagged_ensemble_model_path=self.bagged_ensemble_model.path,
            X=X_ref,
            y=y_ref,
            X_pseudo=X_pseudo_ref,
            y_pseudo=y_pseudo_ref,
            task_id=task_id,
            fold_ctx=fold_ctx_ref,
            task_gpu_ids=gpu_assignments[task_id],
            time_limit_fold=time_limit_fold,
            save_bag_folds=save_bag_folds,
            resources=resources_model,
            kwargs_fold=kwargs_fold,
            head_node_id=head_node_id,
            keep_fold=not self.bagged_ensemble_model._refit_folds_pending,
        )

    def _update_bagged_ensemble(
        self,
        fold_model,
        pred_proba,
        time_start_fit,
        time_end_fit,
        predict_time,
        predict_1_time,
        predict_n_size,
        fit_num_cpus,
        fit_num_gpus,
        fold_ctx,
    ):
        self.models.append(fold_model)
        self._add_fold_oof(pred_proba=pred_proba, fold_ctx=fold_ctx)
        if self.time_start_fit:
            self.time_start_fit = min(time_start_fit, self.time_start_fit)
        else:
            self.time_start_fit = time_start_fit
        if self.time_end_fit:
            self.time_end_fit = max(time_end_fit, self.time_end_fit)
        else:
            self.time_end_fit = time_end_fit
        self.predict_time += predict_time
        if predict_1_time is not None:
            if self.predict_1_time is None:
                self.predict_1_time = 0
            self.predict_1_time += predict_1_time
        if self.predict_n_size_lst is None:
            self.predict_n_size_lst = []
        self.predict_n_size_lst.append(predict_n_size)
        if self.fit_num_cpus is None:
            self.fit_num_cpus = []
        self.fit_num_cpus.append(fit_num_cpus)
        if self.fit_num_gpus is None:
            self.fit_num_gpus = []
        self.fit_num_gpus.append(fit_num_gpus)

    def _get_fold_time_limit(self):
        time_elapsed = time.time() - self.time_start
        if self.time_limit is not None:
            time_left = self.time_limit - time_elapsed
            required_time_per_fold = time_left / self.batches
            time_limit_fold = required_time_per_fold * self._fold_time_limit_ratio
            if time_left <= 0:
                raise TimeLimitExceeded
            time_limit_fold = self._floored_fold_time_limit(
                time_limit_fold, time_left, self.resources_model["num_cpus"]
            )
        else:
            time_limit_fold = None
        return time_limit_fold

    def _get_resource_suggestions(
        self, num_jobs: int, user_specified_num_folds_parallel: int, user_resources_per_job: dict
    ) -> Tuple[dict, dict, int, int]:
        """
        Get resources per job, number of total batches, and number of jobs running in parallel for a single batch
        based on total number of jobs, user specified number of jobs to be run in parallel, and user specified resources per job.
        When user specified resources per job, will validate and force this value if legit.
        Otherwise, will try to run as many jobs in parallel as possible respecting the minimum resources required per job.
        """
        user_specified_num_folds_parallel = min(num_jobs, user_specified_num_folds_parallel)
        model_min_resources = self._initialized_model_base.get_minimum_resources(is_gpu_available=(self.num_gpus > 0))
        resources_calculator = ResourceCalculatorFactory.get_resource_calculator(
            calculator_type="cpu" if self.num_gpus == 0 else "gpu"
        )
        # use minimum resource to control number of jobs running in parallel
        min_cpu_per_job_based_on_num_folds_parallel = self.num_cpus // user_specified_num_folds_parallel
        min_gpu_per_job_based_on_num_folds_parallel = self.num_gpus / user_specified_num_folds_parallel
        min_cpu_based_on_model = model_min_resources.get("num_cpus", 1)
        min_gpu_based_on_model = model_min_resources.get("num_gpus", 0)

        get_resources_per_job_args = dict(
            total_num_cpus=self.num_cpus,
            total_num_gpus=self.num_gpus,
            num_jobs=num_jobs,
            minimum_cpu_per_job=max(min_cpu_per_job_based_on_num_folds_parallel, min_cpu_based_on_model),
            minimum_gpu_per_job=max(min_gpu_per_job_based_on_num_folds_parallel, min_gpu_based_on_model),
            user_resources_per_job=user_resources_per_job,
        )
        if user_resources_per_job is not None:
            get_resources_per_job_args["minimum_cpu_per_job"] = min_cpu_based_on_model
            get_resources_per_job_args["minimum_gpu_per_job"] = min_gpu_based_on_model

        resources_info = resources_calculator.get_resources_per_job(**get_resources_per_job_args)
        resources = resources_info.get("resources_per_job")
        if "num_gpus" not in resources:
            resources["num_gpus"] = 0
        # A count of folds: with a share of a GPU per fold the calculator returns a float (1 GPU and 0.3 of it
        # per fold: 3.33), and the folds that run at a time are the whole ones.
        num_parallel_jobs = max(1, int(resources_info.get("num_parallel_jobs") + 1e-9))
        if num_parallel_jobs > user_specified_num_folds_parallel:
            # The folds at a time that were asked for, lowered to what memory holds, are the limit. A fold gets
            # whole CPUs, so more folds can fit the CPUs than that (6 CPUs and 4 folds at a time: 1 CPU per fold,
            # 6 folds), and CPUs or GPUs given per fold say nothing about memory: of the two limits the lower
            # one holds, also for a bag whose CPUs per fold the parallel fit of the trainer set.
            num_parallel_jobs = user_specified_num_folds_parallel
            if user_resources_per_job is None or "num_cpus" not in user_resources_per_job:
                # fewer folds at a time leave each of them more CPUs, unless their CPUs were given
                resources["cpu"] = max(resources["cpu"], self.num_cpus // num_parallel_jobs)
        batches = math.ceil(num_jobs / num_parallel_jobs)

        # renname key to match ray job requirement
        resources["num_cpus"] = resources.pop("cpu")
        num_gpus = resources.pop("gpu", None)
        if num_gpus is not None and num_gpus > 0:
            resources["num_gpus"] = num_gpus

        num_cpus_model, num_gpus_model = self._initialized_model_base._get_default_resources()
        resources_model = dict(
            num_cpus=num_cpus_model,
            num_gpus=num_gpus_model,
        )

        if resources["num_cpus"] < resources_model["num_cpus"]:
            resources_model["num_cpus"] = resources["num_cpus"]
        if resources["num_gpus"] < resources_model["num_gpus"]:
            resources_model["num_gpus"] = resources["num_gpus"]
        if user_resources_per_job is not None:
            if "num_cpus" in user_resources_per_job:
                resources_model["num_cpus"] = resources["num_cpus"]
            if "num_gpus" in user_resources_per_job:
                resources_model["num_gpus"] = resources["num_gpus"]

        assert resources_model["num_cpus"] <= resources["num_cpus"]
        assert resources_model["num_gpus"] <= resources["num_gpus"]

        return resources, resources_model, batches, num_parallel_jobs

    def _prepare_data(self, in_mem=True):
        X_pseudo = None
        y_pseudo = None
        if in_mem:
            X = self.ray.put(self.X)
            y = self.ray.put(self.y)
            if self.X_pseudo is not None and self.y_pseudo is not None:
                X_pseudo = self.ray.put(self.X_pseudo)
                y_pseudo = self.ray.put(self.y_pseudo)
        else:
            X = "X.pkl"
            y = "y.pkl"
            utils = "utils"
            X = os.path.join(self.bagged_ensemble_model.path, utils, X)
            y = os.path.join(self.bagged_ensemble_model.path, utils, y)
            with open(X, "wb") as X_f, open(y, "wb") as y_f:
                pickle.dump(self.X, X_f)
                pickle.dump(self.y, y_f)
            if self.X_pseudo is not None and self.y_pseudo is not None:
                X_pseudo = "X_pseudo.pkl"
                y_pseudo = "y_pseudo.pkl"
                X_pseudo = os.path.join(self.bagged_ensemble_model.path, utils, X_pseudo)
                y_pseudo = os.path.join(self.bagged_ensemble_model.path, utils, y_pseudo)
        return X, y, X_pseudo, y_pseudo

    def _parse_ray_error(self, e):
        error = str(e).lower()
        if "cuda" in error and ("out of memory" in error or "alloc" in error):
            default_error_msg = (
                "If none working, use sequential folding by passing SequentialLocalFoldFittingStrategy to ag_args_ensemble "
                "when calling `predictor.fit` and try again."
            )
            # FIXME: Avoid hardcoding model names.
            if self.model_base.__class__.__name__ in [TEXT_MODEL, IMAGE_MODEL]:
                error_msg = (
                    f"Out of CUDA memory while training "
                    f"{self.model_base.__class__.__name__}. "
                    f"Consider decreasing batch size in hyperparameter and try again.\n"
                    f"Alternatively, decrease folds trained in parallel by passing num_folds_parallel "
                    f"to ag_args_ensemble when calling `predictor.fit` if you have multiple GPUs and try again"
                )
                logger.warning(error_msg)
            # FIXME: Avoid hardcoding model names.
            elif self.model_base.__class__.__name__ in [TABULAR_TORCH_MODEL, TABULAR_FASTAI_MODEL]:
                error_msg = (
                    f"Out of CUDA memory while training {self.model_base.__class__.__name__}. "
                    f"Consider decreasing batch size in hyperparameter and try again.\n"
                    f"Alternatively, decrease folds trained in parallel by passing num_folds_parallel "
                    f"to ag_args_ensemble when calling `predictor.fit` and try again"
                )
                logger.warning(error_msg)
            else:
                error_msg = (
                    f"Out of CUDA memory while training "
                    f"{self.model_base.__class__.__name__}. "
                    f"Consider decreasing folds trained in parallel by passing "
                    f"num_folds_parallel to ag_args_ensemble when calling `predictor.fit` "
                    f"and try again."
                )
                logger.warning(error_msg)
            logger.warning(default_error_msg)
            e = NotEnoughCudaMemoryError
        return e


class ParallelLocalFoldFittingStrategy(ParallelFoldFittingStrategy):
    def _get_ray_init_args(self):
        ray_init_args = dict(log_to_driver=False, logging_level=logging.ERROR, num_cpus=self.num_cpus)
        if self.num_gpus > 0:
            ray_init_args["num_gpus"] = self.num_gpus
        return ray_init_args


class ParallelDistributedFoldFittingStrategy(ParallelFoldFittingStrategy):
    """Fits folds in parallel on an existing multi-node Ray cluster.

    Fold models are saved under the bagged model's path by whichever node fits them, so that path must be on a
    file system shared by all nodes (for example NFS).
    """


def _json_safe(x: Any) -> Any:
    try:
        json.dumps(x)  # fast path
        return x
    except Exception:
        return repr(x)


def encode_exception(e: BaseException) -> dict[str, Any]:
    return {
        "exc_type": e.__class__.__name__,
        "message": str(e),
        "args": [_json_safe(a) for a in getattr(e, "args", ())],
        "attrs": {k: _json_safe(v) for k, v in getattr(e, "__dict__", {}).items()},
        "remote_traceback": traceback.format_exc(),
    }


class UnknownRemoteException(RuntimeError):
    def __init__(self, exc_type: str, message: str):
        super().__init__(f"{exc_type}: {message}")
        self.exc_type = exc_type


EXPECTED_EXC_LST = [
    AutoGluonException,
    NoGPUError,
    NoValidFeatures,
    NoStackFeatures,
    NotValidStacker,
    InsufficientTime,
    NotEnoughCudaMemoryError,
    NotEnoughMemoryError,
    TimeLimitExceeded,
    MemoryError,
    ImportError,
]
EXPECTED_EXC_REGISTRY: Mapping[str, Type[BaseException]] = {err_cls.__name__: err_cls for err_cls in EXPECTED_EXC_LST}


def decode_exception(
    payload: Dict[str, Any], registry: Mapping[str, Type[BaseException]] = EXPECTED_EXC_REGISTRY
) -> BaseException:
    name = payload.get("exc_type", "Exception")
    args = payload.get("args", [])
    attrs = payload.get("attrs", {}) or {}
    msg = payload.get("message", "")
    tb_str = payload.get("remote_traceback")

    cls = registry.get(name)
    if cls is None:
        # If it's not registered, wrap as UnknownRemoteException but keep context
        ex = UnknownRemoteException(name, msg)
        ex.remote_traceback = tb_str
        ex.remote_attrs = attrs
        return ex

    # Try normal construction with original args; fall back to message-only
    try:
        ex = cls(*args)
    except Exception:
        ex = cls(msg)

    # Restore extra attributes (best-effort)
    for k, v in attrs.items():
        try:
            setattr(ex, k, v)
        except Exception:
            pass

    # Attach remote traceback string for debugging
    try:
        setattr(ex, "remote_traceback", tb_str)
    except Exception:
        pass
    return ex
