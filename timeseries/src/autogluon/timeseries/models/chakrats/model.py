import logging
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd
from typing_extensions import Self

from autogluon.core.utils.exceptions import TimeLimitExceeded
from autogluon.timeseries import TimeSeriesDataFrame
from autogluon.timeseries.models.abstract import AbstractTimeSeriesModel
from autogluon.timeseries.utils.features import CovariateMetadata

try:
    from yhatmodels import ChakraTS
except ImportError:
    # ChakraTS is optional; importing AutoGluon's model registry must still work without it.
    ChakraTS = None

logger = logging.getLogger(__name__)

# Weights under these licenses need no notice; ChakraTS-OS-10M's are under a non-commercial license.
_OPEN_LICENSES = {"apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause"}
_HAS_LOGGED_NONCOMMERCIAL: bool = False


class ChakraTSModel(AbstractTimeSeriesModel):
    """ChakraTS-OS-10M pretrained time series forecasting model.

    ChakraTS-OS-10M is a 10.6M-parameter causal patch decoder developed by YHat Labs. It produces probabilistic
    multi-horizon forecasts at 21 quantile levels from 0.01 to 0.99, and other quantile levels are interpolated from
    them. It reads past-only and known covariates, and its default ``"pro"`` preset averages its forecasts across the
    patch sizes it was trained on. More details are available on
    `Hugging Face <https://huggingface.co/yhatlabs/ChakraTS-OS-10M>`_ and
    `GitHub <https://github.com/yhatlabs/yhatmodels>`_.

    AutoGluon supports ChakraTS for **inference only**, so the model is not trained or fine-tuned on the supplied
    training data. Numeric past covariates are supplied over the context, while numeric known covariates are supplied
    over both the context and prediction horizon. Categorical covariates and static features are ignored.
    Install the optional runtime with ``pip install "autogluon.timeseries[chakrats]"``.

    The runtime's recommended inference settings are always on, each using only the series' own history: the forecast
    is averaged with the mirrored forecast of the negated series (two passes), quantiles are clipped at zero for
    series whose history is non-negative, and rounded for series whose history is integer-valued.

    The ``yhatmodels`` code is Apache-2.0. The ChakraTS-OS-10M weights are released under a **non-commercial**
    license (research, evaluation and benchmarks), which applies to their use through AutoGluon as well; a notice is
    logged when the weights are loaded. AutoGluon does not accept the license on the user's behalf: by default,
    ``yhatmodels`` names the license and where to read it when it first downloads the weights. Set
    ``accept_license=True`` if you have read the license and accept it; ``yhatmodels`` then skips that notice.

    References
    ----------
    .. [YHatLabs2026] YHat Labs.
        "How we trained a 10M model with frontier performance." (2026).
        https://yhatlabs.com/research/chakrats-os-10m


    Other Parameters
    ----------------
    model_path : str, default = "yhatlabs/ChakraTS-OS-10M"
        Hugging Face model identifier or path to a local directory containing a compatible checkpoint (``config.json``
        and weights, as written by ``ChakraTS.save``). The alias ``"ChakraTS-OS-10M"`` resolves to the default
        checkpoint.
    revision : str or None, default = None
        Hugging Face revision (branch, tag or commit) of ``model_path``. If None, the latest revision is used.
    preset : {"pro", "pro_lite", "fast"} or None, default = None
        Inference preset. ``"pro"`` reads each series at every patch size the model was trained on and averages the
        forecasts; ``"pro_lite"`` does the same with the finer patch sizes reading only the latest 1,024 tokens of
        history, faster on long series; ``"fast"`` reads it at the base patch size only, which is several times
        faster on CPU. If None, the checkpoint's default is used (``"pro"`` for ChakraTS-OS-10M).
    batch_size : int, default = 256
        Number of time series passed to the model at once. The model splits them into forward passes by its own
        memory budget and retries a pass in halves if the accelerator runs out of memory; the time limit is checked
        after each batch. With ``cross_learning``, the groups are formed within each batch, so results depend on
        ``batch_size``.
    device : str or None, default = None
        Device used for inference. If None, CUDA is used when available and CPU otherwise.
    context_length : int or None, default = None
        Maximum number of recent observations supplied to the model for each series. If None, the model's own
        context window is used (32,768 steps for ChakraTS-OS-10M). On CPU, 8192 makes the ``"pro"`` preset several
        times faster for long series.
    disable_known_covariates : bool, default = False
        If True, known covariates are not provided to the model.
    disable_past_covariates : bool, default = False
        If True, past covariates are not provided to the model.
    cross_learning : bool, default = False
        If True, series without covariates are forecast together in groups of 16, so the model's cross-series layers
        read related series together, as it was trained to. The groups are formed within each batch of ``batch_size``
        series, after sorting them by length, so results depend on which series share a group and therefore on
        ``batch_size``. If False, each series is forecast on its own. This matches ``cross_learning`` in Chronos-2.
    accept_license : bool, default = False
        Set to True if you have read the license of the weights and accept it (for ChakraTS-OS-10M, the non-commercial
        license on its Hugging Face page). If False, ``yhatmodels`` names the license when it first downloads the
        weights.
    """

    ag_priority = 50
    default_model_path = "yhatlabs/ChakraTS-OS-10M"
    model_path_aliases = {
        "ChakraTS-OS-10M": "yhatlabs/ChakraTS-OS-10M",
    }
    _supports_known_covariates = True
    _supports_past_covariates = True

    def __init__(
        self,
        path: str | None = None,
        name: str | None = None,
        hyperparameters: dict[str, Any] | None = None,
        freq: str | None = None,
        prediction_length: int = 1,
        covariate_metadata: CovariateMetadata | None = None,
        target: str = "target",
        quantile_levels: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
        eval_metric: Any = None,
    ):
        hyperparameters = hyperparameters if hyperparameters is not None else {}
        model_path = hyperparameters.get("model_path", self.default_model_path)
        self.model_path = self.model_path_aliases.get(model_path, model_path)

        super().__init__(
            path=path,
            name=name,
            hyperparameters=hyperparameters,
            freq=freq,
            prediction_length=prediction_length,
            covariate_metadata=covariate_metadata,
            target=target,
            quantile_levels=quantile_levels,
            eval_metric=eval_metric,
        )
        self._model: Any | None = None

    def save(self, path: str | None = None, verbose: bool = True) -> str:
        model = self._model
        self._model = None
        path = super().save(path=path, verbose=verbose)
        self._model = model
        return str(path)

    def _is_gpu_available(self) -> bool:
        import torch.cuda

        return torch.cuda.is_available()

    def get_minimum_resources(self, is_gpu_available: bool = False) -> dict[str, int | float]:
        resources: dict[str, int | float] = {"num_cpus": 1}
        if is_gpu_available:
            resources["num_gpus"] = 1
        return resources

    def _get_device(self) -> str:
        device = self.get_hyperparameter("device")
        if device is None:
            device = "cuda" if self._is_gpu_available() else "cpu"
        return device

    def load_model(self) -> None:
        if ChakraTS is None:
            raise ImportError(
                "ChakraTSModel requires the optional yhatmodels runtime. Install it with "
                '`pip install "autogluon.timeseries[chakrats]"`.'
            )
        self._model = ChakraTS.from_pretrained(
            self.model_path,
            device=self._get_device(),
            revision=self.get_hyperparameter("revision"),
            accept_license=bool(self.get_hyperparameter("accept_license")),
        )
        self._log_license()

    def _is_yhatlabs_checkpoint(self) -> bool:
        return self.model_path.startswith("yhatlabs/")

    def _log_license(self) -> None:
        global _HAS_LOGGED_NONCOMMERCIAL
        config = self._model.config if self._model is not None else {}
        if str(config.get("license", "")).lower() in _OPEN_LICENSES or _HAS_LOGGED_NONCOMMERCIAL:
            return
        authors, link = "", ""
        if self._is_yhatlabs_checkpoint():
            authors, link = " (YHat Labs)", f" License: https://huggingface.co/{self.model_path}"
        logger.log(
            30,
            f"\tWarning: {config.get('model_name', self.model_path)} is a NONCOMMERCIAL model. Usage of its weights "
            "(including through AutoGluon) is not permitted for commercial tasks unless granted explicit permission "
            f"by the model authors{authors}.{link}",
        )
        _HAS_LOGGED_NONCOMMERCIAL = True  # Avoid repeated logging

    def persist(self) -> Self:
        if self._model is None:
            self.load_model()
        return self

    def _get_default_hyperparameters(self) -> dict:
        return {
            "revision": None,
            "preset": None,
            "batch_size": 256,
            "device": None,
            "context_length": None,
            "disable_known_covariates": False,
            "disable_past_covariates": False,
            "cross_learning": False,
            "accept_license": False,
        }

    @property
    def allowed_hyperparameters(self) -> list[str]:
        return super().allowed_hyperparameters + [
            "model_path",
            "revision",
            "preset",
            "batch_size",
            "device",
            "context_length",
            "disable_known_covariates",
            "disable_past_covariates",
            "cross_learning",
            "accept_license",
        ]

    def _more_tags(self) -> dict:
        return {
            "allow_nan": True,
            "can_use_train_data": False,
            "can_use_val_data": False,
        }

    def _fit(
        self,
        train_data: TimeSeriesDataFrame,
        val_data: TimeSeriesDataFrame | None = None,
        time_limit: float | None = None,
        num_cpus: int | None = None,
        num_gpus: int | None = None,
        verbosity: int = 2,
        **kwargs,
    ) -> None:
        self._check_fit_params()
        self.load_model()
        if verbosity >= 2:
            self._log_license()

    def _predict(
        self, data: TimeSeriesDataFrame, known_covariates: TimeSeriesDataFrame | None = None, **kwargs
    ) -> TimeSeriesDataFrame:
        if self._model is None:
            self.load_model()
        assert self._model is not None, "ChakraTS model failed to load"

        hyperparameters = self.get_hyperparameters()
        past_columns = (
            [] if hyperparameters["disable_past_covariates"] else self.covariate_metadata.past_covariates_real
        )
        known_columns = (
            [] if hyperparameters["disable_known_covariates"] else self.covariate_metadata.known_covariates_real
        )
        if known_columns and known_covariates is None:
            raise ValueError("known_covariates must be provided when known real-valued covariates are enabled")
        context_length = self._model.max_context
        if hyperparameters["context_length"] is not None:
            if int(hyperparameters["context_length"]) < 1:
                raise ValueError(f"context_length must be a positive integer, got {hyperparameters['context_length']}")
            context_length = min(int(hyperparameters["context_length"]), context_length)
        horizon = self.prediction_length

        indptr = data.get_indptr()
        target = data[self.target].to_numpy(dtype=np.float32)
        past = data[past_columns].to_numpy(dtype=np.float32)
        known_history = data[known_columns].to_numpy(dtype=np.float32)
        # AutoGluon keeps known covariates split: their historical values are in `data`, while `known_covariates`
        # holds the prediction horizon, aligned to the items of `data` with exactly prediction_length rows each.
        known_future = (
            known_covariates[known_columns].to_numpy(dtype=np.float32) if known_columns else np.empty((0, 0))
        )

        requested_quantiles = sorted({0.5, *self.quantile_levels})
        num_items = len(indptr) - 1
        quantile_forecast = np.empty((num_items, horizon, len(requested_quantiles)), dtype=np.float32)
        time_limit = kwargs.get("time_limit")
        start_time = time.monotonic()
        batch_size = hyperparameters["batch_size"]
        for start in range(0, num_items, batch_size):
            items = range(start, min(start + batch_size, num_items))
            targets, past_rows, known_rows = [], [], []
            for item in items:
                stop = indptr[item + 1]
                first = max(indptr[item], stop - context_length)
                targets.append(target[first:stop])
                if past_columns:
                    past_rows.append({col: past[first:stop, j] for j, col in enumerate(past_columns)})
                if known_columns:
                    future = known_future[item * horizon : (item + 1) * horizon]
                    known_rows.append(
                        {
                            col: np.concatenate([known_history[first:stop, j], future[:, j]])
                            for j, col in enumerate(known_columns)
                        }
                    )
            # One (prediction_length, quantiles) array per series, quantiles in increasing order.
            forecasts = self._model.forecast(
                targets,
                horizon,
                quantiles=requested_quantiles,
                preset=hyperparameters["preset"],
                cross_series=bool(hyperparameters["cross_learning"]),
                max_context=context_length,
                past=past_rows or None,
                known=known_rows or None,
            )
            quantile_forecast[start : start + len(items)] = np.stack(forecasts)
            more_to_do = start + batch_size < num_items  # a finished forecast is never thrown away
            if more_to_do and time_limit is not None and time.monotonic() - start_time > time_limit:
                raise TimeLimitExceeded

        quantile_forecast = quantile_forecast.reshape(-1, len(requested_quantiles))
        median_idx = requested_quantiles.index(0.5)
        predictions = {"mean": quantile_forecast[:, median_idx]}
        predictions |= {str(q): quantile_forecast[:, requested_quantiles.index(q)] for q in self.quantile_levels}

        df = pd.DataFrame(predictions, index=self.get_forecast_horizon_index(data))
        return TimeSeriesDataFrame(df)
