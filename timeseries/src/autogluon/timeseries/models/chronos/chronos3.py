import logging
from pathlib import Path
from typing import Any

import pandas as pd
from typing_extensions import Self

from autogluon.timeseries.dataset import TimeSeriesDataFrame
from autogluon.timeseries.models.abstract import AbstractTimeSeriesModel
from autogluon.timeseries.utils.warning_filters import warning_filter

logger = logging.getLogger(__name__)

MODEL_ALIASES = {size: f"amazon/chronos-3-{size}" for size in ["tiny", "mini", "small", "base", "large"]}


class Chronos3Model(AbstractTimeSeriesModel):
    """Chronos-3 pretrained time series forecasting model, which provides strong zero-shot forecasting capability
    natively taking advantage of past and known covariates.

    This implementation wraps the original implementation in the `chronos-forecasting`
    `library <https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos3/pipeline.py>`_ .

    Chronos-3 is available in 5 sizes: ``amazon/chronos-3-tiny`` (25M parameters), ``amazon/chronos-3-mini`` (46M),
    ``amazon/chronos-3-small`` (156M), ``amazon/chronos-3-base`` (473M) and ``amazon/chronos-3-large`` (1.5B).
    The smaller models run fast on CPU, while for ``base`` and ``large`` we recommend using a GPU.

    Chronos-3 is used for zero-shot forecasting only, it does not support fine-tuning.

    Other Parameters
    ----------------
    model_path : str, default = "small"
        Model path used for the model, i.e., a Hugging Face transformers ``name_or_path``. Can be a
        compatible model name on Hugging Face Hub or a local path to a model directory. The model sizes
        ``"tiny"``, ``"mini"``, ``"small"``, ``"base"`` and ``"large"`` can be used as aliases for the
        corresponding ``amazon/chronos-3-*`` models.
    batch_size : int, default = 128
        Number of series per forward pass during inference, counting each target and covariate as one series.
    device : str, default = None
        Device to use for inference. If None, model will use the GPU if available.
    cross_learning : bool, default = True
        If True, the cross-learning mode of Chronos-3 is enabled. This means that the model will make joint
        predictions across time series in a batch.
        Note: Enabling this mode makes the results sensitive to the ``batch_size`` used.
    context_length : int or None, default = 8192
        The context length to use for inference. If None, the model will use its maximum context length
        of 32768. Longer context lengths may improve accuracy for long time series, but result in slower inference
        and higher memory usage.
    symmetric_averaging : bool, default = True
        If True, each forecast is averaged with the negated forecast of the negated series, which improves
        accuracy at up to twice the compute.
    trend_differencing : bool or None, default = None
        If True, series with a clear trend are also forecast from their first differences, and the two
        forecasts are averaged. If None, enabled for data with daily or coarser frequency.
    context_upsampling : bool, default = True
        If True, short series (at most 1024 observations) are forecast from their upsampled context, and the
        forecast is averaged back to the original resolution. More accurate for short series, at up to 4x the
        compute.
    clip_nonnegative : bool, default = True
        If True, forecasts are clipped at 0 for series whose context is non-negative.
    snap_integers : bool, default = True
        If True, forecasts are rounded for series whose context is integer-valued.
    revision : str, default = None
        Model revision to use (branch name or commit hash). If None, the default branch (usually "main") is used.
    disable_known_covariates : bool, default = False
        If True, known covariates won't be used by the model even if they are present in the dataset.
    disable_past_covariates : bool, default = False
        If True, past covariates won't be used by the model even if they are present in the dataset.
    """

    ag_model_aliases = ["Chronos-3"]
    ag_priority = 75

    _supports_known_covariates = True
    _supports_past_covariates = True
    _supports_export = True

    def __init__(
        self,
        freq: str | None = None,
        prediction_length: int = 1,
        path: str | None = None,
        name: str | None = None,
        eval_metric: str | None = None,
        hyperparameters: dict[str, Any] | None = None,
        **kwargs,
    ):
        super().__init__(
            path=path,
            freq=freq,
            prediction_length=prediction_length,
            name=name,
            eval_metric=eval_metric,
            hyperparameters=hyperparameters,
            **kwargs,
        )
        self._model_pipeline = None

    @property
    def model_path(self) -> str:
        model_path = self.get_hyperparameter("model_path")
        return MODEL_ALIASES.get(model_path, model_path)

    def save(self, path: str | None = None, verbose: bool = True) -> str:
        pipeline = self._model_pipeline
        self._model_pipeline = None
        path = super().save(path=path, verbose=verbose)
        self._model_pipeline = pipeline

        return str(path)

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
        if self.get_hyperparameters().get("fine_tune"):
            raise ValueError(
                "Chronos-3 does not support fine-tuning. Use Chronos-3 in zero-shot mode, or fine-tune Chronos-2 "
                'with `hyperparameters={"Chronos2": {"fine_tune": True}}`.'
            )
        self._check_fit_params()
        self._log_unused_hyperparameters()
        self.load_model_pipeline()

        # NOTE: This must be placed after load_model_pipeline to ensure that the loggers are available in loggerDict
        self._update_transformers_loggers(logging.ERROR if verbosity <= 3 else logging.WARNING)

    def _get_default_hyperparameters(self) -> dict:
        return {
            "model_path": "small",
            "batch_size": 128,
            "device": None,
            "cross_learning": True,
            "context_length": 8192,
            "symmetric_averaging": True,
            "trend_differencing": None,
            "context_upsampling": True,
            "clip_nonnegative": True,
            "snap_integers": True,
            "revision": None,
            "disable_known_covariates": False,
            "disable_past_covariates": False,
        }

    @property
    def allowed_hyperparameters(self) -> list[str]:
        return super().allowed_hyperparameters + list(self._get_default_hyperparameters())

    def _remove_disabled_covariates(
        self, past_df: pd.DataFrame, future_df: pd.DataFrame | None
    ) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        """Remove covariates from dataframes based on disable flags."""
        cols_to_remove = []
        if self.get_hyperparameter("disable_past_covariates"):
            cols_to_remove.extend(self.covariate_metadata.past_covariates)
        if self.get_hyperparameter("disable_known_covariates"):
            cols_to_remove.extend(self.covariate_metadata.known_covariates)
            future_df = None

        if cols_to_remove:
            past_df = past_df.drop(columns=cols_to_remove)

        return past_df, future_df

    def _predict(
        self,
        data: TimeSeriesDataFrame,
        known_covariates: TimeSeriesDataFrame | None = None,
        **kwargs,
    ) -> TimeSeriesDataFrame:
        from .utils import timeout_callback

        if self._model_pipeline is None:
            self.load_model_pipeline()
        assert self._model_pipeline is not None

        context_df = data.reset_index().to_data_frame()
        future_df = known_covariates.reset_index().to_data_frame() if known_covariates is not None else None
        context_df, future_df = self._remove_disabled_covariates(context_df, future_df)
        hp = self.get_hyperparameters()

        forecast_df = self._model_pipeline.predict_df(
            df=context_df,
            future_df=future_df,
            target=self.target,
            prediction_length=self.prediction_length,
            quantile_levels=self.quantile_levels,
            batch_size=hp["batch_size"],
            context_length=hp["context_length"],
            cross_learning=hp["cross_learning"],
            symmetric_averaging=hp["symmetric_averaging"],
            trend_differencing=hp["trend_differencing"],
            context_upsampling=hp["context_upsampling"],
            clip_nonnegative=hp["clip_nonnegative"],
            snap_integers=hp["snap_integers"],
            validate_inputs=False,
            freq=self.freq,
            after_batch=timeout_callback(kwargs.get("time_limit")),
        )

        forecast_df = forecast_df.rename(columns={"predictions": "mean"}).drop(columns="target_name")

        return TimeSeriesDataFrame(forecast_df)

    def load_model_pipeline(self):
        device = self.get_hyperparameter("device") or ("cuda" if self._is_gpu_available() else "cpu")

        # importing chronos triggers `import tqdm.auto`, which emits a TqdmWarning if ipywidgets is missing
        with warning_filter(all_warnings=True):
            from chronos.chronos3.pipeline import Chronos3Pipeline

            pipeline = Chronos3Pipeline.from_pretrained(
                self.model_path,
                device_map=device,
                revision=self.get_hyperparameter("revision"),
            )

        self._model_pipeline = pipeline

    def persist(self) -> Self:
        self.load_model_pipeline()
        return self

    def export_model(self, path: str | Path) -> str:
        """Export the model as a Hugging Face checkpoint that can be loaded with
        ``chronos.Chronos3Pipeline.from_pretrained``.

        See `TimeSeriesPredictor.export_model` for details.
        """
        from chronos.chronos3.pipeline import Chronos3Pipeline

        self._assert_no_transforms_for_export()

        path = Path(path)
        # load the weights in the dtype of the checkpoint, since on CPU `from_pretrained` upcasts them to float32
        Chronos3Pipeline.from_pretrained(
            self.model_path,
            revision=self.get_hyperparameter("revision"),
            dtype="auto",
        ).save_pretrained(path)
        return str(path)

    def _update_transformers_loggers(self, log_level: int):
        for logger_name in logging.root.manager.loggerDict:
            if "transformers" in logger_name:
                transformers_logger = logging.getLogger(logger_name)
                transformers_logger.setLevel(log_level)

    def _more_tags(self) -> dict[str, Any]:
        return {
            "allow_nan": True,
            "can_use_train_data": False,
            "can_use_val_data": False,
        }

    def _is_gpu_available(self) -> bool:
        import torch.cuda

        return torch.cuda.is_available()
