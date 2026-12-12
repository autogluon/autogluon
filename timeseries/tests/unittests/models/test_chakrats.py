import atexit
import functools
import logging
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

from autogluon.core.utils.exceptions import TimeLimitExceeded
from autogluon.timeseries import TimeSeriesDataFrame
from autogluon.timeseries.models.chakrats import ChakraTSModel
from autogluon.timeseries.models.chakrats import model as chakrats_module
from autogluon.timeseries.utils.features import CovariateMetadata

from ..common import get_data_frame_with_item_index, get_data_frame_with_variable_lengths


@functools.lru_cache(maxsize=None)
def tiny_model_path() -> str:
    """A tiny untrained ChakraTS saved to a local folder: the real load and forecast path, with no download."""
    from yhatmodels import ChakraTS

    path = tempfile.mkdtemp(prefix="chakrats-tiny-")
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    ChakraTS.from_config().save(path)
    return path


def tiny_model(**hyperparameters) -> ChakraTSModel:
    return ChakraTSModel(hyperparameters={"model_path": tiny_model_path(), "device": "cpu", **hyperparameters})


def spy_on_forecast(model: ChakraTSModel) -> Mock:
    """Load `model` and wrap its forecaster's forecast() in a Mock that records each call and forecasts as before."""
    model.load_model()
    spy = Mock(side_effect=model._model.forecast)
    model._model.forecast = spy
    return spy


def make_future_covariates(data: TimeSeriesDataFrame, prediction_length: int, values: list[float]):
    index = []
    for item_id in data.item_ids:
        last_timestamp = data.loc[item_id].index[-1]
        future_timestamps = pd.date_range(last_timestamp, periods=prediction_length + 1, freq=data.freq)[1:]
        index.extend((item_id, timestamp) for timestamp in future_timestamps)
    return TimeSeriesDataFrame(
        pd.DataFrame({"known": values}, index=pd.MultiIndex.from_tuples(index, names=["item_id", "timestamp"]))
    )


class TestChakraTSModel:
    def test_autogluon_imports_without_optional_yhatmodels_runtime(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                'import sys; sys.modules["yhatmodels"] = None\n'
                "from autogluon.timeseries import TimeSeriesPredictor\n"
                "from autogluon.timeseries.models import ChakraTSModel\n"
                "try:\n"
                "    ChakraTSModel().load_model()\n"
                "except ImportError as error:\n"
                '    assert "autogluon.timeseries[chakrats]" in str(error)\n'
                "else:\n"
                '    raise AssertionError("Missing runtime must raise ImportError")\n',
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr

    def test_when_yhatmodels_runtime_is_missing_then_predict_raises_install_message(self):
        df = get_data_frame_with_item_index(["A"], data_length=10)
        with patch.object(chakrats_module, "ChakraTS", None):
            with pytest.raises(ImportError, match=r"autogluon\.timeseries\[chakrats\]"):
                ChakraTSModel()._predict(df)

    def test_load_model_accepts_the_license_and_uses_checkpoint_revision_and_device(self):
        model = ChakraTSModel(hyperparameters={"model_path": "ChakraTS-OS-10M", "revision": "abc123", "device": "cpu"})
        with patch.object(chakrats_module.ChakraTS, "from_pretrained") as from_pretrained:
            model.load_model()
        from_pretrained.assert_called_once_with(
            "yhatlabs/ChakraTS-OS-10M", device="cpu", revision="abc123", accept_license=True
        )
        assert model._model is from_pretrained.return_value

    def test_load_model_keeps_the_license_step_for_other_repositories(self):
        model = ChakraTSModel(hyperparameters={"model_path": "someone/other-checkpoint", "device": "cpu"})
        with patch.object(chakrats_module.ChakraTS, "from_pretrained") as from_pretrained:
            model.load_model()
        assert from_pretrained.call_args.kwargs["accept_license"] is False

    @pytest.mark.parametrize(
        "model_path, expected_path",
        [
            (None, "yhatlabs/ChakraTS-OS-10M"),
            ("ChakraTS-OS-10M", "yhatlabs/ChakraTS-OS-10M"),
            ("yhatlabs/ChakraTS-OS-10M", "yhatlabs/ChakraTS-OS-10M"),
            ("/local/checkpoint", "/local/checkpoint"),
        ],
    )
    def test_model_path_resolves_aliases(self, model_path, expected_path):
        hyperparameters = {} if model_path is None else {"model_path": model_path}
        assert ChakraTSModel(hyperparameters=hyperparameters).model_path == expected_path

    @pytest.mark.parametrize("num_items", [1, 5, 23])
    @pytest.mark.parametrize("batch_size", [4, 256])
    def test_predict_with_tiny_model_returns_correct_format(self, num_items, batch_size):
        item_index = [f"item{x:03d}" for x in range(num_items)]
        df = get_data_frame_with_item_index(item_index, data_length=50)
        model = tiny_model(batch_size=batch_size)
        model.prediction_length, model.quantile_levels = 10, [0.1, 0.5, 0.9]
        model.load_model()

        predictions = model._predict(df)

        assert len(predictions) == num_items * 10
        assert list(predictions.columns) == ["mean", "0.1", "0.5", "0.9"]
        assert predictions.index.names == ["item_id", "timestamp"]
        assert list(predictions.item_ids) == item_index
        assert np.isfinite(predictions.to_numpy()).all()
        assert (np.diff(predictions[["0.1", "0.5", "0.9"]].to_numpy(), axis=1) >= 0).all()

    def test_predictions_follow_item_order_when_lengths_differ(self):
        df = get_data_frame_with_variable_lengths({"A": 40, "B": 3, "C": 17})
        model = tiny_model()
        model.prediction_length = 4
        spy = spy_on_forecast(model)

        predictions = model._predict(df)

        assert list(predictions.item_ids) == ["A", "B", "C"]
        assert [len(t) for t in spy.call_args.args[0]] == [40, 3, 17]

    def test_median_is_requested_for_mean_when_not_in_quantile_levels(self):
        df = get_data_frame_with_item_index(["A", "B"], data_length=20)
        model = tiny_model()
        model.prediction_length, model.quantile_levels = 3, [0.1, 0.9]
        spy = spy_on_forecast(model)

        predictions = model._predict(df)

        assert spy.call_args.kwargs["quantiles"] == [0.1, 0.5, 0.9]
        assert list(predictions.columns) == ["mean", "0.1", "0.9"]

    def test_predict_uses_numeric_past_and_known_covariates(self):
        df = get_data_frame_with_item_index(["A", "B"], data_length=6)
        df["past"] = np.arange(12, dtype=float)
        df["known"] = 100.0 + np.arange(12, dtype=float)
        future = make_future_covariates(df, prediction_length=2, values=[200.0, 201.0, 202.0, 203.0])
        model = tiny_model(context_length=4)
        model.prediction_length = 2
        model.covariate_metadata = CovariateMetadata(past_covariates_real=["past"], known_covariates_real=["known"])
        spy = spy_on_forecast(model)

        model._predict(df, known_covariates=future)

        kwargs = spy.call_args.kwargs
        # The last 4 steps of each item's history; known covariates also over the 2 horizon steps.
        assert np.allclose(kwargs["past"][0]["past"], [2, 3, 4, 5])
        assert np.allclose(kwargs["past"][1]["past"], [8, 9, 10, 11])
        assert np.allclose(kwargs["known"][0]["known"], [102, 103, 104, 105, 200, 201])
        assert np.allclose(kwargs["known"][1]["known"], [108, 109, 110, 111, 202, 203])
        assert np.allclose(spy.call_args.args[0][1], df.loc["B", "target"].to_numpy()[-4:])

    def test_predict_does_not_use_disabled_covariates(self):
        df = get_data_frame_with_item_index(["A"], data_length=6)
        df["past"] = 1.0
        df["known"] = 2.0
        future = make_future_covariates(df, prediction_length=2, values=[3.0, 4.0])
        model = tiny_model(disable_past_covariates=True, disable_known_covariates=True)
        model.prediction_length = 2
        model.covariate_metadata = CovariateMetadata(past_covariates_real=["past"], known_covariates_real=["known"])
        spy = spy_on_forecast(model)

        model._predict(df, known_covariates=future)

        assert spy.call_args.kwargs["past"] is None
        assert spy.call_args.kwargs["known"] is None

    @pytest.mark.parametrize("hyperparameters, expected", [({}, False), ({"cross_learning": True}, True)])
    def test_cross_learning_and_preset_are_passed_to_forecast(self, hyperparameters, expected):
        df = get_data_frame_with_item_index(["A", "B"], data_length=20)
        model = tiny_model(preset="fast", **hyperparameters)
        spy = spy_on_forecast(model)

        model._predict(df)

        assert spy.call_args.kwargs["cross_series"] is expected
        assert spy.call_args.kwargs["preset"] == "fast"

    def test_context_length_is_capped_at_the_model_window(self):
        df = get_data_frame_with_item_index(["A"], data_length=20)
        model = tiny_model(context_length=10**9)
        spy = spy_on_forecast(model)

        model._predict(df)

        assert spy.call_args.kwargs["max_context"] == model._model.max_context

    def test_when_time_limit_is_exceeded_then_predict_stops_after_a_batch(self):
        df = get_data_frame_with_item_index([f"item{x}" for x in range(6)], data_length=20)
        model = tiny_model(batch_size=2)
        spy = spy_on_forecast(model)

        with pytest.raises(TimeLimitExceeded):
            model._predict(df, time_limit=0)
        assert spy.call_count == 1

    def test_when_the_last_batch_finishes_after_the_time_limit_then_its_forecast_is_kept(self):
        df = get_data_frame_with_item_index(["A", "B"], data_length=20)
        model = tiny_model()
        model.load_model()

        predictions = model._predict(df, time_limit=0)

        assert len(predictions) == 2 * model.prediction_length

    @pytest.mark.parametrize("context_length", [0, -5])
    def test_when_context_length_is_not_positive_then_predict_raises(self, context_length):
        df = get_data_frame_with_item_index(["A"], data_length=20)
        model = tiny_model(context_length=context_length)
        model.load_model()
        with pytest.raises(ValueError, match="context_length"):
            model._predict(df)

    def test_float_context_length_is_used_as_an_integer(self):
        df = get_data_frame_with_item_index(["A"], data_length=20)
        model = tiny_model(context_length=5.0)
        spy = spy_on_forecast(model)

        model._predict(df)

        assert spy.call_args.kwargs["max_context"] == 5
        assert len(spy.call_args.args[0][0]) == 5

    def test_noncommercial_notice_is_logged_once_for_noncommercial_weights(self):
        model = tiny_model()
        model.load_model()
        with (
            patch.object(chakrats_module, "_HAS_LOGGED_NONCOMMERCIAL", False),
            patch.object(chakrats_module.logger, "log") as log,
        ):
            model._log_license()  # the tiny model is Apache-2.0: no notice
            assert log.call_count == 0
            model._model.config["license"] = "other"
            model._log_license()
            model._log_license()
        assert log.call_count == 1
        level, message = log.call_args.args
        assert level == logging.WARNING and "NONCOMMERCIAL" in message

    def test_chakrats_preset_trains_only_chakrats(self, tmp_path):
        from autogluon.timeseries import TimeSeriesPredictor

        df = get_data_frame_with_item_index(["A", "B"], data_length=30)
        predictor = TimeSeriesPredictor(path=str(tmp_path))
        with patch("autogluon.timeseries.learner.TimeSeriesLearner.fit") as learner_fit:
            predictor.fit(df, presets="chakrats")
        kwargs = learner_fit.call_args.kwargs
        assert kwargs["hyperparameters"] == {"ChakraTS": {"model_path": "yhatlabs/ChakraTS-OS-10M"}}
        assert kwargs["skip_model_selection"] is True

    def test_chakrats_is_not_in_the_default_presets(self):
        from autogluon.timeseries.configs.hyperparameter_presets import get_hyperparameter_presets

        for name, models in get_hyperparameter_presets().items():
            assert "ChakraTS" not in models, f"ChakraTS must stay out of the {name!r} hyperparameter preset"

    def test_saved_model_reloads_and_predicts_the_same(self, tmp_path):
        df = get_data_frame_with_item_index(["A", "B"], data_length=30)
        model = tiny_model()
        model.path = str(tmp_path)
        model.load_model()
        before = model._predict(df)

        path = model.save()
        loaded = ChakraTSModel.load(path)
        assert loaded._model is None  # the weights are not pickled with the model

        after = loaded.persist()._predict(df)
        pd.testing.assert_frame_equal(before, after)
