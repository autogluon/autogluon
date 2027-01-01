"""Unit tests for predictors"""

import copy
import logging
import math
import sys
from pathlib import Path
from unittest import mock
from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from autogluon.common import space
from autogluon.common.utils.log_utils import verbosity2loglevel
from autogluon.tabular.models import CatBoostModel
from autogluon.timeseries.configs.hyperparameter_presets import get_hyperparameter_presets
from autogluon.timeseries.dataset import TimeSeriesDataFrame
from autogluon.timeseries.metrics import DEFAULT_METRIC_NAME, MASE
from autogluon.timeseries.models import DeepARModel, SimpleFeedForwardModel
from autogluon.timeseries.models.ensemble import GreedyEnsemble
from autogluon.timeseries.models.registry import ModelRegistry
from autogluon.timeseries.predictor import TimeSeriesPredictor
from autogluon.timeseries.regressor import GlobalCovariateRegressor
from autogluon.timeseries.utils.tabular import get_tabular_model_cls

from .common import (
    DATAFRAME_WITH_COVARIATES,
    DUMMY_TS_DATAFRAME,
    PREDICTIONS_FOR_DUMMY_TS_DATAFRAME,
    CustomMetric,
    get_data_frame_with_variable_lengths,
    get_static_features,
    to_supported_pandas_freq,
)

TEST_HYPERPARAMETER_SETTINGS = [
    {"SimpleFeedForward": {"max_epochs": 1, "num_batches_per_epoch": 1}},
    {"ETS": {"maxiter": 1}, "SimpleFeedForward": {"max_epochs": 1, "num_batches_per_epoch": 1}},
]
DUMMY_HYPERPARAMETERS = {"SeasonalNaive": {"n_jobs": 1}, "Average": {"n_jobs": 1}}
CHRONOS_HYPERPARAMETER_SETTINGS = [
    {"Chronos": {"model_path": "tiny", "context_length": 16}},
    {"Chronos": {"model_path": "tiny", "context_length": 16}, "SeasonalNaive": {"n_jobs": 1}},
]


def test_predictor_can_be_initialized(temp_model_path):
    predictor = TimeSeriesPredictor(path=temp_model_path)
    assert isinstance(predictor, TimeSeriesPredictor)


# smoke test for the short 'happy path'
def test_when_predictor_called_then_training_is_performed(temp_model_path):
    predictor = TimeSeriesPredictor(path=temp_model_path, eval_metric="MAPE")
    predictor.fit(
        train_data=DUMMY_TS_DATAFRAME,
        hyperparameters={"SimpleFeedForward": {"max_epochs": 1}},
        tuning_data=DUMMY_TS_DATAFRAME,
    )
    assert "SimpleFeedForward" in predictor.model_names()


@pytest.mark.parametrize("hyperparameters", TEST_HYPERPARAMETER_SETTINGS + CHRONOS_HYPERPARAMETER_SETTINGS + ["light"])
def test_given_hyperparameters_when_predictor_called_then_model_can_predict(temp_model_path, hyperparameters):
    predictor = TimeSeriesPredictor(path=temp_model_path, eval_metric="MAPE", prediction_length=3)
    predictor.fit(
        train_data=DUMMY_TS_DATAFRAME,
        hyperparameters=hyperparameters,
        tuning_data=DUMMY_TS_DATAFRAME,
    )
    predictions = predictor.predict(DUMMY_TS_DATAFRAME)

    assert isinstance(predictions, TimeSeriesDataFrame)

    predicted_item_index = predictions.item_ids
    assert all(predicted_item_index == DUMMY_TS_DATAFRAME.item_ids)  # noqa
    assert all(len(predictions.loc[i]) == 3 for i in predicted_item_index)
    assert not np.any(np.isnan(predictions))


def test_when_pathlib_path_provided_to_predictor_then_loaded_predictor_can_predict(temp_model_path):
    predictor = TimeSeriesPredictor(path=Path(temp_model_path))
    predictor.fit(
        train_data=DUMMY_TS_DATAFRAME,
        hyperparameters={"SimpleFeedForward": {"max_epochs": 1}},
    )
    predictor.save()
    loaded_predictor = TimeSeriesPredictor.load(predictor.path)
    predictions = loaded_predictor.predict(DUMMY_TS_DATAFRAME)
    assert isinstance(predictions, TimeSeriesDataFrame)


@pytest.mark.parametrize("hyperparameters", TEST_HYPERPARAMETER_SETTINGS + CHRONOS_HYPERPARAMETER_SETTINGS + ["light"])
def test_given_different_target_name_when_predictor_called_then_model_can_predict(temp_model_path, hyperparameters):
    df = TimeSeriesDataFrame(copy.copy(DUMMY_TS_DATAFRAME))
    df.rename(columns={"target": "mytarget"}, inplace=True)

    predictor = TimeSeriesPredictor(
        target="mytarget",
        path=temp_model_path,
        eval_metric="MAPE",
        prediction_length=3,
    )
    predictor.fit(
        train_data=df,
        hyperparameters=hyperparameters,
    )
    predictions = predictor.predict(df)

    assert isinstance(predictions, TimeSeriesDataFrame)

    predicted_item_index = predictions.item_ids
    assert all(predicted_item_index == DUMMY_TS_DATAFRAME.item_ids)  # noqa
    assert all(len(predictions.loc[i]) == 3 for i in predicted_item_index)
    assert not np.any(np.isnan(predictions))


@pytest.mark.parametrize("hyperparameters", TEST_HYPERPARAMETER_SETTINGS + CHRONOS_HYPERPARAMETER_SETTINGS)
def test_given_no_tuning_data_when_predictor_called_then_model_can_predict(temp_model_path, hyperparameters):
    predictor = TimeSeriesPredictor(path=temp_model_path, eval_metric="MAPE", prediction_length=3)
    predictor.fit(
        train_data=DUMMY_TS_DATAFRAME,
        hyperparameters=hyperparameters,
    )
    predictions = predictor.predict(DUMMY_TS_DATAFRAME)

    assert isinstance(predictions, TimeSeriesDataFrame)

    predicted_item_index = predictions.item_ids
    assert all(predicted_item_index == DUMMY_TS_DATAFRAME.item_ids)  # noqa
    assert all(len(predictions.loc[i]) == 3 for i in predicted_item_index)
    assert not np.any(np.isnan(predictions))


@pytest.mark.parametrize("hyperparameters", TEST_HYPERPARAMETER_SETTINGS)
@pytest.mark.parametrize("tuning_data", [None, DUMMY_TS_DATAFRAME])
def test_given_hyperparameters_and_quantiles_when_predictor_called_then_model_can_predict(
    temp_model_path, hyperparameters, tuning_data
):
    predictor = TimeSeriesPredictor(
        path=temp_model_path,
        eval_metric="MAPE",
        prediction_length=3,
        quantile_levels=[0.1, 0.4, 0.9],
    )

    predictor.fit(
        train_data=DUMMY_TS_DATAFRAME,
        hyperparameters=hyperparameters,
        tuning_data=tuning_data,
    )
    predictions = predictor.predict(DUMMY_TS_DATAFRAME)

    assert tuple(predictions.columns) == ("mean", "0.1", "0.4", "0.9")
    assert np.isfinite(predictions.to_numpy()).all()


@pytest.mark.parametrize("eval_metric", ["MAPE", None])
@pytest.mark.parametrize(
    "hyperparameters, expected_board_length",
    [
        ({DeepARModel: {"max_epochs": 1}}, 1),
        (
            {
                DeepARModel: {"max_epochs": 1},
                SimpleFeedForwardModel: {"max_epochs": 1},
            },
            2,
        ),
    ],
)
def test_given_hyperparameters_and_custom_models_when_predictor_called_then_leaderboard_is_correct(
    temp_model_path, eval_metric, hyperparameters, expected_board_length
):
    predictor = TimeSeriesPredictor(path=temp_model_path, eval_metric=eval_metric)
    predictor.fit(
        train_data=DUMMY_TS_DATAFRAME,
        hyperparameters=hyperparameters,
        tuning_data=DUMMY_TS_DATAFRAME,
    )
    leaderboard = predictor.leaderboard()

    if predictor._trainer.enable_ensemble and len(hyperparameters) > 1:
        expected_board_length += 1

    assert len(leaderboard) == expected_board_length
    assert np.all(leaderboard["score_val"] < 0)  # all MAPEs should be negative


@pytest.mark.parametrize("hyperparameters", TEST_HYPERPARAMETER_SETTINGS)
def test_given_hyperparameters_when_predictor_called_and_loaded_back_then_all_models_can_predict(
    temp_model_path, hyperparameters
):
    predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=2)
    predictor.fit(
        train_data=DUMMY_TS_DATAFRAME,
        hyperparameters=hyperparameters,
        tuning_data=DUMMY_TS_DATAFRAME,
    )
    predictor.save()
    del predictor

    loaded_predictor = TimeSeriesPredictor.load(temp_model_path)

    for model_name in loaded_predictor.model_names():
        predictions = loaded_predictor.predict(DUMMY_TS_DATAFRAME, model=model_name)

        assert isinstance(predictions, TimeSeriesDataFrame)

        predicted_item_index = predictions.item_ids
        assert all(predicted_item_index == DUMMY_TS_DATAFRAME.item_ids)  # noqa
        assert all(len(predictions.loc[i]) == 2 for i in predicted_item_index)
        assert not np.any(np.isnan(predictions))


@pytest.mark.skipif(sys.platform.startswith("win"), reason="HPO tests lead to known issues in Windows platform tests")
@pytest.mark.parametrize("target_column", ["target", "custom"])
@pytest.mark.parametrize(
    "hyperparameters",
    [
        {"Naive": {"maxiter": 1}, "SimpleFeedForward": {"max_epochs": 1}},
        {"Naive": {"maxiter": 1}, "SimpleFeedForward": {"max_epochs": space.Int(1, 3)}},
    ],
)
def test_given_hp_spaces_and_custom_target_when_predictor_called_predictor_can_predict(
    temp_model_path, hyperparameters, target_column
):
    df = DUMMY_TS_DATAFRAME.rename(columns={"target": target_column})

    fit_kwargs = dict(
        train_data=df,
        hyperparameters=hyperparameters,
        tuning_data=df,
    )
    init_kwargs = dict(path=temp_model_path, prediction_length=2)
    if target_column != "target":
        init_kwargs.update({"target": target_column})

    for hps in hyperparameters.values():
        if any(isinstance(v, space.Space) for v in hps.values()):
            fit_kwargs.update(
                {
                    "hyperparameter_tune_kwargs": {
                        "scheduler": "local",
                        "searcher": "random",
                        "num_trials": 2,
                    },
                }
            )
            break

    predictor = TimeSeriesPredictor(**init_kwargs)
    predictor.fit(**fit_kwargs)

    assert predictor.model_names()

    for model_name in predictor.model_names():
        predictions = predictor.predict(df, model=model_name)

        assert isinstance(predictions, TimeSeriesDataFrame)

        predicted_item_index = predictions.item_ids
        assert all(predicted_item_index == df.item_ids)  # noqa
        assert all(len(predictions.loc[i]) == 2 for i in predicted_item_index)
        assert not np.any(np.isnan(predictions))


@pytest.mark.parametrize("hyperparameters", TEST_HYPERPARAMETER_SETTINGS)
def test_given_hyperparameters_when_predictor_called_and_loaded_back_then_loaded_learner_can_predict(
    temp_model_path, hyperparameters
):
    predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=2)
    predictor.fit(
        train_data=DUMMY_TS_DATAFRAME,
        hyperparameters=hyperparameters,
        tuning_data=DUMMY_TS_DATAFRAME,
    )
    predictor.save()
    del predictor

    loaded_predictor = TimeSeriesPredictor.load(temp_model_path)

    predictions = loaded_predictor._learner.predict(DUMMY_TS_DATAFRAME)

    assert isinstance(predictions, TimeSeriesDataFrame)

    predicted_item_index = predictions.item_ids
    assert all(predicted_item_index == DUMMY_TS_DATAFRAME.item_ids)  # noqa
    assert all(len(predictions.loc[i]) == 2 for i in predicted_item_index)
    assert not np.any(np.isnan(predictions))


def test_given_enable_ensemble_true_when_predictor_called_then_ensemble_is_fitted(temp_model_path):
    predictor = TimeSeriesPredictor(
        path=temp_model_path,
        eval_metric="MAPE",
    )
    predictor.fit(
        train_data=DUMMY_TS_DATAFRAME,
        hyperparameters={
            "SimpleFeedForward": {"max_epochs": 1},
            "DeepAR": {"max_epochs": 1},
        },
    )
    assert any("ensemble" in n.lower() for n in predictor.model_names())


def test_given_enable_ensemble_true_and_only_one_model_when_predictor_called_then_ensemble_is_not_fitted(
    temp_model_path,
):
    predictor = TimeSeriesPredictor(
        path=temp_model_path,
        eval_metric="MAPE",
    )
    predictor.fit(
        train_data=DUMMY_TS_DATAFRAME,
        hyperparameters={"SimpleFeedForward": {"max_epochs": 1}},
    )
    assert not any("ensemble" in n.lower() for n in predictor.model_names())


def test_given_enable_ensemble_false_when_predictor_called_then_ensemble_is_not_fitted(temp_model_path):
    predictor = TimeSeriesPredictor(
        path=temp_model_path,
        eval_metric="MAPE",
    )
    predictor.fit(
        train_data=DUMMY_TS_DATAFRAME,
        hyperparameters={"SimpleFeedForward": {"max_epochs": 1}},
        enable_ensemble=False,
    )
    assert not any("ensemble" in n.lower() for n in predictor.model_names())


def test_given_model_fails_when_predictor_predicts_then_exception_is_raised(temp_model_path):
    predictor = TimeSeriesPredictor(path=temp_model_path)
    predictor.fit(train_data=DUMMY_TS_DATAFRAME, hyperparameters={"ETS": {}})
    with mock.patch("autogluon.timeseries.models.local.statsforecast.ETSModel.predict") as arima_predict:
        arima_predict.side_effect = RuntimeError("Numerical error")
        with pytest.raises(RuntimeError, match="Following models failed to predict: \\['ETS'\\]"):
            predictor.predict(DUMMY_TS_DATAFRAME)


def test_given_model_fails_when_predictor_scores_then_exception_is_raised(temp_model_path):
    predictor = TimeSeriesPredictor(path=temp_model_path)
    predictor.fit(train_data=DUMMY_TS_DATAFRAME, hyperparameters={"ETS": {}})
    with mock.patch("autogluon.timeseries.models.local.statsforecast.ETSModel.predict") as arima_predict:
        arima_predict.side_effect = RuntimeError("Numerical error")
        with pytest.raises(RuntimeError, match="Following models failed to predict: \\['ETS'\\]"):
            predictor.evaluate(DUMMY_TS_DATAFRAME)


def test_given_no_searchspace_and_hyperparameter_tune_kwargs_when_predictor_fits_then_exception_is_raised(
    temp_model_path,
):
    predictor = TimeSeriesPredictor(path=temp_model_path)
    with pytest.raises(ValueError, match="no model contains a hyperparameter search space"):
        predictor.fit(
            train_data=DUMMY_TS_DATAFRAME,
            hyperparameters={"SimpleFeedForward": {"max_epochs": 1}},
            hyperparameter_tune_kwargs="random",
        )


def test_given_searchspace_and_no_hyperparameter_tune_kwargs_when_predictor_fits_then_exception_is_raised(
    temp_model_path,
):
    predictor = TimeSeriesPredictor(path=temp_model_path)
    with pytest.raises(
        ValueError, match="Hyperparameter tuning not specified, so hyperparameters must have fixed values"
    ):
        predictor.fit(
            train_data=DUMMY_TS_DATAFRAME,
            hyperparameters={"SimpleFeedForward": {"max_epochs": space.Categorical(1, 2)}},
        )


@pytest.mark.skipif(sys.platform.startswith("win"), reason="HPO tests lead to known issues in Windows platform tests")
def test_given_mixed_searchspace_and_hyperparameter_tune_kwargs_when_predictor_fits_then_no_exception_is_raised(
    temp_model_path,
):
    predictor = TimeSeriesPredictor(path=temp_model_path)
    predictor.fit(
        train_data=DUMMY_TS_DATAFRAME,
        hyperparameters={"SimpleFeedForward": {"max_epochs": space.Categorical(1, 2), "ETS": {}}},
        hyperparameter_tune_kwargs={
            "scheduler": "local",
            "searcher": "random",
            "num_trials": 2,
        },
    )


@pytest.mark.parametrize("target_column", ["target", "CUSTOM_TARGET"])
def test_when_target_included_in_known_covariates_then_exception_is_raised(temp_model_path, target_column):
    with pytest.raises(ValueError, match="cannot be one of the known covariates"):
        TimeSeriesPredictor(
            path=temp_model_path, target=target_column, known_covariates_names=["Y", target_column, "X"]
        )


EXPECTED_FIT_SUMMARY_KEYS = [
    "model_types",
    "model_performance",
    "model_best",
    "model_paths",
    "model_fit_times",
    "model_pred_times",
    "model_hyperparams",
    "leaderboard",
]


@pytest.mark.parametrize(
    "hyperparameters, num_models",
    [
        ({"Naive": {}}, 1),
        ({"Naive": {}, "DeepAR": {"max_epochs": 1, "num_batches_per_epoch": 1}}, 3),  # + 1 for ensemble
    ],
)
def test_when_fit_summary_is_called_then_all_keys_and_models_are_included(
    temp_model_path, hyperparameters, num_models
):
    predictor = TimeSeriesPredictor(path=temp_model_path)
    predictor.fit(DUMMY_TS_DATAFRAME, hyperparameters=hyperparameters)
    fit_summary = predictor.fit_summary()
    for key in EXPECTED_FIT_SUMMARY_KEYS:
        assert key in fit_summary
        # All keys except model_best return a dict with results per model
        if key != "model_best":
            assert len(fit_summary[key]) == num_models


EXPECTED_INFO_KEYS = [
    "path",
    "version",
    "time_fit_training",
    "time_limit",
    "best_model",
    "best_model_score_val",
    "num_models_trained",
    "model_info",
]


@pytest.mark.parametrize(
    "hyperparameters, num_models",
    [
        ({"Naive": {}}, 1),
        ({"Naive": {}, "DeepAR": {"max_epochs": 1, "num_batches_per_epoch": 1}}, 3),  # + 1 for ensemble
    ],
)
def test_when_info_is_called_then_all_keys_and_models_are_included(temp_model_path, hyperparameters, num_models):
    predictor = TimeSeriesPredictor(path=temp_model_path)
    predictor.fit(DUMMY_TS_DATAFRAME, hyperparameters=hyperparameters)
    info = predictor.info()
    for key in EXPECTED_INFO_KEYS:
        assert key in info

    assert len(info["model_info"]) == num_models


def test_when_predictor_is_loaded_then_info_works(temp_model_path):
    predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=2)
    predictor.fit(train_data=DUMMY_TS_DATAFRAME, hyperparameters=DUMMY_HYPERPARAMETERS)
    predictor.save()
    del predictor
    predictor = TimeSeriesPredictor.load(temp_model_path)
    info = predictor.info()
    for key in EXPECTED_INFO_KEYS:
        assert key in info

    assert len(info["model_info"]) == len(DUMMY_HYPERPARAMETERS) + 1  # + 1 for ensemble


def test_when_train_data_contains_nans_then_predictor_can_fit(temp_model_path):
    predictor = TimeSeriesPredictor(path=temp_model_path)
    df = DATAFRAME_WITH_COVARIATES.copy()
    df.iloc[5] = np.nan
    predictor.fit(
        df,
        hyperparameters=TEST_HYPERPARAMETER_SETTINGS[0],
    )
    assert "SimpleFeedForward" in predictor.model_names()


def test_when_prediction_data_contains_nans_then_predictor_can_predict(temp_model_path):
    predictor = TimeSeriesPredictor(path=temp_model_path)
    predictor.fit(DUMMY_TS_DATAFRAME, hyperparameters={"Naive": {}})
    df = DATAFRAME_WITH_COVARIATES.copy()
    df.iloc[5] = np.nan
    predictions = predictor.predict(df)
    assert isinstance(predictions, TimeSeriesDataFrame)
    assert not np.any(np.isnan(predictions))


def test_when_some_train_time_series_contain_only_nans_then_they_are_removed_from_train_data(temp_model_path):
    predictor = TimeSeriesPredictor(path=temp_model_path)
    train_data = TimeSeriesDataFrame.from_iterable_dataset(
        [
            {"target": [float("nan")] * 10, "start": pd.Period("2020-01-01", "D")},
            {"target": [float(5)] * 10, "start": pd.Period("2020-01-01", "D")},
        ]
    )
    with mock.patch("autogluon.timeseries.learner.TimeSeriesLearner.fit") as mock_learner_fit:
        predictor.fit(train_data)
        learner_train_data = mock_learner_fit.call_args[1]["train_data"]
        assert all(learner_train_data.item_ids == [1])


@pytest.mark.parametrize("preset", ["experimental_quality", "experimental"])
def test_when_experimental_preset_used_then_experimental_hyperparameters_are_passed_to_learner(
    temp_model_path, preset
):
    predictor = TimeSeriesPredictor(path=temp_model_path)
    with mock.patch("autogluon.timeseries.learner.TimeSeriesLearner.fit") as mock_learner_fit:
        predictor.fit(DUMMY_TS_DATAFRAME, presets=preset)
        assert mock_learner_fit.call_args[1]["hyperparameters"] == "experimental"


def test_when_fast_training_preset_used_then_warning_logged_and_falls_back_to_medium_quality(temp_model_path):
    predictor = TimeSeriesPredictor(path=temp_model_path)
    with mock.patch("autogluon.timeseries.learner.TimeSeriesLearner.fit") as mock_learner_fit:
        with mock.patch("autogluon.timeseries.predictor.logger.warning") as mock_warning:
            predictor.fit(DUMMY_TS_DATAFRAME, presets="fast_training")
        assert any("fast_training" in str(call) and "deprecated" in str(call) for call in mock_warning.call_args_list)
        # medium_quality uses the "light" hyperparameter preset
        assert mock_learner_fit.call_args[1]["hyperparameters"] == "light"


@pytest.mark.parametrize("preset", list(get_hyperparameter_presets()))
def test_hyperparameter_presets_do_not_use_catboost(preset):
    # CatBoost is an optional dependency of autogluon.timeseries, so the presets must work without it
    for alias, configs in get_hyperparameter_presets()[preset].items():
        model_cls = ModelRegistry.get_model_class(alias)
        for config in configs if isinstance(configs, list) else [configs]:
            config = {k: v for k, v in config.items() if k != "ag_args"}
            hyperparameters = model_cls(hyperparameters=config).get_hyperparameters()
            tabular_model_classes = []
            if hyperparameters.get("model_name") is not None:
                tabular_model_classes.append(get_tabular_model_cls(hyperparameters["model_name"]))
            covariate_regressor = hyperparameters.get("covariate_regressor")
            if isinstance(covariate_regressor, str):
                tabular_model_classes.append(GlobalCovariateRegressor(covariate_regressor).model_type)
            elif isinstance(covariate_regressor, dict):
                tabular_model_classes.append(GlobalCovariateRegressor(**covariate_regressor).model_type)
            for tabular_model_cls in tabular_model_classes:
                assert not issubclass(tabular_model_cls, CatBoostModel), f"{alias} in {preset!r} uses CatBoost"


def test_when_all_train_time_series_contain_only_nans_then_exception_is_raised(temp_model_path):
    predictor = TimeSeriesPredictor(path=temp_model_path)
    train_data = DUMMY_TS_DATAFRAME.copy()
    train_data["target"] = float("nan")
    with pytest.raises(ValueError, match="At least some time series in train"):
        predictor.fit(train_data)


def test_when_all_nan_data_passed_to_predict_then_predictor_can_predict(temp_model_path):
    predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=3)
    predictor.fit(DUMMY_TS_DATAFRAME, hyperparameters=DUMMY_HYPERPARAMETERS)
    data = DUMMY_TS_DATAFRAME.copy()
    data["target"] = float("nan")
    predictions = predictor.predict(data)
    assert not predictions.isna().any(axis=None) and all(predictions.item_ids == data.item_ids)


@pytest.mark.parametrize("method", ["evaluate", "leaderboard"])
def test_when_scoring_method_receives_only_future_data_then_exception_is_raised(temp_model_path, method):
    prediction_length = 3
    predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=prediction_length)
    predictor.fit(DUMMY_TS_DATAFRAME, hyperparameters={"Naive": {}})
    future_data = DUMMY_TS_DATAFRAME.slice_by_timestep(-prediction_length, None)
    with pytest.raises(ValueError, match=" data includes both historical and future data"):
        getattr(predictor, method)(data=future_data)


def test_when_fit_receives_only_future_data_as_tuning_data_then_exception_is_raised(temp_model_path):
    prediction_length = 3
    predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=prediction_length)
    future_data = DUMMY_TS_DATAFRAME.slice_by_timestep(-prediction_length, None)
    with pytest.raises(ValueError, match=r"tuning_data includes both historical and future data"):
        predictor.fit(DUMMY_TS_DATAFRAME, hyperparameters={"Naive": {}}, tuning_data=future_data)


def test_given_data_is_in_dataframe_format_then_predictor_works(temp_model_path):
    df = pd.DataFrame(DUMMY_TS_DATAFRAME.reset_index())
    predictor = TimeSeriesPredictor(path=temp_model_path)
    predictor.fit(df, hyperparameters={"Naive": {}})
    predictor.leaderboard(df)
    predictor.evaluate(df)
    predictions = predictor.predict(df)
    assert isinstance(predictions, TimeSeriesDataFrame)


@pytest.mark.parametrize("path_format", [str, Path])
def test_given_data_is_in_str_format_then_predictor_works(temp_model_path, tmp_path, path_format):
    df = pd.DataFrame(DUMMY_TS_DATAFRAME.reset_index())
    tmp_path_subdir = tmp_path / str(uuid4())[:4]
    data_path = path_format(str(tmp_path_subdir))

    df.to_csv(data_path, index=False)

    predictor = TimeSeriesPredictor(path=temp_model_path)
    predictor.fit(data_path, hyperparameters={"Naive": {}})
    predictor.leaderboard(data_path)
    predictor.evaluate(data_path)
    predictions = predictor.predict(data_path)

    assert isinstance(predictions, TimeSeriesDataFrame)


@pytest.mark.parametrize(
    "rename_columns",
    [{TimeSeriesDataFrame.TIMESTAMP: "custom_timestamp"}, {TimeSeriesDataFrame.ITEMID: "custom_item_id"}],
)
def test_given_data_cannot_be_interpreted_as_tsdf_then_exception_raised(temp_model_path, rename_columns):
    df = pd.DataFrame(DUMMY_TS_DATAFRAME.reset_index())
    df = df.rename(columns=rename_columns)
    predictor = TimeSeriesPredictor(path=temp_model_path)
    with pytest.raises(ValueError, match="cannot be automatically converted to a TimeSeriesDataFrame"):
        predictor.fit(df, hyperparameters={"Naive": {}})


@pytest.mark.parametrize("timestamp_format", ["column", "iso_utc", "multi_index"])
def test_given_timestamps_with_time_zone_then_fit_explains_how_to_convert_them(tmp_path, timestamp_format):
    timestamps = pd.date_range("2026-10-25", periods=4, freq="h", tz="UTC")
    df = pd.DataFrame({"item_id": "A", "timestamp": timestamps, "target": range(len(timestamps))})
    if timestamp_format == "iso_utc":
        df["timestamp"] = timestamps.strftime("%Y-%m-%dT%H:%M:%SZ")
    elif timestamp_format == "multi_index":
        df["timestamp"] = timestamps.tz_convert("Europe/Berlin")
        df = df.set_index(["item_id", "timestamp"])

    predictor = TimeSeriesPredictor(path=tmp_path)
    with pytest.raises(ValueError, match=r"train_data.*time zone.*UTC.*removing the time zone"):
        predictor.fit(df, hyperparameters={"Naive": {}})


def test_given_data_is_not_sorted_then_predictor_can_fit_and_predict(temp_model_path):
    shuffled_df = pd.DataFrame(DUMMY_TS_DATAFRAME).sample(frac=1.0)
    ts_df = TimeSeriesDataFrame(shuffled_df)

    predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=2)
    predictor.fit(ts_df, hyperparameters={"Naive": {}})
    predictions = predictor.predict(ts_df)
    assert len(predictions) == predictor.prediction_length * ts_df.num_items


def test_given_data_is_not_sorted_then_preprocessed_data_is_sorted(temp_model_path):
    shuffled_df = pd.DataFrame(DUMMY_TS_DATAFRAME).sample(frac=1.0)
    ts_df = TimeSeriesDataFrame(shuffled_df)

    predictor = TimeSeriesPredictor(path=temp_model_path)
    ts_df_processed = predictor._check_and_prepare_data_frame(ts_df)
    assert ts_df_processed.index.is_monotonic_increasing


@pytest.mark.parametrize("value", [float("inf"), float("-inf")])
def test_when_data_passed_to_predictor_contains_infs_then_they_are_replaced_with_nans(temp_model_path, value):
    ts_df = DUMMY_TS_DATAFRAME.copy()
    ts_df.iloc[5] = value
    predictor = TimeSeriesPredictor(path=temp_model_path)
    ts_df_processed = predictor._check_and_prepare_data_frame(ts_df)
    assert not np.isinf(ts_df_processed).any(axis=None)
    assert np.isnan(ts_df_processed).any(axis=None)


def test_when_both_argument_aliases_are_passed_to_init_then_exception_is_raised(temp_model_path):
    with pytest.raises(ValueError, match="Please specify at most one of these arguments"):
        TimeSeriesPredictor(path=temp_model_path, target="custom_target", label="custom_target")


def test_when_invalid_argument_passed_to_init_then_exception_is_raised(temp_model_path):
    with pytest.raises(TypeError, match="unexpected keyword argument 'invalid_argument'"):
        TimeSeriesPredictor(path=temp_model_path, invalid_argument=23)


def test_when_invalid_argument_passed_to_fit_then_exception_is_raised(temp_model_path):
    predictor = TimeSeriesPredictor(path=temp_model_path)
    with pytest.raises(TypeError, match="unexpected keyword argument 'invalid_argument'"):
        predictor.fit(DUMMY_TS_DATAFRAME, invalid_argument=23)


@pytest.mark.parametrize("set_best_to_refit_full", [True, False])
def test_when_refit_full_called_then_best_model_is_updated(temp_model_path, set_best_to_refit_full):
    predictor = TimeSeriesPredictor(path=temp_model_path)
    predictor.fit(
        DUMMY_TS_DATAFRAME,
        hyperparameters={
            "DeepAR": {"max_epochs": 1, "num_batches_per_epoch": 1},
            "SimpleFeedForward": {"max_epochs": 1, "num_batches_per_epoch": 1},
        },
    )
    model_best_before = predictor.model_best
    model_refit_map = predictor.refit_full(set_best_to_refit_full=set_best_to_refit_full)
    model_best_after = predictor.model_best
    if set_best_to_refit_full:
        assert model_best_after == model_refit_map[model_best_before]
    else:
        assert model_best_after == model_best_before


@pytest.mark.parametrize("tuning_data, refit_called", [(None, True), (DUMMY_TS_DATAFRAME, False)])
def test_when_refit_full_is_passed_to_fit_then_refit_full_is_skipped(temp_model_path, tuning_data, refit_called):
    predictor = TimeSeriesPredictor(path=temp_model_path)
    with mock.patch("autogluon.timeseries.predictor.TimeSeriesPredictor.refit_full") as refit_method:
        predictor.fit(
            DUMMY_TS_DATAFRAME,
            tuning_data=tuning_data,
            hyperparameters=TEST_HYPERPARAMETER_SETTINGS[0],
            refit_full=True,
        )
        if refit_called:
            refit_method.assert_called()
        else:
            refit_method.assert_not_called()


@pytest.fixture
def update_predictor_and_data(temp_model_path):
    df = get_data_frame_with_variable_lengths({"A": 40, "B": 40, "C": 40}, freq="D")
    train_data = df.slice_by_timestep(None, -5)
    predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=3, verbosity=0).fit(
        train_data,
        hyperparameters={"Naive": {}, "Average": {}, "SeasonalNaive": {}},
        num_val_windows=2,
    )
    yield predictor, df


def test_when_update_called_then_val_scores_change(update_predictor_and_data):
    predictor, fresh_data = update_predictor_and_data
    scores_before = predictor.leaderboard().set_index("model")["score_val"].to_dict()
    predictor.update(fresh_data)
    scores_after = predictor.leaderboard().set_index("model")["score_val"].to_dict()
    assert set(scores_before) == set(scores_after)
    assert any(scores_before[m] != scores_after[m] for m in scores_before)


def test_when_update_called_then_ensemble_is_refit_and_all_models_can_predict(update_predictor_and_data):
    predictor, fresh_data = update_predictor_and_data
    updated_models = predictor.update(fresh_data)
    assert "WeightedEnsemble" in updated_models
    weights_after = predictor._trainer.load_model("WeightedEnsemble").model_to_weight
    # ensemble was re-fit: weights are re-derived over the base models on the updated validation window
    base_model_names = set(predictor._trainer.get_model_names(layer=0))
    assert weights_after and set(weights_after).issubset(base_model_names)
    for model in predictor.model_names():
        preds = predictor.predict(fresh_data, model=model)
        assert isinstance(preds, TimeSeriesDataFrame)
        assert len(preds) == fresh_data.num_items * predictor.prediction_length


def test_when_predict_called_before_update_then_best_model_is_recomputed_after_update(update_predictor_and_data):
    predictor, fresh_data = update_predictor_and_data
    predictor.predict(fresh_data)  # caches model_best before update
    predictor.update(fresh_data)
    assert predictor._trainer.model_best is None
    assert predictor.model_best == predictor._trainer.get_model_best()


def test_when_update_called_and_predictor_reloaded_then_updated_scores_persist(
    update_predictor_and_data, temp_model_path
):
    _, fresh_data = update_predictor_and_data
    df = get_data_frame_with_variable_lengths({"A": 40, "B": 40}, freq="D")
    predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=3, verbosity=0).fit(
        df.slice_by_timestep(None, -5),
        hyperparameters={"Naive": {}, "Average": {}},
        num_val_windows=1,
    )
    predictor.update(df)
    scores_before = predictor.leaderboard().set_index("model")["score_val"].to_dict()
    reloaded = TimeSeriesPredictor.load(temp_model_path)
    scores_after = reloaded.leaderboard().set_index("model")["score_val"].to_dict()
    assert scores_before == scores_after


def test_when_update_called_after_refit_full_then_exception_is_raised(temp_model_path):
    df = get_data_frame_with_variable_lengths({"A": 40, "B": 40}, freq="D")
    predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=3, verbosity=0).fit(
        df.slice_by_timestep(None, -5),
        hyperparameters={"Naive": {}},
        num_val_windows=1,
    )
    predictor.refit_full()
    with pytest.raises(NotImplementedError, match="refit_full"):
        predictor.update(df)


def test_when_update_called_repeatedly_with_multiple_val_windows_then_no_error(update_predictor_and_data):
    predictor, fresh_data = update_predictor_and_data
    assert sum(predictor._trainer.num_val_windows) > 1
    # Simulate the sliding-window evaluation flow: each update reveals one more recent window.
    for end in [-4, -2, None]:
        updated_models = predictor.update(fresh_data.slice_by_timestep(None, end))
    assert "WeightedEnsemble" in updated_models
    preds = predictor.predict(fresh_data)
    assert len(preds) == fresh_data.num_items * predictor.prediction_length


def test_when_update_called_with_short_series_then_they_are_filtered(temp_model_path):
    df = get_data_frame_with_variable_lengths({"A": 40, "B": 40, "SHORT": 4}, freq="D")
    predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=3, verbosity=0).fit(
        df.slice_by_timestep(None, -5).query("item_id != 'SHORT'"),
        hyperparameters={"Naive": {}},
        num_val_windows=1,
    )
    predictor.update(df)  # should not raise; short series filtered out


@pytest.mark.parametrize("update_items", [["A", "B", "C"], ["A"]])
def test_when_update_items_differ_from_training_then_only_common_items_are_used(temp_model_path, update_items):
    df = get_data_frame_with_variable_lengths({"A": 40, "B": 40}, freq="D")
    predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=3, verbosity=0).fit(
        df.slice_by_timestep(None, -5),
        hyperparameters={"Naive": {}},
        num_val_windows=1,
    )
    update_data = get_data_frame_with_variable_lengths({item: 40 for item in update_items}, freq="D")
    updated_models = predictor.update(update_data)  # extra items ignored, missing items dropped, no error
    assert "Naive" in updated_models


def test_when_excluded_model_names_provided_then_excluded_models_are_not_trained(temp_model_path):
    predictor = TimeSeriesPredictor(path=temp_model_path)
    predictor.fit(
        DUMMY_TS_DATAFRAME,
        hyperparameters={
            "DeepAR": {"max_epochs": 1, "num_batches_per_epoch": 1},
            "SimpleFeedForward": {"max_epochs": 1, "num_batches_per_epoch": 1},
        },
        excluded_model_types=["DeepAR"],
    )
    leaderboard = predictor.leaderboard()
    assert leaderboard["model"].values == ["SimpleFeedForward"]


@pytest.fixture(
    scope="module",
    params=[
        [
            [
                "2020-01-01 00:00:00",
                "2020-01-02 00:00:00",
                "2020-01-03 00:01:00",
                "2020-01-04 00:01:00",
                "2020-01-06 00:01:00",
                "2020-01-07 00:01:00",
            ],
        ],
        [
            [
                "2020-01-01 00:00:00",
                "2020-01-02 00:00:00",
                "2020-01-03 00:00:00",
                "2020-01-04 00:00:00",
                "2020-01-05 00:00:00",
            ],
            [
                "2020-01-01 00:00:00",
                "2020-01-03 00:00:00",
                "2020-01-05 00:00:00",
                "2020-01-07 00:00:00",
                "2020-01-09 00:00:00",
            ],
        ],
        [
            [
                "2020-01-01 00:00:00",
                "2020-01-02 00:00:00",
                "2020-01-03 00:00:00",
                "2020-01-04 00:00:00",
                "2020-01-05 00:00:00",
                "2020-01-06 00:00:00",
            ],
            [
                "2020-01-01 00:00:00",
                "2020-01-02 00:00:00",
                "2020-01-03 00:00:00",
                "2020-01-04 00:00:00",
                "2020-01-05 00:00:00",
                "2020-01-06 00:00:00",
            ],
            [
                "2020-01-01 00:00:00",
                "2020-01-02 00:00:00",
                "2020-01-03 00:00:00",
                "2020-01-04 00:00:00",
                "2020-01-05 00:00:00",
                "2020-01-06 00:00:01",
            ],
        ],
    ],
)
def irregular_timestamp_data_frame(request):
    df_tuples = []
    for i, ts in enumerate(request.param):
        for t in ts:
            df_tuples.append((i, pd.Timestamp(t), np.random.rand()))
    return TimeSeriesDataFrame.from_data_frame(
        pd.DataFrame(df_tuples, columns=[TimeSeriesDataFrame.ITEMID, TimeSeriesDataFrame.TIMESTAMP, "target"])
    )


def test_given_irregular_time_series_when_predictor_called_with_freq_then_predictor_can_predict(
    temp_model_path, irregular_timestamp_data_frame
):
    df = irregular_timestamp_data_frame
    predictor = TimeSeriesPredictor(
        path=temp_model_path,
        freq="D",
    )
    predictor.fit(
        train_data=df,
        hyperparameters=TEST_HYPERPARAMETER_SETTINGS[0],
        tuning_data=df,
    )
    predictions = predictor.predict(df)
    assert isinstance(df, TimeSeriesDataFrame)
    assert not np.any(np.isnan(predictions))
    assert all(len(predictions.loc[i]) == 1 for i in df.item_ids)
    assert "SimpleFeedForward" in predictor.model_names()


def test_given_irregular_time_series_and_no_tuning_when_predictor_called_with_freq_then_predictor_can_predict(
    temp_model_path, irregular_timestamp_data_frame
):
    df = irregular_timestamp_data_frame
    predictor = TimeSeriesPredictor(
        path=temp_model_path,
        freq="D",
    )
    predictor.fit(
        train_data=df,
        hyperparameters=TEST_HYPERPARAMETER_SETTINGS[0],
    )
    predictions = predictor.predict(df)
    assert isinstance(df, TimeSeriesDataFrame)
    assert not np.any(np.isnan(predictions))
    assert all(len(predictions.loc[i]) == 1 for i in df.item_ids)
    assert "SimpleFeedForward" in predictor.model_names()


@pytest.mark.parametrize("predictor_freq", ["h", "2h", "20min"])
def test_given_regular_time_series_when_predictor_called_with_freq_then_predictions_have_predictor_freq(
    temp_model_path, predictor_freq
):
    predictor_freq = to_supported_pandas_freq(predictor_freq)
    df = DUMMY_TS_DATAFRAME.copy()
    predictor = TimeSeriesPredictor(
        path=temp_model_path,
        freq=predictor_freq,
        prediction_length=3,
    )
    predictor.fit(
        train_data=df,
        hyperparameters=TEST_HYPERPARAMETER_SETTINGS[0],
    )
    predictions = predictor.predict(df)
    assert pd.tseries.frequencies.to_offset(predictions.freq) == pd.tseries.frequencies.to_offset(predictor_freq)


def test_given_irregular_time_series_when_predictor_called_without_freq_then_training_fails(
    temp_model_path, irregular_timestamp_data_frame
):
    df = irregular_timestamp_data_frame
    predictor = TimeSeriesPredictor(
        path=temp_model_path,
    )
    with pytest.raises(ValueError, match="expected data frequency"):
        predictor.fit(
            train_data=df,
            hyperparameters=TEST_HYPERPARAMETER_SETTINGS[0],
        )


def test_given_regular_time_series_when_predictor_called_without_freq_then_freq_is_inferred(temp_model_path):
    predictor = TimeSeriesPredictor(
        path=temp_model_path,
    )
    assert predictor.freq is None
    predictor.fit(
        train_data=DUMMY_TS_DATAFRAME,
        hyperparameters=TEST_HYPERPARAMETER_SETTINGS[0],
    )
    assert predictor.freq is not None
    assert predictor.freq == DUMMY_TS_DATAFRAME.freq


def test_given_regular_time_series_when_predictor_loaded_from_disk_then_inferred_freq_persists(temp_model_path):
    predictor = TimeSeriesPredictor(
        path=temp_model_path,
    )
    assert predictor.freq is None
    predictor.fit(
        train_data=DUMMY_TS_DATAFRAME,
        hyperparameters=TEST_HYPERPARAMETER_SETTINGS[0],
    )
    predictor.save()
    del predictor

    loaded_predictor = TimeSeriesPredictor.load(temp_model_path)
    assert loaded_predictor.freq is not None
    assert loaded_predictor.freq == DUMMY_TS_DATAFRAME.freq


@pytest.mark.parametrize("prediction_length", [2, 7])
@pytest.mark.parametrize("num_val_windows", [1, 5])
@pytest.mark.parametrize("val_step_size", [1, 4])
def test_given_short_and_long_series_in_train_data_when_fit_called_then_trainer_receives_only_long_series(
    temp_model_path, prediction_length, num_val_windows, val_step_size
):
    predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=prediction_length, freq="h")
    min_train_length = predictor._min_train_length
    min_val_length = min_train_length + prediction_length + (num_val_windows - 1) * val_step_size

    item_id_to_length = {
        "long_series_1": min_val_length + val_step_size,
        "long_series_2": min_val_length,
        "long_series_3": min_val_length,
        "long_series_4": min_val_length,
        "short_series_1": min_train_length + (num_val_windows - 1) * val_step_size,
        "short_series_2": min_train_length + 1,
        "short_series_3": 2,
    }
    data = get_data_frame_with_variable_lengths(item_id_to_length, freq="h")
    with mock.patch("autogluon.timeseries.learner.TimeSeriesLearner.fit") as learner_fit:
        predictor.fit(data, num_val_windows=num_val_windows, val_step_size=val_step_size)
        learner_fit_kwargs = learner_fit.call_args[1]
        item_ids_received_by_learner = learner_fit_kwargs["train_data"].item_ids
        assert (
            item_ids_received_by_learner == ["long_series_1", "long_series_2", "long_series_3", "long_series_4"]
        ).all()


@pytest.mark.parametrize("prediction_length", [1, 7])
def test_given_short_and_long_series_in_train_data_and_tuning_data_when_fit_called_then_trainer_receives_only_long_series(
    temp_model_path, prediction_length
):
    predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=prediction_length, freq="h")
    min_train_length = predictor._min_train_length

    item_id_to_length = {
        "long_series_1": min_train_length,
        "short_series_1": min_train_length - 1,
        "short_series_2": 2,
    }
    data = get_data_frame_with_variable_lengths(item_id_to_length, freq="h")
    with mock.patch("autogluon.timeseries.learner.TimeSeriesLearner.fit") as learner_fit:
        predictor.fit(data, tuning_data=DUMMY_TS_DATAFRAME)
        learner_fit_kwargs = learner_fit.call_args[1]
        item_ids_received_by_learner = learner_fit_kwargs["train_data"].item_ids
        assert (item_ids_received_by_learner == ["long_series_1"]).all()


@pytest.mark.parametrize("prediction_length", [1, 7])
@pytest.mark.parametrize("num_val_windows", [1, 3])
@pytest.mark.parametrize("val_step_size", [1, 3])
def test_given_only_short_series_in_train_data_when_fit_called_then_exception_is_raised(
    temp_model_path, prediction_length, num_val_windows, val_step_size
):
    predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=prediction_length, freq="h")
    min_train_length = predictor._min_train_length

    item_id_to_length = {
        "short_series_1": min_train_length + prediction_length - 1,
        "short_series_2": min_train_length,
        "short_series_3": 2,
    }
    data = get_data_frame_with_variable_lengths(item_id_to_length, freq="h")
    with pytest.raises(ValueError, match="Please provide longer time series as train"):
        predictor.fit(data, num_val_windows=num_val_windows, val_step_size=val_step_size)


@pytest.mark.parametrize("prediction_length", [1, 7])
@pytest.mark.parametrize("num_val_windows", [1, 2])
def test_given_only_short_series_in_train_data_then_exception_is_raised(
    temp_model_path, prediction_length, num_val_windows
):
    predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=prediction_length, freq="h")
    min_train_length = predictor._min_train_length

    item_id_to_length = {
        "short_series_1": min_train_length + prediction_length - 1,
        "short_series_2": min_train_length,
        "short_series_3": 2,
    }
    data = get_data_frame_with_variable_lengths(item_id_to_length, freq="h")
    with pytest.raises(ValueError, match="Please provide longer time series as train"):
        predictor.fit(data, num_val_windows=num_val_windows, hyperparameters=TEST_HYPERPARAMETER_SETTINGS[0])


@pytest.mark.parametrize(
    "num_val_windows, refit_every_n_windows, expected_num_refits",
    [(5, None, 1), (1, None, 1), (7, 7, 1), (5, 1, 5), (6, 2, 3)],
)
@pytest.mark.parametrize("model_name", ["Naive", "RecursiveTabular"])
def test_given_refit_every_n_windows_when_fit_then_model_is_fit_correct_number_of_times(
    temp_model_path, num_val_windows, refit_every_n_windows, expected_num_refits, model_name
):
    predictor = TimeSeriesPredictor(path=temp_model_path)
    predictor.fit(
        DUMMY_TS_DATAFRAME,
        num_val_windows=num_val_windows,
        refit_every_n_windows=refit_every_n_windows,
        hyperparameters={model_name: {}},
    )
    models_info = predictor._trainer.get_models_info([model_name])
    actual_num_refits = 0
    for window_info in models_info[model_name]["info_per_val_window"]:
        actual_num_refits += window_info["refit_this_window"]
    assert actual_num_refits == expected_num_refits


def test_given_custom_metric_when_creating_predictor_then_predictor_can_evaluate(temp_model_path):
    predictor = TimeSeriesPredictor(path=temp_model_path, eval_metric=CustomMetric(), prediction_length=2)
    predictor.fit(DUMMY_TS_DATAFRAME, hyperparameters={"Naive": {}})
    scores = predictor.evaluate(DUMMY_TS_DATAFRAME)
    assert isinstance(scores[predictor.eval_metric.name], float)


def test_when_custom_metric_passed_to_score_then_predictor_can_evaluate(temp_model_path):
    predictor = TimeSeriesPredictor(path=temp_model_path, eval_metric="MASE", prediction_length=2)
    predictor.fit(DUMMY_TS_DATAFRAME, hyperparameters={"Naive": {}})
    eval_metric = CustomMetric()
    scores = predictor.evaluate(DUMMY_TS_DATAFRAME, metrics=eval_metric)
    assert isinstance(scores[eval_metric.name], float)


@pytest.mark.parametrize(
    "cutoff, prediction_length, error_match",
    [
        (-8, 9, "`cutoff` should be a negative integer"),
        (-9.0, 9, "`cutoff` should be a negative integer"),
        (9, 9, "`cutoff` should be a negative integer"),
        ("2020-01-01", 9, "`cutoff` should be a negative integer"),
        (-10, 9, r"Cannot reserve last \d+ time steps for evaluation"),
        (-10, 10, r"Cannot reserve last \d+ time steps for evaluation"),
    ],
)
def test_given_invalid_cutoff_when_evaluate_called_then_exception_is_raised(
    temp_model_path, cutoff, prediction_length, error_match
):
    predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=prediction_length, freq="h")

    data = get_data_frame_with_variable_lengths({"A": 30, "B": 10}, freq="h")
    predictor.fit(data, hyperparameters={"Naive": {}})

    with pytest.raises(ValueError, match=error_match):
        predictor.evaluate(data, cutoff=cutoff)


@pytest.mark.parametrize("cutoff", [-6, -10])
def test_metric_with_non_default_cutoff_is_different_from_metric_without_cutoff(temp_model_path, cutoff):
    predictor = TimeSeriesPredictor(prediction_length=5, path=temp_model_path, eval_metric="MASE")
    predictor.fit(DUMMY_TS_DATAFRAME, hyperparameters=DUMMY_HYPERPARAMETERS)

    metric_cutoff = predictor.evaluate(DUMMY_TS_DATAFRAME, cutoff=cutoff)
    metric_no_cutoff = predictor.evaluate(DUMMY_TS_DATAFRAME)

    assert metric_cutoff != metric_no_cutoff

    lb_cutoff = predictor.leaderboard(DUMMY_TS_DATAFRAME, cutoff=cutoff).set_index("model").sort_index()
    lb_no_cutoff = predictor.leaderboard(DUMMY_TS_DATAFRAME).set_index("model").sort_index()

    assert (lb_cutoff["score_test"] != lb_no_cutoff["score_test"]).all()


@pytest.mark.parametrize("cutoff", [-6, -10])
def test_metric_with_cutoff_is_same_as_slicing_and_evaluating(temp_model_path, cutoff):
    prediction_length = 5
    predictor = TimeSeriesPredictor(prediction_length=prediction_length, path=temp_model_path, eval_metric="MASE")
    predictor.fit(DUMMY_TS_DATAFRAME, hyperparameters=DUMMY_HYPERPARAMETERS)

    sliced_df = DUMMY_TS_DATAFRAME.slice_by_timestep(None, prediction_length + cutoff)

    metric_cutoff = predictor.evaluate(DUMMY_TS_DATAFRAME, cutoff=cutoff)
    metric_sliced = predictor.evaluate(sliced_df)

    assert metric_cutoff == metric_sliced

    lb_cutoff = predictor.leaderboard(DUMMY_TS_DATAFRAME, cutoff=cutoff).set_index("model").sort_index()
    lb_sliced = predictor.leaderboard(sliced_df).set_index("model").sort_index()

    assert (lb_cutoff["score_test"] == lb_sliced["score_test"]).all()


@pytest.mark.parametrize(
    "fit_metric, metrics_passed_to_eval, expected_keys",
    [
        ("MASE", None, ["MASE"]),
        (None, None, [DEFAULT_METRIC_NAME]),
        (None, "MASE", ["MASE"]),
        (CustomMetric(), [None, "WAPE"], [CustomMetric().name, "WAPE"]),
        (None, ["MAPE", "WAPE"], ["MAPE", "WAPE"]),
        ("MAPE", ["MASE", CustomMetric(), None], ["MASE", CustomMetric().name, "MAPE"]),
        (None, ["MASE", CustomMetric(), None], ["MASE", CustomMetric().name, DEFAULT_METRIC_NAME]),
    ],
)
def test_when_evaluate_receives_multiple_metrics_then_score_dict_contains_all_keys(
    temp_model_path, fit_metric, metrics_passed_to_eval, expected_keys
):
    predictor = TimeSeriesPredictor(path=temp_model_path, eval_metric=fit_metric)
    predictor.fit(DUMMY_TS_DATAFRAME, hyperparameters={"Naive": {}})
    scores = predictor.evaluate(DUMMY_TS_DATAFRAME, metrics=metrics_passed_to_eval)
    assert len(scores) == len(expected_keys) and all(k in scores for k in expected_keys)


@pytest.mark.parametrize("enable_ensemble", [True, False])
@pytest.mark.parametrize(
    "hyperparameters, hyperparameter_tune_kwargs",
    [
        (DUMMY_HYPERPARAMETERS, None),
        (
            {
                "SeasonalNaive": {"seasonal_period": space.Categorical(1, 2), "n_jobs": 1},
                "Average": {"n_jobs": 1},
            },
            "auto",
        ),
    ],
)
def test_given_time_limit_is_not_none_then_first_model_doesnt_receive_full_time_limit(
    temp_model_path, enable_ensemble, hyperparameters, hyperparameter_tune_kwargs
):
    time_limit = 20
    expected_time_limit_for_first_model = time_limit / (len(hyperparameters) + int(enable_ensemble)) + 0.1
    predictor = TimeSeriesPredictor(path=temp_model_path)
    with mock.patch("autogluon.timeseries.models.local.naive.SeasonalNaiveModel.fit") as snaive_fit:
        predictor.fit(
            DUMMY_TS_DATAFRAME,
            time_limit=time_limit,
            hyperparameters=hyperparameters,
            hyperparameter_tune_kwargs=hyperparameter_tune_kwargs,
            enable_ensemble=enable_ensemble,
        )
        assert snaive_fit.call_args[1]["time_limit"] < expected_time_limit_for_first_model


@pytest.mark.parametrize("num_val_windows", [1, 5])
@pytest.mark.parametrize("refit_every_n_windows", [1, 2, 5, 6])
@pytest.mark.parametrize("time_limit", [15, 60])
@pytest.mark.parametrize("enable_ensemble", [True, False])
def test_given_time_limit_is_not_none_then_time_is_distributed_across_windows_for_global_models(
    temp_model_path, num_val_windows, time_limit, refit_every_n_windows, enable_ensemble
):
    data = get_data_frame_with_variable_lengths({"A": 100, "B": 100})
    num_refits = math.ceil(num_val_windows / refit_every_n_windows)
    expected_time_limit_for_first_model = 0.9 * time_limit / num_refits + 0.1

    predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=5)
    with mock.patch("autogluon.timeseries.models.RecursiveTabularModel._fit") as mock_fit:
        mock_fit.side_effect = RuntimeError("Numerical error")
        try:
            predictor.fit(
                data,
                time_limit=time_limit,
                hyperparameters={"RecursiveTabular": {"model_name": "DUMMY"}},
                num_val_windows=num_val_windows,
                refit_every_n_windows=refit_every_n_windows,
                enable_ensemble=enable_ensemble,
            )
        except RuntimeError:
            pass
        assert mock_fit.call_args[1]["time_limit"] < expected_time_limit_for_first_model


def test_when_log_to_file_set_then_predictor_logs_to_file(temp_model_path):
    predictor = TimeSeriesPredictor(path=temp_model_path, log_to_file=True)
    predictor.fit(DUMMY_TS_DATAFRAME, hyperparameters={"Naive": {}})
    log_path = Path(temp_model_path) / "logs/predictor_log.txt"
    assert Path.exists(log_path)

    # check if the log contains text
    with open(log_path, "r") as f:
        log_text = f.read()
    assert "Naive" in log_text


def test_when_log_file_set_then_predictor_logs_to_custom_file(temp_model_path):
    predictor = TimeSeriesPredictor(path=temp_model_path, log_to_file=True, log_file_path="custom_log.txt")
    log_path = Path(".") / "custom_log.txt"
    try:
        predictor.fit(DUMMY_TS_DATAFRAME, hyperparameters={"Naive": {}})
        assert Path.exists(log_path)

        # check if the log contains text
        with open(log_path, "r") as f:
            log_text = f.read()
        assert "Naive" in log_text
    finally:
        try:
            log_path.unlink(missing_ok=True)
        except PermissionError:
            # Windows won't allow to clean up the directory if logs are saved to it;
            # Permission Error: The process can't access the file since it is being used by another process
            # skip deletion
            pass


def test_when_log_file_set_with_pathlib_then_predictor_logs_to_custom_file(temp_model_path):
    predictor = TimeSeriesPredictor(path=temp_model_path, log_to_file=True, log_file_path=Path(".") / "custom_log.txt")
    log_path = Path(".") / "custom_log.txt"
    try:
        predictor.fit(DUMMY_TS_DATAFRAME, hyperparameters={"Naive": {}})
        assert Path.exists(log_path)

        # check if the log contains text
        with open(log_path, "r") as f:
            log_text = f.read()
        assert "Naive" in log_text
    finally:
        try:
            log_path.unlink(missing_ok=True)
        except PermissionError:
            # Windows won't allow to clean up the directory if logs are saved to it;
            # Permission Error: The process can't access the file since it is being used by another process
            # skip deletion
            pass


def test_when_log_to_file_set_to_false_then_predictor_does_not_log_to_file(temp_model_path):
    predictor = TimeSeriesPredictor(path=temp_model_path, log_to_file=False)
    predictor.fit(DUMMY_TS_DATAFRAME, hyperparameters={"Naive": {}})
    log_path = Path(temp_model_path) / "logs/predictor_log.txt"
    assert not Path.exists(log_path)


@pytest.mark.parametrize("verbosity", [-1, 0, 1, 2, 3, 4, 5])
def test_when_predictor_init_with_verbosity_then_verbosity_propagates_to_all_loggers(temp_model_path, verbosity):
    logger_suffixes = ["learner", "trainer", "abstract_local_model"]

    predictor = TimeSeriesPredictor(path=temp_model_path, log_to_file=False, verbosity=verbosity)
    predictor.fit(DUMMY_TS_DATAFRAME, hyperparameters={"Naive": {}})

    for suffix in logger_suffixes:
        level = logging.getLogger(f"autogluon.timeseries.{suffix}").getEffectiveLevel()
        assert level == verbosity2loglevel(verbosity)


@pytest.mark.parametrize("verbosity", [-1, 0, 1, 2, 3, 4, 5])
def test_when_predictor_fit_with_verbosity_then_verbosity_overridden_and_propagates_to_all_loggers(
    temp_model_path, verbosity
):
    logger_suffixes = ["learner", "trainer", "abstract_local_model"]

    predictor = TimeSeriesPredictor(path=temp_model_path, log_to_file=False, verbosity=-1)
    predictor.fit(DUMMY_TS_DATAFRAME, hyperparameters={"Naive": {}}, verbosity=verbosity)

    for suffix in logger_suffixes:
        level = logging.getLogger(f"autogluon.timeseries.{suffix}").getEffectiveLevel()
        assert level == verbosity2loglevel(verbosity)


@pytest.mark.parametrize("random_seed", [123, 42])
def test_when_predictor_predict_called_with_random_seed_then_torch_seed_set_for_all_predictions(
    temp_model_path, random_seed
):
    predictor = TimeSeriesPredictor(path=temp_model_path)

    predictor.fit(
        DUMMY_TS_DATAFRAME,
        hyperparameters={
            "SeasonalNaive": {},
            "DeepAR": {"max_epochs": 1},
        },
        random_seed=random_seed,
        enable_ensemble=False,
    )

    import torch

    def predict_model_side_effect(*args, **kwargs):
        assert torch.get_rng_state().numpy()[0] == random_seed
        return DUMMY_TS_DATAFRAME

    with mock.patch("autogluon.timeseries.trainer.TimeSeriesTrainer._predict_model") as mock_predict_model:
        mock_predict_model.side_effect = predict_model_side_effect
        try:
            predictor.predict(DUMMY_TS_DATAFRAME, random_seed=random_seed)
        except RuntimeError:
            pass
        assert mock_predict_model.call_count == 1


@pytest.mark.parametrize("predictions", [PREDICTIONS_FOR_DUMMY_TS_DATAFRAME, None])
@pytest.mark.parametrize("quantile_levels", [[0.1, 0.7, 0.9], None])
@pytest.mark.parametrize("max_history_length", [10, None])
@pytest.mark.parametrize("point_forecast_column", ["mean", "0.7", None])
@pytest.mark.parametrize(
    "max_num_item_ids, item_ids, expected_num_subplots",
    [
        (1, None, 1),
        (8, DUMMY_TS_DATAFRAME.item_ids[:2], 2),
        (3, DUMMY_TS_DATAFRAME.item_ids, 3),
    ],
)
def test_when_plot_called_then_figure_contains_correct_number_of_subplots(
    predictions,
    quantile_levels,
    item_ids,
    max_num_item_ids,
    max_history_length,
    point_forecast_column,
    expected_num_subplots,
):
    fig = TimeSeriesPredictor().plot(
        DUMMY_TS_DATAFRAME,
        predictions=predictions,
        quantile_levels=quantile_levels,
        item_ids=item_ids,
        max_num_item_ids=max_num_item_ids,
        max_history_length=max_history_length,
        point_forecast_column=point_forecast_column,
    )
    num_subplots = len([ax for ax in fig.axes if ax.get_title() != ""])
    assert num_subplots == expected_num_subplots
    plt.close(fig)


@pytest.mark.parametrize(
    "selected_columns",
    [["mean"], ["mean", "0.1"], ["mean", "0.5"], ["mean", "0.5", "0.8"], ["mean", "0.1", "0.2", "0.4"]],
)
def test_when_not_all_quantile_forecasts_available_then_predictor_can_plot(selected_columns):
    max_num_item_ids = 3
    fig = TimeSeriesPredictor().plot(
        DUMMY_TS_DATAFRAME,
        predictions=PREDICTIONS_FOR_DUMMY_TS_DATAFRAME[selected_columns],
        max_num_item_ids=max_num_item_ids,
    )
    num_subplots = len([ax for ax in fig.axes if ax.get_title() != ""])
    assert num_subplots == max_num_item_ids
    plt.close(fig)


@pytest.mark.parametrize(
    "predictions",
    [
        pd.DataFrame(PREDICTIONS_FOR_DUMMY_TS_DATAFRAME),
        PREDICTIONS_FOR_DUMMY_TS_DATAFRAME.drop(columns="mean"),
        PREDICTIONS_FOR_DUMMY_TS_DATAFRAME.loc[PREDICTIONS_FOR_DUMMY_TS_DATAFRAME.item_ids[0]],
    ],
)
def test_when_predictions_for_plot_have_incorrect_format_then_exception_is_raised(predictions):
    with pytest.raises(ValueError, match="predictions must be a TimeSeriesDataFrame"):
        TimeSeriesPredictor().plot(DUMMY_TS_DATAFRAME, predictions=predictions)


def test_given_skip_model_selection_when_multiple_models_provided_then_exception_is_raised(temp_model_path):
    with pytest.raises(ValueError, match="a single model must be provided"):
        TimeSeriesPredictor(path=temp_model_path).fit(
            DUMMY_TS_DATAFRAME, skip_model_selection=True, hyperparameters={"Naive": {}, "SeasonalNaive": {}}
        )


def test_given_skip_model_selection_when_search_space_provided_then_exception_is_raised(temp_model_path):
    with pytest.raises(ValueError, match="should contain no search spaces"):
        TimeSeriesPredictor(path=temp_model_path).fit(
            DUMMY_TS_DATAFRAME,
            skip_model_selection=True,
            hyperparameters={"SeasonalNaive": {"seasonal_period": space.Categorical(1, 2)}},
            hyperparameter_tune_kwargs="auto",
        )


@pytest.mark.parametrize("hyperparameters", [{"RecursiveTabular": {}}, {"Chronos": {"model_path": "tiny"}}])
@pytest.mark.parametrize("tuning_data", [None, DUMMY_TS_DATAFRAME])
def test_given_skip_model_selection_then_predictor_can_fit_predict(temp_model_path, hyperparameters, tuning_data):
    predictor = TimeSeriesPredictor(prediction_length=10, path=temp_model_path).fit(
        DUMMY_TS_DATAFRAME, tuning_data=tuning_data, skip_model_selection=True, hyperparameters=hyperparameters
    )
    predictions = predictor.predict(DUMMY_TS_DATAFRAME)
    assert all(predictions.item_ids == DUMMY_TS_DATAFRAME.item_ids)


@pytest.mark.parametrize("hyperparameters", [{"RecursiveTabular": {}}, {"Chronos": {"model_path": "tiny"}}])
def test_given_skip_model_selection_then_all_predictor_methods_work(temp_model_path, hyperparameters):
    predictor = TimeSeriesPredictor(prediction_length=10, path=temp_model_path).fit(
        DUMMY_TS_DATAFRAME, skip_model_selection=True, hyperparameters=hyperparameters
    )

    assert predictor.model_best is not None
    assert isinstance(predictor.leaderboard(DUMMY_TS_DATAFRAME), pd.DataFrame)

    info = predictor.info()
    for key in EXPECTED_INFO_KEYS:
        assert key in info
    assert len(info["model_info"]) == 1

    fit_summary = predictor.fit_summary()
    for key in EXPECTED_FIT_SUMMARY_KEYS:
        assert key in fit_summary
        # All keys except model_best return a dict with results per model
        if key != "model_best":
            assert len(fit_summary[key]) == 1


@pytest.mark.parametrize("hyperparameters", [{"Naive": {}}, {"SeasonalNaive": {}}, {"Naive": {}, "SeasonalNaive": {}}])
def test_when_persist_called_then_at_least_one_model_persisted(temp_model_path, hyperparameters):
    predictor = TimeSeriesPredictor(path=temp_model_path).fit(
        DUMMY_TS_DATAFRAME,
        hyperparameters=hyperparameters,
        enable_ensemble=False,
    )
    predictor.persist()

    assert len(predictor._learner.trainer.models) > 0


@pytest.mark.parametrize("hyperparameters", [{"Naive": {}}, {"SeasonalNaive": {}}, {"Naive": {}, "SeasonalNaive": {}}])
def test_when_predictor_saved_loaded_and_persist_called_then_at_least_one_model_persisted(
    temp_model_path, hyperparameters
):
    predictor = TimeSeriesPredictor(path=temp_model_path).fit(
        DUMMY_TS_DATAFRAME,
        hyperparameters=hyperparameters,
        enable_ensemble=False,
    )
    path = predictor.path
    predictor.save()
    predictor = TimeSeriesPredictor.load(path)
    predictor.persist()

    assert len(predictor._learner.trainer.models) > 0


@pytest.mark.parametrize("hyperparameters", [{"Naive": {}}, {"SeasonalNaive": {}}, {"Naive": {}, "SeasonalNaive": {}}])
def test_when_persist_not_called_then_no_models_persisted(temp_model_path, hyperparameters):
    predictor = TimeSeriesPredictor(path=temp_model_path).fit(
        DUMMY_TS_DATAFRAME,
        hyperparameters=hyperparameters,
        enable_ensemble=False,
    )

    assert len(predictor._learner.trainer.models) == 0


@pytest.mark.parametrize("hyperparameters", [{"Naive": {}}, {"SeasonalNaive": {}}, {"Naive": {}, "SeasonalNaive": {}}])
def test_when_predictor_saved_loaded_and_persist_not_called_then_no_models_persisted(temp_model_path, hyperparameters):
    predictor = TimeSeriesPredictor(path=temp_model_path).fit(
        DUMMY_TS_DATAFRAME,
        hyperparameters=hyperparameters,
        enable_ensemble=False,
    )
    path = predictor.path
    predictor.save()
    predictor = TimeSeriesPredictor.load(path)

    assert len(predictor._learner.load_trainer().models) == 0


@pytest.mark.parametrize("hyperparameters", [{"Naive": {}}, {"SeasonalNaive": {}}, {"Naive": {}, "SeasonalNaive": {}}])
def test_when_predictor_persisted_saved_loaded_and_persist_not_called_then_no_models_persisted(
    temp_model_path, hyperparameters
):
    predictor = TimeSeriesPredictor(path=temp_model_path).fit(
        DUMMY_TS_DATAFRAME,
        hyperparameters=hyperparameters,
        enable_ensemble=False,
    )
    path = predictor.path
    predictor.persist()

    assert len(predictor._learner.load_trainer().models) > 0

    predictor.save()
    predictor = TimeSeriesPredictor.load(path)

    assert len(predictor._learner.load_trainer().models) == 0


@pytest.mark.parametrize("hyperparameters", [{"Naive": {}}, {"SeasonalNaive": {}}, {"Naive": {}, "SeasonalNaive": {}}])
def test_when_persist_called_then_persisted_models_names_are_returned(temp_model_path, hyperparameters):
    predictor = TimeSeriesPredictor(path=temp_model_path).fit(
        DUMMY_TS_DATAFRAME,
        hyperparameters=hyperparameters,
        enable_ensemble=False,
    )
    persisted_models = predictor.persist()

    assert set(persisted_models).issubset(set(hyperparameters.keys()))


@pytest.mark.parametrize("hyperparameters", [{"Naive": {}}, {"SeasonalNaive": {}}, {"Naive": {}, "SeasonalNaive": {}}])
def test_when_persist_and_unpersisted_called_then_persisted_and_unpersisted_models_names_are_returned(
    temp_model_path, hyperparameters
):
    predictor = TimeSeriesPredictor(path=temp_model_path).fit(
        DUMMY_TS_DATAFRAME,
        hyperparameters=hyperparameters,
        enable_ensemble=False,
    )
    persisted_models = predictor.persist()

    assert set(persisted_models).issubset(set(hyperparameters.keys()))

    unpersisted_models = predictor.unpersist()

    assert set(unpersisted_models) == set(persisted_models)
    assert len(predictor._learner.load_trainer().models) == 0


def _add_ensemble_to_predictor(predictor, hyperparameters, make_best_model=True):
    trainer = predictor._learner.load_trainer()

    # Manually add ensemble to ensure that both models have non-zero weight
    ensemble = GreedyEnsemble(name="WeightedEnsemble", path=trainer.path)
    ensemble.model_to_weight = {k: 1 / len(hyperparameters) for k in hyperparameters.keys()}
    if make_best_model:
        ensemble.val_score = 0  # make the ensemble the best model

    trainer._add_model(model=ensemble, base_models=hyperparameters.keys())
    trainer.save_model(model=ensemble)
    predictor._learner.save()

    return predictor


@pytest.mark.parametrize("hyperparameters", [{"Naive": {}}, {"SeasonalNaive": {}}])
def test_given_single_model_with_ensemble_when_predictor_persisted_then_only_one_model_persisted(
    temp_model_path, hyperparameters
):
    predictor = TimeSeriesPredictor(path=temp_model_path).fit(
        DUMMY_TS_DATAFRAME,
        hyperparameters=hyperparameters,
        enable_ensemble=False,
    )
    predictor = _add_ensemble_to_predictor(predictor, hyperparameters, make_best_model=False)

    predictor.persist()
    assert len(predictor._learner.load_trainer().models) == 1

    predictor.unpersist()
    assert len(predictor._learner.load_trainer().models) == 0


@pytest.mark.parametrize(
    "hyperparameters",
    [
        {"Naive": {}, "SeasonalNaive": {}},
        {"Naive": {}, "DeepAR": {"max_epochs": 1}},
    ],
)
def test_given_multiple_models_with_ensemble_when_predictor_all_persisted_then_all_models_persisted(
    temp_model_path, hyperparameters
):
    predictor = TimeSeriesPredictor(path=temp_model_path).fit(
        DUMMY_TS_DATAFRAME,
        hyperparameters=hyperparameters,
        enable_ensemble=False,
    )
    predictor = _add_ensemble_to_predictor(predictor, hyperparameters)

    print(predictor._learner.load_trainer().get_model_names())
    persisted_models = predictor.persist("all")
    assert len(predictor._learner.load_trainer().models) == len(hyperparameters) + 1
    assert any(m == "WeightedEnsemble" for m in persisted_models)

    predictor.unpersist()
    assert len(predictor._learner.load_trainer().models) == 0


def test_given_multiple_models_with_ensemble_when_predictor_persisted_then_ensemble_and_dependencies_persisted(
    temp_model_path,
):
    hyperparameters = {"Naive": {}, "SeasonalNaive": {}}
    predictor = TimeSeriesPredictor(path=temp_model_path).fit(
        DUMMY_TS_DATAFRAME,
        hyperparameters=hyperparameters,
        enable_ensemble=False,
    )
    predictor = _add_ensemble_to_predictor(predictor, hyperparameters)

    persisted_models = predictor.persist()
    assert len(predictor._learner.load_trainer().models) == len(hyperparameters) + 1
    assert any(m == "WeightedEnsemble" for m in persisted_models)

    predictor.unpersist()
    assert len(predictor._learner.load_trainer().models) == 0


@pytest.mark.parametrize("with_ancestors", [True, False])
def test_given_multiple_models_with_ensemble_when_ensemble_persisted_then_persist_obeys_with_ancestors(
    temp_model_path, with_ancestors
):
    hyperparameters = {"Naive": {}, "SeasonalNaive": {}}
    predictor = TimeSeriesPredictor(path=temp_model_path).fit(
        DUMMY_TS_DATAFRAME,
        hyperparameters=hyperparameters,
        enable_ensemble=False,
    )
    predictor = _add_ensemble_to_predictor(predictor, hyperparameters)

    persisted_models = predictor.persist(with_ancestors=with_ancestors)
    assert len(predictor._learner.load_trainer().models) == 1 + (2 if with_ancestors else 0)
    assert any(m == "WeightedEnsemble" for m in persisted_models)

    predictor.unpersist()
    assert len(predictor._learner.load_trainer().models) == 0


def test_given_multiple_models_with_ensemble_when_predictor_persisted_saved_loaded_then_ensemble_and_dependencies_persisted(
    temp_model_path,
):
    hyperparameters = {"Naive": {}, "SeasonalNaive": {}}
    predictor = TimeSeriesPredictor(path=temp_model_path).fit(
        DUMMY_TS_DATAFRAME,
        hyperparameters=hyperparameters,
        enable_ensemble=False,
    )
    predictor = _add_ensemble_to_predictor(predictor, hyperparameters)
    predictor.save()

    path = predictor.path
    predictor = TimeSeriesPredictor.load(path)

    persisted_models = predictor.persist()
    assert len(predictor._learner.load_trainer().models) == len(hyperparameters) + 1
    assert any(m == "WeightedEnsemble" for m in persisted_models)

    predictor.unpersist()
    assert len(predictor._learner.load_trainer().models) == 0


def test_given_multiple_models_with_ensemble_when_single_model_persisted_then_single_model_persisted(temp_model_path):
    hyperparameters = {"Naive": {}, "SeasonalNaive": {}}
    predictor = TimeSeriesPredictor(path=temp_model_path).fit(
        DUMMY_TS_DATAFRAME,
        hyperparameters=hyperparameters,
        enable_ensemble=False,
    )
    predictor = _add_ensemble_to_predictor(predictor, hyperparameters)

    persisted_models = predictor.persist(["Naive"])
    assert len(predictor._learner.load_trainer().models) == 1
    assert persisted_models[0] == "Naive"

    predictor.unpersist()
    assert len(predictor._learner.load_trainer().models) == 0


@pytest.fixture(
    scope="session",
    params=[
        {"A": 10, "B": 15},
        {"A": 10, "C": 20, "B": 5},
        {"A": 10, "C": 10, "B": 10},
    ],
)
def importance_dataset_and_predictors(request, tmp_path_factory):
    item_id_to_length = request.param

    df = get_data_frame_with_variable_lengths(
        item_id_to_length,
        static_features=get_static_features(item_id_to_length.keys(), ["feat1", "feat2", "feat3"]),
        covariates_names=["cov1", "cov2", "cov3"],
    )

    prediction_length = 2
    df_train = df.slice_by_timestep(None, -prediction_length)

    hyperparameter_map = {
        "no_features": {"Naive": {}},
        "known_and_categorical_only": {"DeepAR": {"max_epochs": 1}},
        "all_features": {"TemporalFusionTransformer": {"max_epochs": 1}},
    }

    predictors = {}

    for name, hyperparameters in hyperparameter_map.items():
        predictor = TimeSeriesPredictor(
            path=tmp_path_factory.mktemp(str(uuid4())[:6]),
            prediction_length=prediction_length,
            eval_metric="MAPE",
            known_covariates_names=["cov1", "cov2"],  # cov3 is past covariate
        )
        predictor.fit(
            df_train,
            hyperparameters=hyperparameters,
            enable_ensemble=False,
        )
        predictors[name] = predictor

    return df_train, predictors


@pytest.mark.parametrize("num_iterations", [1, 2, 5])
@pytest.mark.parametrize("relative_scores", [True, False])
@pytest.mark.parametrize("method", ["naive", "permutation"])
@pytest.mark.parametrize(
    "features, scores_returned, expected_absolute_importances",
    [
        (["cov1"], [-0.22, -0.26], [0.04]),
        (["cov2"], [-0.22, -0.26], [0.04]),
        (["cov1", "cov2"], [-0.22, -0.26, -0.30], [0.04, 0.08]),
        (["cov1", "feat1"], [-0.22, -0.26, -0.30], [0.04, 0.08]),
        (
            None,  # all features
            [-0.22, -0.26, -0.30, -0.20, -0.27, -0.29, -0.19],
            [0.04, 0.08, -0.02, 0.05, 0.07, -0.03],
        ),
    ],
)
def test_when_feature_importance_called_with_improvements_then_improvements_are_correct(
    num_iterations,
    relative_scores,
    method,
    features,
    scores_returned,
    expected_absolute_importances,
    importance_dataset_and_predictors,
):
    df_train, predictors = importance_dataset_and_predictors
    predictor = predictors["all_features"]

    with mock.patch("autogluon.timeseries.trainer.TimeSeriesTrainer.evaluate") as mock_evaluate:
        mock_evaluate.side_effect = [{"MAPE": v} for v in scores_returned] * num_iterations  # baseline, feature

        feature_importance = predictor.feature_importance(
            df_train,
            num_iterations=num_iterations,
            method=method,
            features=features,
            relative_scores=relative_scores,
        )
        expected_score = np.array(expected_absolute_importances)
        if relative_scores:
            expected_score /= 0.22

        assert mock_evaluate.call_count == len(scores_returned) * (num_iterations if method == "permutation" else 1)
        # Features with highest importance are listed first
        assert np.allclose(feature_importance["importance"], sorted(expected_score, reverse=True), atol=1e-3)


@pytest.mark.parametrize("num_iterations", [1, 2, 5])
@pytest.mark.parametrize("relative_scores", [True, False])
@pytest.mark.parametrize("method", ["naive", "permutation"])
@pytest.mark.parametrize(
    "features, scores_returned",
    [
        (["cov1"], [-0.22, -0.26]),
        (["cov2"], [-0.22, -0.26]),
        (["cov1", "cov2"], [-0.22, -0.26, -0.30]),
        (["cov1", "feat1"], [-0.22, -0.26, -0.30]),
        (
            None,  # all features
            [-0.22, -0.26, -0.30, -0.20, -0.27, -0.29, -0.19],
        ),
    ],
)
def test_given_predictor_takes_no_features_when_feature_importance_called_with_improvements_then_improvements_are_zero(
    num_iterations,
    relative_scores,
    method,
    features,
    scores_returned,
    importance_dataset_and_predictors,
):
    df_train, predictors = importance_dataset_and_predictors
    predictor = predictors["no_features"]

    with mock.patch("autogluon.timeseries.trainer.TimeSeriesTrainer.evaluate") as mock_evaluate:
        mock_evaluate.side_effect = [
            {"MAPE": v} for v in scores_returned
        ] * num_iterations  # baseline, feature taken out

        feature_importance = predictor.feature_importance(
            df_train,
            num_iterations=num_iterations,
            method=method,
            features=features,
            relative_scores=relative_scores,
        )

        assert np.allclose(feature_importance["importance"], 0, atol=1e-8)


@pytest.mark.parametrize("num_iterations", [1, 2, 5])
@pytest.mark.parametrize("relative_scores", [True, False])
@pytest.mark.parametrize("method", ["naive", "permutation"])
@pytest.mark.parametrize(
    "features, scores_returned",
    [
        (["cov1"], [-0.22, -0.26]),
        (["cov2"], [-0.22, -0.26]),
        (["cov1", "cov2"], [-0.22, -0.26, -0.30]),
        (["cov1", "feat1"], [-0.22, -0.26, -0.30]),
        (
            None,  # all features
            [-0.22, -0.26, -0.30, -0.20, -0.27, -0.29, -0.19],
        ),
    ],
)
def test_given_predictor_takes_known_only_when_feature_importance_called_with_improvements_then_past_and_static_improvements_are_zero(
    num_iterations,
    relative_scores,
    method,
    features,
    scores_returned,
    importance_dataset_and_predictors,
):
    df_train, predictors = importance_dataset_and_predictors
    predictor = predictors["no_features"]

    with mock.patch("autogluon.timeseries.trainer.TimeSeriesTrainer.evaluate") as mock_evaluate:
        mock_evaluate.side_effect = [
            {"MAPE": v} for v in scores_returned
        ] * num_iterations  # baseline, feature taken out

        feature_importance = predictor.feature_importance(
            df_train,
            num_iterations=num_iterations,
            method=method,
            features=features,
            relative_scores=relative_scores,
        )

        for i, importance in feature_importance["importance"].items():
            if i in ["feat1", "feat2", "feat3", "cov3"]:
                assert np.allclose(importance, 0, atol=1e-8)
            else:
                assert np.isfinite(importance)


def test_when_predictor_saved_to_same_directory_then_leaderboard_works(temp_model_path):
    data = DUMMY_TS_DATAFRAME
    old_predictor = TimeSeriesPredictor(path=temp_model_path).fit(data, hyperparameters={"Naive": {}})
    old_predictor.leaderboard(data)

    new_predictor = TimeSeriesPredictor(path=temp_model_path).fit(data, hyperparameters={"Average": {}})
    assert len(new_predictor.leaderboard(data)) == 1


def test_when_predictor_saved_to_same_directory_and_loaded_then_number_of_models_matches(temp_model_path):
    data = DUMMY_TS_DATAFRAME
    old_predictor = TimeSeriesPredictor(path=temp_model_path).fit(data, hyperparameters={"Naive": {}, "Average": {}})
    old_predictor.leaderboard(data)

    hyperparameters = {"SeasonalNaive": {}, "SeasonalAverage": {}}
    new_predictor = TimeSeriesPredictor(path=temp_model_path).fit(data, hyperparameters=hyperparameters)
    loaded_predictor = TimeSeriesPredictor.load(temp_model_path)
    assert (
        set(new_predictor.model_names())
        == set(loaded_predictor.model_names())
        == set(hyperparameters).union({"WeightedEnsemble"})
    )


def test_when_invalid_path_provided_to_load_then_correct_exception_is_raised():
    with pytest.raises(FileNotFoundError, match="No such file"):
        TimeSeriesPredictor.load("some_invalid_path")


@pytest.mark.parametrize("tuning_data", [DUMMY_TS_DATAFRAME, None])
def test_when_extra_info_is_true_then_leaderboard_returns_concrete_hyperparameters(temp_model_path, tuning_data):
    predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=3)
    predictor.fit(
        DUMMY_TS_DATAFRAME,
        tuning_data=tuning_data,
        hyperparameters={"SeasonalNaive": {"seasonal_period": space.Int(1, 24)}},
        hyperparameter_tune_kwargs="auto",
    )
    leaderboard = predictor.leaderboard(extra_info=True)
    for hps in leaderboard["hyperparameters"]:
        for val in hps.values():
            assert not isinstance(val, space.Space)


@pytest.mark.parametrize("extra_metrics", [["WQL", "MASE"], ["wql", "MASE"], [CustomMetric(), "MAPE"]])
def test_when_extra_metrics_provided_then_leaderboard_contains_metric_values(temp_model_path, extra_metrics):
    data = DUMMY_TS_DATAFRAME
    predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=3)
    predictor.fit(data, hyperparameters={"SeasonalNaive": {}, "Naive": {}})
    leaderboard = predictor.leaderboard(data, extra_metrics=extra_metrics)
    for metric in extra_metrics:
        assert leaderboard[str(metric)].notna().all()


def test_when_extra_metrics_provided_and_data_missing_then_exception_is_raised(temp_model_path):
    predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=3)
    predictor.fit(DUMMY_TS_DATAFRAME, hyperparameters={"Naive": {}})
    with pytest.raises(ValueError, match="is only valid when"):
        predictor.leaderboard(extra_metrics=["WQL"])


def test_when_extra_metrics_and_extra_info_provided_then_leaderboard_contains_correct_columns(temp_model_path):
    data = DUMMY_TS_DATAFRAME
    predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=3)
    predictor.fit(data, hyperparameters={"SeasonalNaive": {}, "Naive": {}})
    extra_metrics = ["MASE", "smape"]
    leaderboard = predictor.leaderboard(data, extra_info=True, extra_metrics=extra_metrics)
    for col in ["hyperparameters"] + extra_metrics:
        assert col in leaderboard.columns


@pytest.mark.parametrize("target_scaler", ["mean_abs", None])
def test_when_leaky_feature_provided_then_model_with_regressor_achieves_good_accuracy(temp_model_path, target_scaler):
    data = DATAFRAME_WITH_COVARIATES.copy()
    data["target"] += pd.Series([10, 20, 30, 40], index=data.item_ids)
    data.static_features = None
    data["leaky_feature"] = data["target"] * 0.5
    prediction_length = 1
    train_data, test_data = data.train_test_split(prediction_length)
    predictor = TimeSeriesPredictor(
        path=temp_model_path, prediction_length=prediction_length, known_covariates_names=["leaky_feature"]
    )
    predictor.fit(
        train_data,
        hyperparameters={"Zero": [{"covariate_regressor": "LR", "target_scaler": target_scaler}]},
    )
    score = predictor.evaluate(test_data, metrics=["RMSE"])["RMSE"]
    assert score > -1.0


@pytest.mark.parametrize("method", ["evaluate", "predict", "feature_importance"])
def test_when_invalid_model_provided_then_informative_error_is_raised(method, temp_model_path):
    data = DUMMY_TS_DATAFRAME.copy()
    predictor = TimeSeriesPredictor(path=temp_model_path).fit(data, hyperparameters={"Naive": {}})
    with pytest.raises(KeyError, match="Available models"):
        getattr(predictor, method)(data=data, model="InvalidModel")


def test_when_freq_is_none_and_predictor_is_not_fit_then_make_future_data_frame_raises_an_error(temp_model_path):
    predictor = TimeSeriesPredictor(path=temp_model_path)
    with pytest.raises(ValueError, match=""):
        predictor.make_future_data_frame(DUMMY_TS_DATAFRAME)


def test_when_predictor_predicts_then_forecast_index_matches_the_make_future_data_frame_output(temp_model_path):
    predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=4)
    # make_future_data_frame sorts the item_ids, so we make sure that the index is sorted
    data = DUMMY_TS_DATAFRAME.sort_index()
    predictor.fit(data, hyperparameters={"Naive": {}})
    predictions = predictor.predict(data)
    predictions_index_df = predictions.index.to_frame(index=False)
    assert predictions_index_df.equals(predictor.make_future_data_frame(data))


def test_when_freq_is_set_and_predictor_is_not_fit_then_make_future_data_frame_returns_correct_index(temp_model_path):
    data = DUMMY_TS_DATAFRAME.copy()
    predictor = TimeSeriesPredictor(path=temp_model_path, freq="3D", prediction_length=3)
    future_df = predictor.make_future_data_frame(data)
    assert isinstance(future_df, pd.DataFrame)
    assert len(future_df) == data.num_items * predictor.prediction_length


def test_when_make_future_data_frame_output_is_used_to_set_the_known_covariates_then_prediction_works(temp_model_path):
    data = DUMMY_TS_DATAFRAME.copy()
    data["foo"] = range(len(data))
    predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=3, known_covariates_names=["foo"])
    predictor.fit(data, hyperparameters={"Naive": {}})
    known_covariates = predictor.make_future_data_frame(data)
    known_covariates["foo"] = range(len(known_covariates))
    predictions = predictor.predict(data, known_covariates)
    assert isinstance(predictions, TimeSeriesDataFrame)


@pytest.mark.parametrize("horizon_weight", [[0, 4, 4], None])
def test_when_horizon_weight_is_provided_to_predictor_then_eval_metric_uses_it_during_training(
    temp_model_path, horizon_weight
):
    predictor = TimeSeriesPredictor(
        prediction_length=3, horizon_weight=horizon_weight, path=temp_model_path, eval_metric="MASE"
    )
    expected_horizon_weight = copy.deepcopy(predictor.eval_metric.horizon_weight)

    class MockMASE(MASE):
        def compute_metric(self, *args, **kwargs):
            assert self.horizon_weight == expected_horizon_weight, f"Unexpected horizon_weight: {self.horizon_weight}"
            return super().compute_metric(*args, **kwargs)

    with mock.patch("autogluon.timeseries.metrics.MASE", MockMASE):
        predictor.fit(DUMMY_TS_DATAFRAME, hyperparameters=DUMMY_HYPERPARAMETERS)
        predictor.evaluate(DUMMY_TS_DATAFRAME)
        predictor.leaderboard(DUMMY_TS_DATAFRAME)


@pytest.mark.parametrize("input_seasonal_period, expected_seasonal_period", [(None, 24), (4, 4)])
def test_when_seasonal_period_is_provided_to_predictor_then_eval_metric_uses_it_during_training(
    temp_model_path, input_seasonal_period, expected_seasonal_period
):
    predictor = TimeSeriesPredictor(
        prediction_length=3,
        eval_metric_seasonal_period=input_seasonal_period,
        path=temp_model_path,
        eval_metric="RMSE",
    )

    with mock.patch("autogluon.timeseries.metrics.TimeSeriesScorer.save_past_metrics") as mock_save_past_metrics:
        predictor.fit(DUMMY_TS_DATAFRAME, hyperparameters=DUMMY_HYPERPARAMETERS)
        predictor.evaluate(DUMMY_TS_DATAFRAME)
        predictor.leaderboard(DUMMY_TS_DATAFRAME)
        assert mock_save_past_metrics.call_args[1]["seasonal_period"] == expected_seasonal_period


@pytest.mark.parametrize(
    "data, num_val_windows, expected_len",
    [
        (None, None, 3),
        (DUMMY_TS_DATAFRAME, 2, 2),
        (DUMMY_TS_DATAFRAME, None, 1),
    ],
)
def test_when_backtest_predictions_and_targets_called_then_metrics_can_be_computed(
    temp_model_path, data, num_val_windows, expected_len
):
    predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=4)
    num_val_windows_during_fit = 3
    predictor.fit(
        DUMMY_TS_DATAFRAME, hyperparameters=DUMMY_HYPERPARAMETERS, num_val_windows=num_val_windows_during_fit
    )

    predictions = predictor.backtest_predictions(data, num_val_windows=num_val_windows)
    targets = predictor.backtest_targets(data, num_val_windows=num_val_windows)

    assert isinstance(predictions, list) and isinstance(targets, list)
    assert len(predictions) == len(targets) == expected_len
    for pred, tgt in zip(predictions, targets):
        assert isinstance(pred, TimeSeriesDataFrame) and isinstance(tgt, TimeSeriesDataFrame)
        metric_value = predictor.eval_metric(tgt, pred)
        assert isinstance(metric_value, float) and np.isfinite(metric_value)


@pytest.mark.parametrize("enable_ensemble", [True, False])
def test_when_backtest_predictions_called_with_multiple_models_then_dict_is_returned(temp_model_path, enable_ensemble):
    predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=2)
    predictor.fit(DUMMY_TS_DATAFRAME, hyperparameters=DUMMY_HYPERPARAMETERS, enable_ensemble=enable_ensemble)
    model_names = predictor.model_names()
    assert len(model_names) == (len(DUMMY_HYPERPARAMETERS) + int(enable_ensemble))
    predictions = predictor.backtest_predictions(model=model_names)
    assert isinstance(predictions, dict)
    for model_preds in predictions.values():
        assert isinstance(model_preds, list) and all(isinstance(p, TimeSeriesDataFrame) for p in model_preds)


@pytest.mark.parametrize(
    "method",
    [
        "predict",
        "evaluate",
        "leaderboard",
        "backtest_predictions",
        "backtest_targets",
        "feature_importance",
        "model_names",
        "persist",
        "fit_summary",
        "refit_full",
    ],
)
def test_when_method_called_before_fit_then_exception_is_raised(temp_model_path, method):
    predictor = TimeSeriesPredictor(path=temp_model_path)
    with pytest.raises(AssertionError, match="Predictor is not fit"):
        args = [DUMMY_TS_DATAFRAME] if method in ["predict", "evaluate"] else []
        getattr(predictor, method)(*args)


class TestExportModel:
    def test_when_export_model_called_before_fit_then_exception_is_raised(self, temp_model_path):
        predictor = TimeSeriesPredictor(path=temp_model_path)
        with pytest.raises(AssertionError, match="Predictor is not fit"):
            predictor.export_model(Path(temp_model_path) / "export", model="Naive")

    def test_when_model_does_not_support_export_then_exception_lists_supported_models(self, temp_model_path):
        predictor = TimeSeriesPredictor(path=temp_model_path)
        predictor.fit(DUMMY_TS_DATAFRAME, hyperparameters={"Naive": {}})

        with pytest.raises(
            NotImplementedError, match="Naive does not support export_model.*Trained models that support export"
        ):
            predictor.export_model(Path(temp_model_path) / "export", model="Naive")

    def test_when_unknown_model_name_provided_then_exception_is_raised(self, temp_model_path):
        predictor = TimeSeriesPredictor(path=temp_model_path)
        predictor.fit(DUMMY_TS_DATAFRAME, hyperparameters={"Naive": {}})

        with pytest.raises(KeyError, match="not found"):
            predictor.export_model(Path(temp_model_path) / "export", model="NonExistentModel")

    def test_when_model_provided_then_that_model_is_exported(self, temp_model_path):
        predictor = TimeSeriesPredictor(path=temp_model_path)
        predictor.fit(DUMMY_TS_DATAFRAME, hyperparameters={"Naive": {}})

        with mock.patch(
            "autogluon.timeseries.models.local.naive.NaiveModel.export_model", return_value="dummy_path"
        ) as mock_export:
            predictor.export_model(Path(temp_model_path) / "export", model="Naive")

        assert mock_export.call_count == 1


class TestMultilayerValidationAndNormalization:
    def test_given_int_num_val_windows_when_normalized_then_converted_to_tuple(self, temp_model_path):
        predictor = TimeSeriesPredictor(path=temp_model_path)
        result = predictor._normalize_num_val_windows_input(num_val_windows=5, tuning_data_provided=False)
        assert result == (5,)

    def test_given_negative_values_when_normalized_then_validation_error_raised(self, temp_model_path):
        predictor = TimeSeriesPredictor(path=temp_model_path)
        with pytest.raises(ValueError, match="positive integers"):
            predictor._normalize_num_val_windows_input(num_val_windows=(2, -1, 3), tuning_data_provided=False)

    def test_given_empty_tuple_when_normalized_then_validation_error_raised(self, temp_model_path):
        predictor = TimeSeriesPredictor(path=temp_model_path)
        with pytest.raises(ValueError, match="cannot be empty"):
            predictor._normalize_num_val_windows_input(num_val_windows=(), tuning_data_provided=False)

    def test_given_list_instead_of_tuple_when_normalized_then_type_error_raised(self, temp_model_path):
        predictor = TimeSeriesPredictor(path=temp_model_path)
        with pytest.raises(TypeError, match="must be int or tuple"):
            predictor._normalize_num_val_windows_input(
                num_val_windows=[2, 3],
                tuning_data_provided=False,  # type: ignore
            )

    @pytest.mark.parametrize("median_length, val_step_size", [(10.0, 1), (10.0, 2), (20.0, 5)])
    def test_given_short_time_series_when_reduced_then_num_val_windows_reduced(
        self, temp_model_path, median_length, val_step_size
    ):
        predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=1)
        max_allowed = (median_length - predictor._min_train_length - predictor.prediction_length) // val_step_size + 1
        result = predictor._reduce_num_val_windows_if_necessary(
            num_val_windows=(3, 4),
            val_step_size=val_step_size,
            median_time_series_length=median_length,
            tuning_data_provided=False,
        )
        assert sum(result) <= max_allowed
        assert len(result) <= 2

    def test_given_very_short_series_when_reduced_then_layers_trimmed_to_max_allowed(self, temp_model_path):
        predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=1)
        result = predictor._reduce_num_val_windows_if_necessary(
            num_val_windows=(2, 3), val_step_size=1, median_time_series_length=7.0, tuning_data_provided=False
        )
        assert sum(result) == 2
        assert result == (1, 1)

    def test_given_very_short_series_when_reduced_then_layers_deleted_to_max_allowed(self, temp_model_path):
        predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=1)
        # median_length=6.5, min_train_length=5, prediction_length=1
        # Can fit: (6.5 - 5 - 1) / 1 + 1 = 1.5 -> 1 window
        result = predictor._reduce_num_val_windows_if_necessary(
            num_val_windows=(2, 3), val_step_size=1, median_time_series_length=6.5, tuning_data_provided=False
        )
        # Should reduce from 2 layers to 1 layer with 1 window
        assert sum(result) == 1
        assert len(result) == 1
        assert result == (1,)

    def test_given_mismatched_lengths_when_explicitly_provided_then_value_error_raised(self, temp_model_path):
        predictor = TimeSeriesPredictor(path=temp_model_path)
        with pytest.raises(ValueError, match="Length mismatch"):
            predictor.fit(
                DUMMY_TS_DATAFRAME,
                num_val_windows=(2, 3),
                ensemble_hyperparameters=[{"WeightedEnsemble": {}}],
                hyperparameters={"Naive": {}},
            )

    def test_given_dict_ensemble_hyperparameters_when_validated_then_converted_to_list(self, temp_model_path):
        predictor = TimeSeriesPredictor(path=temp_model_path)
        num_val_windows, ensemble_hyperparameters = predictor._validate_and_normalize_validation_and_ensemble_inputs(
            num_val_windows=2,
            ensemble_hyperparameters={"WeightedEnsemble": {}},
            val_step_size=1,
            median_timeseries_length=100.0,
            tuning_data_provided=False,
        )
        assert num_val_windows == (2,)
        assert ensemble_hyperparameters == [{"WeightedEnsemble": {}}]

    def test_given_reduced_layers_when_validated_then_ensemble_hyperparameters_trimmed(self, temp_model_path):
        predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=1)
        # Short series will reduce (3, 4) to fewer windows
        num_val_windows, ensemble_hyperparameters = predictor._validate_and_normalize_validation_and_ensemble_inputs(
            num_val_windows=(3, 4),
            ensemble_hyperparameters=[
                {"WeightedEnsemble": {}},
                {"PerformanceWeightedEnsemble": {}},
            ],
            val_step_size=1,
            median_timeseries_length=10.0,
            tuning_data_provided=False,
        )
        assert ensemble_hyperparameters is not None
        assert len(ensemble_hyperparameters) == len(num_val_windows)
        assert len(ensemble_hyperparameters) <= 2

    def test_given_none_ensemble_hyperparameters_when_validated_then_none_returned(self, temp_model_path):
        predictor = TimeSeriesPredictor(path=temp_model_path)
        num_val_windows, ensemble_hyperparameters = predictor._validate_and_normalize_validation_and_ensemble_inputs(
            num_val_windows=(2, 3),
            ensemble_hyperparameters=None,
            val_step_size=1,
            median_timeseries_length=100.0,
            tuning_data_provided=False,
        )
        assert num_val_windows == (2, 3)
        assert ensemble_hyperparameters is None

    @pytest.mark.parametrize("num_val_windows", [1, 3, 5])
    def test_given_tuning_data_when_fit_called_then_num_val_windows_is_set_to_one(
        self, temp_model_path, num_val_windows
    ):
        predictor = TimeSeriesPredictor(path=temp_model_path)
        with mock.patch("autogluon.timeseries.learner.TimeSeriesLearner.fit") as learner_fit:
            predictor.fit(DUMMY_TS_DATAFRAME, tuning_data=DUMMY_TS_DATAFRAME, num_val_windows=num_val_windows)
            learner_fit_kwargs = learner_fit.call_args[1]
            assert learner_fit_kwargs["num_val_windows"] == (1,)

    @pytest.mark.parametrize("prediction_length", [1, 5, 7])
    @pytest.mark.parametrize("val_step_size", [1, 3])
    @pytest.mark.parametrize("original_num_val_windows, expected_num_val_windows", [(4, 1), (4, 3), (1, 1), (4, 4)])
    def test_given_num_val_windows_too_high_for_given_data_then_num_val_windows_is_reduced(
        self, temp_model_path, prediction_length, val_step_size, original_num_val_windows, expected_num_val_windows
    ):
        predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=prediction_length)
        min_val_length = (
            predictor._min_train_length + prediction_length + (expected_num_val_windows - 1) * val_step_size
        )
        df = get_data_frame_with_variable_lengths({item_id: min_val_length for item_id in ["A", "B", "C"]})
        median_length = df.num_timesteps_per_item().median()
        reduced_num_val_windows = predictor._reduce_num_val_windows_if_necessary(
            num_val_windows=(original_num_val_windows,),
            val_step_size=val_step_size,
            median_time_series_length=median_length,
            tuning_data_provided=False,
        )
        assert reduced_num_val_windows == (expected_num_val_windows,)

    def test_given_tuning_data_provided_when_normalized_then_last_element_set_to_one(self, temp_model_path):
        predictor = TimeSeriesPredictor(path=temp_model_path)
        result = predictor._normalize_num_val_windows_input(num_val_windows=(2, 3, 5), tuning_data_provided=True)
        assert result == (2, 3, 1)

    def test_given_tuning_data_provided_when_reduced_then_last_element_ignored_in_calculation(self, temp_model_path):
        predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=1)
        result = predictor._reduce_num_val_windows_if_necessary(
            num_val_windows=(3, 100),  # 100 cannot be provided by Predictor, but even if it is, it is ignored
            val_step_size=1,
            median_time_series_length=10.0,
            tuning_data_provided=True,
        )
        assert result == (3, 100)

    def test_given_tuning_data_when_validated_then_last_num_val_windows_set_to_one(self, temp_model_path):
        predictor = TimeSeriesPredictor(path=temp_model_path)
        num_val_windows, _ = predictor._validate_and_normalize_validation_and_ensemble_inputs(
            num_val_windows=(3, 5),
            ensemble_hyperparameters=[{"GreedyEnsemble": {}}, {"WeightedEnsemble": {}}],
            val_step_size=1,
            median_timeseries_length=100.0,
            tuning_data_provided=True,
        )
        assert num_val_windows == (3, 1)


class TestPredictorMultilayerEnsemble:
    @pytest.fixture()
    def multilayer_hyperparameters(self):
        return {"Naive": {}, "SeasonalNaive": {}}

    @pytest.fixture()
    def multilayer_ensemble_hyperparameters(self):
        return [
            {"WeightedEnsemble": [{"ensemble_size": 2}, {"ensemble_size": 2}]},
            {"WeightedEnsemble": {"ensemble_size": 2}},
        ]

    @pytest.fixture()
    def fitted_predictor(
        self, temp_model_path, patch_naive_models, multilayer_hyperparameters, multilayer_ensemble_hyperparameters
    ):
        predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=2)
        predictor.fit(
            DUMMY_TS_DATAFRAME,
            hyperparameters=multilayer_hyperparameters,
            ensemble_hyperparameters=multilayer_ensemble_hyperparameters,
            num_val_windows=(2, 3),
        )
        return predictor

    def test_given_multilayer_params_when_predictor_fit_then_multiple_ensembles_created(self, fitted_predictor):
        model_names = fitted_predictor.model_names()
        ensemble_models = [m for m in model_names if "Ensemble" in m]
        assert len(ensemble_models) == 3

    def test_given_multilayer_ensembles_when_predict_called_then_predictions_returned(self, fitted_predictor):
        predictions = fitted_predictor.predict(DUMMY_TS_DATAFRAME)
        assert isinstance(predictions, TimeSeriesDataFrame)

    def test_given_multilayer_ensembles_when_saved_and_loaded_then_loaded_predictor_can_predict(
        self, fitted_predictor
    ):
        predictions_original = fitted_predictor.predict(DUMMY_TS_DATAFRAME)

        loaded_predictor = TimeSeriesPredictor.load(fitted_predictor.path)
        predictions_loaded = loaded_predictor.predict(DUMMY_TS_DATAFRAME)

        assert isinstance(predictions_loaded, TimeSeriesDataFrame)
        assert predictions_loaded.index.equals(predictions_original.index)
        assert not np.any(np.isnan(predictions_loaded.to_numpy()))

    def test_given_multilayer_ensembles_when_leaderboard_called_then_all_ensembles_included(self, fitted_predictor):
        leaderboard = fitted_predictor.leaderboard()
        ensemble_models = leaderboard[leaderboard["model"].str.contains("Ensemble")]
        assert len(leaderboard) == 5
        assert len(ensemble_models) == 3

    def test_given_multilayer_ensembles_when_leaderboard_called_then_all_ensembles_have_layer_ids(
        self, fitted_predictor
    ):
        leaderboard = fitted_predictor.leaderboard()
        assert len(leaderboard[leaderboard["model"].str.contains("L2")]) == 2
        assert len(leaderboard[leaderboard["model"].str.contains("L3")]) == 1

    def test_given_multilayer_ensembles_when_saved_and_loaded_then_loaded_predictor_computes_new_leaderboard(
        self, fitted_predictor
    ):
        loaded_predictor = TimeSeriesPredictor.load(fitted_predictor.path)
        test_data = get_data_frame_with_variable_lengths({"A": 30, "B": 30, "C": 30})
        leaderboard = loaded_predictor.leaderboard(test_data)

        ensemble_models = leaderboard[leaderboard["model"].str.contains("Ensemble")]
        assert len(leaderboard) == 5
        assert len(ensemble_models) == 3

    def test_given_multilayer_ensembles_when_model_names_called_then_all_ensembles_included(self, fitted_predictor):
        model_names = fitted_predictor.model_names()
        ensemble_models = [m for m in model_names if "Ensemble" in m]
        assert len(ensemble_models) >= 2
        assert any("WeightedEnsemble" in m for m in ensemble_models)

    def test_given_tuning_data_and_multilayer_when_fit_called_then_predictor_can_fit_and_predict(
        self, temp_model_path, patch_naive_models, multilayer_hyperparameters, multilayer_ensemble_hyperparameters
    ):
        predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=2)
        predictor.fit(
            DUMMY_TS_DATAFRAME,
            tuning_data=DUMMY_TS_DATAFRAME,
            hyperparameters=multilayer_hyperparameters,
            ensemble_hyperparameters=multilayer_ensemble_hyperparameters,
            num_val_windows=(2, 3),
        )
        predictions = predictor.predict(DUMMY_TS_DATAFRAME)
        assert isinstance(predictions, TimeSeriesDataFrame)
        assert len(predictions) > 0

    def test_given_short_series_and_multilayer_when_fit_called_then_layers_reduced_with_warning(
        self, temp_model_path, patch_naive_models, multilayer_hyperparameters, multilayer_ensemble_hyperparameters
    ):
        short_data = get_data_frame_with_variable_lengths({"A": 6, "B": 6, "C": 6})
        predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=1)
        predictor.fit(
            short_data,
            hyperparameters=multilayer_hyperparameters,
            ensemble_hyperparameters=multilayer_ensemble_hyperparameters,
            num_val_windows=(5, 5),
        )

        ensemble_models = [m for m in predictor.model_names() if "Ensemble" in m]
        assert len(ensemble_models) < 3

    def test_given_tuning_data_and_multilayer_when_fit_called_then_correct_num_val_windows_passed_to_learner(
        self, temp_model_path, patch_naive_models, multilayer_hyperparameters, multilayer_ensemble_hyperparameters
    ):
        predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=2)
        original_fit = predictor._learner.fit
        captured_kwargs = {}

        def capture_and_restore(*args, **kwargs):
            captured_kwargs.update(kwargs)
            predictor._learner.fit = original_fit
            return original_fit(*args, **kwargs)

        predictor._learner.fit = capture_and_restore
        predictor.fit(
            DUMMY_TS_DATAFRAME,
            tuning_data=DUMMY_TS_DATAFRAME,
            hyperparameters=multilayer_hyperparameters,
            ensemble_hyperparameters=multilayer_ensemble_hyperparameters,
            num_val_windows=(2, 3),
        )

        assert "num_val_windows" in captured_kwargs
        assert captured_kwargs["num_val_windows"] == (2, 1)

    def test_given_multilayer_ensembles_when_fit_called_then_top_layer_ensemble_has_best_score(
        self, temp_model_path, multilayer_hyperparameters, multilayer_ensemble_hyperparameters
    ):
        predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=2)
        predictor.fit(
            DUMMY_TS_DATAFRAME,
            hyperparameters=multilayer_hyperparameters,
            ensemble_hyperparameters=multilayer_ensemble_hyperparameters,
            num_val_windows=(2, 3),
        )

        leaderboard = predictor.leaderboard()
        best_score = leaderboard.iloc[0]["score_val"]
        l3_models = leaderboard[leaderboard["model"].str.contains("L3")]

        assert len(l3_models) == 1
        l3_score = l3_models.iloc[0]["score_val"]
        assert np.isclose(l3_score, best_score)


class TestAutoValidationSettings:
    @pytest.mark.parametrize(
        "num_items, median_length, prediction_length, ensemble_hps, expected_num_val_windows",
        [
            # Single layer: few items -> 5 windows, many items -> 2 windows
            (10, 100, 5, None, (5,)),
            (50, 100, 5, None, (3,)),
            (150, 100, 5, None, (2,)),
            # Multi-layer with enough windows: distribute across layers
            (10, 100, 5, [{}, {}], (4, 1)),
            (10, 100, 5, [{}, {}, {}], (3, 1, 1)),
            # Multi-layer with limited windows: fewer layers get windows
            (150, 100, 5, [{}, {}], (1, 1)),
            # Very short data: only 1 window fits, reduce layers
            (10, 12, 5, [{}, {}, {}], (1,)),
        ],
    )
    def test_when_num_val_windows_auto_then_correct_distribution(
        self, temp_model_path, num_items, median_length, prediction_length, ensemble_hps, expected_num_val_windows
    ):
        predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=prediction_length)
        data = get_data_frame_with_variable_lengths({f"ts_{i}": median_length for i in range(num_items)}, freq="h")

        with mock.patch("autogluon.timeseries.learner.TimeSeriesLearner.fit") as learner_fit:
            predictor.fit(
                data,
                hyperparameters={"Naive": {}},
                num_val_windows="auto",
                ensemble_hyperparameters=ensemble_hps,
            )
            num_val_windows = learner_fit.call_args[1]["num_val_windows"]
            ensemble_hps_received = learner_fit.call_args[1]["ensemble_hyperparameters"]

            assert num_val_windows == expected_num_val_windows
            if ensemble_hps is not None:
                assert len(ensemble_hps_received) == len(num_val_windows)

    @pytest.mark.parametrize(
        "num_val_windows, expected_refit",
        [
            ((1,), 1),
            ((2,), 1),
            ((3,), 2),
            ((5,), 2),
            ((9,), 3),
            ((2, 1), 2),
            ((4, 1, 1), 2),
            ((8, 1, 1), 3),
        ],
    )
    def test_when_refit_auto_then_follows_sqrt_formula(self, temp_model_path, num_val_windows, expected_refit):
        predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=3)
        data = get_data_frame_with_variable_lengths({"ts_0": 50}, freq="h")

        with mock.patch("autogluon.timeseries.learner.TimeSeriesLearner.fit") as learner_fit:
            predictor.fit(
                data,
                hyperparameters={"Naive": {}},
                num_val_windows=num_val_windows,
                refit_every_n_windows="auto",
            )
            refit = learner_fit.call_args[1]["refit_every_n_windows"]
            assert refit == expected_refit

    @pytest.mark.parametrize(
        "num_items, ensemble_hps, expected_num_val_windows",
        [
            (10, [{}, {}], (4, 1)),
            (10, [{}, {}, {}], (3, 1, 1)),
            (50, [{}, {}], (2, 1)),
        ],
    )
    def test_when_tuning_data_with_auto_then_last_window_one(
        self, temp_model_path, num_items, ensemble_hps, expected_num_val_windows
    ):
        predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=3)
        data = get_data_frame_with_variable_lengths({f"ts_{i}": 50 for i in range(num_items)}, freq="h")

        with mock.patch("autogluon.timeseries.learner.TimeSeriesLearner.fit") as learner_fit:
            predictor.fit(
                data,
                hyperparameters={"Naive": {}},
                num_val_windows="auto",
                tuning_data=DUMMY_TS_DATAFRAME,
                ensemble_hyperparameters=ensemble_hps,
            )
            num_val_windows = learner_fit.call_args[1]["num_val_windows"]
            assert num_val_windows == expected_num_val_windows
            assert num_val_windows[-1] == 1

    @pytest.mark.parametrize(
        "num_val_windows, expected_refit",
        [
            ((5,), 2),
            ((3, 1, 1), 2),
            ((2, 1), 2),
        ],
    )
    def test_when_both_auto_then_refit_matches_sqrt(self, temp_model_path, num_val_windows, expected_refit):
        predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=3)
        data = get_data_frame_with_variable_lengths({f"ts_{i}": 50 for i in range(10)}, freq="h")

        with mock.patch("autogluon.timeseries.learner.TimeSeriesLearner.fit") as learner_fit:
            predictor.fit(
                data,
                hyperparameters={"Naive": {}},
                num_val_windows=num_val_windows,
                refit_every_n_windows="auto",
            )
            refit = learner_fit.call_args[1]["refit_every_n_windows"]
            assert refit == expected_refit

    @pytest.mark.parametrize(
        "median_length, val_step_size, ensemble_hps, expected_num_val_windows",
        [
            # val_step_size affects max_windows calculation
            (50, 5, None, (5,)),  # step_size=5 allows more windows
            (50, 10, None, (4,)),  # step_size=10 allows fewer windows
            (30, 5, [{}, {}], (2, 1)),  # multi-layer with small step
            (30, 10, [{}, {}], (1, 1)),  # multi-layer with large step
        ],
    )
    def test_when_val_step_size_varies_then_auto_adjusts_windows(
        self, temp_model_path, median_length, val_step_size, ensemble_hps, expected_num_val_windows
    ):
        predictor = TimeSeriesPredictor(path=temp_model_path, prediction_length=5)
        data = get_data_frame_with_variable_lengths({f"ts_{i}": median_length for i in range(10)}, freq="h")

        with mock.patch("autogluon.timeseries.learner.TimeSeriesLearner.fit") as learner_fit:
            predictor.fit(
                data,
                hyperparameters={"Naive": {}},
                num_val_windows="auto",
                val_step_size=val_step_size,
                ensemble_hyperparameters=ensemble_hps,
            )
            num_val_windows = learner_fit.call_args[1]["num_val_windows"]
            assert num_val_windows == expected_num_val_windows
