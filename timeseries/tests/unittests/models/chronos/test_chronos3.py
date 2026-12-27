from unittest import mock

import pytest

from autogluon.timeseries.models.chronos import Chronos3Model

from ...common import DUMMY_TS_DATAFRAME
from ..common import CHRONOS3_MODEL_PATH

PREDICTION_LENGTH = 5


class PredictDfCalled(Exception):
    pass


def get_predict_df_kwargs(df_with_covariates, **hyperparameters) -> dict:
    """Fit and predict with a mocked pipeline and return the arguments passed to ``predict_df``."""
    data, covariate_metadata = df_with_covariates
    past_data = data.slice_by_timestep(None, -PREDICTION_LENGTH)
    known_covariates = data.slice_by_timestep(-PREDICTION_LENGTH, None)[covariate_metadata.known_covariates]

    with mock.patch("chronos.chronos3.pipeline.Chronos3Pipeline.from_pretrained") as mock_from_pretrained:
        mock_pipeline = mock.Mock()
        mock_pipeline.predict_df.side_effect = PredictDfCalled
        mock_from_pretrained.return_value = mock_pipeline

        model = Chronos3Model(
            prediction_length=PREDICTION_LENGTH,
            hyperparameters={"model_path": CHRONOS3_MODEL_PATH, **hyperparameters},
            covariate_metadata=covariate_metadata,
        )
        model.fit(past_data)
        with pytest.raises(PredictDfCalled):
            model.predict(past_data, known_covariates=known_covariates)

    return mock_pipeline.predict_df.call_args.kwargs


def test_when_covariates_provided_then_chronos3_uses_them(df_with_covariates):
    _, covariate_metadata = df_with_covariates
    call_kwargs = get_predict_df_kwargs(df_with_covariates)

    assert set(covariate_metadata.covariates).issubset(call_kwargs["df"].columns)
    assert set(covariate_metadata.known_covariates).issubset(call_kwargs["future_df"].columns)


@pytest.mark.parametrize("disable_past, disable_known", [(True, False), (False, True), (True, True)])
def test_when_covariates_disabled_then_chronos3_does_not_use_them(df_with_covariates, disable_past, disable_known):
    _, covariate_metadata = df_with_covariates
    call_kwargs = get_predict_df_kwargs(
        df_with_covariates, disable_past_covariates=disable_past, disable_known_covariates=disable_known
    )
    df_columns = set(call_kwargs["df"].columns)

    assert df_columns.isdisjoint(covariate_metadata.past_covariates) == disable_past
    assert df_columns.isdisjoint(covariate_metadata.known_covariates) == disable_known
    assert (call_kwargs["future_df"] is None) == disable_known


def test_when_fine_tune_requested_then_fit_raises(tmp_path):
    model = Chronos3Model(
        path=str(tmp_path),
        prediction_length=PREDICTION_LENGTH,
        hyperparameters={"model_path": CHRONOS3_MODEL_PATH, "fine_tune": True},
    )
    with pytest.raises(ValueError, match="does not support fine-tuning"):
        model.fit(DUMMY_TS_DATAFRAME)


@pytest.mark.parametrize(
    "model_path, expected_model_path",
    [("tiny", "amazon/chronos-3-tiny"), ("large", "amazon/chronos-3-large"), ("./my_model", "./my_model")],
)
def test_when_model_size_alias_provided_then_pipeline_loaded_from_full_path(model_path, expected_model_path):
    model = Chronos3Model(hyperparameters={"model_path": model_path})
    with mock.patch("chronos.chronos3.pipeline.Chronos3Pipeline.from_pretrained") as mock_from_pretrained:
        model.load_model_pipeline()

    assert mock_from_pretrained.call_args.args[0] == expected_model_path
