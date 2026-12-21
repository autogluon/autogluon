from autogluon.tabular.models import EBMModel
from autogluon.tabular.testing import FitHelper

toy_model_params = {}


def test_ebm():
    model_cls = EBMModel
    model_hyperparameters = toy_model_params

    FitHelper.verify_model(model_cls=model_cls, model_hyperparameters=model_hyperparameters)


def test_ebm_binary():
    fit_args = dict(
        hyperparameters={EBMModel: {}},
    )
    dataset_name = "toy_binary"
    FitHelper.fit_and_validate_dataset(dataset_name=dataset_name, fit_args=fit_args, refit_full=False)


def test_ebm_multiclass():
    fit_args = dict(
        hyperparameters={EBMModel: {}},
    )
    dataset_name = "covertype_small"
    FitHelper.fit_and_validate_dataset(dataset_name=dataset_name, fit_args=fit_args, refit_full=False)


def test_ebm_regression():
    fit_args = dict(
        hyperparameters={EBMModel: {}},
    )
    dataset_name = "ames"
    FitHelper.fit_and_validate_dataset(dataset_name=dataset_name, fit_args=fit_args, refit_full=False)


def test_ebm_keep_top_features(tmp_path):
    """A fit capped by `ag.keep_top_features` estimates its memory and fits on the kept features only."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 40)), columns=[f"c{j}" for j in range(40)])
    y = pd.Series((X["c0"] + X["c1"] > 0).astype(int))
    model = EBMModel(
        path=str(tmp_path),
        name="EBM",
        problem_type="binary",
        eval_metric="roc_auc",
        hyperparameters={"interactions": 2, "ag.keep_top_features": 5},
    )
    model.fit(X=X.iloc[:150], y=y.iloc[:150], X_val=X.iloc[150:], y_val=y.iloc[150:])
    assert len(model.model.feature_names_in_) == 5
    assert model.predict_proba(X).shape == (200,)
