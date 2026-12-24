import shutil

import numpy as np
import pandas as pd
import pytest

from autogluon.core.models import AbstractModel
from autogluon.tabular import TabularPredictor
from autogluon.tabular.testing import FitHelper


def test_refit_full_train_data_extra():
    """
    Verifies that `refit_full(train_data_extra)` works.
    """
    dataset = "adult"  # Need a dataset with categorical features + NaNs in categories
    train_data, test_data, dataset_info = FitHelper.load_dataset(dataset)

    len_train = len(train_data)
    len_test = len(test_data)
    len_combined = len_train + len_test

    predictor = TabularPredictor(label=dataset_info["label"], problem_type=dataset_info["problem_type"])

    predictor.fit(
        train_data=train_data,
        hyperparameters={"NN_TORCH": {"num_epochs": 1}},
        raise_on_model_failure=True,
        fit_weighted_ensemble=False,
    )

    assert len(predictor.model_names()) == 1
    model_name = predictor.model_names()[0]
    refit_model_map = predictor.refit_full(train_data_extra=test_data)
    refit_model_name = refit_model_map[model_name]

    assert len(predictor.model_names()) == 2

    refit_model_info = predictor.model_info(refit_model_name)

    # Ensure refit uses all of train_data and all of train_data_extra
    assert refit_model_info["num_samples"] == len_combined

    predictor.predict(test_data, model=refit_model_name)

    shutil.rmtree(predictor.path, ignore_errors=True)


def test_refit_full_train_data_extra_bag():
    """
    Verifies that `refit_full(train_data_extra)` works when bagging
    """
    dataset = "adult"  # Need a dataset with categorical features + NaNs in categories
    train_data, test_data, dataset_info = FitHelper.load_dataset(dataset)

    len_train = len(train_data)
    len_test = len(test_data)
    len_combined = len_train + len_test

    predictor = TabularPredictor(label=dataset_info["label"], problem_type=dataset_info["problem_type"])

    predictor.fit(
        train_data=train_data,
        hyperparameters={"NN_TORCH": {"num_epochs": 1}},
        raise_on_model_failure=True,
        fit_weighted_ensemble=False,
        num_bag_folds=2,
        ag_args_ensemble={"fold_fitting_strategy": "sequential_local"},
    )

    assert len(predictor.model_names()) == 1
    model_name = predictor.model_names()[0]
    refit_model_map = predictor.refit_full(train_data_extra=test_data)
    refit_model_name = refit_model_map[model_name]

    assert len(predictor.model_names()) == 2

    refit_model_info = predictor.model_info(refit_model_name)

    # Ensure refit uses all of train_data and all of train_data_extra
    assert refit_model_info["num_samples"] == len_train
    assert refit_model_info["children_info"]["S1F1"]["num_samples"] == len_combined

    predictor.predict(test_data, model=refit_model_name)

    shutil.rmtree(predictor.path, ignore_errors=True)


class _RecordFitModel(AbstractModel):
    """Keeps the data and the sample weights it is fit on, and predicts a constant."""

    ag_key = "RECORD_FIT"
    ag_name = "RecordFit"

    def _fit(self, X, y, sample_weight=None, **kwargs):
        self.fit_data = self.preprocess(X).assign(label=y)
        self.fit_weight = sample_weight
        self.model = "constant"

    def _predict_proba(self, X, **kwargs):
        return np.full(len(X), 0.5)

    def _more_tags(self):
        return {"can_refit_full": True}


def _weighted_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    n = 60
    data = pd.DataFrame({"row": np.arange(n) + 0.5, "label": [0, 0, 1] * (n // 3)})
    # Integer weights in the training data and fractional weights in the extra data: the latter must not be truncated.
    data["weight"] = data["row"].astype(int) % 4 + 1
    train_data, extra_data = data.iloc[:40], data.iloc[40:].reset_index(drop=True)
    return train_data, extra_data.assign(weight=(extra_data["row"] % 3 + 1) / 7)


def _fit_weighted(path, train_data: pd.DataFrame, num_bag_folds: int, **init_args) -> TabularPredictor:
    return TabularPredictor(label="label", path=str(path), verbosity=0, **init_args).fit(
        train_data,
        hyperparameters={_RecordFitModel: {}},
        num_bag_folds=num_bag_folds,
        ag_args_ensemble={"fold_fitting_strategy": "sequential_local"} if num_bag_folds else None,
        fit_weighted_ensemble=False,
        raise_on_model_failure=True,
    )


@pytest.mark.parametrize("extra", [True, False])
@pytest.mark.parametrize("sample_weight", ["weight", "balance_weight"])
@pytest.mark.parametrize("num_bag_folds", [0, 2])
def test_refit_full_sample_weight(tmp_path, num_bag_folds, sample_weight, extra):
    """Each row that a refit model is fit on, including the rows of `train_data_extra`, comes with its own weight."""
    train_data, extra_data = _weighted_data()
    if sample_weight == "balance_weight":
        train_data, extra_data = train_data.drop(columns="weight"), extra_data.drop(columns="weight")
    predictor = _fit_weighted(tmp_path, train_data, num_bag_folds, sample_weight=sample_weight)

    (refit_name,) = predictor.refit_full(train_data_extra=extra_data if extra else None).values()

    model = predictor._trainer.load_model(refit_name)
    if num_bag_folds:
        model = model.load_child(model.models[0])
    expected = pd.concat([train_data, extra_data]) if extra else train_data
    if sample_weight == "balance_weight":
        # The class weights are those of the training data
        class_weights = len(train_data) / (2 * train_data["label"].value_counts())
        expected = expected.assign(weight=expected["label"].map(class_weights))

    assert list(model.fit_data.columns) == ["row", "label"]
    assert sorted(model.fit_data["row"]) == sorted(expected["row"])
    expected = expected.set_index("row").loc[model.fit_data["row"]]
    np.testing.assert_array_equal(model.fit_data["label"], expected["label"])
    np.testing.assert_allclose(model.fit_weight, expected["weight"] / expected["weight"].mean())


def test_refit_full_train_data_extra_invalid_sample_weight(tmp_path):
    train_data, extra_data = _weighted_data()
    predictor = _fit_weighted(tmp_path, train_data, num_bag_folds=0, sample_weight="weight")
    for invalid_data, error, match in [
        (extra_data.drop(columns="weight"), KeyError, "missing from train_data_extra"),
        (extra_data.assign(weight=np.nan), ValueError, "cannot be nan"),
        (extra_data.assign(weight="1"), ValueError, "must be numeric"),
        (extra_data.assign(weight=-1), ValueError, "must be nonnegative"),
    ]:
        with pytest.raises(error, match=match):
            predictor.refit_full(train_data_extra=invalid_data)


def _fit_bagged_dummy_with_refit_full() -> TabularPredictor:
    fit_args = dict(
        hyperparameters={"DUMMY": {}},
        num_bag_folds=2,
        num_bag_sets=1,
        ag_args_ensemble={"fold_fitting_strategy": "sequential_local"},
    )
    return FitHelper.fit_and_validate_dataset(
        dataset_name="toy_binary",
        fit_args=fit_args,
        expected_model_count=2,
        refit_full=True,
        delete_directory=False,
    )


def _simulate_refit_without_predict_time(predictor: TabularPredictor) -> None:
    """Dummy refit_full clones the parent and copies predict_time; real refits leave it None."""
    for full_model in predictor.model_refit_map().values():
        predictor._trainer._update_model_attr(full_model, predict_time=None)
    predictor._trainer.save()


def test_get_model_best_when_only_refit_full_models_remain():
    """get_model_best() must work when only `_FULL` models remain (issue #5552)."""
    predictor = _fit_bagged_dummy_with_refit_full()
    _, test_data, _ = FitHelper.load_dataset(name="toy_binary")
    _simulate_refit_without_predict_time(predictor)

    full_models = list(predictor.model_refit_map().values())
    assert full_models
    for full_model in full_models:
        assert predictor._trainer.get_model_attribute(full_model, "val_score") is None
        assert predictor._trainer.get_model_attribute_full(full_model, "predict_time") is None

    predictor.delete_models(models_to_keep=full_models, dry_run=False)
    assert set(predictor.model_names()) == set(full_models)
    assert predictor._trainer.get_model_best() in full_models
    predictor.predict(test_data)
    shutil.rmtree(predictor.path, ignore_errors=True)


def test_clone_for_deployment_non_best_refit_full_model():
    """clone_for_deployment of a non-best `_FULL` model (issue #5552)."""
    predictor = _fit_bagged_dummy_with_refit_full()
    _, test_data, _ = FitHelper.load_dataset(name="toy_binary")
    _simulate_refit_without_predict_time(predictor)

    refit_map = predictor.model_refit_map()
    assert len(refit_map) >= 2
    non_best_full = next(full for full in refit_map.values() if full != predictor.model_best)
    assert predictor._trainer.get_model_attribute(non_best_full, "val_score") is None
    assert predictor._trainer.get_model_attribute_full(non_best_full, "predict_time") is None

    clone_path = predictor.path + "_clone_for_deployment_full"
    clone = predictor.clone_for_deployment(path=clone_path, model=non_best_full, return_clone=True)
    assert clone.model_best == non_best_full
    clone.predict(test_data)
    shutil.rmtree(predictor.path, ignore_errors=True)
    shutil.rmtree(clone_path, ignore_errors=True)
