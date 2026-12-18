"""`ag.keep_top_features` fits a wider table on its features of the highest F-score instead of skipping the model, and
a bag fitted with `groups` gives them to the fit of each fold of a model that reads them (`uses_groups`)."""

import numpy as np
import pandas as pd
import pytest

from autogluon.core.models import AbstractModel, BaggedEnsembleModel
from autogluon.core.models.abstract.abstract_model import ConstraintViolationError
from autogluon.core.utils.data_reduction import subsample_positions


class _Records(AbstractModel):
    """Predicts the mean label and writes down the columns its fit and predict see, and the groups of its fit."""

    def _fit(self, X, y, groups=None, **kwargs):
        X = self.preprocess(X, is_train=True)
        self.fit_columns, self.fit_groups = list(X.columns), groups
        self.model = float(np.mean(y))

    def _predict_proba(self, X, **kwargs):
        X = self.preprocess(X)
        self.predict_columns = list(X.columns)
        return np.full(len(X), self.model)


class _ReadsGroups(_Records):
    uses_groups = True


def _data(n_rows: int = 200, n_cols: int = 12):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(n_rows, n_cols)), columns=[f"c{j}" for j in range(n_cols)])
    y = pd.Series(X["c3"] * 3 + X["c7"] * 2 + X["c10"] + rng.normal(scale=0.1, size=n_rows))
    return X, y


def _model(tmp_path, cls=_Records, **hyperparameters):
    return cls(path=str(tmp_path), name="m", problem_type="regression", hyperparameters=hyperparameters)


def test_a_capped_fit_keeps_the_features_of_the_highest_f_score_for_fit_and_predict(tmp_path):
    X, y = _data()
    model = _model(tmp_path, **{"ag.keep_top_features": 3})
    model.fit(X=X, y=y)
    model.predict(X[X.columns[::-1]])  # the query rows are read by name
    assert model.fit_columns == ["c3", "c7", "c10"] == model.predict_columns
    assert model._feature_metadata.get_features() == ["c3", "c7", "c10"]  # what `_preprocess` reads
    assert model.features == list(X.columns)  # the model still takes every input column
    assert model._fit_y_for_feature_cap is None  # the labels are not kept with the model


def test_a_table_within_the_cap_keeps_every_feature(tmp_path):
    X, y = _data()
    for hyperparameters in ({}, {"ag.keep_top_features": 20}):
        model = _model(tmp_path, **hyperparameters)
        model.fit(X=X, y=y)
        assert model.fit_columns == list(X.columns)


def test_the_feature_constraints_and_the_memory_estimate_count_the_kept_features(tmp_path):
    X, y = _data(n_cols=40)
    with pytest.raises(ConstraintViolationError):
        _model(tmp_path, **{"ag.max_features": 10}).validate_fit_args(X=X, y=y)
    _model(tmp_path, **{"ag.max_features": 10, "ag.keep_top_features": 10}).validate_fit_args(X=X, y=y)

    capped, plain = _model(tmp_path, **{"ag.keep_top_features": 4}), _model(tmp_path)
    for model in (capped, plain):
        model.initialize(X=X, y=y)
    assert capped.estimate_memory_usage(X=X) < plain.estimate_memory_usage(X=X)


def test_a_bag_gives_each_fold_the_groups_of_its_train_rows_only_when_the_model_reads_them(tmp_path):
    X, y = _data(n_rows=120)
    groups = pd.Series(np.repeat(np.arange(24), 5), name="g")
    for cls, reads in ((_ReadsGroups, True), (_Records, False)):
        bag = BaggedEnsembleModel(
            model_base=_model(tmp_path / cls.__name__, cls),
            path=str(tmp_path / cls.__name__),
            name="bag",
            hyperparameters={
                "use_child_oof": False,
                "save_bag_folds": True,
                "fold_fitting_strategy": "sequential_local",
            },
        )
        bag.fit(X=X, y=y, k_fold=4, groups=groups)
        for name in bag.models:
            child = bag.load_child(name)
            if not reads:
                assert child.fit_groups is None
                continue
            # `groups` splits one group out per fold: the fold fits on the 23 other groups, whole
            assert child.fit_groups.groupby(child.fit_groups).size().eq(5).all()
            assert child.fit_groups.nunique() == 23


def test_a_row_sample_keeps_whole_groups_or_each_class_share():
    groups = np.repeat(np.arange(30), 4)
    rows = subsample_positions(120, 50, groups=groups, random_state=1)
    assert len(rows) <= 50 and pd.Series(groups[rows]).value_counts().eq(4).all()
    y = np.array([0] * 90 + [1] * 30)
    rows = subsample_positions(120, 40, y=y, classification=True, random_state=1)
    assert len(rows) == 40 and (y[rows] == 1).sum() == 10
    assert np.array_equal(rows, np.sort(rows))
    assert np.array_equal(subsample_positions(10, 20), np.arange(10))
