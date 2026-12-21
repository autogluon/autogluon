"""`ag.keep_top_features` fits a wider table on its features of the highest F-score, and `ag.subsample_rows` and
`ag.subsample_cells` fit a longer one on a row sample (whole groups when the fit gets them), instead of skipping the
model like `ag.max_features`, `ag.max_rows` and `ag.max_cells`, which count the data before the reduction, so the two
give two thresholds. A bag fitted with `groups` gives each fold the groups of its train rows, which reach `_fit` of a
model that reads them (`uses_groups`). A feature that names a row's group (`S_GROUP_KEY`) reaches the fit and the
prediction of a model that reads it (`uses_group_key`), and `ag.keep_top_features` keeps it without ranking it."""

import numpy as np
import pandas as pd
import pytest

from autogluon.common.features.feature_metadata import FeatureMetadata
from autogluon.common.features.types import S_GROUP_KEY
from autogluon.core.models import AbstractModel, BaggedEnsembleModel
from autogluon.core.models.abstract.abstract_model import ConstraintViolationError
from autogluon.core.utils.data_reduction import subsample_positions


class _Records(AbstractModel):
    """Predicts the mean label and writes down the columns its fit and predict see, and the groups of its fit."""

    def _fit(self, X, y, groups=None, **kwargs):
        X = self.preprocess(X, is_train=True)
        self.fit_columns, self.fit_groups, self.fit_index = list(X.columns), groups, list(X.index)
        self.model = float(np.mean(y))

    def _predict_proba(self, X, **kwargs):
        X = self.preprocess(X)
        self.predict_columns = list(X.columns)
        return np.full(len(X), self.model)


class _ReadsGroups(_Records):
    uses_groups = True


class _ReadsGroupKey(_Records):
    uses_group_key = True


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


def _keyed(X: pd.DataFrame) -> tuple[pd.DataFrame, FeatureMetadata]:
    """`X` with a group key as its first column (the feature of the highest F-score), and the metadata naming it."""
    keyed = X.copy()
    keyed.insert(0, "key", (X["c3"] * 1_000).round().astype(np.int64))
    return keyed, FeatureMetadata.from_df(keyed).add_special_types({"key": [S_GROUP_KEY]})


def test_a_capped_fit_keeps_the_group_key_of_a_model_that_reads_it_and_ranks_the_other_features(tmp_path):
    X, y = _data()
    keyed, feature_metadata = _keyed(X)
    reads = _model(tmp_path, cls=_ReadsGroupKey, **{"ag.keep_top_features": 3})
    reads.fit(X=keyed, y=y, feature_metadata=feature_metadata)
    reads.predict(keyed[keyed.columns[::-1]])
    # the key is no fourth feature of the cap, and its F-score (the highest of the frame) takes no place of the three
    assert reads.fit_columns == ["key", "c3", "c7", "c10"] == reads.predict_columns
    assert reads._feature_metadata.get_features(required_special_types=[S_GROUP_KEY]) == ["key"]

    within = _model(tmp_path, cls=_ReadsGroupKey, **{"ag.keep_top_features": 12})
    within.fit(X=keyed, y=y, feature_metadata=feature_metadata)
    assert within.fit_columns == list(keyed.columns)  # 12 features and the key: nothing to drop

    other = _model(tmp_path, **{"ag.keep_top_features": 3})
    other.fit(X=keyed, y=y, feature_metadata=feature_metadata)
    other.predict(keyed)
    assert other.fit_columns == ["c3", "c7", "c10"] == other.predict_columns  # a model that does not read the key


def test_a_bag_hands_the_group_key_to_every_fold_of_a_model_that_reads_it(tmp_path):
    X, y = _data()
    keyed, feature_metadata = _keyed(X)
    for cls, reads in ((_ReadsGroupKey, True), (_Records, False)):
        bag = BaggedEnsembleModel(
            model_base=cls(path=str(tmp_path / cls.__name__), name="m", problem_type="regression", hyperparameters={}),
            path=str(tmp_path / cls.__name__),
            name="bag",
            hyperparameters={"fold_fitting_strategy": "sequential_local"},
        )
        bag.fit(X=keyed, y=y, k_fold=4, feature_metadata=feature_metadata)
        bag.predict(keyed)
        for child in bag.models:
            child = bag.load_child(child)
            assert ("key" in child.fit_columns) is reads
            assert ("key" in child.predict_columns) is reads


def test_a_table_within_the_cap_keeps_every_feature(tmp_path):
    X, y = _data()
    for hyperparameters in ({}, {"ag.keep_top_features": 20}):
        model = _model(tmp_path, **hyperparameters)
        model.fit(X=X, y=y)
        assert model.fit_columns == list(X.columns)


def test_the_feature_constraints_count_the_features_before_the_cap_and_the_memory_estimate_the_kept_ones(tmp_path):
    X, y = _data(n_cols=40)
    with pytest.raises(ConstraintViolationError):
        _model(tmp_path, **{"ag.max_features": 10, "ag.keep_top_features": 10}).validate_fit_args(X=X, y=y)
    # two thresholds: keep 10 features above 10, skip the model above 100
    _model(tmp_path, **{"ag.max_features": 100, "ag.keep_top_features": 10}).validate_fit_args(X=X, y=y)
    with pytest.raises(ConstraintViolationError):
        _model(tmp_path, **{"ag.max_features": 30, "ag.keep_top_features": 10}).validate_fit_args(X=X, y=y)

    capped, plain = _model(tmp_path, **{"ag.keep_top_features": 4}), _model(tmp_path)
    for model in (capped, plain):
        model.initialize(X=X, y=y)
    assert capped.estimate_memory_usage(X=X) < plain.estimate_memory_usage(X=X)


def test_the_static_estimates_count_the_kept_features():
    X, y = _data(n_cols=40)

    class _Static(_Records):
        @classmethod
        def _estimate_memory_usage_static(cls, *, X, **kwargs):
            return X.shape[0] * X.shape[1]

        @classmethod
        def _estimate_gpu_memory_usage_static(cls, *, X, **kwargs):
            return X.shape[1]

    static = {"X": X, "y": y, "problem_type": "regression"}
    assert _Static.estimate_memory_usage_static(**static) == 200 * 40
    assert _Static.estimate_memory_usage_static(**static, hyperparameters={"ag.keep_top_features": 4}) == 200 * 4
    by_args = {"ag_args_fit": {"keep_top_features": 4}}
    assert _Static.estimate_memory_usage_static(**static, hyperparameters=by_args) == 200 * 4
    assert _Static.estimate_gpu_memory_usage_static(**static, hyperparameters={"ag.keep_top_features": 4}) == 4


def test_the_model_names_only_the_kept_features_after_a_capped_fit(tmp_path):
    X, y = _data()
    model = _model(tmp_path, **{"ag.keep_top_features": 3})
    model.fit(X=X, y=y)
    assert model._features == ["c3", "c7", "c10"]  # what a model counts its features from (e.g. pairs per feature)
    plain = _model(tmp_path / "plain")
    plain.fit(X=X, y=y)
    assert plain._features == list(X.columns)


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


def test_a_row_sample_fits_on_that_many_rows_and_max_rows_still_skips_above_its_threshold(tmp_path):
    X, y = _data(n_rows=200)
    with pytest.raises(ConstraintViolationError):
        _model(tmp_path, **{"ag.max_rows": 50, "ag.subsample_rows": 50}).validate_fit_args(X=X, y=y)
    # two thresholds: sample 50 rows above 50, skip the model above 1,000
    model = _model(tmp_path, **{"ag.max_rows": 1000, "ag.subsample_rows": 50})
    model.fit(X=X, y=y, random_seed=3)
    again = _model(tmp_path / "again", **{"ag.subsample_rows": 50})
    again.fit(X=X, y=y, random_seed=3)
    assert len(model.fit_index) == 50 and model.fit_index == again.fit_index  # seeded by the model's seed
    assert model.fit_index == sorted(model.fit_index)  # the rows keep their order


def test_a_cell_sample_counts_the_kept_features(tmp_path):
    X, y = _data(n_rows=200, n_cols=12)
    model = _model(tmp_path, **{"ag.subsample_cells": 400, "ag.keep_top_features": 4})
    model.fit(X=X, y=y)
    assert len(model.fit_index) == 100 and len(model.fit_columns) == 4
    with pytest.raises(ConstraintViolationError):
        _model(tmp_path, **{"ag.max_cells": 1000, "ag.subsample_cells": 1000}).validate_fit_args(X=X, y=y)
    _model(tmp_path, **{"ag.max_cells": 10_000, "ag.subsample_cells": 1000}).validate_fit_args(X=X, y=y)


def test_a_bagged_row_sample_keeps_whole_groups(tmp_path):
    X, y = _data(n_rows=120)
    groups = pd.Series(np.repeat(np.arange(24), 5), name="g")
    for cls in (_ReadsGroups, _Records):
        bag = BaggedEnsembleModel(
            model_base=_model(tmp_path / cls.__name__, cls, **{"ag.subsample_rows": 52}),
            path=str(tmp_path / cls.__name__),
            name="bag",
            hyperparameters={
                "use_child_oof": False,
                "save_bag_folds": True,
                "fold_fitting_strategy": "sequential_local",
            },
        )
        bag.fit(X=X, y=y, groups=groups)
        for name in bag.models:
            child = bag.load_child(name)
            fit_groups = groups.loc[child.fit_index]
            assert len(child.fit_index) == 50 and fit_groups.value_counts().eq(5).all()
            if cls is _ReadsGroups:
                assert child.fit_groups.index.tolist() == child.fit_index
