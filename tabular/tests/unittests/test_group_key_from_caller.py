"""A column the caller gives the special type `S_GROUP_KEY` reaches the models that read group keys and no other.

`TabularPredictor.fit(feature_metadata=...)` names the column. A model class with `uses_group_key = True` gets it in
the frames of `_fit` and of `_predict`, so a group has one name at fit and at predict, alone, in a bag, after a refit
on all rows and under `ag.keep_top_features`. The feature generator treats the column like any other of its raw
type: numbers keep the values of the caller, and the default generator encodes text as a category. Every other
model fits and predicts without the column.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from autogluon.common.features.feature_metadata import FeatureMetadata
from autogluon.common.features.types import S_GROUP_KEY
from autogluon.core.models import AbstractModel
from autogluon.tabular import TabularPredictor

KEY = "patient"
N_ROWS, PER_GROUP = 240, 6


class RecordsModel(AbstractModel):
    """Predicts the mean label and keeps the columns of its fit and of its last prediction, and the keys it saw."""

    ag_key = "GROUP_KEY_RECORDS"
    ag_name = "GroupKeyRecords"

    def _fit(self, X, y, **kwargs):
        X = self.preprocess(X)
        self.fit_columns = list(X.columns)
        self.fit_keys = set(X[KEY]) if KEY in X.columns else None
        self.model = float(np.mean(y))

    def _predict_proba(self, X, **kwargs):
        X = self.preprocess(X, **kwargs)
        self.predict_columns = list(X.columns)
        self.predict_keys = set(X[KEY]) if KEY in X.columns else None
        return np.full(len(X), self.model)

    def _get_default_auxiliary_params(self) -> dict:
        return {**super()._get_default_auxiliary_params(), "valid_raw_types": None}

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}


class ReadsGroupKeyModel(RecordsModel):
    ag_key = "GROUP_KEY_READS"
    ag_name = "GroupKeyReads"
    uses_group_key = True


def _frame(keys: str) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    group = np.repeat(np.arange(N_ROWS // PER_GROUP), PER_GROUP)
    frame = pd.DataFrame(rng.normal(size=(N_ROWS, 5)), columns=[f"f{j}" for j in range(5)])
    frame[KEY] = group * 7919 + 13 if keys == "int" else [f"p{g}" for g in group]
    frame["label"] = frame["f1"] * 2 + frame["f3"] + rng.normal(scale=0.1, size=N_ROWS)
    return frame


def _fit(tmp_path, cls: type, frame: pd.DataFrame, **kwargs) -> TabularPredictor:
    metadata = FeatureMetadata.from_df(frame.drop(columns="label")).add_special_types({KEY: [S_GROUP_KEY]})
    predictor = TabularPredictor(label="label", problem_type="regression", path=str(tmp_path / "p"), verbosity=0)
    hyperparameters = {cls: kwargs.pop("hyperparameters", {})}
    return predictor.fit(
        frame,
        hyperparameters=hyperparameters,
        feature_metadata=metadata,
        fit_weighted_ensemble=False,
        raise_on_model_failure=True,
        num_gpus=0,
        dynamic_stacking=False,
        **kwargs,
    )


def _splits() -> list[tuple[np.ndarray, np.ndarray]]:
    """Four folds that hold whole groups out."""
    rows, fold = np.arange(N_ROWS), N_ROWS // 4
    return [(np.setdiff1d(rows, rows[i * fold : (i + 1) * fold]), rows[i * fold : (i + 1) * fold]) for i in range(4)]


@pytest.mark.parametrize("keys", ["int", "str"])
@pytest.mark.parametrize("feature_generator", [None, "auto"])
def test_the_key_of_the_caller_reaches_fit_and_predict_of_a_model_that_reads_it(tmp_path, keys, feature_generator):
    frame = _frame(keys)
    later = frame.iloc[: 2 * PER_GROUP].assign(**{KEY: frame[KEY].iloc[-1]}).drop(columns="label")
    for cls, reads in ((ReadsGroupKeyModel, True), (RecordsModel, False)):
        predictor = _fit(tmp_path / cls.__name__, cls, frame, num_bag_folds=0, feature_generator=feature_generator)
        model = predictor._trainer.load_model(predictor.model_names()[0])
        model.predict_proba(predictor.transform_features(later))
        assert (KEY in model.fit_columns) is reads
        assert (KEY in model.predict_columns) is reads
        assert len(model.fit_columns) == (6 if reads else 5)
        if reads:  # one value per group, and a row at predict names a group of the fit by the value of the fit
            assert len(model.fit_keys) == frame[KEY].nunique()
            assert len(model.predict_keys) == 1
            assert model.predict_keys <= model.fit_keys
            if keys == "int" or feature_generator is None:  # the default generator encodes a text key as a category
                assert model.fit_keys == set(frame[KEY])
                assert model.predict_keys == {frame[KEY].iloc[-1]}


def test_a_bag_and_its_refit_hand_the_key_to_every_model_that_reads_it(tmp_path):
    frame = _frame("int")
    for cls, reads in ((ReadsGroupKeyModel, True), (RecordsModel, False)):
        predictor = _fit(
            tmp_path / cls.__name__,
            cls,
            frame,
            feature_generator=None,
            num_bag_folds=4,
            num_bag_sets=1,
            ag_args_ensemble={"custom_splits": _splits(), "fold_fitting_strategy": "sequential_local"},
        )
        name = predictor.model_names()[0]
        bag = predictor._trainer.load_model(name)
        features = predictor.transform_features(frame.drop(columns="label"))
        bag.predict_proba(features)
        for child, (fit_rows, _) in zip(bag.models, _splits()):
            child = bag.load_child(child)
            assert (KEY in child.fit_columns) is (KEY in child.predict_columns) is reads
            if reads:  # a fold reads the keys of its own train rows
                assert child.fit_keys == set(frame[KEY].iloc[fit_rows])
        predictor.refit_full(model=name)
        full = predictor._trainer.load_model(predictor.model_names()[-1])
        full = full.load_child(full.models[0])  # the one model fitted on all rows
        full.predict_proba(features)
        assert (KEY in full.fit_columns) is (KEY in full.predict_columns) is reads


def test_keep_top_features_keeps_the_key_next_to_its_features(tmp_path):
    frame = _frame("int")
    predictor = _fit(
        tmp_path,
        ReadsGroupKeyModel,
        frame,
        num_bag_folds=0,
        feature_generator=None,
        hyperparameters={"ag.keep_top_features": 2},
    )
    model = predictor._trainer.load_model(predictor.model_names()[0])
    model.predict_proba(predictor.transform_features(frame.drop(columns="label")))
    assert model.fit_columns == ["f1", "f3", KEY] == model.predict_columns
