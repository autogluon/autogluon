"""Tests for `TabularPredictor(sample_weight={class label: weight})`."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from autogluon.tabular import TabularPredictor

RF = {"RF": {"n_estimators": 1, "bootstrap": False}}


def _train_data(labels: list) -> pd.DataFrame:
    """40 rows of the first class and 20 of each other class, with a feature that is independent of the label."""
    y = [labels[0]] * 40 + [label for label in labels[1:] for _ in range(20)]
    return pd.DataFrame({"x": np.arange(len(y)) % 2, "label": y})


def _eval_data(labels: list) -> pd.DataFrame:
    """3 rows of the first class and 1 of the second, which a model cannot tell apart. Other classes are absent."""
    return pd.DataFrame({"x": 1, "label": [labels[0]] * 3 + [labels[1]]})


def _scores(predictor: TabularPredictor, data: pd.DataFrame) -> pd.DataFrame:
    return predictor.leaderboard(data, display=False).set_index("model")[["score_val", "score_test"]].sort_index()


@pytest.mark.parametrize(
    "labels, dtype, positive_class",
    [
        (["সাধারণ", "বিরল"], object, "বিরল"),
        ([2, 1], "int64", None),  # the weighted label 1 is also the internal id of the other class
        (["a", "b"], "category", None),
        ([30, 10, 20], "int64", None),
    ],
)
def test_class_weights_match_weight_column(tmp_path, labels, dtype, positive_class):
    """Class weights behave like a sample weight column holding the weight of each row's class."""
    class_weights = {labels[1]: 5}
    if dtype == "category":
        dtype = pd.CategoricalDtype(labels)
    train, val = (data.astype({"label": dtype}) for data in (_train_data(labels), _eval_data(labels)))
    train_original = train.copy()

    predictor = TabularPredictor(
        label="label",
        sample_weight=class_weights,
        weight_evaluation=True,
        positive_class=positive_class,
        path=str(tmp_path / "dict"),
        verbosity=0,
    ).fit(train, tuning_data=val, hyperparameters=RF, fit_weighted_ensemble=False)

    train_w, val_w = (data.assign(w=[class_weights.get(label, 1) for label in data["label"]]) for data in (train, val))
    predictor_column = TabularPredictor(
        label="label",
        sample_weight="w",
        weight_evaluation=True,
        positive_class=positive_class,
        path=str(tmp_path / "column"),
        verbosity=0,
    ).fit(train_w, tuning_data=val_w, hyperparameters=RF, fit_weighted_ensemble=False)

    # The same feature distribution in every class makes weighting decisive. The up-weighted class
    # has 1 of 4 validation rows but 5/8 of the total validation weight.
    pred_proba = predictor.predict_proba(val)
    pd.testing.assert_frame_equal(pred_proba, predictor_column.predict_proba(val))
    scores = _scores(predictor, val)
    pd.testing.assert_frame_equal(scores, _scores(predictor_column, val_w))
    assert set(predictor.predict(val)) == {labels[1]}
    assert np.allclose(scores, 0.625)
    assert predictor.evaluate(val, auxiliary_metrics=False)["accuracy"] == pytest.approx(0.625)
    assert predictor.evaluate_predictions(val["label"], pred_proba, auxiliary_metrics=False)[
        "accuracy"
    ] == pytest.approx(0.625)
    explicit = predictor.evaluate_predictions(
        val["label"], pred_proba, sample_weight=np.ones(len(val)), auxiliary_metrics=False
    )
    assert explicit["accuracy"] == pytest.approx(0.25)
    if predictor.problem_type == "binary":
        threshold = predictor.calibrate_decision_threshold(val, metric="accuracy", verbose=False)
        assert set(predictor.predict(val, decision_threshold=threshold)) == {labels[1]}

    # The weights are not a feature, and the caller's objects are untouched.
    assert predictor.features() == ["x"]
    assert predictor.features("transformed") == ["x"]
    pd.testing.assert_frame_equal(train, train_original)
    assert class_weights == {labels[1]: 5}


def test_class_weights_without_weight_evaluation(tmp_path):
    """With `weight_evaluation=False` the class weights affect training but no metric."""
    labels = ["a", "b"]
    test = _eval_data(labels)
    predictor = TabularPredictor(label="label", sample_weight={"b": 5}, path=str(tmp_path), verbosity=0).fit(
        _train_data(labels), tuning_data=test.copy(), hyperparameters=RF, fit_weighted_ensemble=False
    )
    assert set(predictor.predict(test)) == {"b"}
    assert np.allclose(_scores(predictor, test), 0.25)
    assert predictor.evaluate(test)["accuracy"] == pytest.approx(0.25)


@pytest.mark.parametrize("bagged", [False, True])
def test_class_weights_with_grouped_holdout(tmp_path, bagged):
    """Every group has the same 3:1 class ratio, so any held-out groups should score 5/8."""
    i = np.arange(80)
    train = pd.DataFrame({"x": (i // 4) % 2, "group": i // 8, "label": np.where(i % 4 == 0, "rare", "common")})
    predictor = TabularPredictor(
        label="label",
        sample_weight={"rare": 5},
        weight_evaluation=True,
        path=str(tmp_path),
        verbosity=0,
        learner_kwargs={"ignored_columns": ["group"]},
    ).fit(
        train,
        hyperparameters=RF,
        validation_structure={"group_on": "group"},
        fit_weighted_ensemble=False,
        num_bag_folds=2 if bagged else 0,
        use_bag_holdout=bagged,
        ag_args_ensemble={"fold_fitting_strategy": "sequential_local", "use_child_oof": False},
    )
    assert predictor.leaderboard(display=False).iloc[0]["score_val"] == pytest.approx(0.625)


def test_class_weights_evaluation_data_without_weight_raises(tmp_path):
    """A weighted metric is undefined when every evaluated row belongs to a class of weight 0."""
    labels = ["a", "b"]
    predictor = TabularPredictor(
        label="label", sample_weight={"a": 0}, weight_evaluation=True, path=str(tmp_path), verbosity=0
    ).fit(
        _train_data(labels),
        tuning_data=_eval_data(labels),
        hyperparameters={"DUMMY": {}},
        fit_weighted_ensemble=False,
    )
    test = _eval_data(labels)
    # The model predicts "a", and only the "b" row counts.
    assert predictor.evaluate(test, auxiliary_metrics=False)["accuracy"] == 0
    with pytest.raises(ValueError, match="every row a weight of 0"):
        predictor.evaluate(test[test["label"] == "a"], auxiliary_metrics=False)


@pytest.mark.parametrize(
    "class_weights",
    [{}, {"a": "1"}, {"a": None}, {"a": True}, {"a": 1j}, {"a": np.nan}, {"a": np.inf}, {"a": -1}],
)
def test_invalid_class_weights_raise_at_init(tmp_path, class_weights):
    with pytest.raises(ValueError, match="sample_weight"):
        TabularPredictor(label="label", sample_weight=class_weights, path=str(tmp_path), verbosity=0)


@pytest.mark.parametrize(
    "class_weights, problem_type, extra_columns, match",
    [
        ({1: 2, "1": 2}, None, {}, r"not in the training data: \['1'\]"),
        ({0: 0, 1: 0}, None, {}, "every row a weight of 0"),
        ({1: 2}, "regression", {}, "can only be a dict"),
        ({1: 2}, None, {"__ag_class_weight__": 1.0}, "reserved"),
    ],
)
def test_class_weights_incompatible_with_train_data_raise(tmp_path, class_weights, problem_type, extra_columns, match):
    predictor = TabularPredictor(
        label="label", problem_type=problem_type, sample_weight=class_weights, path=str(tmp_path), verbosity=0
    )
    with pytest.raises(ValueError, match=match):
        predictor.fit(_train_data([0, 1]).assign(**extra_columns), hyperparameters={"DUMMY": {}})
