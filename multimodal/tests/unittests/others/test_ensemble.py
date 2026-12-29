import os
import shutil

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from sklearn import metrics

from autogluon.multimodal import MultiModalPredictor
from autogluon.multimodal.data import MultiModalFeaturePreprocessor
from autogluon.multimodal.learners.ensemble import EnsembleLearner

from ..utils import PetFinderDataset, get_home_dir, verify_predictor_save_load


def test_ensemble_from_scratch():
    dataset = PetFinderDataset()
    metric_name = dataset.metric

    hyperparameters = {
        "learner_names": ["lf_mlp", "lf_clip"],
        "lf_mlp": {
            "model.names": ["ft_transformer", "timm_image", "hf_text", "fusion_mlp"],
            "model.timm_image.train_transforms": ["resize_shorter_side", "center_crop"],
            "env.num_workers": 0,
            "env.num_workers_inference": 0,
            "optim.max_epochs": 1,
        },
        "lf_clip": {
            "model.names": ["ft_transformer", "clip_image", "clip_text", "fusion_mlp"],
            "model.clip_image.data_types": ["image"],
            "model.clip_text.data_types": ["text"],
            "env.num_workers": 0,
            "env.num_workers_inference": 0,
            "optim.max_epochs": 1,
        },
    }
    save_path = os.path.join(get_home_dir(), "outputs", "ensemble")
    if os.path.exists(save_path):
        shutil.rmtree(save_path)
    predictor = MultiModalPredictor(
        label=dataset.label_columns[0],
        problem_type=dataset.problem_type,
        eval_metric=metric_name,
        use_ensemble=True,
        ensemble_mode="one_shot",
    )
    predictor.fit(
        train_data=dataset.train_df,
        hyperparameters=hyperparameters,
        time_limit=20,
        save_path=save_path,
    )
    assert len(predictor._learner._all_learners) == 2
    assert len(predictor._learner._selected_learners) == 2
    score = predictor.evaluate(dataset.test_df)
    verify_predictor_save_load(predictor, dataset.test_df, verify_embedding=False)


def test_ensemble_with_pretrained_predictors():
    dataset = PetFinderDataset()
    metric_name = dataset.metric

    hyperparameters_1 = {
        "model.names": ["ft_transformer", "timm_image", "hf_text", "fusion_mlp"],
        "model.timm_image.train_transforms": ["resize_shorter_side", "center_crop"],
        "env.num_workers": 0,
        "env.num_workers_inference": 0,
        "optim.max_epochs": 1,
    }
    hyperparameters_2 = {
        "model.names": ["ft_transformer", "clip_image", "clip_text", "fusion_mlp"],
        "model.clip_image.data_types": ["image"],
        "model.clip_text.data_types": ["text"],
        "env.num_workers": 0,
        "env.num_workers_inference": 0,
        "optim.max_epochs": 1,
    }

    save_path_1 = os.path.join(get_home_dir(), "outputs", "lf_mlp")
    save_path_2 = os.path.join(get_home_dir(), "outputs", "lf_clip")
    save_path_ensemble = os.path.join(get_home_dir(), "outputs", "ensemble")

    for per_path in [save_path_1, save_path_2, save_path_ensemble]:
        if os.path.exists(per_path):
            shutil.rmtree(per_path)

    predictors = []
    for per_path, per_hparams in zip([save_path_1, save_path_2], [hyperparameters_1, hyperparameters_2]):
        per_predictor = MultiModalPredictor(
            label=dataset.label_columns[0],
            problem_type=dataset.problem_type,
            eval_metric=metric_name,
        )
        per_predictor.fit(
            train_data=dataset.train_df,
            hyperparameters=per_hparams,
            time_limit=20,
            save_path=per_path,
        )
        predictors.append(per_predictor.path)

    ensemble_predictor = MultiModalPredictor(
        label=dataset.label_columns[0],
        problem_type=dataset.problem_type,
        eval_metric=metric_name,
        use_ensemble=True,
        ensemble_mode="one_shot",
    )
    ensemble_predictor.fit(
        train_data=dataset.train_df,
        predictors=predictors,
    )
    assert len(ensemble_predictor._learner._all_learners) == 2
    assert len(ensemble_predictor._learner._selected_learners) == 2
    score = ensemble_predictor.evaluate(dataset.test_df)
    verify_predictor_save_load(ensemble_predictor, dataset.test_df, verify_embedding=False)


@pytest.mark.parametrize(
    "problem_type,metric_name,binary_matrix",
    [
        ("binary", "roc_auc", False),
        ("binary", "log_loss", False),
        ("binary", "log_loss", True),
        ("binary", "accuracy", False),
        ("multiclass", "log_loss", False),
        ("multiclass", "accuracy", False),
        ("regression", "root_mean_squared_error", False),
    ],
)
def test_ensemble_scoring(problem_type, metric_name, binary_matrix, tmp_path):
    # Precomputed member predictions exercise ensemble selection and evaluation
    # without training or downloading any multimodal models.
    if problem_type == "binary":
        labels = np.array([0, 1, 0, 1])
        predictions = [np.array([0.2, 0.7, 0.4, 0.8]), np.array([0.6, 0.9, 0.1, 0.4])]
        if binary_matrix:
            predictions = [np.column_stack((1 - p, p)) for p in predictions]
    elif problem_type == "multiclass":
        labels = np.array([0, 1, 2])
        predictions = [
            np.array([[0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.2, 0.7]]),
            np.array([[0.4, 0.5, 0.1], [0.1, 0.7, 0.2], [0.1, 0.2, 0.7]]),
        ]
    else:
        labels = np.array([0.1, 1.3, 2.5])
        predictions = [np.array([0.2, 1.0, 2.6]), np.array([0.3, 1.2, 2.8])]

    learner = EnsembleLearner(
        label="label", problem_type=problem_type, eval_metric=metric_name, path=str(tmp_path / "ensemble")
    )
    learner._df_preprocessor = MultiModalFeaturePreprocessor(
        config=OmegaConf.create({"pos_label": None, "label": {"numerical_preprocessing": None}}),
        column_types={"label": "numerical" if problem_type == "regression" else "categorical"},
        label_column="label",
    )
    data = pd.DataFrame({"label": labels})
    learner._df_preprocessor.fit(y=data["label"])

    members = ["first", "second"]
    learner._weighted_ensemble, learner._selected_indices = learner.fit_ensemble(
        predictions=predictions, labels=labels, learners=members
    )
    learner._selected_learners = [members[i] for i in learner._selected_indices]
    learner._fit_called = True

    scores = learner.evaluate(data=data, predictions=predictions, labels=labels)
    expected_predictions = dict(zip(members, predictions))
    expected_predictions["ensemble"] = learner._weighted_ensemble.predict_proba(predictions)
    assert scores.keys() == expected_predictions.keys()
    metric = {
        "roc_auc": metrics.roc_auc_score,
        "log_loss": metrics.log_loss,
        "accuracy": metrics.accuracy_score,
        "root_mean_squared_error": metrics.root_mean_squared_error,
    }[metric_name]
    for name, prediction in expected_predictions.items():
        if metric_name == "accuracy":
            prediction = (prediction > 0.5).astype(int) if problem_type == "binary" else prediction.argmax(axis=1)
        assert scores[name] == pytest.approx(metric(labels, prediction))
