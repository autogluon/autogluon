from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from autogluon.common.features.feature_metadata import FeatureMetadata
from autogluon.core.constants import REGRESSION
from autogluon.tabular.trainer.auto_trainer import AutoTrainer


@pytest.mark.parametrize(
    "time_limit, augment_method, expected_budgets, elapsed",
    [
        (None, "spunge", [None], 6),
        (10, "spunge", [4], 6),
        (6, "spunge", [], 6),
        (2, "spunge", [], 2),
        (0, "spunge", [], 0),
        (0, None, [], 0),
        (10, None, [8], 2),
    ],
)
def test_distill_shares_budget_with_augmentation(
    tmp_path, monkeypatch, time_limit, augment_method, expected_budgets, elapsed
):
    X = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
    y = X["x"].copy()
    trainer = AutoTrainer(
        path=str(tmp_path), problem_type=REGRESSION, feature_metadata=FeatureMetadata.from_df(X), k_fold=2
    )
    clock = 100.0
    budgets = []
    choose = np.random.choice

    def sample(*args, **kwargs):
        nonlocal clock
        # Each row of SPUNGE's perturbation mask takes one simulated second.
        if kwargs.get("replace") is False:
            clock += 1
        return choose(*args, **kwargs)

    def predict(data, model):
        nonlocal clock
        clock += 2
        return data["x"].to_numpy()

    def train(*, time_limit, **kwargs):
        budgets.append(time_limit)
        return []

    monkeypatch.setattr(time, "monotonic", lambda: clock)
    monkeypatch.setattr(np.random, "choice", sample)
    monkeypatch.setattr(trainer, "get_model_names", lambda **kwargs: ["teacher"])
    monkeypatch.setattr(trainer, "predict", predict)
    monkeypatch.setattr(trainer, "train_multi_levels", train)
    monkeypatch.setattr(trainer, "leaderboard", lambda: pd.DataFrame({"model": []}))

    assert (
        trainer.distill(
            X=X,
            y=y,
            X_val=X,
            y_val=y,
            time_limit=time_limit,
            teacher="teacher",
            teacher_preds="hard",
            augment_method=augment_method,
            augment_args={"num_augmented_samples": 4},
            verbosity=4,
        )
        == []
    )

    assert budgets == expected_budgets
    assert clock == 100 + elapsed
    assert trainer.bagged_mode
    assert trainer.verbosity == 2
