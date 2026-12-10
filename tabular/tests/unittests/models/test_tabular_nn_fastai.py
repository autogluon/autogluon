from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import torch
from fastai.callback.core import CancelFitException

from autogluon.tabular.models.fastainn.callbacks import BatchTimeTracker, RecorderLossesAsFloats
from autogluon.tabular.models.fastainn.tabular_nn_fastai import NNFastAiTabularModel
from autogluon.tabular.testing import FitHelper

toy_model_params = {"epochs": 3}


def test_tabular_nn_fastai():
    model_cls = NNFastAiTabularModel
    model_hyperparameters = toy_model_params

    FitHelper.verify_model(
        model_cls=model_cls,
        model_hyperparameters=model_hyperparameters,
        verify_load_wo_cuda=True,
    )


__GET_EPOCHS_NUMBER_CASES = {
    "happy_path": [dict(time_left=45, batch_size=256, epochs="auto"), 2],
    "given negative time return 0 epochs": [dict(time_left=-45, batch_size=256, epochs="auto"), 0],
    "given time for more than default_epochs epochs, return default_epochs": [
        dict(time_left=21 * 31, epochs="auto", batch_size=256, default_epochs=12),
        12,
    ],
    "given time for less than 1 epoch, return 0 epoch": [dict(time_left=10, batch_size=256, epochs="auto"), 0],
    "given no time_left, return default_epochs": [dict(epochs="auto", batch_size=256, default_epochs=14), 14],
    "given there is not enough batches to get min_batches_count, return default_epochs": [
        dict(epochs="auto", time_left=45, batch_size=4096, default_epochs=14),
        14,
    ],
    "given explicit epoch count return specified value": [dict(time_left=45, batch_size=256, epochs=100), 100],
}


@pytest.mark.parametrize("test_input", __GET_EPOCHS_NUMBER_CASES.values(), ids=__GET_EPOCHS_NUMBER_CASES.keys())
def test_get_epochs_number(test_input):
    args, epochs_expected = test_input
    with mock.patch.object(NNFastAiTabularModel, "_measure_batch_times", return_value=1.2732) as mock_method:
        # batches = (4000/256) + 1 = 16
        # est_epoch_time = 16 * 1.2732 = 20.371
        # time_left:45/est_epoch_time:20.371 = 2
        model = NNFastAiTabularModel(path="", name="")
        assert epochs_expected == model._get_epochs_number(4000, min_batches_count=4, **args)
        if "time_left" in args:
            if args.get("epochs", None) == "auto" and args["batch_size"] * 4 <= 4000:
                mock_method.assert_called_with(4)


__GET_BATCH_SIZE_CASES = {
    "given batch size provided return specified value": [dict(bs=111, input_size=400), 111],
    "given batch size larger than dataset use default_batch_size_for_small_inputs": [dict(bs=111, input_size=100), 32],
    "given batch size auto return default_batch_size_for_small_inputs for small datasets": [
        dict(bs="auto", input_size=100),
        32,
    ],
    "given batch size auto return value for small datasets": [dict(bs="auto", input_size=2048), 256],
    "given batch size auto return value for large datasets": [dict(bs="auto", input_size=200000), 512],
}


@pytest.mark.parametrize("test_input", __GET_BATCH_SIZE_CASES.values(), ids=__GET_BATCH_SIZE_CASES.keys())
def test_get_batch_size_with_bs_provided(test_input):
    args, expected_bs = test_input
    bs, input_size = args["bs"], args["input_size"]
    model = NNFastAiTabularModel(path="", name="")
    model.params["bs"] = bs
    x = np.arange(input_size)
    assert expected_bs == model._get_batch_size(x)


def test_BatchTimeTracker():
    with mock.patch.object(BatchTimeTracker, "_time_now") as mock_method:
        mock_method.side_effect = [10, 40]
        iterations_to_complete = 3
        tracker = BatchTimeTracker(batches_to_measure=iterations_to_complete)
        stopped = False
        for i in range(iterations_to_complete + 1):
            try:
                tracker.after_batch()
                if i == iterations_to_complete:
                    raise ValueError("CancelFitException should be raised, but was not")
            except CancelFitException:
                stopped = True
        assert stopped
        assert tracker.batch_measured_time == 10.0


def _recorder_callback(losses, training=True):
    callback = RecorderLossesAsFloats()
    callback.learn = SimpleNamespace(training=training, recorder=SimpleNamespace(losses=losses))
    return callback


def test_RecorderLossesAsFloats_replaces_the_loss_of_the_batch():
    losses = [0.5, torch.tensor(1.25)]
    _recorder_callback(losses).after_batch()
    assert losses == [0.5, 1.25]
    assert all(type(loss) is float for loss in losses)


def test_RecorderLossesAsFloats_leaves_validation_batches_and_an_empty_recorder_alone():
    loss = torch.tensor(1.25)
    losses = [loss]
    _recorder_callback(losses, training=False).after_batch()
    assert losses[0] is loss
    _recorder_callback([]).after_batch()


def test_RecorderLossesAsFloats_leaves_a_loss_that_is_a_float_alone():
    """The recorder appends nothing for a batch without targets, so the callback meets its own float again."""
    losses = [0.5]
    _recorder_callback(losses).after_batch()
    assert losses == [0.5]
    assert type(losses[0]) is float


def test_tabular_nn_fastai_keeps_no_tensor_per_training_batch(tmp_path):
    """A fit on the CPU ends with one float per training batch in the recorder, and no tensor."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(600, 4)), columns=list("abcd"))
    y = pd.Series(X["a"] * 2 + rng.normal(size=600))
    model = NNFastAiTabularModel(
        path=str(tmp_path), name="fastai", problem_type="regression", hyperparameters={"epochs": 2, "bs": 64}
    )
    import fastai.callback.schedule  # noqa: F401  (adds fit_one_cycle to the Learner)
    from fastai.learner import Learner

    # The model validates after its fit, which starts the recorder's lists again, so the losses are read in between.
    losses = []
    fit_one_cycle = Learner.fit_one_cycle

    def fit_and_keep_the_losses(self, *args, **kwargs):
        fit_one_cycle(self, *args, **kwargs)
        losses.extend(self.recorder.losses)

    with mock.patch.object(Learner, "fit_one_cycle", fit_and_keep_the_losses):
        model.fit(X=X[:500], y=y[:500], X_val=X[500:], y_val=y[500:], num_cpus=1, num_gpus=0)
    assert len(losses) == 2 * (500 // 64)
    assert all(type(loss) is float for loss in losses)
