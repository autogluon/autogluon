"""The folds a bag fits at one time are the ones it planned, whatever the CPUs Ray counts."""

from __future__ import annotations

import importlib
import os
import sys
import time

import numpy as np
import pandas as pd
import pytest

from autogluon.core.models import AbstractModel, BaggedEnsembleModel
from autogluon.core.models.ensemble.fold_fitting_strategy import ParallelLocalFoldFittingStrategy


class _Model(AbstractModel):
    def get_minimum_resources(self, **kwargs):
        return {"num_cpus": 1, "num_gpus": 0}

    def _get_default_resources(self):
        return 1, 0


def _strategy(
    *,
    num_cpus: int,
    num_folds_parallel: int,
    num_jobs: int = 8,
    num_gpus: int = 0,
    ag_args_fit: dict | None = None,
    time_limit: float | None = None,
) -> ParallelLocalFoldFittingStrategy:
    pytest.importorskip("ray")
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([10.0, 20.0, 30.0, 40.0])
    model_base = _Model(hyperparameters={"ag_args_fit": ag_args_fit or {}})
    return ParallelLocalFoldFittingStrategy(
        num_jobs=num_jobs,
        num_folds_parallel=num_folds_parallel,
        model_base=model_base,
        model_base_kwargs={},
        bagged_ensemble_model=BaggedEnsembleModel(model_base, hyperparameters={}),
        X=X,
        y=y,
        X_pseudo=None,
        y_pseudo=None,
        sample_weight=None,
        time_start=time.time(),
        time_limit=time_limit,
        models=[],
        oof_pred_proba=np.array([]),
        oof_pred_model_repeats=np.array([]),
        save_folds=True,
        num_cpus=num_cpus,
        num_gpus=num_gpus,
    )


@pytest.mark.parametrize(
    ("num_cpus", "num_folds_parallel", "cpus_per_fold"),
    [(6, 4, 1), (7, 4, 1), (10, 4, 2), (8, 3, 2), (8, 5, 1), (8, 4, 2), (8, 8, 1), (8, 2, 4), (8, 1, 8)],
)
def test_the_folds_at_a_time_are_the_ones_asked_for(num_cpus, num_folds_parallel, cpus_per_fold):
    """A fold gets whole CPUs, so the CPUs hold more folds than were asked for where they do not divide:
    6 CPUs and 4 folds at a time give 1 CPU per fold, and 6 such folds fit the CPUs."""
    strategy = _strategy(num_cpus=num_cpus, num_folds_parallel=num_folds_parallel)
    assert strategy.num_parallel_jobs == num_folds_parallel
    assert strategy.batches == -(-8 // num_folds_parallel)
    assert strategy.resources["num_cpus"] == cpus_per_fold


def test_cpus_given_per_fold_do_not_raise_the_folds_at_a_time():
    """`num_cpus` of a fold, set by the user, says how many CPUs a fold has and not how many folds memory holds."""
    strategy = _strategy(num_cpus=8, num_folds_parallel=2, ag_args_fit={"num_cpus": 1})
    assert strategy.resources["num_cpus"] == 1
    assert strategy.num_parallel_jobs == 2 and strategy.batches == 4
    # and they still lower it: two folds of 4 CPUs fit 8 CPUs
    strategy = _strategy(num_cpus=8, num_folds_parallel=8, ag_args_fit={"num_cpus": 4})
    assert strategy.num_parallel_jobs == 2 and strategy.batches == 4


def test_a_memory_plan_below_the_cpus_given_per_fold_holds(monkeypatch):
    """A bag with 8 CPUs and 1 CPU per fold has CPUs for 8 folds at a time. Where memory holds 2, it fits 2,
    each with the CPU it was given. The parallel fit of the trainer sets the CPUs of a fold in the same way."""
    monkeypatch.setattr(ParallelLocalFoldFittingStrategy, "folds_to_fit_in_parallel_with_mem", lambda self, **_: 2)
    strategy = _strategy(num_cpus=8, num_folds_parallel=8, ag_args_fit={"num_cpus": 1})
    assert strategy.num_parallel_jobs == 2 and strategy.batches == 4
    assert strategy.resources["num_cpus"] == 1 and not strategy._pseudo_sequential


def test_the_memory_of_a_fold_is_estimated_with_the_cpus_of_the_bag(monkeypatch):
    """A fold is fit with no more CPUs than the bag has, whatever the CPUs of the machine are. A model whose
    memory grows with its threads (LightGBM where it renews the leaves of a tree) reads them from the call."""
    seen = []

    def estimate(self, X, **kwargs):
        seen.append((len(X), sorted(kwargs)))
        return 1 if kwargs["num_cpus"] == 6 else 2**60

    monkeypatch.setattr(_Model, "estimate_memory_usage", estimate)
    strategy = _strategy(num_cpus=6, num_folds_parallel=2)
    assert seen == [(4, ["num_cpus", "y"])]
    assert strategy.mem_est_model == 1 and strategy.num_parallel_jobs == 2


def test_gpu_folds_at_a_time_are_the_ones_asked_for():
    strategy = _strategy(num_cpus=6, num_gpus=1, num_folds_parallel=4)
    assert strategy.num_parallel_jobs == 4 and strategy.batches == 2
    assert strategy.resources == {"num_cpus": 1, "num_gpus": 0.25}


def test_a_gpu_share_given_per_fold_does_not_raise_the_folds_at_a_time():
    """Half a GPU per fold on 2 GPUs has room for 4 folds at a time. With 2 asked for, 2 run, and the CPUs
    that were not given per fold are shared among those 2."""
    strategy = _strategy(num_cpus=8, num_gpus=2, num_folds_parallel=2, ag_args_fit={"num_gpus": 0.5})
    assert strategy.num_parallel_jobs == 2 and strategy.batches == 4
    assert strategy.resources == {"num_cpus": 4, "num_gpus": 0.5}
    # CPUs that were given per fold stay as given
    strategy = _strategy(num_cpus=8, num_gpus=2, num_folds_parallel=2, ag_args_fit={"num_gpus": 0.5, "num_cpus": 1})
    assert strategy.num_parallel_jobs == 2 and strategy.resources == {"num_cpus": 1, "num_gpus": 0.5}


def test_the_folds_at_a_time_are_a_whole_number():
    """0.3 of a GPU per fold on 1 GPU is room for 3.33 folds: 3 run at a time, in 6 rounds for 16 folds, and
    the time limit of a fold is planned with those 6."""
    strategy = _strategy(
        num_cpus=8, num_gpus=1, num_folds_parallel=16, num_jobs=16, ag_args_fit={"num_gpus": 0.3}, time_limit=600
    )
    assert strategy.num_parallel_jobs == 3 and isinstance(strategy.num_parallel_jobs, int)
    assert strategy.batches == 6
    assert strategy._get_fold_time_limit() == pytest.approx(600 / 6 * strategy._fold_time_limit_ratio, rel=0.01)


def test_the_time_limit_of_a_fold_is_planned_with_the_folds_at_a_time():
    """6 CPUs hold 6 folds of 1 CPU, which is 2 rounds for 12 folds. With 4 at a time there are 3 rounds, and a
    fold gets the time of one."""
    strategy = _strategy(num_cpus=6, num_folds_parallel=4, num_jobs=12, time_limit=600)
    assert strategy.batches == 3
    assert strategy._get_fold_time_limit() == pytest.approx(600 / 3 * strategy._fold_time_limit_ratio, rel=0.01)


def test_cpus_given_per_fold_of_a_gpu_bag_whose_model_needs_no_gpu():
    """The folds at a time follow from the CPUs where a fold has no GPU share: no division by that share."""
    strategy = _strategy(num_cpus=8, num_gpus=1, num_folds_parallel=8, ag_args_fit={"num_cpus": 2})
    assert strategy.num_parallel_jobs == 4 and strategy.batches == 2
    assert strategy.resources == {"num_cpus": 2, "num_gpus": 0}


class _Ray:
    """A Ray that runs nothing: `wait` returns the fold handed over last, and records how many were out."""

    def __init__(self):
        self.most_at_a_time = 0

    def wait(self, refs, num_returns):
        assert num_returns == 1 and refs
        self.most_at_a_time = max(self.most_at_a_time, len(refs))
        return [refs[-1]], refs[:-1]


def _run(strategy: ParallelLocalFoldFittingStrategy, monkeypatch, *, num_jobs: int = 8) -> tuple[_Ray, list, list]:
    """Run the folds of a bag on a Ray that fits nothing. Returns the Ray, the (task, slot) pairs in the order
    Ray got them, and the tasks in the order they returned."""
    ray, handed, returned = _Ray(), [], []

    def fit(*, task_id, slot, fold_ctx, **kwargs):
        assert fold_ctx == {"fold": task_id}
        handed.append((task_id, slot))
        return f"ref{task_id}"

    def process(finished, unfinished, fold_ctx):
        assert finished == f"ref{fold_ctx['fold']}" and finished not in unfinished
        returned.append(fold_ctx["fold"])

    monkeypatch.setattr(strategy, "ray", ray)
    monkeypatch.setattr(strategy, "_fit", fit)
    monkeypatch.setattr(strategy, "_process_fold_results", process)
    monkeypatch.setattr(strategy, "_update_bagged_ensemble_child_resources", lambda: None)
    monkeypatch.setattr(strategy, "_update_bagged_ensemble_times", lambda: None)
    for fold in range(num_jobs):
        strategy.schedule_fold_model_fit({"fold": fold})
    strategy._run_parallel(None, None, None, None, None, None, None)
    return ray, handed, returned


@pytest.mark.parametrize("num_folds_parallel", [1, 2, 3, 4, 8])
def test_ray_gets_a_fold_when_a_fold_before_it_returned(num_folds_parallel, monkeypatch):
    strategy = _strategy(num_cpus=8, num_folds_parallel=num_folds_parallel)
    ray, handed, returned = _run(strategy, monkeypatch)
    assert ray.most_at_a_time == num_folds_parallel
    assert [task for task, _ in handed] == list(range(8)), "every fold, in its order"
    assert sorted(returned) == list(range(8))


def test_a_fold_runs_in_the_slot_that_came_free(monkeypatch):
    """The GPUs of a fold are those of its slot. The fold handed over last returns first here, so the fold
    after it gets that slot, where going around by task would put it into a slot that is still taken."""
    strategy = _strategy(num_cpus=8, num_folds_parallel=2, num_jobs=4)
    _, handed, returned = _run(strategy, monkeypatch, num_jobs=4)
    assert handed == [(0, 0), (1, 1), (2, 1), (3, 1)]
    assert returned == [1, 2, 3, 0]


class _RemoteFit:
    """Stands in for the Ray remote function of a fold: records what a fold was handed over with."""

    def __init__(self):
        self.folds = []

    def options(self, **options):
        self._options = options
        return self

    def remote(self, **kwargs):
        self.folds.append({"task_id": kwargs["task_id"], "gpus": kwargs["task_gpu_ids"], "options": self._options})
        return f"ref{kwargs['task_id']}"


class _RayWithPlacement(_Ray):
    """What `_fit` asks of Ray next to `wait`: an object store and the placement of the bag."""

    class util:
        class scheduling_strategies:
            @staticmethod
            def PlacementGroupSchedulingStrategy(placement_group):
                return placement_group

        @staticmethod
        def get_current_placement_group():
            return None

    @staticmethod
    def put(value):
        return value


def _fold_ctx(fold: int, num_folds: int) -> dict:
    return {
        "fold": (np.array([0, 1]), np.array([2, 3])),
        "folds_finished": fold,
        "folds_left": num_folds - fold,
        "folds_to_fit": num_folds,
        "is_last_fold": fold == num_folds - 1,
        "model_name_suffix": f"S1F{fold + 1}",
        "random_seed": fold,
    }


@pytest.mark.parametrize(
    ("ag_args_fit", "gpus_by_fold"),
    [
        # a whole GPU per fold: the fold that takes over a slot takes over its GPU
        ({}, [[0], [1], [1], [1]]),
        # two folds on each GPU, four at a time: the same, with the slots of both GPUs
        ({"num_gpus": 0.5}, [[0], [0], [1], [1], [1], [1], [1], [1]]),
    ],
)
def test_a_fold_gets_the_gpus_of_the_slot_that_came_free(ag_args_fit, gpus_by_fold, monkeypatch):
    """Through the hand-over itself, with folds that return out of their order: the fold handed over last
    returns first, so every later fold runs in the last slot while the folds before it still hold theirs.
    Going around by task puts fold 2 of the first case on GPU 0, which fold 0 still holds."""
    num_folds = len(gpus_by_fold)
    strategy = _strategy(
        num_cpus=8, num_gpus=2, num_folds_parallel=num_folds // 2, num_jobs=num_folds, ag_args_fit=ag_args_fit
    )
    assert strategy.num_parallel_jobs == num_folds // 2
    remote_fit, returned = _RemoteFit(), []
    monkeypatch.setattr(strategy, "ray", _RayWithPlacement())
    monkeypatch.setattr(strategy, "_ray_fit", remote_fit)
    monkeypatch.setattr(
        strategy, "_process_fold_results", lambda finished, unfinished, fold_ctx: returned.append(finished)
    )
    monkeypatch.setattr(strategy, "_update_bagged_ensemble_child_resources", lambda: None)
    monkeypatch.setattr(strategy, "_update_bagged_ensemble_times", lambda: None)
    for fold in range(num_folds):
        strategy.schedule_fold_model_fit(_fold_ctx(fold, num_folds))
    strategy._run_parallel(None, None, None, None, None, None, None)
    assert [fold["task_id"] for fold in remote_fit.folds] == list(range(num_folds))
    assert [fold["gpus"] for fold in remote_fit.folds] == gpus_by_fold
    assert all(fold["options"]["num_gpus"] == strategy.resources["num_gpus"] for fold in remote_fit.folds)
    assert len(returned) == num_folds


def test_no_fold_is_handed_over_after_one_failed(monkeypatch):
    strategy = _strategy(num_cpus=8, num_folds_parallel=2)
    handed = []

    def fit(*, task_id, **kwargs):
        handed.append(task_id)
        return f"ref{task_id}"

    def process(finished, unfinished, fold_ctx):
        raise MemoryError

    monkeypatch.setattr(strategy, "ray", _Ray())
    monkeypatch.setattr(strategy, "_fit", fit)
    monkeypatch.setattr(strategy, "_process_fold_results", process)
    for fold in range(8):
        strategy.schedule_fold_model_fit({"fold": fold})
    with pytest.raises(MemoryError):
        strategy._run_parallel(None, None, None, None, None, None, None)
    assert handed == [0, 1]


_SLOW_MODEL = '''
import os
import time
import uuid

from sklearn.dummy import DummyRegressor

from autogluon.core.models import AbstractModel


class SlowModel(AbstractModel):
    """A model whose fit takes two seconds and writes when it ran into the folder of its hyperparameters."""

    def _fit(self, X, y, **kwargs):
        start = time.time()
        time.sleep(2.0)
        self.model = DummyRegressor().fit(X, y)
        with open(os.path.join(self.params["log_dir"], uuid.uuid4().hex), "w") as file:
            file.write(f"{start} {time.time()}")

    def _get_default_resources(self):
        return 1, 0

    def get_minimum_resources(self, **kwargs):
        return {"num_cpus": 1, "num_gpus": 0}
'''


def test_a_bag_on_a_ray_with_more_cpus_fits_the_planned_folds_at_a_time(tmp_path, monkeypatch):
    """A Ray that was started with every CPU of the machine, as a user's own `ray.init()` does, has room for all
    four folds of a bag that was given 2 CPUs. The bag still fits two at a time."""
    ray = pytest.importorskip("ray")
    if ray.is_initialized():
        # The test needs a Ray with more CPUs than the bag has and with workers that can import the model, so
        # it shuts down one that an earlier test left running and starts its own (`address="local"`: not a
        # cluster that `RAY_ADDRESS` or a head node on this machine points at).
        ray.shutdown()
    # the fold workers import the model's class and pickle the fitted model, so it is in a module they can import
    module_dir = tmp_path / "module"
    module_dir.mkdir()
    (module_dir / "slow_fold_model.py").write_text(_SLOW_MODEL)
    monkeypatch.syspath_prepend(str(module_dir))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, [str(module_dir), os.environ.get("PYTHONPATH")])))
    slow_fold_model = importlib.import_module("slow_fold_model")
    log_dir = tmp_path / "fits"
    log_dir.mkdir()
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(80, 3)), columns=list("abc"))
    y = pd.Series(rng.normal(size=80))
    try:
        ray.init(address="local", num_cpus=8, log_to_driver=False, logging_level="ERROR")
        bag = BaggedEnsembleModel(
            slow_fold_model.SlowModel(
                path=str(tmp_path / "child"), name="slow", hyperparameters={"log_dir": str(log_dir)}
            ),
            path=str(tmp_path / "bag"),
            name="slow_BAG",
            hyperparameters={"fold_fitting_strategy": "parallel_local", "num_folds_parallel": 2},
        )
        bag.fit(X=X, y=y, k_fold=4, num_cpus=2, num_gpus=0)
    finally:
        ray.shutdown()
        sys.modules.pop("slow_fold_model", None)
    spans = sorted(tuple(map(float, file.read_text().split())) for file in log_dir.iterdir())
    assert len(spans) == 4
    most = max(sum(start <= at < end for start, end in spans) for at, _ in spans)
    # Four at a time without the limit. Two when both workers are up at the same time, which a loaded machine
    # does not promise, so only the limit is asserted here; that both slots are used is asserted above.
    assert most <= 2
