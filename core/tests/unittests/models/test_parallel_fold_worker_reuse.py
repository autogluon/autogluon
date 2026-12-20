"""Worker recycling of the parallel fold fitting strategy: fresh processes only where a reused one would leak state."""

import time

import numpy as np
import pandas as pd
import pytest

from autogluon.core.models import AbstractModel, BaggedEnsembleModel, DummyModel
from autogluon.core.models.ensemble import fold_fitting_strategy
from autogluon.core.models.ensemble.fold_fitting_strategy import (
    REUSED_WORKER_MEMORY_LIMIT,
    ParallelFoldFittingStrategy,
    ParallelLocalFoldFittingStrategy,
)


class _Model(AbstractModel):
    def get_minimum_resources(self, **kwargs):
        return {"num_cpus": 1, "num_gpus": 0}

    def _get_default_resources(self):
        return 1, 0


@pytest.fixture(autouse=True)
def _no_carried_memory(monkeypatch):
    """Every test starts as a process that has fitted no bag."""
    monkeypatch.setattr(ParallelFoldFittingStrategy, "_carried_by_workers", 0)


def _strategy(*, num_gpus: int, num_folds_parallel: int, num_jobs: int = 4) -> ParallelLocalFoldFittingStrategy:
    pytest.importorskip("ray")
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([10.0, 20.0, 30.0, 40.0])
    model_base = _Model(hyperparameters={})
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
        time_limit=None,
        models=[],
        oof_pred_proba=np.array([]),
        oof_pred_model_repeats=np.array([]),
        save_folds=True,
        num_cpus=4,
        num_gpus=num_gpus,
    )


def test__cpu_folds_in_parallel__reuse_workers():
    strategy = _strategy(num_gpus=0, num_folds_parallel=4)
    assert strategy.resources["num_gpus"] == 0 and not strategy._pseudo_sequential
    assert strategy._ray_fit._default_options["max_calls"] == 0


def test__gpu_folds__get_a_fresh_worker_each():
    strategy = _strategy(num_gpus=1, num_folds_parallel=4)
    assert strategy.resources["num_gpus"] > 0
    assert strategy._ray_fit._default_options["max_calls"] == 1


def test__pseudo_sequential_folds__get_a_fresh_worker_each():
    strategy = _strategy(num_gpus=0, num_folds_parallel=1)
    assert strategy._pseudo_sequential
    assert strategy._ray_fit._default_options["max_calls"] == 1


def _fold_result(carried_memory: int) -> tuple:
    return ("S1F1", np.array([]), 0.0, 1.0, 0.1, None, None, 1, 0, None, carried_memory)


def _report(strategy, monkeypatch, *carried: int) -> None:
    """The folds of a bag return, each with the memory its worker brought in."""
    monkeypatch.setattr(strategy, "_update_bagged_ensemble", lambda **kwargs: None)
    monkeypatch.setattr(strategy, "ray", type("Ray", (), {"get": staticmethod(lambda ref: ref)}))
    for carried_memory in carried:
        strategy._process_fold_results(_fold_result(carried_memory), [], fold_ctx={})


def test__cpu_folds__exit_workers_that_came_in_heavy(monkeypatch):
    """A reused worker keeps memory of every fold it fitted, so the bag after a heavy one exits its workers,
    and the one after that starts on new workers and reuses them."""
    heavy = REUSED_WORKER_MEMORY_LIMIT + 1
    first = _strategy(num_gpus=0, num_folds_parallel=4)
    assert first._ray_fit._default_options["max_calls"] == 0
    _report(first, monkeypatch, REUSED_WORKER_MEMORY_LIMIT // 4, heavy, REUSED_WORKER_MEMORY_LIMIT // 2)
    assert ParallelFoldFittingStrategy._carried_by_workers == heavy, "the most of the bag"

    second = _strategy(num_gpus=0, num_folds_parallel=4)
    assert second._ray_fit._default_options["max_calls"] == 1, "its folds exit the heavy workers"
    assert ParallelFoldFittingStrategy._carried_by_workers == heavy, "until a fold reports"
    _report(second, monkeypatch, heavy, heavy)  # its folds run on the heavy workers and say so
    assert ParallelFoldFittingStrategy._carried_by_workers == heavy, "workers without a fold are still there"
    second._all_folds_returned()
    assert ParallelFoldFittingStrategy._carried_by_workers == 0, "the workers that reported are gone"

    third = _strategy(num_gpus=0, num_folds_parallel=4)
    assert third._ray_fit._default_options["max_calls"] == 0, "new workers are reused again"
    _report(third, monkeypatch, REUSED_WORKER_MEMORY_LIMIT // 4)
    third._all_folds_returned()
    assert ParallelFoldFittingStrategy._carried_by_workers == REUSED_WORKER_MEMORY_LIMIT // 4, "the last bag counts"


def test__a_bag_that_stops_early__leaves_the_heavy_workers_to_the_next(monkeypatch):
    """A bag that exits its workers and stops before every fold returned (a time limit) did not reach every
    heavy worker, so the next bag exits its workers too."""
    heavy = REUSED_WORKER_MEMORY_LIMIT + 1
    ParallelFoldFittingStrategy._carried_by_workers = heavy
    stopped = _strategy(num_gpus=0, num_folds_parallel=4)
    _report(stopped, monkeypatch, heavy)  # one fold returned, then the bag raised
    assert _strategy(num_gpus=0, num_folds_parallel=4)._ray_fit._default_options["max_calls"] == 1


def test__folds_with_a_worker_each__leave_nothing_carried(monkeypatch):
    """GPU folds exit their workers for their own reasons, so what they brought in is gone with them."""
    strategy = _strategy(num_gpus=1, num_folds_parallel=4)
    _report(strategy, monkeypatch, REUSED_WORKER_MEMORY_LIMIT + 1)
    strategy._all_folds_returned()
    assert ParallelFoldFittingStrategy._carried_by_workers == 0
    assert _strategy(num_gpus=0, num_folds_parallel=4)._ray_fit._default_options["max_calls"] == 0


def test__a_bag_without_a_fold__keeps_what_the_last_bag_reported():
    ParallelFoldFittingStrategy._carried_by_workers = REUSED_WORKER_MEMORY_LIMIT + 1
    _strategy(num_gpus=0, num_folds_parallel=4)  # skipped before a fold returned
    assert _strategy(num_gpus=0, num_folds_parallel=4)._ray_fit._default_options["max_calls"] == 1


def test__own_memory__leaves_out_shared_pages():
    import psutil

    info = psutil.Process().memory_info()
    own = fold_fitting_strategy._own_memory()
    assert 0 < own <= info.rss
    if hasattr(info, "shared"):
        assert own < info.rss, "the pages of libraries are shared"


def test__reused_workers_are_exited_over_real_bags(monkeypatch, tmp_path):
    """Four bags on real Ray workers. With a limit of zero every worker counts as heavy, so a bag that reused
    its workers is followed by one with a fresh process per fold, and that one by a bag that reuses again."""
    ray = pytest.importorskip("ray")
    monkeypatch.setattr(fold_fitting_strategy, "REUSED_WORKER_MEMORY_LIMIT", 0)
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
    y = pd.Series((X["a"] > 0).astype(int))
    calls, carried = [], []
    original = ParallelFoldFittingStrategy._make_ray_fit

    def recorded(self):
        remote = original(self)
        calls.append(remote._default_options["max_calls"])
        return remote

    monkeypatch.setattr(ParallelFoldFittingStrategy, "_make_ray_fit", recorded)
    started_here = not ray.is_initialized()
    try:
        for name in ("first", "second", "third", "fourth"):
            bag = BaggedEnsembleModel(
                DummyModel(path=str(tmp_path / name), name=name, problem_type="binary", eval_metric="accuracy"),
                hyperparameters={"fold_fitting_strategy": "parallel_local"},
                path=str(tmp_path / name),
                name=f"{name}_BAG",
            )
            bag.fit(X=X, y=y, k_fold=4, num_cpus=4, num_gpus=0)
            carried.append(ParallelFoldFittingStrategy._carried_by_workers)
    finally:
        if started_here and ray.is_initialized():
            ray.shutdown()
    assert calls == [0, 1, 0, 1], "a bag exits the workers that came in heavy, and the next one reuses new ones"
    assert carried[0] > 0 and carried[2] > 0, "each fold reports what its worker brought in"
    assert carried[1] == 0 and carried[3] == 0, "workers that exit carry nothing into the next bag"
