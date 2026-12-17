"""The memory estimate of LightGBM counts the dense array LightGBM builds from a frame."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from autogluon.common.utils.pandas_utils import get_approximate_df_mem_usage
from autogluon.tabular.models.lgb.lgb_model import LGBModel, dense_conversion_bytes

ROWS = 200


def _frame(**columns: object) -> pd.DataFrame:
    return pd.DataFrame({name: pd.Series(values) for name, values in columns.items()})


def _narrow(dtype: str, n: int = 30) -> dict:
    rng = np.random.default_rng(0)
    return {f"g{i}": rng.integers(0, 3, size=ROWS).astype(dtype) for i in range(n)}


def _category(missing: bool) -> pd.Categorical:
    values = np.random.default_rng(1).integers(0, 5, size=ROWS).astype(object)
    if missing:
        values[0] = None
    return pd.Categorical(values)


FRAMES = {
    "uint8": (_frame(**_narrow("uint8")), 4),
    "bool": (_frame(**_narrow("bool")), 4),
    "uint16": (_frame(**_narrow("uint16")), 4),
    "float32": (_frame(**_narrow("float32")), 4),
    "int32": (_frame(**_narrow("int32")), 8),
    "int64": (_frame(**_narrow("int64")), 8),
    "uint8 and one float64": (_frame(**_narrow("uint8"), f=np.linspace(0, 1, ROWS)), 8),
    "uint8 and a category": (_frame(**_narrow("uint8"), c=_category(missing=False)), 4),
    "uint8 and a category with a missing value": (_frame(**_narrow("uint8"), c=_category(missing=True)), 8),
}


@pytest.mark.parametrize("name", FRAMES)
def test_dense_conversion_bytes_follow_the_dtype_of_the_array(name):
    X, itemsize = FRAMES[name]
    assert dense_conversion_bytes(X) == X.shape[0] * X.shape[1] * (itemsize + 1)


@pytest.mark.parametrize("name", FRAMES)
def test_the_dtype_is_the_one_lightgbm_converts_to(name, monkeypatch):
    lightgbm = pytest.importorskip("lightgbm")
    X, itemsize = FRAMES[name]
    seen = []
    convert = lightgbm.basic._pandas_to_numpy

    def recording(data, target_dtype):
        seen.append(np.dtype(target_dtype))
        return convert(data, target_dtype=target_dtype)

    monkeypatch.setattr(lightgbm.basic, "_pandas_to_numpy", recording)
    y = np.arange(ROWS) % 2
    lightgbm.Dataset(X, label=y).construct()
    assert [dtype.itemsize for dtype in seen] == [itemsize]


def test_a_frame_of_narrow_columns_is_estimated_by_its_dense_array():
    X, _ = FRAMES["uint8 and one float64"]
    data = get_approximate_df_mem_usage(X).sum()
    estimate = LGBModel._estimate_memory_usage_static(X=X)
    without = LGBModel._estimate_memory_usage_common(num_features=X.shape[1], data_mem_usage=data)
    dense = X.shape[0] * X.shape[1] * 9
    assert dense > data * 5.25
    assert estimate - without == pytest.approx(dense - data * 5.25, abs=2)


def test_a_frame_of_float64_columns_keeps_its_estimate():
    X = _frame(**_narrow("float64"))
    estimate = LGBModel._estimate_memory_usage_static(X=X)
    data = get_approximate_df_mem_usage(X).sum()
    assert estimate == LGBModel._estimate_memory_usage_common(num_features=X.shape[1], data_mem_usage=data)


def test_the_estimate_without_a_frame_is_unchanged():
    lite = LGBModel._estimate_memory_usage_static_lite(num_samples=1000, num_features=50)
    assert lite == LGBModel._estimate_memory_usage_common(num_features=50, data_mem_usage=1000 * 50 * 4)
