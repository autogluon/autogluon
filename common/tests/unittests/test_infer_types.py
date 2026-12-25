import numpy as np
import pandas as pd
import pytest

from autogluon.common.features.infer_types import get_bool_true_val


@pytest.mark.parametrize(
    "uniques,expected",
    [
        (np.array([0, 1]), 1),
        (np.array([1, 0]), 1),  # reversed order, still sorted
        (np.array(["no", "yes"]), "yes"),
        (pd.Index([0, 1]), 1),
    ],
)
def test_when_sortable_uniques_then_returns_sorted_second_value(uniques, expected):
    assert get_bool_true_val(uniques) == expected


def test_when_numpy_array_with_nan_then_nan_not_chosen_as_true():
    uniques = np.array([1.0, np.nan])
    assert get_bool_true_val(uniques) == 1.0


@pytest.mark.parametrize(
    "series",
    [
        pd.Series([1, 0, 1, 0], dtype="category"),
        pd.Series(["yes", "no", "yes", "no"], dtype="category"),
    ],
)
def test_when_pandas_categorical_then_no_attribute_error(series):
    """Regression test: Categorical objects don't have .sort() method."""
    uniques = series.unique()
    result = get_bool_true_val(uniques)
    assert result in list(series.unique())


@pytest.mark.parametrize(
    "series,expected",
    [
        (pd.Series(["yes", None], dtype="string"), "yes"),
        (pd.Series([True, None], dtype="boolean"), True),
        (pd.Series([1, None], dtype="Int64"), 1),
        (pd.Series([1.5, None], dtype="Float64"), 1.5),
    ],
)
def test_when_nullable_dtype_with_pd_na_then_na_not_chosen_as_true(series, expected):
    """Regression test: pd.NA must not be chosen as the True value, and must not raise.

    np.isnan(pd.NA) returns pd.NA instead of raising, so `if is_nan:` raised
    "TypeError: boolean value of NA is ambiguous" for any nullable-dtype column whose two unique
    values include pd.NA (e.g. a `string` column holding one value plus nulls).
    """
    uniques = series.unique()
    assert len(uniques) == 2
    assert get_bool_true_val(uniques) == expected


@pytest.mark.parametrize(
    ("series", "expected"),
    [
        (pd.Series([1, 2, 3]), "int"),
        (pd.Series([1.0, np.nan]), "float"),
        (pd.Series(["a", "b"]), "object"),
        (pd.Series(["a", "b"], dtype="string"), "object"),
        (pd.Series(["a", "b"], dtype="category"), "category"),
        (pd.Series([True, False]), "bool"),
        (pd.Series([True, pd.NA], dtype="boolean"), "bool"),
        (pd.Series([1, pd.NA], dtype="Int32"), "int"),
        (pd.Series([2**63 + 1, pd.NA], dtype="UInt64"), "int"),
        (pd.Series([1.5, pd.NA], dtype="Float32"), "float"),
        (pd.Series(pd.to_datetime(["2020-01-01", "2020-01-02"])), "datetime"),
        (pd.Series(pd.arrays.SparseArray([0, 1, 0])), "int"),
    ],
)
def test_get_type_family_raw_is_stable_across_repeated_calls(series, expected):
    from autogluon.common.features.infer_types import get_type_family_raw

    assert get_type_family_raw(series.dtype) == expected
    assert get_type_family_raw(series.dtype) == expected
    # a categorical with other categories is a different dtype and must not hit a stale entry
    other = pd.Series([1, 2], dtype="category")
    assert get_type_family_raw(other.dtype) == "category"


@pytest.mark.parametrize(
    ("series", "expected"),
    [
        (pd.Series([np.nan, np.nan]), False),  # all missing, float
        (pd.Series([None, None], dtype=object), False),  # all missing, object
        (pd.Series([1.5, 2.5]), False),
        (pd.Series(["2020-01-01", "2020-01-02", "2020-01-03"]), True),
        (pd.Series(["184", "822828", "20170206"]), False),
        (pd.Series(["a", "b", "c"]), False),
    ],
)
def test_check_if_datetime_as_object_feature(series, expected):
    from autogluon.common.features.infer_types import check_if_datetime_as_object_feature

    assert check_if_datetime_as_object_feature(series) is expected


def test_get_type_map_real_names():
    from autogluon.common.features.infer_types import get_type_map_real

    df = pd.DataFrame(
        {
            "i": [1, 2],
            "f": [1.0, 2.0],
            "b": [True, False],
            "o": ["a", "b"],
            "s": pd.Series(["a", "b"], dtype="string"),
            "c": pd.Series(["a", "b"], dtype="category"),
            "d": pd.to_datetime(["2020-01-01", "2020-01-02"]),
            "sp": pd.arrays.SparseArray([0, 1]),
        }
    )
    expected = {column: dtype.name for column, dtype in df.dtypes.items()}
    assert get_type_map_real(df) == expected
    assert get_type_map_real(df) == expected


def test_get_type_map_special_matches_per_column_check():
    from autogluon.common.features.infer_types import get_type_map_special, get_types_special

    df = pd.DataFrame(
        {
            "i": [1, 2, 3],
            "f": [1.0, np.nan, 3.0],
            "b": [True, False, True],
            "dt_obj": ["2020-01-01", "2020-01-02", "2020-01-03"],
            "text": ["one two three four", "five six seven eight", "nine ten eleven twelve"],
            "cat": pd.Series(["a", "b", "a"], dtype="category"),
            "sp": pd.arrays.SparseArray([0, 1, 0]),
            "sp_obj": pd.arrays.SparseArray(["2020-01-01", "2020-01-02", "2020-01-03"], fill_value=None),
        }
    )
    per_column = {c: get_types_special(df[c]) for c in df.columns}
    assert get_type_map_special(df) == {c: t for c, t in per_column.items() if t}
    assert set(get_type_map_special(df)) == {"dt_obj", "text", "sp", "sp_obj"}
