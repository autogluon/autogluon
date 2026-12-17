import hashlib

import numpy as np
import pandas as pd
import pytest

from autogluon.common import FeatureMetadata
from autogluon.features.generators import DropDuplicatesFeatureGenerator


@pytest.mark.parametrize(
    "keep, expected_dropped", [("first", ["B", "E"]), ("last", ["A", "B"]), (False, ["A", "B", "E"])]
)
def test_drop_duplicates_numeric_without_blake2b(monkeypatch, keep, expected_dropped):
    def disabled_blake2b(*args, **kwargs):
        raise ValueError("BLAKE2b is unavailable in FIPS mode")

    monkeypatch.setattr(hashlib, "blake2b", disabled_blake2b)
    df = pd.DataFrame(
        {
            "A": [0.0, 1.0, np.nan, 3.0, 4.0],
            "B": [-0.0, 1.0, np.nan, 3.0, 4.0],
            "C": [4.0, 1.0, np.nan, 3.0, 0.0],
            "D": [np.nan, 1.0, 0.0, 3.0, 4.0],
            "E": [0.0, 1.0, np.nan, 3.0, 4.0],
        }
    )

    assert DropDuplicatesFeatureGenerator._drop_duplicate_features_numeric(df, keep=keep) == expected_dropped


@pytest.mark.parametrize("dtype", ["int64", "uint64", "Int64", "UInt64"])
@pytest.mark.parametrize(
    "keep, expected",
    [("first", ["a_copy", "b_copy"]), ("last", ["a", "b"]), (False, ["a", "a_copy", "b", "b_copy"])],
)
def test_drop_duplicates_preserves_large_integers(dtype, keep, expected):
    # The two columns have identical float64 representations, but different integer values.
    a = pd.Series([2**53, 2**53 + 4], dtype=dtype)
    b = pd.Series([2**53 + 1, 2**53 + 5], dtype=dtype)
    if dtype in ["Int64", "UInt64"]:
        a.iloc[1] = pd.NA
        b.iloc[1] = pd.NA
    X = pd.DataFrame({"a": a, "b": b, "a_copy": a, "b_copy": b})

    dropped = DropDuplicatesFeatureGenerator._drop_duplicate_features_numeric(X, keep=keep)

    assert dropped == expected


@pytest.mark.parametrize("dtype", ["int64", "uint64", "Int64", "UInt64"])
def test_drop_duplicates_integer_float_equality(dtype):
    X = pd.DataFrame(
        {
            "exact": pd.Series([2**53, 2**53 + 4], dtype=dtype),
            "rounded": pd.Series([2**53 + 1, 2**53 + 5], dtype=dtype),
            "float": [float(2**53), float(2**53 + 4)],
        }
    )

    assert DropDuplicatesFeatureGenerator._drop_duplicate_features_numeric(X) == ["float"]


def test_drop_duplicates_signed_unsigned_limits():
    largest_signed = np.iinfo(np.int64).max
    largest_unsigned = np.iinfo(np.uint64).max
    X = pd.DataFrame(
        {
            "signed": pd.Series([largest_signed, largest_signed - 1], dtype="int64"),
            "same_unsigned": pd.Series([largest_signed, largest_signed - 1], dtype="uint64"),
            "above_signed": pd.Series([largest_signed + 1, largest_signed + 2], dtype="uint64"),
            "rounded_float": [float(largest_signed), float(largest_signed)],
            "unsigned": pd.Series([largest_unsigned, largest_unsigned - 1], dtype="uint64"),
            "unsigned_other": pd.Series([largest_unsigned - 2, largest_unsigned - 3], dtype="uint64"),
        }
    )

    assert DropDuplicatesFeatureGenerator._drop_duplicate_features_numeric(X) == ["same_unsigned"]


def test_drop_duplicates_negative_integer_limit():
    smallest = np.iinfo(np.int64).min
    X = pd.DataFrame(
        {
            "a": pd.Series([smallest, smallest + 1], dtype="int64"),
            "b": pd.Series([smallest + 1, smallest + 2], dtype="int64"),
            "rounded_float": [float(smallest), float(smallest)],
        }
    )

    assert DropDuplicatesFeatureGenerator._drop_duplicate_features_numeric(X) == []


def test_drop_duplicates_nullable_numeric_missing_values():
    X = pd.DataFrame(
        {
            "nullable_int": pd.Series([1, pd.NA, 3], dtype="Int64"),
            "nullable_float": pd.Series([1, pd.NA, 3], dtype="Float64"),
            "float": [1.0, np.nan, 3.0],
            "different_missing": [1.0, 3.0, np.nan],
        }
    )

    assert DropDuplicatesFeatureGenerator._drop_duplicate_features_numeric(X) == ["nullable_float", "float"]


def test_drop_duplicates_feature_generator(generator_helper, data_helper):
    # Given
    input_data = data_helper.generate_multi_feature_full()

    generator = DropDuplicatesFeatureGenerator()

    og_feature_metadata_in = FeatureMetadata.from_df(input_data).to_dict(inverse=True)

    expected_og_feature_metadata_in = {
        ("category", ()): ["cat"],
        ("datetime", ()): ["datetime"],
        ("float", ()): ["float"],
        ("int", ()): ["int_bool", "int"],
        ("object", ()): ["obj"],
        ("object", ("datetime_as_object",)): ["datetime_as_object"],
        ("object", ("text",)): ["text"],
    }

    assert expected_og_feature_metadata_in == og_feature_metadata_in

    expected_feature_metadata_in_full = {
        ("category", ()): ["cat"],
        ("datetime", ()): ["datetime"],
        ("float", ()): ["float"],
        ("int", ()): ["int_bool", "int"],
        ("object", ()): ["obj"],
        ("object", ("datetime_as_object",)): ["datetime_as_object"],
        ("object", ("text",)): ["text"],
    }

    expected_feature_metadata_full = {
        ("category", ()): ["cat"],
        ("datetime", ()): ["datetime"],
        ("float", ()): ["float"],
        ("int", ()): ["int_bool", "int"],
        ("object", ()): ["obj"],
        ("object", ("datetime_as_object",)): ["datetime_as_object"],
        ("object", ("text",)): ["text"],
    }

    # When
    generator_helper.fit_transform_assert(
        input_data=input_data,
        generator=generator,
        expected_feature_metadata_in_full=expected_feature_metadata_in_full,
        expected_feature_metadata_full=expected_feature_metadata_full,
    )


def test_drop_duplicates_feature_generator_with_dupes(generator_helper, data_helper):
    # Given
    input_data = data_helper.generate_duplicate()

    generator = DropDuplicatesFeatureGenerator()

    og_feature_metadata_in = FeatureMetadata.from_df(input_data).to_dict(inverse=True)

    expected_og_feature_metadata_in = {
        ("category", ()): ["cat"],
        ("datetime", ()): ["datetime"],
        ("float", ()): ["float"],
        ("int", ()): [
            "int_bool",
            "int",
            "int_bool_dup_1",
            "int_bool_dup_2",
            "int_bool_dup_3",
            "int_bool_dup_4",
            "int_bool_dup_5",
            "int_bool_dup_6",
            "int_bool_dup_7",
            "int_bool_dup_8",
            "int_bool_dup_9",
            "int_bool_dup_10",
            "int_bool_dup_11",
            "int_bool_dup_12",
            "int_bool_dup_13",
            "int_bool_dup_14",
            "int_bool_dup_15",
            "int_bool_dup_16",
            "int_bool_dup_17",
            "int_bool_dup_18",
            "int_bool_dup_19",
            "int_bool_dup_20",
            "int_bool_dup_final",
        ],
        ("object", ()): ["cat_useless", "obj"],
        ("object", ("datetime_as_object",)): ["datetime_as_object"],
        ("object", ("text",)): ["text"],
    }

    assert expected_og_feature_metadata_in == og_feature_metadata_in

    expected_feature_metadata_in_full = {
        ("category", ()): ["cat"],
        ("datetime", ()): ["datetime"],
        ("float", ()): ["float"],
        ("int", ()): ["int_bool", "int"],
        ("object", ()): ["cat_useless", "obj"],
        ("object", ("datetime_as_object",)): ["datetime_as_object"],
        ("object", ("text",)): ["text"],
    }

    expected_feature_metadata_full = {
        ("category", ()): ["cat"],
        ("datetime", ()): ["datetime"],
        ("float", ()): ["float"],
        ("int", ()): ["int_bool", "int"],
        ("object", ()): ["cat_useless", "obj"],
        ("object", ("datetime_as_object",)): ["datetime_as_object"],
        ("object", ("text",)): ["text"],
    }

    # When
    generator_helper.fit_transform_assert(
        input_data=input_data,
        generator=generator,
        expected_feature_metadata_in_full=expected_feature_metadata_in_full,
        expected_feature_metadata_full=expected_feature_metadata_full,
    )


def test_drop_duplicates_numeric_edge_cases(generator_helper):
    df = pd.DataFrame(
        {
            "A": [0, 1, 2, 3, 4],
            "B": ["0", "1", "2", "3", "4"],
            "C": [np.nan, 1, 2, 3, 4],
            "D": [np.nan, 1, 2, 3, 4],
            "E": [4, 3, 2, 1, 4],
            "F": [4, 3, 2, 1, 0],
            "G": [4, 3, 2, 1, 4],
            "H": [4.0, 3.0, 2.0, 1.0, 4.0],
            "I": [4.2, 3.6, -4.3, 1.7, 4.2],
            "J": [4.2, 3.6, -4.3, 1.7, 4.2],
        }
    )

    feature_generator = DropDuplicatesFeatureGenerator()
    feature_metadata_in = FeatureMetadata.from_df(df)

    # Drop D because C and D are identical and both numerical, and C comes earlier
    # Drop G and H because E and G are identical and both numerical, and G comes earlier
    # Drop J because I and J are identical and both numerical, and I comes earlier
    expected_dropped_1 = ["D", "G", "H", "J"]
    actual_dropped_1 = feature_generator._drop_duplicate_features(X=df, feature_metadata_in=feature_metadata_in)
    assert expected_dropped_1 == actual_dropped_1

    og_feature_metadata_in = FeatureMetadata.from_df(df).to_dict(inverse=True)

    expected_og_feature_metadata_in = {
        ("float", ()): ["C", "D", "H", "I", "J"],
        ("int", ()): ["A", "E", "F", "G"],
        ("object", ()): ["B"],
    }

    assert expected_og_feature_metadata_in == og_feature_metadata_in

    expected_feature_metadata_in_full = {
        ("float", ()): ["C", "I"],
        ("int", ()): ["A", "E", "F"],
        ("object", ()): ["B"],
    }

    expected_feature_metadata_full = {("float", ()): ["C", "I"], ("int", ()): ["A", "E", "F"], ("object", ()): ["B"]}

    # When
    output_data = generator_helper.fit_transform_assert(
        input_data=df,
        generator=feature_generator,
        expected_feature_metadata_in_full=expected_feature_metadata_in_full,
        expected_feature_metadata_full=expected_feature_metadata_full,
    )

    for removed_feature in expected_dropped_1:
        assert removed_feature not in output_data.columns


def test_drop_duplicates_category_edge_cases():
    df = pd.DataFrame(
        {
            "A": [0, 1, 2, 3, 4],
            "B": [0, 3, "b", 4, np.nan],
            "C": ["a", "b", 3, "d", "e"],
            "D": [0, 3, "b", 4, np.nan],
            "E": [5, np.nan, "b", 4, 3],
            "F": [4, 3, 2, 1, 0],
            "G": [4, 3, 2, 1, 4],
        }
    )
    feature_generator = DropDuplicatesFeatureGenerator()
    feature_metadata_in = FeatureMetadata.from_df(df)

    # Drop D because B and D are identical with same dtype, and B comes earlier
    expected_dropped_1 = ["D"]
    actual_dropped_1 = feature_generator._drop_duplicate_features(X=df, feature_metadata_in=feature_metadata_in)
    assert expected_dropped_1 == actual_dropped_1

    df2 = pd.DataFrame(
        {
            "A": [0, 1, 2, 3, 4],
            "D": [0, 3, "b", 4, np.nan],
            "C": ["a", "b", 3, "d", "e"],
            "B": [0, 3, "b", 4, np.nan],
            "E": [5, np.nan, "b", 4, 3],
            "F": [4, 3, 2, 1, 0],
            "G": [4, 3, 2, 1, 4],
        }
    )
    feature_metadata_in2 = FeatureMetadata.from_df(df2)
    # Drop B because B and D are identical with same dtype, and D comes earlier
    expected_dropped_2 = ["B"]
    actual_dropped_2 = feature_generator._drop_duplicate_features(X=df2, feature_metadata_in=feature_metadata_in2)
    assert expected_dropped_2 == actual_dropped_2

    df["D"] = df["D"].astype("category")
    feature_metadata_in = FeatureMetadata.from_df(df)

    # Drop nothing because even though B and D have same values, they aren't the same dtype and thus aren't safe to drop.
    expected_dropped_3 = []
    actual_dropped_3 = feature_generator._drop_duplicate_features(X=df, feature_metadata_in=feature_metadata_in)
    assert expected_dropped_3 == actual_dropped_3

    df["B"] = df["B"].astype("category")
    feature_metadata_in = FeatureMetadata.from_df(df)

    # Drop D because B and D are identical with same dtype, and B comes earlier
    expected_dropped_4 = ["D"]
    actual_dropped_4 = feature_generator._drop_duplicate_features(X=df, feature_metadata_in=feature_metadata_in)
    assert expected_dropped_4 == actual_dropped_4

    df["E"] = df["E"].astype("category")
    feature_metadata_in = FeatureMetadata.from_df(df)

    # Drop D and E because B and D are identical with same dtype, and B comes earlier, and E is functionally identical and comes later
    expected_dropped_5 = ["D", "E"]
    actual_dropped_5 = feature_generator._drop_duplicate_features(X=df, feature_metadata_in=feature_metadata_in)
    assert expected_dropped_5 == actual_dropped_5

    # Make everything category type
    df["A"] = df["A"].astype("category")
    df["C"] = df["C"].astype("category")
    df["F"] = df["F"].astype("category")
    df["G"] = df["G"].astype("category")
    feature_metadata_in = FeatureMetadata.from_df(df)

    # Drop all except A and G, because all others are equal to A functionally
    expected_dropped_6 = ["B", "C", "D", "E", "F"]
    actual_dropped_6 = feature_generator._drop_duplicate_features(X=df, feature_metadata_in=feature_metadata_in)
    assert expected_dropped_6 == actual_dropped_6

    # Make everything object type
    df = df.astype("object")
    feature_metadata_in = FeatureMetadata.from_df(df)

    # Drop only D, because B and D are identical with same dtype, and B is earlier
    expected_dropped_7 = ["D"]
    actual_dropped_7 = feature_generator._drop_duplicate_features(X=df, feature_metadata_in=feature_metadata_in)
    assert expected_dropped_7 == actual_dropped_7


def test_get_unused_features_generic_matches_reference():
    """The set-based unused-feature walk agrees with the original list-based one on random chains."""
    import random

    from autogluon.features.generators.abstract import AbstractFeatureGenerator

    def reference(feature_links_chain, features_in_list):
        unused_features = []
        unused_features_by_stage = []
        for i, chain in enumerate(reversed(feature_links_chain)):
            stage = len(feature_links_chain) - i
            used_features = set()
            for key in chain.keys():
                new_val = [val for val in chain[key] if val not in unused_features]
                if new_val:
                    used_features.add(key)
            features_in = features_in_list[stage - 1]
            unused_features = [feature for feature in features_in if feature not in used_features]
            unused_features_by_stage.append(unused_features)
        return list(reversed(unused_features_by_stage))

    rng = random.Random(0)
    for _ in range(200):
        n_stages = rng.randint(1, 4)
        features_in_list, chain = [], []
        stage_in = [f"f{i}" for i in range(rng.randint(1, 8))]
        for _stage in range(n_stages):
            stage_out = [f"{f}_o{_stage}" for f in stage_in if rng.random() < 0.7] + [
                f"new{_stage}_{k}" for k in range(rng.randint(0, 2))
            ]
            links = {f: [o for o in stage_out if rng.random() < 0.4] for f in stage_in if rng.random() < 0.9}
            features_in_list.append(list(stage_in))
            chain.append(links)
            stage_in = stage_out
        assert AbstractFeatureGenerator._get_unused_features_generic(chain, features_in_list) == reference(
            chain, features_in_list
        )
