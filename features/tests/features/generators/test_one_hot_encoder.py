import warnings

import numpy as np
import pandas as pd

from autogluon.features.generators import OneHotEncoderFeatureGenerator
from autogluon.features.generators.one_hot_encoder import CatToInt


def test_one_hot_encoder_feature_generator(generator_helper, data_helper):
    # Given
    input_data = data_helper.generate_multi_feature_standard()

    generator = OneHotEncoderFeatureGenerator()

    expected_feature_metadata_in_full = {
        ("category", ()): ["cat"],
        ("int", ()): ["int"],
    }
    expected_feature_metadata_full = {
        ("int", ("bool", "sparse")): [
            "_ohe_0",
            "_ohe_1",
            "_ohe_2",
            "_ohe_3",
            "_ohe_4",
            "_ohe_5",
            "_ohe_6",
            "_ohe_7",
            "_ohe_8",
            "_ohe_9",
            "_ohe_10",
        ]
    }

    expected_output_data_int_0_val = [0, 1, 0, 0, 0, 0, 0, 1, 0]

    # When
    output_data = generator_helper.fit_transform_assert(
        input_data=input_data,
        generator=generator,
        expected_feature_metadata_in_full=expected_feature_metadata_in_full,
        expected_feature_metadata_full=expected_feature_metadata_full,
    )

    # Therefore
    assert len(output_data.columns) == 11
    assert output_data["_ohe_1"].dtype.subtype == np.uint8
    assert list(output_data["_ohe_1"].values) == expected_output_data_int_0_val


def test_one_hot_encoder_feature_generator_advanced(generator_helper, data_helper):
    # Given
    input_data = data_helper.generate_multi_feature_standard()

    generator = OneHotEncoderFeatureGenerator(max_levels=3, sparse=False, dtype=np.uint16)

    expected_feature_metadata_in_full = {
        ("category", ()): ["cat"],
        ("int", ()): ["int"],
    }
    # TODO: improve readability of names when max_levels is specified
    expected_feature_metadata_full = {
        ("int", ("bool",)): ["_ohe_0", "_ohe_1", "_ohe_2", "_ohe_3", "_ohe_4", "_ohe_5", "_ohe_6", "_ohe_7"]
    }

    expected_output_data_int_0_val = [0, 1, 0, 0, 0, 0, 0, 1, 0]

    # When
    output_data = generator_helper.fit_transform_assert(
        input_data=input_data,
        generator=generator,
        expected_feature_metadata_in_full=expected_feature_metadata_in_full,
        expected_feature_metadata_full=expected_feature_metadata_full,
    )

    # Therefore
    assert len(output_data.columns) == 8
    assert output_data["_ohe_0"].dtype == np.uint16
    assert list(output_data["_ohe_0"].values) == expected_output_data_int_0_val


def test_one_hot_encoder_max_levels_preserves_long_string_categories():
    # Lexicographical min ("a") and max ("z") are 1-char strings; longer categories
    # sharing a prefix ("category_1", "category_2", "category_3") must not be truncated
    # to "<U1" and collapsed into a single column.
    train = pd.DataFrame({"item": pd.Categorical(["a", "category_1", "category_2", "category_3", "z"] * 2)})
    generator = OneHotEncoderFeatureGenerator(max_levels=10, sparse=False)
    out = generator.fit_transform(train)
    assert out.shape == (len(train), 5)
    # Each distinct category must have a distinct one-hot row.
    unique_rows = out.iloc[:5].drop_duplicates()
    assert len(unique_rows) == 5


def test_one_hot_encoder_max_levels_unseen_longer_string_not_truncated_at_transform():
    # At transform time, an unseen category sharing a prefix with a training category
    # ("caterpillar" vs "cat") must not be truncated to the training string length.
    train = pd.DataFrame({"animal": pd.Categorical(["cat", "cat", "dog", "dog"])})
    test = pd.DataFrame({"animal": pd.Categorical(["cat", "caterpillar"])})

    generator = OneHotEncoderFeatureGenerator(max_levels=10, sparse=False)
    generator.fit_transform(train)
    out_test = generator.transform(test)

    assert not np.array_equal(out_test.iloc[0].to_numpy(), out_test.iloc[1].to_numpy())
    # Unseen category is mapped to infrequent_val (not in OHE fitted categories -> all zeros).
    assert out_test.iloc[1].sum() == 0


def test_cat_to_int_does_not_truncate_infrequent_sentinel_on_short_test_strings():
    train = pd.DataFrame(
        {
            "cat": pd.Categorical(["a", "a", "b", "b", "c", "d"]),
            "num": pd.Series([0, 1, 2, 3, 4, 1000], dtype=np.int64),
        }
    )
    # Test frame only contains 1-char strings and small ints, while infrequent_val is 1001 (4 chars).
    test = pd.DataFrame(
        {
            "cat": pd.Categorical(["a", "d"]),
            "num": pd.Series([0, 1], dtype=np.int64),
        }
    )
    c2i = CatToInt(max_levels=2)
    c2i.fit(train)
    transformed = c2i.transform(test)
    assert transformed[0, 0] == "a"
    assert transformed[1, 0] == str(c2i.infrequent_val)


def test_cat_to_int_int8_boundary_no_overflow():
    cats = np.array([-128, 0, 127], dtype=np.int8)
    train = pd.DataFrame({"x": pd.Categorical([-128, 0, 127], categories=cats)})
    c2i = CatToInt(max_levels=10)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        c2i.fit(train)
    assert c2i.fillna_val == 128
    assert c2i._dtype == np.int16

    test = pd.DataFrame({"x": pd.Categorical([-128, np.nan, 127], categories=cats)})
    transformed = c2i.transform(test)
    assert transformed[0, 0] == -128
    assert transformed[1, 0] == 128
    assert transformed[2, 0] == 127
