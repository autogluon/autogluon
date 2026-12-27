import numpy as np
import pandas as pd
import pytest

from autogluon.features.generators import OOFTargetEncodingFeatureGenerator

can_transform_on_train = False


def _assert_all_between(series: pd.Series, low: float, high: float):
    assert ((series >= low) & (series <= high)).all()


def test_oof_target_encoding_regression(generator_helper, data_helper):
    # Given
    X = data_helper.generate_multi_feature_standard()
    # Simple regression target
    y = pd.Series([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])

    generator = OOFTargetEncodingFeatureGenerator(
        target_type="regression",
        keep_original=False,
        n_splits=3,
        alpha=10.0,
        random_state=0,
    )

    # When
    X_out = generator_helper.fit_transform_assert(
        input_data=X,
        generator=generator,
        y=y,
        can_transform_on_train=can_transform_on_train,
    )

    # Then
    assert generator.is_fit()
    # Categorical columns detected
    assert generator.cols_ == ["obj", "cat"]
    assert set(generator.passthrough_cols_) == set()

    expected_encoded_cols = ["obj__te", "cat__te"]
    expected_columns = generator.passthrough_cols_ + expected_encoded_cols
    assert list(X_out.columns) == expected_columns

    # Original categorical features removed
    assert "obj" not in X_out.columns
    assert "cat" not in X_out.columns

    # Encoded columns are float and non-null
    for col in expected_encoded_cols:
        assert np.issubdtype(X_out[col].dtype, np.floating)
        assert not X_out[col].isna().any()

    # Encoded values between min/max of target
    y_min, y_max = float(y.min()), float(y.max())
    for col in expected_encoded_cols:
        _assert_all_between(X_out[col], y_min, y_max)

    # FeatureMetadata: in = original features, out = transformed features
    fm_in = generator.feature_metadata_in
    fm_out = generator.feature_metadata
    assert set(fm_in.get_features()) == {"cat", "obj"}
    assert set(fm_out.get_features()) == set(X_out.columns)
    for col in expected_encoded_cols:
        assert fm_out.get_feature_type_raw(col) == "float"


def test_oof_target_encoding_binary(generator_helper, data_helper):
    # Given
    X = data_helper.generate_multi_feature_standard()
    y = pd.Series([0, 1, 0, 1, 0, 1, 0, 1, 0])

    generator = OOFTargetEncodingFeatureGenerator(
        target_type="binary",
        keep_original=False,
        n_splits=3,
        alpha=5.0,
        random_state=1,
    )

    # When
    X_out = generator_helper.fit_transform_assert(
        input_data=X,
        generator=generator,
        y=y,
        can_transform_on_train=can_transform_on_train,
    )

    # Then
    assert generator.is_fit()
    assert generator.cols_ == ["obj", "cat"]
    assert set(generator.passthrough_cols_) == set()

    expected_encoded_cols = ["obj__te", "cat__te"]
    expected_columns = generator.passthrough_cols_ + expected_encoded_cols
    assert list(X_out.columns) == expected_columns

    # classes_ must have exactly 2 classes
    assert hasattr(generator, "classes_")
    assert len(generator.classes_) == 2
    assert set(generator.classes_) == {0, 1}

    # Encoded values are probabilities in [0, 1]
    for col in expected_encoded_cols:
        _assert_all_between(X_out[col], 0.0, 1.0)


def test_oof_target_encoding_binary_raises_if_more_than_two_classes(data_helper):
    # Given
    X = data_helper.generate_multi_feature_standard()
    # 3 unique classes but target_type="binary"
    y = pd.Series([0, 1, 2, 0, 1, 2, 0, 1, 2])

    generator = OOFTargetEncodingFeatureGenerator(
        target_type="binary",
        keep_original=False,
        n_splits=3,
        alpha=5.0,
        random_state=1,
    )

    # Then
    with pytest.raises(AssertionError):
        generator.fit_transform(X, y=y)


def test_oof_target_encoding_multiclass(generator_helper, data_helper):
    # Given
    X = data_helper.generate_multi_feature_standard()
    # 3-class labels
    y = pd.Series([0, 1, 2, 0, 1, 2, 0, 1, 2])

    generator = OOFTargetEncodingFeatureGenerator(
        target_type="multiclass",
        keep_original=False,
        n_splits=3,
        alpha=5.0,
        random_state=2,
    )

    # When
    X_out = generator_helper.fit_transform_assert(
        input_data=X,
        generator=generator,
        y=y,
        can_transform_on_train=can_transform_on_train,
    )

    # Then
    assert generator.is_fit()
    assert generator.cols_ == ["obj", "cat"]
    assert set(generator.passthrough_cols_) == set()

    n_classes = len(np.unique(y))
    expected_encoded_cols = [
        "obj__te_class0",
        "obj__te_class1",
        "obj__te_class2",
        "cat__te_class0",
        "cat__te_class1",
        "cat__te_class2",
    ]
    assert len(expected_encoded_cols) == 2 * n_classes

    expected_columns = generator.passthrough_cols_ + expected_encoded_cols
    assert list(X_out.columns) == expected_columns

    # classes_ must match unique classes
    assert hasattr(generator, "classes_")
    assert set(generator.classes_) == set(np.unique(y))

    # Each encoded column must be in [0, 1]
    for col in expected_encoded_cols:
        _assert_all_between(X_out[col], 0.0, 1.0)


def test_oof_target_encoding_keep_original_true(generator_helper, data_helper):
    # Given
    X = data_helper.generate_multi_feature_standard()
    y = pd.Series(range(len(X)))  # regression

    generator = OOFTargetEncodingFeatureGenerator(
        target_type="regression",
        keep_original=True,
        n_splits=3,
        alpha=10.0,
        random_state=0,
    )

    # When
    X_out = generator_helper.fit_transform_assert(
        input_data=X,
        generator=generator,
        y=y,
        can_transform_on_train=can_transform_on_train,
    )

    # Then
    assert generator.is_fit()
    # FeatureMetadata: original raw types preserved for original features
    fm_in = generator.feature_metadata_in
    fm_out = generator.feature_metadata
    used_input_feats = fm_in.get_features()
    for col in used_input_feats:
        assert col in X_out.columns

    expected_encoded_cols = ["obj__te", "cat__te"]
    for col in expected_encoded_cols:
        assert col in X_out.columns

    # Total columns = original + encoded
    assert len(X_out.columns) == len(used_input_feats) + len(expected_encoded_cols)

    for col in used_input_feats:
        assert fm_out.get_feature_type_raw(col) == fm_in.get_feature_type_raw(col)
    for col in expected_encoded_cols:
        assert fm_out.get_feature_type_raw(col) == "float"


def test_oof_target_encoding_no_categorical_columns(generator_helper):
    # Given: X has only numeric
    X = pd.DataFrame({"int": [1, 2, 3, 4, 5]})
    y = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])

    generator = OOFTargetEncodingFeatureGenerator(
        target_type="regression",
        keep_original=False,
        n_splits=2,
        alpha=1.0,
        random_state=0,
    )

    # When
    X_out = generator_helper.fit_transform_assert(
        input_data=X,
        generator=generator,
        y=y,
        can_transform_on_train=can_transform_on_train,
    )

    # Then
    assert generator.is_fit()
    assert generator.cols_ == []
    assert generator.encodings_ == {}
    # Output should be empty
    assert X_out.equals(pd.DataFrame(index=X.index))


def test_oof_target_encoding_unseen_and_nan_categories():
    # Given: simple single-categorical, binary
    X_train = pd.DataFrame({"feat": ["a", "b", "a", "c"]})
    y = pd.Series([0, 1, 0, 1])

    X_test = pd.DataFrame(
        {
            "feat": ["a", "d", np.nan, "b"],  # "d" unseen, np.nan missing
        }
    )

    generator = OOFTargetEncodingFeatureGenerator(
        target_type="binary",
        keep_original=False,
        n_splits=2,
        alpha=5.0,
        random_state=0,
    )

    # When
    _ = generator.fit_transform(X_train, y=y)
    X_test_enc = generator.transform(X_test)

    # Then
    encoded_col = "feat__te"
    assert encoded_col in X_test_enc.columns

    # All encodings are probabilities
    _assert_all_between(X_test_enc[encoded_col], 0.0, 1.0)

    # Unseen category "d" and NaN should map to same global-mean encoding
    val_unseen = X_test_enc.loc[1, encoded_col]
    val_nan = X_test_enc.loc[2, encoded_col]
    assert val_unseen == pytest.approx(val_nan)


@pytest.mark.parametrize(
    "target_type, labels, expected",
    [
        ("regression", [100, 1, 3], [2.0]),
        ("binary", [0, 1] * 3, [0.5]),
        ("multiclass", [0, 1, 2] * 3, [1 / 3] * 3),
    ],
)
def test_sparse_category_does_not_leak_held_out_targets(target_type, labels, expected):
    # Only row 0 has a category. Its training fold contains targets 1 and 3 for regression,
    # or two rows per class for stratified classification.
    X = pd.DataFrame({"sparse": ["a"] + [None] * (len(labels) - 1)})
    gen = OOFTargetEncodingFeatureGenerator(target_type=target_type, n_splits=3)

    encoded = gen.fit_transform(X, y=pd.Series(labels))

    np.testing.assert_allclose(encoded.iloc[0], expected)


def test_oof_target_encoding_estimate_no_of_new_features(data_helper):
    # Given
    X = data_helper.generate_multi_feature_standard()  # has "obj" (object) and "cat" (category)
    num_cat_cols = 2
    num_classes = 3

    gen_reg = OOFTargetEncodingFeatureGenerator(target_type="regression")
    gen_bin = OOFTargetEncodingFeatureGenerator(target_type="binary")
    gen_multi = OOFTargetEncodingFeatureGenerator(target_type="multiclass")

    # When
    n_reg, cols_reg = gen_reg.estimate_no_of_new_features(X, num_classes=num_classes)
    n_bin, cols_bin = gen_bin.estimate_no_of_new_features(X, num_classes=num_classes)
    n_multi, cols_multi = gen_multi.estimate_no_of_new_features(X, num_classes=num_classes)

    # Then
    # Regression & binary: one encoded feature per categorical column
    assert n_reg == num_cat_cols
    assert n_bin == num_cat_cols
    assert cols_reg == ["obj", "cat"]
    assert cols_bin == ["obj", "cat"]

    # Multiclass: num_cat_cols * num_classes
    assert n_multi == num_cat_cols * num_classes
    assert cols_multi == ["obj", "cat"]


def _fit_capture_warnings(gen, X, y):
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gen._fit(X, y)
    return [str(w.message).lower() for w in caught]


def test_oof_target_encoding_all_nan_categorical_does_not_warn_empty_slice():
    """An all-NaN categorical has zero categories -> empty per-category mean matrix.

    Previously ``np.nanmean(mean_all, axis=0)`` averaged an empty slice (a RuntimeWarning). The
    global mean is NaN for such a column regardless; this verifies it is produced without warning.
    """
    n = 20
    X = pd.DataFrame(
        {
            "all_nan_cat": pd.Series([np.nan] * n, dtype="object"),
            "real_cat": pd.Series((["a", "b"] * n)[:n], dtype="object"),
        }
    )
    y = pd.Series(([0, 1] * n)[:n])
    gen = OOFTargetEncodingFeatureGenerator(target_type="binary", n_splits=2)

    messages = _fit_capture_warnings(gen, X, y)
    assert not any("empty slice" in m for m in messages), messages

    # All-NaN column -> no categories -> NaN global mean (degenerate but valid, no crash/warning).
    assert np.isnan(gen.encodings_["all_nan_cat"]["global_mean"]).all()
    assert gen.train_encoded_["all_nan_cat__te"].isna().all()
    assert gen.encodings_["all_nan_cat"]["enc_matrix"].shape[0] == 0
    # The real categorical still gets a finite global mean.
    assert np.isfinite(gen.encodings_["real_cat"]["global_mean"]).all()


def test_oof_target_encoding_normal_categorical_global_mean_finite_no_warning():
    n = 30
    X = pd.DataFrame({"cat": pd.Series((["a", "b", "c"] * n)[:n], dtype="object")})
    y = pd.Series(([0, 1] * n)[:n])
    gen = OOFTargetEncodingFeatureGenerator(target_type="binary", n_splits=2)

    messages = _fit_capture_warnings(gen, X, y)
    assert not any("empty slice" in m for m in messages), messages
    assert np.isfinite(gen.encodings_["cat"]["global_mean"]).all()


def test_categorical_and_object_inputs_encode_identically():
    """A category column and the same values as objects must produce the same encodings.

    The category path reuses the column's existing codes instead of factorizing its values, so
    the two representations have to stay interchangeable.
    """
    rng = np.random.default_rng(0)
    n = 300
    values = rng.integers(0, 25, size=n).astype(str)
    y = pd.Series(rng.integers(0, 2, size=n))
    as_object = pd.DataFrame({"k": values.astype(object)})
    as_category = pd.DataFrame({"k": pd.Categorical(values)})

    def encode(frame):
        gen = OOFTargetEncodingFeatureGenerator(target_type="binary", verbosity=0, random_state=0)
        return gen.fit_transform(frame.copy(), y)

    pd.testing.assert_frame_equal(encode(as_object), encode(as_category))


def test_unused_categories_do_not_leak_nan_encodings():
    """A declared-but-absent category must not produce NaN encodings.

    ``factorize`` only yields observed categories. Reusing a column's own categories can surface
    unobserved ones, which would take a zero count and (with ``alpha=0``) a 0/0 encoding.
    """
    rng = np.random.default_rng(0)
    n = 200
    values = rng.integers(0, 5, size=n).astype(str)
    y = pd.Series(rng.integers(0, 2, size=n))
    # "99" is declared but never observed.
    frame = pd.DataFrame({"k": pd.Categorical(values, categories=[*sorted(set(values)), "99"])})

    gen = OOFTargetEncodingFeatureGenerator(target_type="binary", verbosity=0, alpha=0, random_state=0)
    out = gen.fit_transform(frame.copy(), y)
    assert out.notna().all().all()

    # And a row carrying the unobserved category at predict time falls back to the global mean.
    unseen = pd.DataFrame({"k": pd.Categorical(["99"], categories=frame["k"].cat.categories)})
    assert gen.transform(unseen).notna().all().all()


def test_encodings_are_independent_of_category_order():
    """Category order only relabels codes; the encoded values must not depend on it."""
    rng = np.random.default_rng(0)
    n = 300
    values = rng.integers(0, 12, size=n).astype(str)
    y = pd.Series(rng.integers(0, 2, size=n))
    ascending = sorted(set(values))
    frame_a = pd.DataFrame({"k": pd.Categorical(values, categories=ascending)})
    frame_b = pd.DataFrame({"k": pd.Categorical(values, categories=ascending[::-1])})

    def encode(frame):
        gen = OOFTargetEncodingFeatureGenerator(target_type="binary", verbosity=0, random_state=0)
        return gen.fit_transform(frame.copy(), y)

    pd.testing.assert_frame_equal(encode(frame_a), encode(frame_b))
