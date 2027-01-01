import numpy as np
import pandas as pd
import pytest

from autogluon.common.features.feature_metadata import FeatureMetadata
from autogluon.core.augmentation.distill_utils import spunge_augment


@pytest.mark.parametrize("categories", [[0, 1, 2], ["b", "a", "c"]], ids=["int", "str"])
@pytest.mark.parametrize("has_nan", [False, True])
def test_spunge_augment_keeps_the_values_and_dtype_of_categorical_features(categories, has_nan):
    codes = np.arange(12) % 3
    if has_nan:
        codes[::4] = -1
    X = pd.DataFrame(
        {
            "num": np.linspace(-1, 1, 12),
            "cat": pd.Categorical.from_codes(codes, categories=categories),
        }
    )

    # Without perturbation, the augmented rows are copies of the original rows.
    X_aug = spunge_augment(X, FeatureMetadata.from_df(X), num_augmented_samples=24, frac_perturb=0.0)

    pd.testing.assert_frame_equal(X_aug, pd.concat([X, X], ignore_index=True))
