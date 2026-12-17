from unittest.mock import patch

import numpy as np

from autogluon.tabular.models.mitra._internal.config.enums import Task
from autogluon.tabular.models.mitra._internal.data import preprocessor


def test_mitra_random_transforms_on_unseen_data():
    processor = preprocessor.Preprocessor(
        dim_embedding=None,
        n_classes=2,
        dim_output=2,
        use_quantile_transformer=False,
        use_feature_count_scaling=False,
        use_random_transforms=True,
        shuffle_classes=False,
        shuffle_features=False,
        random_mirror_regression=False,
        random_mirror_x=False,
        task=Task.CLASSIFICATION,
    )
    X = np.random.default_rng(0).normal(size=(25, 4))
    # Select the FeatureUnion branch with passthrough and SVD features.
    with patch.object(preprocessor.random, "random", return_value=0.0):
        processor.fit(X[:20], np.arange(20) % 2)

    transformed = processor.transform_X(X[20:])
    assert transformed.shape == (5, 6)
    assert np.isfinite(transformed).all()
