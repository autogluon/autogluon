import copy
import logging

from pandas import Categorical, DataFrame

from autogluon.common.features.types import R_CATEGORY, S_TEXT_AS_CATEGORY

from .abstract import AbstractFeatureGenerator

logger = logging.getLogger(__name__)


# TODO: LabelEncoderTransformer
class LabelEncoderFeatureGenerator(AbstractFeatureGenerator):
    """Encode categories in their fit-time order, using -1 for missing or unseen values."""

    def _fit_transform(self, X: DataFrame, **kwargs) -> (DataFrame, dict):
        self._categories = {column: X[column].cat.categories for column in X}
        X_out = self.convert_category_to_int(X)
        feature_metadata_out_type_group_map_special = copy.deepcopy(self.feature_metadata_in.type_group_map_special)
        if S_TEXT_AS_CATEGORY in feature_metadata_out_type_group_map_special:
            feature_metadata_out_type_group_map_special.pop(S_TEXT_AS_CATEGORY)
        return X_out, feature_metadata_out_type_group_map_special

    def _transform(self, X: DataFrame) -> DataFrame:
        return self.convert_category_to_int(X, categories=self._categories)

    @staticmethod
    def get_default_infer_features_in_args() -> dict:
        return dict(valid_raw_types=[R_CATEGORY])

    @staticmethod
    def convert_category_to_int(X: DataFrame, categories: dict | None = None) -> DataFrame:
        def encode(column):
            values = column.array
            # Unordered categorical dtypes can compare equal even when their codes differ.
            if categories is not None and not values.categories.equals(categories[column.name]):
                values = Categorical(values, categories=categories[column.name])
            return values.codes

        return DataFrame({name: encode(X[name]) for name in X}, index=X.index, columns=X.columns)

    def _more_tags(self):
        return {"feature_interactions": False}
