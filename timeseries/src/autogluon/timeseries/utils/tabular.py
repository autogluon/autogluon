from typing import Type

from autogluon.common.utils.try_import import try_import_catboost
from autogluon.core.models import AbstractModel
from autogluon.tabular.models import CatBoostModel
from autogluon.tabular.registry import ag_model_registry


def get_tabular_model_cls(model_name: str) -> Type[AbstractModel]:
    """Return the AutoGluon-Tabular model class registered under ``model_name``.

    CatBoost is an optional dependency of ``autogluon.timeseries``. If the model is CatBoost and ``catboost`` is not
    installed, raise an ImportError that names the ``autogluon.timeseries[catboost]`` extra before any training starts.
    """
    model_cls = ag_model_registry.key_to_cls(model_name)
    if issubclass(model_cls, CatBoostModel):
        try:
            try_import_catboost()
        except ImportError as e:
            raise ImportError(
                f"model_name={model_name!r} requires CatBoost, which is an optional dependency of autogluon.timeseries. "
                'Install it with `pip install "autogluon.timeseries[catboost]"`, or set model_name to a different '
                'tabular model, such as "GBM".'
            ) from e
    return model_cls
