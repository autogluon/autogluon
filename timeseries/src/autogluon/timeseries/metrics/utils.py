import numpy as np
import pandas as pd

from autogluon.timeseries.dataset import TimeSeriesDataFrame


def _get_seasonal_diffs(*, y_past: pd.Series, seasonal_period: int = 1) -> pd.Series:
    return y_past.groupby(level=TimeSeriesDataFrame.ITEMID, sort=False).diff(seasonal_period).abs()


def in_sample_abs_seasonal_error(*, y_past: pd.Series, seasonal_period: int = 1) -> pd.Series:
    """Compute seasonal naive forecast error (predict value from seasonal_period steps ago) for each time series."""
    seasonal_diffs = _get_seasonal_diffs(y_past=y_past, seasonal_period=seasonal_period)
    return seasonal_diffs.groupby(level=TimeSeriesDataFrame.ITEMID, sort=False).mean().fillna(1.0)


def in_sample_squared_seasonal_error(*, y_past: pd.Series, seasonal_period: int = 1) -> pd.Series:
    seasonal_diffs = _get_seasonal_diffs(y_past=y_past, seasonal_period=seasonal_period)
    return seasonal_diffs.pow(2.0).groupby(level=TimeSeriesDataFrame.ITEMID, sort=False).mean().fillna(1.0)


def align_seasonal_error(seasonal_error: pd.Series, item_ids: pd.Index) -> np.ndarray:
    """Return the per-item seasonal error as a column aligned with ``item_ids``.

    Items without any past values are missing from ``seasonal_error``; like items whose past is too short
    for the seasonal period, they get a seasonal error of 1.0.
    """
    return seasonal_error.reindex(item_ids, fill_value=1.0).to_numpy()[:, None]
