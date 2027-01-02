"""Mathematical utility functions."""

from typing import Union

import numpy as np
import pandas as pd
from numpy.typing import NDArray


def safe_percentile(
    x: Union[pd.Series, NDArray[np.number], NDArray[np.bool_]], percentile: float
) -> Union[None, np.floating]:
    """Calculate the percentile of an array, handling NA values.

    :param x: Input series or numeric numpy array with potentially nullable values.
    :param percentile: Percentile to calculate, it must be between 0 and 100.
    :return: The calculated percentile value, or None if no valid (non-NA) values are present.

    :raise ValueError: If percentile is not between 0 and 100.
    :raise TypeError: If input is not pandas' Series or numpy array.
    """
    if not isinstance(x, (pd.Series, np.ndarray)):
        raise TypeError("Input must be pandas Series or numpy array")

    if not 0 <= percentile <= 100:
        raise ValueError("Percentile must be between 0 and 100")

    if isinstance(x, np.ndarray):
        # np.percentile cannot subtract booleans, so cast only those;
        # casting everything to float would round large integers and
        # turn timedelta NaT into a finite number.
        values = x.astype(float) if x.dtype == bool else x
        valid_values = values[~np.isnan(values)]
    else:
        valid_values = x[x.notna()]
        if pd.api.types.is_bool_dtype(valid_values):
            valid_values = valid_values.astype(float)

    if len(valid_values) == 0:
        return None

    return np.percentile(valid_values, percentile)
