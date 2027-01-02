"""Mathematical utility functions."""

from typing import Union

import numpy as np
import pandas as pd
from numpy.typing import NDArray


def safe_percentile(x: Union[pd.Series, NDArray[np.number]], percentile: float) -> Union[None, np.floating]:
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
        # Convert first: np.percentile cannot subtract booleans, and isnan
        # rejects some integer dtypes on older NumPy versions.
        values = x.astype(float)
        valid_values = values[~np.isnan(values)]
    else:
        valid_values = x[x.notna()].astype(float)

    if len(valid_values) == 0:
        return None

    return np.percentile(valid_values, percentile)
