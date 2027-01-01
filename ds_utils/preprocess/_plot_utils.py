"""Utility helpers shared across preprocess plotting modules.

These functions provide common logic for handling categorical-like
series and dtypes, including collapsing high-cardinality categories and
checking whether a dtype should be treated as categorical.
"""

import pandas as pd


def _copy_series_or_keep_top_10(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.map({True: "True", False: "False"})

    if len(series.unique()) > 10:
        top10 = series.value_counts().nlargest(10).index
        collapsed = series.map(lambda x: x if x in top10 else "Other values")
        # The collapsed series mixes the original values (e.g. ints) with the
        # "Other values" label, so sorting its index would compare int < str
        # and crash. Only then return an ordered categorical instead, so
        # sort_index follows the category order (kept values sorted, "Other
        # values" last). Mutually comparable values (e.g. strings) keep the
        # plain series and its existing ordering everywhere.
        try:
            sorted(set(collapsed.unique()))
        except TypeError:
            try:
                kept = sorted(top10.tolist())
            except TypeError:
                kept = top10.tolist()
            categories = kept if "Other values" in kept else kept + ["Other values"]
            return collapsed.astype(pd.CategoricalDtype(categories=categories, ordered=True))
        return collapsed
    return series


def _is_categorical_like(dtype):
    """Check if the dtype is categorical-like (categorical, boolean, or object)."""
    return (
        isinstance(dtype, pd.CategoricalDtype)
        or pd.api.types.is_bool_dtype(dtype)
        or pd.api.types.is_object_dtype(dtype)
        or isinstance(dtype, pd.StringDtype)
    )
