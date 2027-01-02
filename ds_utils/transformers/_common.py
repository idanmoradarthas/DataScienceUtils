"""Common utilities for transformers module."""

import re
import warnings
from typing import Any, List, Optional

import numpy as np
import pandas as pd


def _sanitize_column_name(name: Any) -> str:
    """Sanitize a label for use in feature names (e.g. Delta-safe identifiers).

    Replaces invalid characters (space, comma, semicolon, braces, parentheses,
    newline, tab, equals) with underscores, collapses repeated underscores, and
    strips leading and trailing underscores.

    :param name: Label or value from ``classes_``; coerced to ``str``.
    :return: Sanitized string suitable as part of a column name.
    """
    name_str = str(name)
    sanitized = re.sub(r"[ ,;{}()\n\t=]", "_", name_str)
    sanitized = re.sub(r"_+", "_", sanitized)
    return sanitized.strip("_") or "empty"


def _deduplicate_names(names: List[str]) -> List[str]:
    """Make feature names unique with deterministic ``_2``, ``_3`` suffixes."""
    seen: dict = {}
    out: List[str] = []
    for name in names:
        count = seen.get(name, 0) + 1
        candidate = name if count == 1 else f"{name}_{count}"
        while candidate in seen:
            count += 1
            candidate = f"{name}_{count}"
        seen[name] = count
        seen[candidate] = 1
        out.append(candidate)
    return out


def _record_feature_names(estimator: Any, X: Any) -> None:
    """Record ``feature_names_in_`` only for all-string DataFrame columns."""
    if isinstance(X, pd.DataFrame) and all(isinstance(c, str) for c in X.columns):
        estimator.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
    elif hasattr(estimator, "feature_names_in_"):
        del estimator.feature_names_in_


def _validate_input_features(estimator: Any, input_features: Any) -> np.ndarray:
    """Validate ``input_features`` against fitted names, if recorded."""
    input_features = np.asarray(input_features, dtype=object)
    if len(input_features) != estimator.n_features_in_:
        raise ValueError(f"input_features has {len(input_features)} element(s), expected {estimator.n_features_in_}.")
    fitted = getattr(estimator, "feature_names_in_", None)
    if fitted is not None and not np.array_equal(input_features, fitted):
        raise ValueError("input_features is not equal to feature_names_in_")
    return input_features


def _check_feature_names(estimator: Any, X: Any) -> None:
    """Warn when transform input names differ from those seen in fit."""
    fitted: Optional[np.ndarray] = getattr(estimator, "feature_names_in_", None)
    if fitted is None:
        return
    if not isinstance(X, pd.DataFrame):
        warnings.warn(
            f"{type(estimator).__name__} was fitted with feature names {list(fitted)}, "
            "but transform input has no feature names.",
            UserWarning,
            stacklevel=3,
        )
        return
    names = [str(c) for c in X.columns]
    if names != list(fitted):
        warnings.warn(
            f"{type(estimator).__name__} was fitted with feature names {list(fitted)}, "
            f"but transform input has {names}.",
            UserWarning,
            stacklevel=3,
        )


class _TransformerTagsMixin:
    """Estimator tags for text / multi-label single-column transformers."""

    def _more_tags(self) -> dict:
        """Tags for scikit-learn < 1.6."""
        return {"allow_nan": True, "requires_y": False, "stateless": False}

    def __sklearn_tags__(self) -> Any:
        """Tags for scikit-learn >= 1.6."""
        tags = super().__sklearn_tags__()  # type: ignore[misc]
        input_tags = getattr(tags, "input_tags", None)
        if input_tags is not None:
            for attr, value in (
                ("allow_nan", True),
                ("string", True),
                ("dataframe", True),
                ("one_d_array", True),
                ("two_d_array", True),
                ("sparse", False),
            ):
                if hasattr(input_tags, attr):
                    setattr(input_tags, attr, value)
        target_tags = getattr(tags, "target_tags", None)
        if target_tags is not None and hasattr(target_tags, "required"):
            target_tags.required = False
        return tags
