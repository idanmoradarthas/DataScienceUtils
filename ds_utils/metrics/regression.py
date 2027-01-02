"""Regression evaluation metrics and visualization.

This module provides the Regression Error Characteristic (REC) curve and
the associated Area Over the Curve (AOC) metric for evaluating and
comparing regression models.
"""

from typing import Dict, Optional, Tuple

import numpy as np
from plotly import graph_objects as go
from sklearn.metrics import auc


def _calculate_rec_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
    n_points: int = 1000,
    max_error: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Calculate REC curve coordinates.

    :param y_true: True target values.
    :param y_pred: Predicted target values.
    :param sample_weight: Sample weights.
    :param n_points: Number of points to calculate on the curve.
    :param max_error: Largest error tolerance to draw the curve to. Defaults to this
                      model's own maximum absolute error; pass a common value when
                      comparing models so their curves share an x-axis range.
    :return: Tuple of (error_tolerances, accuracies).
    """
    errors = np.abs(y_true - y_pred)

    if sample_weight is not None:
        sample_weight = np.array(sample_weight)
        sample_weight = sample_weight / sample_weight.sum()
    else:
        sample_weight = np.ones(len(errors)) / len(errors)

    if max_error is None:
        max_error = np.max(errors)
    error_tolerances = np.linspace(0, max_error, n_points)

    accuracies = np.array([sample_weight[errors <= tolerance].sum() for tolerance in error_tolerances])

    return error_tolerances, accuracies


def regression_auc_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
    normalize: bool = True,
    *,
    normalization_max_error: Optional[float] = None,
) -> float:
    """Calculate Area Over the REC Curve (AOC) / Regression AUC.

    This is the standalone version of the AUC calculation used in
    :func:`plot_rec_curve_with_annotations`. Lower values indicate
    better model performance. The AOC is calculated as the area between
    the REC curve and the y=1 line.

    When normalized, it is divided by a maximum absolute error to give
    a score in [0, 1]. By default that denominator is this model's own
    maximum absolute error, so default normalized scores are **not**
    comparable across models: a model with one huge error gets a large
    denominator and can score better than a model whose errors are all
    smaller. To compare models, pass the same ``normalization_max_error``
    for every model (for example the largest maximum absolute error across
    the models, as :func:`plot_rec_curve_with_annotations` does), or use
    ``normalize=False``.

    :param y_true: array-like of shape (n_samples,). True target values.
    :param y_pred: array-like of shape (n_samples,). Predicted target values.
    :param sample_weight: array-like of shape (n_samples,), default=None. Sample weights.
    :param normalize: bool, default=True. If True, normalize by a maximum absolute error
                      to get a score in [0, 1] range.
    :param normalization_max_error: float, optional. Denominator used when ``normalize``
                      is True. Defaults to this model's own maximum absolute error.
                      Must be at least this model's maximum absolute error, otherwise
                      the normalized score could exceed 1.
    :return: The regression AUC score. Lower is better (0 = perfect, 1 = worst possible).
    :raises ValueError: If shapes of y_true and y_pred do not match, or if
                        ``normalization_max_error`` is smaller than this model's
                        maximum absolute error.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} and y_pred {y_pred.shape}")

    max_error = np.max(np.abs(y_true - y_pred))

    if not np.isfinite(max_error):
        raise ValueError("y_true and y_pred must contain only finite values")
    if normalization_max_error is not None and not np.isfinite(normalization_max_error):
        raise ValueError(f"normalization_max_error ({normalization_max_error}) must be finite")
    if normalization_max_error is not None and normalization_max_error < max_error:
        raise ValueError(
            f"normalization_max_error ({normalization_max_error}) must be at least the "
            f"maximum absolute error ({max_error})"
        )

    error_tolerances, accuracies = _calculate_rec_curve(y_true, y_pred, sample_weight)

    # Area under the REC curve using sklearn.metrics.auc
    auc_under_curve = auc(error_tolerances, accuracies)

    # AOC = total rectangle area (max_error * 1.0) minus area under curve
    aoc = max_error * 1.0 - auc_under_curve

    if normalize:
        denominator = max_error if normalization_max_error is None else normalization_max_error
        if denominator > 0:
            aoc = aoc / denominator

    return float(aoc)


def plot_rec_curve_with_annotations(
    y_true: np.ndarray,
    regressors_names_and_predictions_dict: Dict[str, np.ndarray],
    *,
    sample_weight: Optional[np.ndarray] = None,
    normalize_auc: bool = True,
    fig: Optional[go.Figure] = None,
    mode: Optional[str] = "lines+markers",
    show_legend: bool = True,
    **kwargs,
) -> go.Figure:
    """Plot Regression Error Characteristic (REC) curves with AUC annotations.

    The REC curve shows the cumulative distribution of absolute errors,
    allowing comparison of regression model performance. The Area Over
    the Curve (AOC) is calculated and displayed in the legend for each
    regressor. All curves are drawn to a common error tolerance (the
    largest maximum absolute error across the regressors) and, when
    normalized, share that value as their denominator, so the AOC values
    are comparable and rank the regressors in the same order as their
    unnormalized AOC. Normalizing each regressor by its own maximum
    error would instead reward a model for having one huge error.

    :param y_true: array-like of shape (n_samples,). True target values.
    :param regressors_names_and_predictions_dict: mapping from regressor name to predictions.
    :param sample_weight: array-like of shape (n_samples,), default=None. Sample weights.
    :param normalize_auc: bool, default=True. If True, normalize every AOC by the largest
                          maximum absolute error across all regressors to get scores in
                          [0, 1] range that are comparable between regressors.
    :param fig: plotly's Figure object, optional. The figure to plot on.
    :param mode: str, default='lines+markers'. Determines the drawing mode for this scatter trace.
    :param show_legend: bool, default=True. Whether to display legend in the plot.
    :param kwargs: additional keyword arguments to be passed to the plot function.
    :return: The Figure object with the plot drawn onto it.
    :raises ValueError: If the input data is invalid or inconsistent.
    """
    if fig is None:
        fig = go.Figure()

    y_true = np.asarray(y_true)

    predictions = {}
    for regressor_name, y_pred in regressors_names_and_predictions_dict.items():
        y_pred = np.asarray(y_pred)

        if y_true.shape != y_pred.shape:
            raise ValueError(
                f"Shape mismatch: y_true {y_true.shape} and y_pred {y_pred.shape} for regressor {regressor_name}"
            )
        predictions[regressor_name] = y_pred

    # One common tolerance range / normalization denominator for every model,
    # so neither the curves nor the legend AOC values use a per-model maximum.
    max_errors = {}
    for regressor_name, y_pred in predictions.items():
        max_error = np.max(np.abs(y_true - y_pred))
        if not np.isfinite(max_error):
            raise ValueError(f"Regressor {regressor_name} has non-finite errors; predictions must be finite")
        max_errors[regressor_name] = max_error
    common_max_error = max(max_errors.values(), default=0.0)

    for regressor_name, y_pred in predictions.items():
        try:
            # Keep each model's local sampling grid so a model with small
            # errors keeps its resolution, then extend to the common endpoint.
            error_tolerances, accuracies = _calculate_rec_curve(y_true, y_pred, sample_weight)
            if error_tolerances[-1] < common_max_error:
                error_tolerances = np.append(error_tolerances, common_max_error)
                accuracies = np.append(accuracies, accuracies[-1])
        except ValueError as e:
            raise ValueError(f"Error calculating REC curve for regressor {regressor_name}: {str(e)}")

        try:
            auc_score = regression_auc_score(
                y_true,
                y_pred,
                sample_weight=sample_weight,
                normalize=normalize_auc,
                normalization_max_error=common_max_error,
            )
        except ValueError as e:
            raise ValueError(f"Error calculating AUC score for regressor {regressor_name}: {str(e)}")

        hover_text = [f"Tolerance: {tol:.4f}<br>Accuracy: {acc:.4f}" for tol, acc in zip(error_tolerances, accuracies)]

        fig.add_trace(
            go.Scatter(
                x=error_tolerances,
                y=accuracies,
                mode=mode,
                text=hover_text,
                hoverinfo="text",
                name=f"{regressor_name} (AOC = {auc_score:.4f})",
                **kwargs,
            )
        )

    fig.update_layout(
        xaxis_title="Error Tolerance",
        yaxis_title="Accuracy (Proportion within tolerance)",
        showlegend=show_legend,
    )

    return fig
