# XAI API Reference

Exhaustive parameter lists, function signatures, return specifications, and common mistakes for `ds_utils.xai`.

## Import Paths

```python
from ds_utils.xai import plot_features_importance
```

---

## plot_features_importance

Plots a horizontal/vertical bar chart ranking features by their calculated model importance. Filters out features with zero importance automatically.

### Signature
```python
plot_features_importance(
    feature_names: Union[np.ndarray, List[str]],
    feature_importance: Union[np.ndarray, List[float]],
    *,
    ax: Optional[matplotlib.axes.Axes] = None,
    **kwargs,
) -> matplotlib.axes.Axes
```

### Parameters
- `feature_names`: Array-like of string feature names with shape `(n_features,)`. Must strictly align with the column order supplied during model `.fit()`.
- `feature_importance`: Array-like of importance values with shape `(n_features,)` (e.g. `clf.feature_importances_`).
- `ax`: Optional target matplotlib axes.
- `**kwargs`: Forwarded directly to `matplotlib.axes.Axes.bar()`.

### Returns
- `matplotlib.axes.Axes`: The matplotlib Axes containing the bar plot.

### Common Mistakes
- Passing linear model coefficients (`model.coef_`): Coefficients have signed directional meanings and different scales; this function is tailored for positive `feature_importances_`.
- Mismatched ordering: If `feature_names` does not align with the order of columns in `X_train`, features will be mislabeled.

---

## Related scikit-learn tools

These scikit-learn functions complement `plot_features_importance` and work on a single decision tree:
- `plot_tree(decision_tree, feature_names=..., class_names=..., filled=True, ax=...)`: draws the tree with matplotlib only.
- `export_text(decision_tree, feature_names=...)`: returns the tree rules as indented text; branches deeper than `max_depth` (default 10) are truncated.
