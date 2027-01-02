"""Tests for the plot_correlation_dendrogram function."""

from pathlib import Path

from matplotlib import pyplot as plt
import pandas as pd
import pytest

from ds_utils.preprocess.visualization import plot_correlation_dendrogram

BASELINE_DIR = Path(__file__).parents[1] / "baseline_images" / Path(__file__).parent.name / Path(__file__).stem


@pytest.mark.mpl_image_compare(baseline_dir=BASELINE_DIR)
@pytest.mark.parametrize("use_existing_ax", [False, True], ids=["default", "exist_ax"])
def test_plot_correlation_dendrogram(data_1m, use_existing_ax):
    """Test plot_correlation_dendrogram function with and without existing axes."""
    corr = data_1m.apply(lambda x: x.factorize()[0]).corr(method="pearson", min_periods=1)
    if use_existing_ax:
        _, ax = plt.subplots()
        ax.set_title("My ax")
        plot_correlation_dendrogram(corr, ax=ax)
        assert ax.get_title() == "My ax"
    else:
        plot_correlation_dendrogram(corr)

    return plt.gcf()


def test_plot_correlation_dendrogram_kwargs_forwarded_to_dendrogram():
    """Regression: kwargs go to scipy's dendrogram, not to Axes.set."""
    corr = pd.DataFrame(
        [[1.0, 0.5, 0.1], [0.5, 1.0, 0.2], [0.1, 0.2, 1.0]], index=["a", "b", "c"], columns=["a", "b", "c"]
    )
    ax = plot_correlation_dendrogram(corr, color_threshold=0.5, leaf_font_size=17)
    assert [label.get_fontsize() for label in ax.get_yticklabels()] == [17.0, 17.0, 17.0]
