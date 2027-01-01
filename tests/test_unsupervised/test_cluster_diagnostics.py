"""Tests for cluster cardinality and magnitude diagnostics."""

from pathlib import Path

import numpy as np
import pytest
from matplotlib import pyplot as plt

from ds_utils.unsupervised.cluster_diagnostics import (
    plot_cluster_cardinality,
    plot_cluster_magnitude,
    plot_magnitude_vs_cardinality,
)

RESOURCES_DIR = Path(__file__).parents[1] / "resources"
BASELINE_DIR = Path(__file__).parents[1] / "baseline_images" / Path(__file__).parent.name / Path(__file__).stem


@pytest.fixture
def distance_wrapper_plot_magnitude_vs_cardinality(mocker):
    """Create a mock distance function that returns preloaded distances."""
    with (RESOURCES_DIR / "euclidean_distances_plot_magnitude_vs_cardinality.txt").open("r") as file:
        loaded_distances = [float(line.strip()) for line in file]

    mock_distance = mocker.Mock(side_effect=loaded_distances)

    # Wrap the mock function to handle numpy arrays
    def wrapper(a, b):
        return mock_distance(tuple(a), tuple(b))

    return wrapper


@pytest.mark.mpl_image_compare(baseline_dir=BASELINE_DIR)
def test_cluster_cardinality(iris_data):
    """Test plotting cluster cardinality."""
    _, labels, _ = iris_data
    plot_cluster_cardinality(np.asarray(labels))
    return plt.gcf()


@pytest.mark.mpl_image_compare(baseline_dir=BASELINE_DIR)
def test_cluster_cardinality_exist_ax(iris_data):
    """Test plotting cluster cardinality on an existing Axes object."""
    fig, ax = plt.subplots()
    ax.set_title("My ax")

    _, labels, _ = iris_data
    plot_cluster_cardinality(np.asarray(labels), ax=ax)
    assert ax.get_title() == "My ax"
    return fig


def test_cluster_cardinality_empty_labels():
    """Test plot_cluster_cardinality raises ValueError for empty labels."""
    with pytest.raises(ValueError, match="Labels array is empty."):
        plot_cluster_cardinality(np.array([]))


@pytest.mark.mpl_image_compare(baseline_dir=BASELINE_DIR)
def test_plot_cluster_magnitude(iris_data, distance_wrapper_plot_magnitude_vs_cardinality):
    """Test plotting cluster magnitude."""
    iris_x, labels, cluster_centers = iris_data

    plot_cluster_magnitude(iris_x.values, labels, cluster_centers, distance_wrapper_plot_magnitude_vs_cardinality)
    return plt.gcf()


@pytest.mark.mpl_image_compare(baseline_dir=BASELINE_DIR)
def test_plot_cluster_magnitude_exist_ax(iris_data, distance_wrapper_plot_magnitude_vs_cardinality):
    """Test plotting cluster magnitude on an existing Axes object."""
    fig, ax = plt.subplots()
    ax.set_title("My ax")

    iris_x, labels, cluster_centers = iris_data
    plot_cluster_magnitude(
        iris_x.values, labels, cluster_centers, distance_wrapper_plot_magnitude_vs_cardinality, ax=ax
    )
    assert ax.get_title() == "My ax"
    return fig


def test_cluster_magnitude_inconsistent_shapes(mocker, iris_data):
    """Test plot_cluster_magnitude with inconsistent X and labels shapes."""
    iris_x, labels, cluster_centers = iris_data
    with pytest.raises(ValueError, match="X and labels must have the same length."):
        plot_cluster_magnitude(iris_x.values[:-1], labels, cluster_centers, mocker.Mock())


def test_cluster_magnitude_invalid_distance_function(mocker, iris_data):
    """Test plot_cluster_magnitude with an invalid distance_function."""
    iris_x, labels, cluster_centers = iris_data
    with pytest.raises(ValueError, match="Invalid distance_function provided."):
        plot_cluster_magnitude(iris_x.values, labels, cluster_centers, mocker.Mock(side_effect=TypeError))


def test_cluster_magnitude_invalid_cluster_number_vs_labels(mocker, iris_data):
    """Test plot_cluster_magnitude with mismatch between cluster_centers and labels."""
    iris_x, labels, cluster_centers = iris_data
    with pytest.raises(ValueError, match="Number of cluster centers must match the number of unique labels."):
        plot_cluster_magnitude(np.array([1]), np.array([99]), cluster_centers, mocker.Mock())


@pytest.mark.mpl_image_compare(baseline_dir=BASELINE_DIR)
def test_plot_magnitude_vs_cardinality(iris_data, distance_wrapper_plot_magnitude_vs_cardinality):
    """Test plotting magnitude vs. cardinality."""
    iris_x, labels, cluster_centers = iris_data
    plot_magnitude_vs_cardinality(
        iris_x.values, labels, cluster_centers, distance_wrapper_plot_magnitude_vs_cardinality
    )
    return plt.gcf()


@pytest.mark.mpl_image_compare(baseline_dir=BASELINE_DIR)
def test_plot_magnitude_vs_cardinality_exist_ax(iris_data, distance_wrapper_plot_magnitude_vs_cardinality):
    """Test plotting magnitude vs. cardinality on an existing Axes object."""
    fig, ax = plt.subplots()
    ax.set_title("My ax")

    iris_x, labels, cluster_centers = iris_data
    plot_magnitude_vs_cardinality(
        iris_x.values, labels, cluster_centers, distance_wrapper_plot_magnitude_vs_cardinality, ax=ax
    )
    assert ax.get_title() == "My ax"
    return fig


def test_plot_magnitude_vs_cardinality_inconsistent_shapes(mocker, iris_data):
    """Test plot_magnitude_vs_cardinality with inconsistent X and labels shapes."""
    iris_x, labels, cluster_centers = iris_data
    with pytest.raises(ValueError, match="X and labels must have the same length."):
        plot_magnitude_vs_cardinality(iris_x.values[:-1], labels, cluster_centers, mocker.Mock())


def test_magnitude_vs_cardinality_inconsistent_centers(mocker, iris_data):
    """Test plot_magnitude_vs_cardinality with inconsistent cluster_centers."""
    iris_x, labels, cluster_centers = iris_data
    with pytest.raises(ValueError, match="Number of cluster centers must match the number of unique labels."):
        plot_magnitude_vs_cardinality(iris_x.values, labels, cluster_centers[:-1], mocker.Mock())


def test_magnitude_vs_cardinality_invalid_distance_function(mocker, iris_data):
    """Test plot_magnitude_vs_cardinality with an invalid distance_function."""
    iris_x, labels, cluster_centers = iris_data
    with pytest.raises(ValueError, match="Invalid distance_function provided."):
        plot_magnitude_vs_cardinality(iris_x.values, labels, cluster_centers, mocker.Mock(side_effect=TypeError))


def test_magnitude_vs_cardinality_uses_counts_not_labels():
    """Regression: x values are cluster sizes, not the label values themselves."""
    X = np.array([[0.0], [1.0], [2.0], [10.0]])
    labels = np.array([0, 0, 0, 1])
    centers = np.array([[0.0], [10.0]])
    fig, ax = plt.subplots()
    plot_magnitude_vs_cardinality(X, labels, centers, lambda a, b: float(abs(a[0] - b[0])), ax=ax)
    offsets = ax.collections[0].get_offsets()
    assert sorted(map(tuple, offsets.tolist())) == [(1.0, 0.0), (3.0, 3.0)]
    plt.close(fig)


def test_cluster_magnitude_non_index_labels_and_noise():
    """Regression: labels need not be 0..n-1, and DBSCAN noise (-1) has no center."""
    X = np.array([[0.0], [2.0], [10.0], [100.0]])
    labels = np.array([1, 1, 2, -1])
    centers = np.array([[0.0], [10.0]])
    fig, ax = plt.subplots()
    plot_cluster_magnitude(X, labels, centers, lambda a, b: float(abs(a[0] - b[0])), ax=ax)
    heights = [patch.get_height() for patch in ax.patches]
    assert heights == [2.0, 0.0]
    plt.close(fig)


def test_cluster_magnitude_unoccupied_centers():
    """Regression: KMeans labels are center indices even if a center is unoccupied."""
    X = np.array([[0.0], [2.0], [20.0]])
    labels = np.array([0, 0, 2])
    centers = np.array([[0.0], [10.0], [20.0]])
    fig, ax = plt.subplots()
    plot_cluster_magnitude(X, labels, centers, lambda a, b: float(abs(a[0] - b[0])), ax=ax)
    heights = [patch.get_height() for patch in ax.patches]
    assert heights == [2.0, 0.0]
    plt.close(fig)


def _other_axes_with_rotated_labels(fig):
    """Make the second Axes current with 45-degree tick labels, so stray global tick changes show."""
    ax, other = fig.axes
    plt.sca(other)
    other.set_xticks([0, 1])
    other.set_xticklabels(["x", "y"])
    for label in other.get_xticklabels():
        label.set_rotation(45)
    return ax, other


def test_cluster_cardinality_xtick_rotation_on_passed_ax_not_current():
    """Regression: tick rotation is set on the passed Axes, not on the current Axes."""
    fig, _ = plt.subplots(1, 2)
    ax, other = _other_axes_with_rotated_labels(fig)

    plot_cluster_cardinality(np.array([0, 0, 1]), ax=ax)
    fig.canvas.draw()

    assert [label.get_rotation() for label in ax.get_xticklabels()] == [0.0, 0.0]
    assert [label.get_rotation() for label in other.get_xticklabels()] == [45.0, 45.0]
    plt.close(fig)


def test_cluster_magnitude_xtick_rotation_on_passed_ax_not_current():
    """Regression: tick rotation is set on the passed Axes, not on the current Axes."""
    fig, _ = plt.subplots(1, 2)
    ax, other = _other_axes_with_rotated_labels(fig)
    X = np.array([[0.0], [2.0], [10.0]])
    labels = np.array([0, 0, 1])
    centers = np.array([[0.0], [10.0]])

    plot_cluster_magnitude(X, labels, centers, lambda a, b: float(abs(a[0] - b[0])), ax=ax)
    fig.canvas.draw()

    assert [label.get_rotation() for label in ax.get_xticklabels()] == [0.0, 0.0]
    assert [label.get_rotation() for label in other.get_xticklabels()] == [45.0, 45.0]
    plt.close(fig)
