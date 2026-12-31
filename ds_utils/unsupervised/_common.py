"""Helpers shared by the unsupervised learning utilities."""

import numpy as np
import pandas as pd


def _extract_cardinality(labels):
    labels_series = pd.Series(np.asarray(labels))
    cardinality = labels_series.value_counts().sort_index().rename_axis("labels").rename("count").to_frame()
    return cardinality


def _center_by_label(labels, cluster_centers):
    unique_labels = np.unique(labels)
    centers = list(cluster_centers)
    if len(centers) == len(unique_labels):
        return dict(zip(unique_labels, centers))
    # DBSCAN-style noise (-1) has no center; allow centers for the real clusters only.
    non_noise_labels = [label for label in unique_labels if label != -1]
    if len(non_noise_labels) != len(unique_labels) and len(centers) == len(non_noise_labels):
        return dict(zip(non_noise_labels, centers))
    # KMeans can leave centers unoccupied: integer labels are then center indices.
    if len(centers) > len(non_noise_labels) and all(
        float(label).is_integer() and 0 <= int(label) < len(centers) for label in non_noise_labels
    ):
        return {label: centers[int(label)] for label in non_noise_labels}
    raise ValueError("Number of cluster centers must match the number of unique labels.")


def _extract_magnitude(X, labels, cluster_centers, distance_function):
    labels_array = np.asarray(labels)
    center_by_label = _center_by_label(labels_array, cluster_centers)
    rows = [
        (label, distance_function(point, center_by_label[label]))
        for point, label in zip(X, labels_array)
        if label in center_by_label
    ]
    data = pd.DataFrame(rows, columns=["label", "distance"])
    magnitude = data.groupby("label")["distance"].sum().sort_index()
    return magnitude
