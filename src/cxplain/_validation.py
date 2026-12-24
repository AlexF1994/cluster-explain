"""Internal input validation shared by explainers, independent of inheritance."""

import numpy as np
import pandas as pd

from cxplain.errors import InconsistentNamingError


def validate_data(data, name="data") -> np.ndarray:
    """Return a nonempty, finite, real numeric 2D array as float64.

    Numeric array-like inputs are accepted; strings, booleans, complex
    numbers, and object arrays are rejected rather than silently coerced.
    """
    array = np.asarray(data)
    if array.ndim != 2 or 0 in array.shape:
        raise ValueError(f"{name} must be a nonempty 2D array.")
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numeric values.")
    array = np.asarray(array, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values.")
    return array


def validate_centers(cluster_centers, num_features, min_clusters=1) -> np.ndarray:
    """Validate numeric centers and their feature and cluster dimensions."""
    centers = validate_data(cluster_centers, "cluster_centers")
    if centers.shape[1] != num_features:
        raise ValueError(
            "cluster_centers and data must have the same number of features."
        )
    if centers.shape[0] < min_clusters:
        raise ValueError(
            f"This explainer requires at least {min_clusters} cluster centers."
        )
    return centers


def validate_predictions(predictions, num_obs, num_clusters=None) -> np.ndarray:
    """Validate label shape, preserving external labels unless indexing centers.

    Center-based methods require non-boolean integer indices in [0, k).
    Surrogates retain class labels, including strings and negative integers.
    """
    labels = np.asarray(predictions)
    if labels.ndim != 1 or len(labels) != num_obs:
        raise ValueError(
            "Predictions must be a 1D array with length equal to the number of observations."
        )
    if num_clusters is not None:
        if labels.dtype.kind not in "iu":
            raise ValueError("Predictions must be integer center indices.")
        if np.any(labels < 0) or np.any(labels >= num_clusters):
            raise ValueError("Center indices must be in range [0, num_clusters).")
        return labels.astype(np.intp, copy=False)
    if pd.isna(labels).any():
        raise ValueError("Predictions must not contain missing labels.")
    if labels.dtype.kind in "fc" and not np.isfinite(labels).all():
        raise ValueError("Predictions must contain only finite labels.")
    return labels


def validate_feature_names(feature_names, num_features):
    """Validate unique string names, reserving the aggregation label column."""
    if feature_names is None:
        return None
    if isinstance(feature_names, str):
        raise TypeError(
            "feature_names must be a sequence of unique strings, not a single string."
        )
    names = list(feature_names)
    if len(names) != num_features:
        raise InconsistentNamingError(
            f"Expected {num_features} feature names, received {len(names)}."
        )
    if any(not isinstance(name, str) for name in names):
        raise ValueError("Feature names must be strings.")
    if len(set(names)) != len(names):
        raise ValueError("Feature names must be unique.")
    if "assigned_clusters" in names:
        raise ValueError(
            "The feature name 'assigned_clusters' is reserved for aggregation."
        )
    return names
