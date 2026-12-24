"""Assigned-class SHAP values must not depend on numeric label positions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from cxplain.shap import ShapExplainer


@pytest.mark.parametrize(
    "classes",
    [
        [0, 1],
        [2, 7],
        [7, 2],
        [-1, 1],
        [-7, -2],
        ["right", "left"],
        [0, 1, 2],
        [9, -1, 4],
        ["z", "a", "m"],
    ],
)
def test_explanation_selects_assigned_forest_class(
    classes: list[int] | list[str],
) -> None:
    data = np.array(
        [[0.0, 0.0], [0.1, 0.2], [1.0, 1.0], [1.1, 1.2], [2.0, 2.0], [2.1, 2.2]]
    )
    labels = np.repeat(classes, len(data) // len(classes))
    model = ShapExplainer(
        data,
        labels,
        feature_names=["first", "second"],
        n_estimators=10,
        random_state=0,
    ).fit()
    explanation = model.explain()
    raw = model.explainer.shap_values(data)
    expected = np.empty_like(data)
    expected_baselines = []
    for row, label in enumerate(labels):
        position = list(model.forest.classes_).index(label)
        expected[row] = raw[row, :, position]
        expected_baselines.append(model.explainer.expected_value[position])
    np.testing.assert_allclose(explanation.pointwise_relevance_df.to_numpy(), expected)
    np.testing.assert_array_equal(model.cluster_predictions, labels)
    pd.testing.assert_frame_equal(
        explanation.cluster_relevance_df,
        pd.DataFrame(expected, columns=["first", "second"])
        .assign(assigned_clusters=labels)
        .groupby("assigned_clusters")
        .mean(),
    )
    np.testing.assert_allclose(explanation.global_relevance_df, expected.mean(axis=0))
    # Independently check SHAP additivity for each observation's assigned output.
    probabilities = model.forest.predict_proba(data)
    assigned_probabilities = [
        probabilities[row, list(model.forest.classes_).index(label)]
        for row, label in enumerate(labels)
    ]
    np.testing.assert_allclose(
        expected.sum(axis=1) + expected_baselines, assigned_probabilities
    )


@pytest.mark.parametrize("label", [0, 7, -1, "only"])
@pytest.mark.parametrize("shape", [(1, 1), (4, 2)])
def test_single_class_explanation_preserves_axes_and_returns_zero(
    label: int | str,
    shape: tuple[int, int],
) -> None:
    data = np.arange(np.prod(shape), dtype=float).reshape(shape)
    model = ShapExplainer(
        data, np.repeat(label, shape[0]), n_estimators=5, random_state=0
    )
    result = model.fit_explain()
    assert result.pointwise_relevance_df.shape == shape
    assert result.cluster_relevance_df.shape == (1, shape[1])
    np.testing.assert_allclose(
        result.pointwise_relevance_df, np.zeros(shape), atol=1e-12
    )
    np.testing.assert_allclose(
        result.global_relevance_df, np.zeros(shape[1]), atol=1e-12
    )
    assert list(result.cluster_relevance_df.index) == [label]


def test_label_order_follows_data_after_row_permutation() -> None:
    data: NDArray[np.floating] = np.array([[0.0], [0.1], [1.0], [1.1]])
    labels = np.array([4, 4, -1, -1])
    order = np.array([2, 0, 3, 1])
    model = ShapExplainer(
        data[order], labels[order], n_estimators=5, random_state=0
    ).fit()
    result = model.explain()
    values = model.explainer.shap_values(data[order])
    expected = np.stack(
        [
            values[row, :, list(model.forest.classes_).index(label)]
            for row, label in enumerate(labels[order])
        ]
    )
    np.testing.assert_allclose(result.pointwise_relevance_df, expected)
