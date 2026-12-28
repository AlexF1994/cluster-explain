"""Public fit-state and compatibility error contracts."""

import numpy as np
import pytest
from sklearn.cluster import KMeans

from cxplain.errors import (
    NonExistingXkmFlavourError,
    NonExsitingXkmFlavourError,
    NotFittedError,
)
from cxplain.exkmc import ExKMCExplainer
from cxplain.neon import NeonKMeansExplainer
from cxplain.shap import ShapExplainer
from cxplain.tree import DecisionTreeExplainer, RandomForestExplainer
from cxplain.xkm import XkmExplainer


@pytest.mark.parametrize(
    "factory",
    [
        lambda data, centers, predictions: XkmExplainer(
            data, centers, "next_best", "euclidean", predictions
        ),
        lambda data, centers, predictions: NeonKMeansExplainer(
            data, centers, predictions
        ),
        lambda data, _centers, predictions: ShapExplainer(data, predictions),
        lambda data, _centers, predictions: DecisionTreeExplainer(data, predictions),
        lambda data, _centers, predictions: RandomForestExplainer(data, predictions),
        lambda data, _centers, _predictions: ExKMCExplainer(
            data, KMeans(n_clusters=2, random_state=0, n_init=1), k=2
        ),
    ],
)
def test_explain_reports_one_consistent_not_fitted_message(factory):
    data = np.array([[0.0, 0.0], [2.0, 2.0]])
    centers = np.array([[0.0, 0.0], [2.0, 2.0]])
    predictions = np.array([0, 1])

    with pytest.raises(NotFittedError, match=r"^Call fit\(\) before explain\(\)\.$"):
        factory(data, centers, predictions).explain()


def test_correct_xkm_flavour_error_name_keeps_legacy_alias():
    assert NonExsitingXkmFlavourError is NonExistingXkmFlavourError
    with pytest.raises(NonExsitingXkmFlavourError):
        XkmExplainer(
            np.array([[0.0], [1.0]]),
            np.array([[0.0], [1.0]]),
            "unknown",
            "euclidean",
            np.array([0, 1]),
        )
