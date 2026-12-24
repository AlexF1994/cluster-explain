import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.exceptions import NotFittedError as SklearnNotFittedError

from cxplain._validation import (
    validate_centers,
    validate_data,
    validate_feature_names,
    validate_predictions,
)
from cxplain.errors import InconsistentNamingError
from cxplain.exkmc import ExKMCExplainer
from cxplain.gradient import GradientExplainer
from cxplain.neon import NeonKMeansExplainer
from cxplain.shap import ShapExplainer
from cxplain.tree import DecisionTreeExplainer, RandomForestExplainer

DATA = np.array([[0, 1], [1, 2], [8, 9], [9, 10]])
CENTERS = np.array([[0, 1], [9, 10]])
PREDICTIONS = np.array([0, 0, 1, 1])
CENTER_EXPLAINERS = [GradientExplainer, NeonKMeansExplainer]
SURROGATE_EXPLAINERS = [
    ShapExplainer,
    DecisionTreeExplainer,
    RandomForestExplainer,
]
PREDICTION_EXPLAINERS = CENTER_EXPLAINERS + SURROGATE_EXPLAINERS
EXPLAINERS = PREDICTION_EXPLAINERS + [ExKMCExplainer]
INVALID_MATRICES = [
    pytest.param(np.array(1), id="scalar"),
    pytest.param(np.array([1, 2]), id="one-dimensional"),
    pytest.param(np.ones((4, 2, 1)), id="three-dimensional"),
    pytest.param(np.empty((0, 2)), id="empty-rows"),
    pytest.param(np.empty((4, 0)), id="empty-features"),
    pytest.param(np.full((4, 2), np.nan), id="nan"),
    pytest.param(np.full((4, 2), np.inf), id="infinity"),
    pytest.param(np.full((4, 2), -np.inf), id="negative-infinity"),
    pytest.param(np.ones((4, 2), dtype=complex), id="complex"),
    pytest.param(np.full((4, 2), "text"), id="strings"),
    pytest.param(np.full((4, 2), "1"), id="numeric-strings"),
]


def make_explainer(
    explainer_class,
    data=DATA,
    predictions=PREDICTIONS,
    centers=CENTERS,
    feature_names=None,
):
    if explainer_class in CENTER_EXPLAINERS:
        return explainer_class(data, centers, predictions, feature_names=feature_names)
    if explainer_class is ExKMCExplainer:
        return explainer_class(
            data,
            kmeans_fitted=KMeans(n_clusters=2, random_state=0, n_init=10),
            feature_names=feature_names,
            k=2,
        )
    return explainer_class(data, predictions, feature_names=feature_names)


@pytest.mark.parametrize("explainer_class", EXPLAINERS)
@pytest.mark.parametrize("data", INVALID_MATRICES)
def test_constructors_reject_invalid_data(explainer_class, data):
    with pytest.raises(ValueError):
        make_explainer(explainer_class, data=data)


@pytest.mark.parametrize("explainer_class", PREDICTION_EXPLAINERS)
@pytest.mark.parametrize(
    "predictions",
    [
        pytest.param(np.array(0), id="scalar"),
        pytest.param(PREDICTIONS[:, None], id="column"),
        pytest.param(PREDICTIONS[None, :], id="row"),
        pytest.param(np.array([], dtype=int), id="empty"),
        pytest.param(np.array([0, 1]), id="too-short"),
        pytest.param(np.array([0, 0, 1, 1, 1]), id="too-long"),
        pytest.param([0, 0, 1, None], id="none"),
        pytest.param([0, 0, 1, np.nan], id="nan"),
        pytest.param([0, 0, 1, np.inf], id="infinity"),
        pytest.param([0, 0, 1, -np.inf], id="negative-infinity"),
        pytest.param(np.array([0, 0, 1, np.nan], dtype=object), id="object-nan"),
        pytest.param([0, 0, 1, pd.NA], id="pandas-na"),
        pytest.param([0, 0, 1, pd.NaT], id="pandas-nat"),
    ],
)
def test_constructors_reject_invalid_predictions(explainer_class, predictions):
    with pytest.raises(ValueError):
        make_explainer(explainer_class, predictions=predictions)


@pytest.mark.parametrize("explainer_class", CENTER_EXPLAINERS)
@pytest.mark.parametrize(
    "centers",
    INVALID_MATRICES + [pytest.param(np.ones((2, 3)), id="feature-count-mismatch")],
)
def test_center_constructors_reject_invalid_centers(explainer_class, centers):
    with pytest.raises(ValueError):
        make_explainer(explainer_class, centers=centers)


@pytest.mark.parametrize("explainer_class", CENTER_EXPLAINERS)
@pytest.mark.parametrize(
    "predictions",
    [
        pytest.param([-1, 0, 1, 1], id="negative"),
        pytest.param([0, 0, 1, 2], id="out-of-bounds"),
        pytest.param([0.0, 0.0, 1.0, 1.0], id="integral-floats"),
        pytest.param([0, 0, 1, 0.5], id="fractional-floats"),
        pytest.param([False, False, True, True], id="booleans"),
        pytest.param(["0", "0", "1", "1"], id="strings"),
    ],
)
def test_center_constructors_reject_invalid_indices(explainer_class, predictions):
    with pytest.raises(ValueError):
        make_explainer(explainer_class, predictions=predictions)


@pytest.mark.parametrize("explainer_class", EXPLAINERS)
@pytest.mark.parametrize("feature_names", [[], ["only-one"], ["a", "b", "c"]])
def test_constructors_reject_feature_name_length(explainer_class, feature_names):
    with pytest.raises(InconsistentNamingError):
        make_explainer(explainer_class, feature_names=feature_names)


@pytest.mark.parametrize("explainer_class", EXPLAINERS)
@pytest.mark.parametrize(
    "feature_names",
    [
        pytest.param(["a", "a"], id="duplicates"),
        pytest.param(["a", 1], id="non-string"),
        pytest.param(["a", None], id="missing"),
        pytest.param(["a", "assigned_clusters"], id="reserved"),
    ],
)
def test_constructors_reject_invalid_feature_names(explainer_class, feature_names):
    with pytest.raises(ValueError):
        make_explainer(explainer_class, feature_names=feature_names)


@pytest.mark.parametrize("explainer_class", EXPLAINERS)
def test_constructors_accept_lists_as_float64(explainer_class):
    explainer = make_explainer(
        explainer_class,
        data=DATA.tolist(),
        centers=CENTERS.tolist(),
        predictions=PREDICTIONS.tolist(),
        feature_names=["first", "second"],
    )

    assert explainer.data.dtype == np.float64
    np.testing.assert_array_equal(explainer.data, DATA)
    assert explainer.num_features == 2
    assert explainer.feature_names == ["first", "second"]
    if explainer_class in CENTER_EXPLAINERS:
        assert explainer.cluster_centers.dtype == np.float64
        np.testing.assert_array_equal(explainer.cluster_centers, CENTERS)
    if explainer_class is not ExKMCExplainer:
        predictions = (
            explainer.predictions
            if explainer_class is NeonKMeansExplainer
            else explainer.cluster_predictions
        )
        assert isinstance(predictions, np.ndarray)
        np.testing.assert_array_equal(predictions, PREDICTIONS)
        if explainer_class in CENTER_EXPLAINERS:
            assert predictions.dtype == np.intp


@pytest.mark.parametrize("explainer_class", [GradientExplainer])
def test_center_constructors_allow_one_center(explainer_class):
    explainer = make_explainer(
        explainer_class, centers=[[0, 1]], predictions=[0, 0, 0, 0]
    )
    assert explainer.cluster_centers.shape == (1, 2)


@pytest.mark.parametrize("explainer_class", SURROGATE_EXPLAINERS)
@pytest.mark.parametrize(
    "labels",
    [
        pytest.param(["left", "left", "right", "right"], id="strings"),
        pytest.param([2, 2, 7, 7], id="noncontiguous"),
        pytest.param([-3, -3, -1, -1], id="negative"),
    ],
)
def test_surrogate_constructors_preserve_labels(explainer_class, labels):
    explainer = make_explainer(explainer_class, predictions=labels)
    assert isinstance(explainer.cluster_predictions, np.ndarray)
    np.testing.assert_array_equal(explainer.cluster_predictions, labels)


def test_gradient_stays_ready_without_fit():
    explainer = make_explainer(GradientExplainer)
    assert explainer.is_fitted
    assert explainer.fit() is explainer
    explanation = explainer.explain()
    assert explanation.pointwise_relevance_df.shape == DATA.shape


@pytest.mark.parametrize("num_features", [1, 3])
def test_exkmc_checks_center_features_before_tree_fit(num_features, monkeypatch):
    model_data = np.arange(4 * num_features).reshape(4, num_features)
    model = KMeans(n_clusters=2, random_state=0, n_init=10).fit(model_data)
    original_centers = model.cluster_centers_
    original_values = original_centers.copy()
    explainer = ExKMCExplainer(DATA, model, k=2)
    tree_fit_calls = []
    monkeypatch.setattr(
        explainer.tree, "fit", lambda *args: tree_fit_calls.append(args)
    )

    with pytest.raises(ValueError):
        explainer.fit()

    assert not tree_fit_calls
    assert not explainer.is_fitted
    assert explainer.kmeans is model
    assert model.cluster_centers_ is original_centers
    np.testing.assert_array_equal(model.cluster_centers_, original_values)


def test_exkmc_checks_fitted_model_before_centers():
    explainer = make_explainer(ExKMCExplainer)
    with pytest.raises(SklearnNotFittedError):
        explainer.fit()


def test_validation_functions_work_without_an_explainer():
    data = validate_data(DATA.tolist())
    centers = validate_centers(CENTERS.tolist(), data.shape[1], min_clusters=2)
    indices = validate_predictions(
        PREDICTIONS.tolist(), data.shape[0], centers.shape[0]
    )
    assert data.dtype == np.float64
    assert centers.dtype == np.float64
    assert indices.dtype == np.intp
    np.testing.assert_array_equal(data, DATA)
    np.testing.assert_array_equal(centers, CENTERS)
    np.testing.assert_array_equal(indices, PREDICTIONS)
    assert validate_feature_names(("first", "second"), 2) == ["first", "second"]
    assert validate_feature_names(None, 2) is None


def test_standalone_validation_preserves_external_labels():
    labels = ["left", "left", "right", "right"]
    np.testing.assert_array_equal(validate_predictions(labels, 4), labels)


def test_standalone_validation_preserves_errors():
    with pytest.raises(ValueError, match="cluster_centers must be a nonempty 2D array"):
        validate_centers([], 2)
    with pytest.raises(ValueError, match="at least 2"):
        validate_centers([[0.0, 1.0]], 2, min_clusters=2)
    with pytest.raises(TypeError, match="not a single string"):
        validate_feature_names("ab", 2)
    with pytest.raises(InconsistentNamingError):
        validate_feature_names([], 2)
