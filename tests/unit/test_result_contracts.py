"""Public result shape and equality contracts without generating plots."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans

from cxplain.base_explainer import ClusterExplainedClustering as Cluster
from cxplain.base_explainer import ExplainedClustering as Explained
from cxplain.base_explainer import GlobalExplainedClustering as Global
from cxplain.base_explainer import PointwiseExplainedClustering as Pointwise
from cxplain.exkmc import ExKMCExplainer
from cxplain.tree import DecisionTreeExplainer, RandomForestExplainer

Result = Global | Cluster | Pointwise
WRAPPERS = (Global, Cluster, Pointwise)
PRESENCE = ((False, False), (False, True), (True, False), (True, True))


def _wrap(wrapper: type[Result], frame: pd.DataFrame) -> Result:
    """Wrap a table as a result, using its first row for global relevance."""
    if wrapper is Global:
        return Global(frame.iloc[0])
    return wrapper(frame)


@pytest.mark.parametrize("wrapper", WRAPPERS)
@pytest.mark.parametrize(
    ("a", "b", "equal"),
    [
        (1.0, 1.0, True),
        (1.0, 1.00001001005, True),
        (-1.0, -1.00001001005, True),
        (1.0, 1.00001002, False),
        (0.0, 0.999e-8, True),
        (0.0, 1.001e-8, False),
        (np.inf, np.inf, True),
        (-np.inf, -np.inf, True),
        (np.inf, -np.inf, False),
        (1.0, np.inf, False),
        (-1.0, -np.inf, False),
        (np.nan, np.nan, False),
        (np.nan, 1.0, False),
    ],
)
def test_numeric_equality_is_symmetric(
    wrapper: type[Result], a: float, b: float, equal: bool
) -> None:
    left, right = (_wrap(wrapper, pd.DataFrame([[x]])) for x in (a, b))
    assert bool(left == right) is equal
    assert bool(right == left) is equal


@pytest.mark.parametrize("wrapper", WRAPPERS)
def test_mixed_infinities_compare_without_warnings(wrapper: type[Result]) -> None:
    left = _wrap(wrapper, pd.DataFrame([[np.inf, -np.inf, 1.0]]))
    right = _wrap(wrapper, pd.DataFrame([[np.inf, -np.inf, 1.000001]]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with np.errstate(all="raise"):
            assert left == right
            assert right == left


@pytest.mark.parametrize("wrapper", WRAPPERS)
@pytest.mark.parametrize("columns", [["a", "different"], ["b", "a"]])
def test_feature_labels_are_ordered(wrapper: type[Result], columns: list[str]) -> None:
    frame = pd.DataFrame([[1.0, 1.0]], columns=["a", "b"])
    left = _wrap(wrapper, frame)
    right = _wrap(wrapper, frame.set_axis(columns, axis=1))
    assert left != right
    assert right != left


@pytest.mark.parametrize("wrapper", [Cluster, Pointwise])
@pytest.mark.parametrize("index", [["x", "different"], ["y", "x"]])
def test_row_labels_are_ordered(wrapper: type[Result], index: list[str]) -> None:
    frame = pd.DataFrame([[1.0], [1.0]], index=["x", "y"])
    left = _wrap(wrapper, frame)
    right = _wrap(wrapper, frame.set_axis(index))
    assert left != right
    assert right != left


@pytest.mark.parametrize("wrapper", WRAPPERS)
@pytest.mark.parametrize("shape", [(1, 1), (2, 1), (3, 3)])
def test_incompatible_shapes_are_unequal(
    wrapper: type[Result], shape: tuple[int, int]
) -> None:
    left = _wrap(wrapper, pd.DataFrame(np.ones((2, 2))))
    right = _wrap(wrapper, pd.DataFrame(np.ones(shape)))
    assert left != right
    assert right != left


@pytest.mark.parametrize("wrapper", (*WRAPPERS, Explained))
def test_unrelated_object_is_unequal(wrapper: type[Result | Explained]) -> None:
    result: Result | Explained
    if wrapper is Explained:
        result = wrapper(pd.Series([1.0]))
    else:
        result = _wrap(wrapper, pd.DataFrame([[1.0]]))
    assert result != object()
    assert object() != result


@pytest.mark.parametrize("left_presence", PRESENCE)
@pytest.mark.parametrize("right_presence", PRESENCE)
def test_optional_components_compare_symmetrically(
    left_presence: tuple[bool, bool], right_presence: tuple[bool, bool]
) -> None:
    frame = pd.DataFrame([[1.0]])
    left, right = (
        Explained(
            pd.Series([1.0]), frame if point else None, frame if cluster else None
        )
        for point, cluster in (left_presence, right_presence)
    )
    expected = left_presence == right_presence
    assert bool(left == right) is expected
    assert bool(right == left) is expected


@pytest.mark.parametrize(
    "explainer_class", [DecisionTreeExplainer, RandomForestExplainer, ExKMCExplainer]
)
def test_one_feature_global_relevance_remains_series(explainer_class) -> None:
    data = np.array([[0.0], [0.1], [1.0], [1.1]])
    labels = np.array([0, 0, 1, 1])
    if explainer_class is ExKMCExplainer:
        fitted = KMeans(n_clusters=2, random_state=0, n_init=10).fit(data)
        explainer = explainer_class(data, fitted, feature_names=["feature"], k=2)
    else:
        explainer = explainer_class(
            data,
            labels,
            feature_names=["feature"],
            random_state=0,
        )
    result = explainer.fit_explain().global_relevance_df
    assert isinstance(result, pd.Series)
    assert list(result.index) == ["feature"]
    assert result.shape == (1,)
