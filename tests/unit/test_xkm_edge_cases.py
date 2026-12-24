import numpy as np
import pytest

from cxplain.errors import InconsistentNamingError
from cxplain.xkm import XkmExplainer


def make_explainer(flavour, data=None, centers=None, predictions=None, **kwargs):
    return XkmExplainer(
        np.array([[0.0, 0.0], [2.0, 0.0]]) if data is None else data,
        np.array([[0.0, 0.0], [2.0, 0.0]]) if centers is None else centers,
        flavour,
        "euclidean",
        np.array([0, 1]) if predictions is None else predictions,
        **kwargs,
    )


@pytest.mark.parametrize(
    "flavour,expected",
    [("next_best", 0.0), ("all", -np.inf), ("scatter_ratio", -np.inf)],
)
def test_constant_feature_has_documented_score_without_runtime_warnings(
    flavour, expected
):
    with np.errstate(all="raise"):
        result = make_explainer(flavour).fit_explain()
    np.testing.assert_array_equal(result.pointwise_relevance_df.iloc[:, 0], [1.0, 1.0])
    np.testing.assert_array_equal(
        result.pointwise_relevance_df.iloc[:, 1], [expected, expected]
    )
    assert result.global_relevance_df.iloc[1] == expected
    np.testing.assert_array_equal(
        result.cluster_relevance_df.iloc[:, 1], [expected, expected]
    )


@pytest.mark.parametrize("flavour", ["next_best", "all", "scatter_ratio"])
def test_comparative_flavours_reject_one_center(flavour):
    with pytest.raises(ValueError, match="at least 2"):
        make_explainer(flavour, centers=np.zeros((1, 2)), predictions=np.array([0, 0]))


def test_within_scatter_allows_one_center():
    result = make_explainer(
        "within_scatter", centers=np.zeros((1, 2)), predictions=np.array([0, 0])
    ).fit_explain()
    np.testing.assert_array_equal(
        result.pointwise_relevance_df, [[1.0, 1.0], [-7.0, 1.0]]
    )


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_integer_medoids_are_converted_before_distance_arithmetic(dtype):
    result = make_explainer(
        "next_best",
        data=np.array([[0, 1], [2, 3]], dtype=dtype),
        centers=np.array([[0, 1], [2, 3]], dtype=dtype),
    ).fit_explain()
    np.testing.assert_array_equal(result.pointwise_relevance_df, np.ones((2, 2)))


def test_scatter_ratio_supports_unused_trailing_center():
    result = make_explainer(
        "scatter_ratio", centers=np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 4.0]])
    ).fit_explain()
    np.testing.assert_array_equal(result.pointwise_relevance_df.iloc[:, 0], [1.0, 1.0])
    assert np.isneginf(result.pointwise_relevance_df.iloc[:, 1]).all()


def test_scatter_ratio_zero_alternative_distance_is_negative_infinity():
    with np.errstate(all="raise"):
        result = make_explainer(
            "scatter_ratio", data=np.array([[1.0, 0.0], [0.0, 0.0]])
        ).fit_explain()
    assert np.isneginf(result.pointwise_relevance_df.iloc[1, 0])


@pytest.mark.parametrize(
    "flavour,expected",
    [("next_best", 0.0), ("all", -np.inf), ("scatter_ratio", -np.inf)],
)
def test_duplicate_centers_at_observation_follow_zero_denominator_policy(
    flavour, expected
):
    with np.errstate(all="raise"):
        result = make_explainer(
            flavour, data=np.zeros((2, 2)), centers=np.zeros((2, 2))
        ).fit_explain()
    np.testing.assert_array_equal(
        result.pointwise_relevance_df, np.full((2, 2), expected)
    )


@pytest.mark.parametrize(
    "predictions",
    [
        np.array([-1, 1]),
        np.array([0, 2]),
        np.array([0.0, 1.0]),
        np.array([True, False]),
    ],
)
def test_invalid_center_indices_rejected(predictions):
    with pytest.raises(ValueError, match="integer.*indices|indices.*range"):
        make_explainer("all", predictions=predictions)


@pytest.mark.parametrize(
    "data",
    [
        np.zeros(2),
        np.empty((0, 2)),
        np.empty((2, 0)),
        [[np.nan, 0], [1, 0]],
        [[np.inf, 0], [1, 0]],
        [[1j, 0], [1, 0]],
        [["a", "b"], ["c", "d"]],
    ],
)
def test_invalid_data_rejected(data):
    with pytest.raises(ValueError):
        make_explainer("all", data=data)


def test_mismatched_center_features_rejected():
    with pytest.raises(ValueError, match="features"):
        make_explainer("all", centers=np.zeros((2, 3)))


@pytest.mark.parametrize("predictions", [np.array([0]), np.array([[0], [1]])])
def test_prediction_shape_rejected(predictions):
    with pytest.raises(ValueError, match="1D.*length"):
        make_explainer("all", predictions=predictions)


@pytest.mark.parametrize("names", [[], ["one"]])
def test_feature_name_length_rejected(names):
    with pytest.raises(InconsistentNamingError):
        make_explainer("all", feature_names=names)


@pytest.mark.parametrize(
    "names", [["same", "same"], ["assigned_clusters", "other"], [0, 1]]
)
def test_invalid_feature_names_rejected(names):
    with pytest.raises(ValueError):
        make_explainer("all", feature_names=names)


@pytest.mark.parametrize("flavour", ["next_best", "all", "scatter_ratio"])
def test_nonzero_tied_distances_are_neutral(flavour):
    result = make_explainer(
        flavour, data=np.ones((2, 2)), centers=np.array([[0.0, 0.0], [2.0, 2.0]])
    ).fit_explain()
    np.testing.assert_array_equal(result.pointwise_relevance_df, np.zeros((2, 2)))


@pytest.mark.parametrize("flavour", ["all", "scatter_ratio"])
def test_negative_infinity_survives_aggregation_with_multiple_rows(flavour):
    with np.errstate(all="raise"):
        result = make_explainer(
            flavour,
            data=np.array([[0.0, 0.0], [0.2, 0.0], [2.0, 0.0], [2.2, 0.0]]),
            predictions=np.array([0, 0, 1, 1]),
        ).fit_explain()
    assert np.isneginf(result.pointwise_relevance_df.iloc[:, 1]).all()
    assert np.isneginf(result.cluster_relevance_df.iloc[:, 1]).all()
    assert np.isneginf(result.global_relevance_df.iloc[1])
