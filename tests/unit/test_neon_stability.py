"""Numerical contracts for NEON's legacy competitor-normalized propagation."""

import math
from collections.abc import Iterator
from typing import Literal

import numpy as np
import pytest
from numpy.typing import NDArray

from cxplain.errors import NotFittedError
from cxplain.neon import KMeansNetwork, NeonKMeansExplainer

DATA = np.array([[0.25, 0.5], [-3.0, 0.5], [3.0, 3.0], [-0.25, 0.5], [0.5, -0.5]])
CENTERS = np.array([[-4.0, 0.0], [0.0, 0.0], [4.0, 4.0]])
PREDICTIONS = np.array([1, 0, 2, 1, 1], dtype=np.int32)
OBSERVATION = np.array([1.0, 2.0])
WEIGHTS = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 1.0]])
PublicPath = Literal["network", "explainer"]


@pytest.fixture(autouse=True)
def strict_arithmetic() -> Iterator[None]:
    """
    Fail on unexpected floating-point errors in every public path and reference.
    """
    with np.errstate(all="raise"):
        yield


def _legacy_reference(
    observation: NDArray[np.floating],
    weights: NDArray[np.floating],
    hidden: NDArray[np.floating],
    index_actual: int,
    beta: float,
) -> NDArray[np.floating]:
    """
    Evaluate legacy feature scores with scalar sums over unassigned centers.
    """
    competitors = [k for k in range(len(hidden)) if k != index_actual]
    output = min(float(hidden[k]) for k in competitors)
    exponentials = [math.exp(-beta * (float(hidden[k]) - output)) for k in competitors]
    normalizer = math.fsum(exponentials)
    result = []
    for i, value in enumerate(observation):
        contributions = [(value - weights[k, i] / 4.0) * hidden[k] for k in competitors]
        # Legacy normalization sums competitors per feature, not features per center.
        weighted = math.fsum(
            p * c for p, c in zip(exponentials, contributions, strict=True)
        )
        result.append(output * weighted / (normalizer * math.fsum(contributions)))
    return np.array(result)


def _batch_reference(
    data: NDArray[np.floating],
    centers: NDArray[np.floating],
    predictions: NDArray[np.int32],
) -> tuple[NDArray[np.floating], NDArray[np.floating], float]:
    """
    Return scalar-loop relevance, squared-distance margins and mean-margin beta.
    """
    margins = []
    for observation, assigned in zip(data, predictions, strict=True):
        distances = np.sum((observation - centers) ** 2, axis=1)
        margins.append(distances - distances[assigned])
    outputs = [min(np.delete(h, k)) for h, k in zip(margins, predictions, strict=True)]
    beta = len(data) / math.fsum(outputs)
    relevance = [
        _legacy_reference(x, 2 * (centers[k] - centers), h, int(k), beta)
        for x, h, k in zip(data, margins, predictions, strict=True)
    ]
    return np.array(relevance), np.array(margins), beta


def _public_scores(
    data: NDArray[np.floating],
    centers: NDArray[np.floating],
    predictions: NDArray[np.int32],
    path: PublicPath,
) -> NDArray[np.floating]:
    """
    Evaluate batch scores or independently forwarded networks with public inputs.
    """
    fitted = NeonKMeansExplainer(data, centers, predictions).fit()
    if path == "explainer":
        return fitted.explain().pointwise_relevance_df.to_numpy()
    beta = len(data) / math.fsum(float(n.output) for n in fitted.networks)
    scores = []
    for observation, network in zip(data, fitted.networks, strict=True):
        network.forward(observation)
        scores.append(network.backward(observation, beta))
    return np.array(scores)


def test_backward_before_forward_raises_not_fitted() -> None:
    network = KMeansNetwork(0, np.array([[0.0, 0.0], [1.0, 1.0]]), np.zeros(2))
    with pytest.raises(NotFittedError):
        network.backward(np.array([1.0, 2.0]), beta=1.0)


@pytest.mark.parametrize(
    ("beta", "bias", "hidden"),
    [
        (b, [0.0, 3.0, 5.0], [0.0, 6.0, 9.0])
        for b in [0.0, 0.1, 1.0, 1e300, float(np.finfo(float).max)]
    ]
    + [pytest.param(1.0, [0.0, 1000.0, 2000.0], [0.0, 1003.0, 2004.0], id="underflow")],
)
def test_backward_matches_reference(
    beta: float, bias: list[float], hidden: list[float]
) -> None:
    network = KMeansNetwork(0, WEIGHTS, np.array(bias))
    expected = _legacy_reference(OBSERVATION, WEIGHTS, np.array(hidden), 0, beta)
    actual = network.forward(OBSERVATION).backward(OBSERVATION, beta)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("beta", [-1.0, -np.inf, np.inf, np.nan])
def test_backward_rejects_invalid_beta(beta: float) -> None:
    network = KMeansNetwork(0, WEIGHTS, np.array([0.0, 3.0, 5.0]))
    network.forward(OBSERVATION)
    with pytest.raises(ValueError):
        network.backward(OBSERVATION, beta)


@pytest.mark.parametrize("path", ["network", "explainer"])
@pytest.mark.parametrize(
    ("observation", "centers"),
    [
        ([2.0, 1.0], [[0.0, 0.0], [4.0, 0.0], [8.0, 0.0]]),
        ([3.0, 3.0], [[0.0, 0.0], [4.0, 4.0], [8.0, 0.0]]),
        ([0.0, 1.0], [[0.0, 0.0], [0.0, 4.0], [0.0, 8.0]]),
        ([1.0, 1.0], [[0.0, 0.0], [0.0, 0.0], [4.0, 4.0]]),
        ([1.0, 2.0], [[0.0, 0.0]]),
    ],
    ids=["tie", "wrong-label", "zero-sum", "duplicate-assigned", "one-center"],
)
def test_undefined_legacy_cases_raise_value_error(
    path: PublicPath,
    observation: list[float],
    centers: list[list[float]],
) -> None:
    data = np.array([observation])
    center_array = np.array(centers)
    with pytest.raises(ValueError):
        if path == "explainer":
            NeonKMeansExplainer(data, center_array, np.array([0])).fit_explain()
        else:
            weights = 2.0 * (center_array[0] - center_array)
            norms = np.sum(center_array**2, axis=1)
            network = KMeansNetwork(0, weights, norms - norms[0]).forward(data[0])
            network.backward(data[0], beta=1.0)


@pytest.mark.parametrize("duplicate_competitors", [False, True])
def test_signed_reference(duplicate_competitors: bool) -> None:
    data, centers, predictions = DATA, CENTERS, PREDICTIONS
    if duplicate_competitors:
        data = np.array([[1.0, 2.0]])
        centers = np.array([[0.0, 0.0], [4.0, 4.0], [4.0, 4.0]])
        predictions = np.array([0], dtype=np.int32)
    expected, _, _ = _batch_reference(data, centers, predictions)
    for path in ("network", "explainer"):
        actual = _public_scores(data, centers, predictions, path)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    assert duplicate_competitors or np.any(expected < 0.0)


@pytest.mark.parametrize("scale", [1e100, 1e120])
@pytest.mark.parametrize("path", ["network", "explainer"])
def test_extreme_scale_invariance(scale: float, path: PublicPath) -> None:
    expected = _public_scores(DATA, CENTERS, PREDICTIONS, path)
    actual = _public_scores(DATA * scale, CENTERS * scale, PREDICTIONS, path)
    np.testing.assert_allclose(actual / scale**2, expected, rtol=1e-12, atol=1e-12)


def test_batch_softmax_handles_near_boundary_observations_and_one_far_margin() -> None:
    data = np.vstack((np.tile([1.0 - 1e-8, 1.0 - 1e-8], (1024, 1)), [0.25, 0.25]))
    centers = np.array([[0.0, 0.0], [2.0, 2.0], [4.0, 0.0]])
    predictions = np.zeros(len(data), dtype=np.int32)
    expected, margins, beta = _batch_reference(data, centers, predictions)
    assert beta * min(margins[-1, 1:]) > 1000.0
    explainer = NeonKMeansExplainer(data, centers, predictions).fit()
    actual = explainer.explain().pointwise_relevance_df.to_numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-12)
    far_relevance = explainer.networks[-1].backward(data[-1], beta)
    np.testing.assert_allclose(far_relevance, expected[-1], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("path", ["network", "explainer"])
def test_unrepresentable_forward_raises(path: PublicPath) -> None:
    data = np.array([[2.0, 2.0]])
    centers = np.array([[0.0, 0.0], [1e200, 1e200]])
    with pytest.raises(ValueError):
        if path == "network":
            KMeansNetwork(0, centers * 1e108, np.zeros(2)).forward(data[0])
        else:
            NeonKMeansExplainer(data, centers, np.array([0])).fit()
