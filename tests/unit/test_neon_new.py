"""Public contracts for NEON Eq. (2) and Eq. (4), arxiv.org/abs/1906.07633."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from cxplain.neon import KMeansNetwork, NeonKMeansExplainer

DATA = np.array(
    [[0.25, 0.5], [-3.0, 0.5], [3.0, 3.0], [-0.25, 0.5], [0.5, -0.5], [3.0, 0.0]]
)
CENTERS = np.array([[-4.0, 0.0], [0.0, 0.0], [4.0, 4.0]])
LABELS = np.array([1, 0, 2, 1, 1, 1], dtype=np.int32)
WEIGHTS, BIAS, MIDPOINTS = -2.0 * CENTERS, np.sum(CENTERS**2, axis=1), CENTERS / 2


def _reference(
    data: NDArray[np.floating],
    centers: NDArray[np.floating],
    labels: NDArray[np.int32],
    beta: float | None = None,
) -> tuple[NDArray[np.floating], NDArray[np.floating], float]:
    """
    Evaluate Eq. (2) competitor weights and Eq. (4) midpoint redistribution.
    """
    margins = []
    for x, assigned in zip(data, labels, strict=True):
        distances = [
            math.fsum((float(a) - float(b)) ** 2 for a, b in zip(x, c, strict=True))
            for c in centers
        ]
        margins.append([distance - distances[assigned] for distance in distances])
    outputs = [
        min(h[k] for k in range(len(centers)) if k != assigned)
        for h, assigned in zip(margins, labels, strict=True)
    ]
    beta = len(data) / math.fsum(outputs) if beta is None else beta
    result = np.zeros_like(data)
    for row, (x, assigned, h, output) in enumerate(
        zip(data, labels, margins, outputs, strict=True)
    ):
        competitors = [k for k in range(len(centers)) if k != assigned]
        exponentials = [math.exp(-beta * (h[k] - output)) for k in competitors]
        normalizer = math.fsum(exponentials)
        for i, value in enumerate(x):
            contributions = []
            for k, exponential in zip(competitors, exponentials, strict=True):
                weight = 2.0 * float(centers[assigned, i] - centers[k, i])
                midpoint = float(centers[assigned, i] + centers[k, i]) / 2.0
                contributions.append(
                    (exponential / normalizer)
                    * (weight * (float(value) - midpoint) / h[k])
                )
            result[row, i] = output * math.fsum(contributions)
    return result, np.array(outputs), beta


def _new_scores(
    data: NDArray[np.floating],
    centers: NDArray[np.floating],
    labels: NDArray[np.int32],
    rtol: float = 1e-12,
) -> NDArray[np.floating]:
    """
    Check batch, cached and independently forwarded networks against scalar math.
    """
    expected, outputs, beta = _reference(data, centers, labels)
    with np.errstate(all="raise"):
        fitted = NeonKMeansExplainer(data, centers, labels, propagation="new").fit()
        actual = fitted.explain().pointwise_relevance_df.to_numpy()
        np.testing.assert_allclose(actual, expected, rtol=rtol, atol=1e-12)
        np.testing.assert_allclose(actual.sum(axis=1), outputs, rtol=rtol, atol=1e-12)
        norms = np.sum(centers**2, axis=1)
        for x, assigned, cached, score in zip(
            data, labels, fitted.networks, actual, strict=True
        ):
            np.testing.assert_allclose(
                cached.backward(x, beta), score, rtol=rtol, atol=1e-12
            )
            fresh = KMeansNetwork(
                int(assigned),
                2 * (centers[assigned] - centers),
                norms - norms[assigned],
                None,
                None,
                propagation="new",
                midpoints=(centers[assigned] + centers) / 2,
            )
            np.testing.assert_allclose(
                fresh.forward(x).backward(x, beta), score, rtol=rtol, atol=1e-12
            )
    return actual


def test_hand_computed_new_differs_from_legacy() -> None:
    data, centers, labels = (
        np.array([[1.5, 0.75]]),
        np.array([[0.0, 0.0], [4.0, 2.0]]),
        np.array([0], dtype=np.int32),
    )
    np.testing.assert_allclose(_new_scores(data, centers, labels), [[4.0, 1.0]])
    default = NeonKMeansExplainer(data, centers, labels).fit_explain()
    legacy = NeonKMeansExplainer(
        data, centers, labels, propagation="legacy"
    ).fit_explain()
    np.testing.assert_allclose(np.asarray(default.pointwise_relevance_df), [[5.0, 5.0]])
    np.testing.assert_allclose(
        np.asarray(default.pointwise_relevance_df),
        np.asarray(legacy.pointwise_relevance_df),
    )
    weights, bias = 2 * (centers[0] - centers), np.sum(centers**2, axis=1)
    implicit = KMeansNetwork(0, weights, bias).forward(data[0]).backward(data[0], 0.2)
    explicit = (
        KMeansNetwork(0, weights, bias, propagation="legacy")
        .forward(data[0])
        .backward(data[0], 0.2)
    )
    np.testing.assert_allclose(implicit, explicit)


@pytest.mark.parametrize("scale", [1.0, 1e100, 1e120])
def test_reference_conservation_signed_scores_and_extreme_scales(scale: float) -> None:
    actual = _new_scores(DATA * scale, CENTERS * scale, LABELS)
    expected, _, _ = _reference(DATA, CENTERS, LABELS)
    np.testing.assert_allclose(actual / scale**2, expected, rtol=1e-12, atol=1e-12)
    assert actual[-1, 0] < 0.0


def test_translation_and_center_and_feature_permutations() -> None:
    expected = _new_scores(DATA, CENTERS, LABELS)
    shift = np.array([16.0, -8.0])
    np.testing.assert_allclose(
        _new_scores(DATA + shift, CENTERS + shift, LABELS), expected, atol=1e-12
    )
    order = np.array([2, 0, 1])
    labels = np.argsort(order)[LABELS].astype(np.int32)
    np.testing.assert_allclose(
        _new_scores(DATA, CENTERS[order], labels), expected, atol=1e-12
    )
    np.testing.assert_allclose(
        _new_scores(DATA[:, ::-1], CENTERS[:, ::-1], LABELS),
        expected[:, ::-1],
        atol=1e-12,
    )


def test_constant_feature_is_zero_only_in_new() -> None:
    data, centers, labels = (
        np.array([[0.0, 1.0]]),
        np.array([[0.0, 0.0], [0.0, 4.0]]),
        np.array([0], dtype=np.int32),
    )
    np.testing.assert_allclose(_new_scores(data, centers, labels), [[0.0, 8.0]])
    with pytest.raises(ValueError):
        NeonKMeansExplainer(data, centers, labels, propagation="legacy").fit_explain()


@pytest.mark.parametrize("beta", [0.0, 0.1, 1e300, float(np.finfo(float).max)])
def test_standalone_beta_zero_and_huge_finite(beta: float) -> None:
    expected, _, _ = _reference(DATA[:1], CENTERS, LABELS[:1], beta)
    with np.errstate(all="raise"):
        network = KMeansNetwork(
            1, WEIGHTS, BIAS, propagation="new", midpoints=MIDPOINTS
        ).forward(DATA[0])
        np.testing.assert_allclose(
            network.backward(DATA[0], beta), expected[0], rtol=1e-12, atol=1e-12
        )


@pytest.mark.parametrize("beta", [-1.0, -np.inf, np.inf, np.nan])
def test_new_rejects_invalid_beta(beta: float) -> None:
    network = KMeansNetwork(1, WEIGHTS, BIAS, propagation="new", midpoints=MIDPOINTS)
    network.forward(DATA[0])
    with pytest.raises(ValueError):
        network.backward(DATA[0], beta)


@pytest.mark.parametrize("path", ["explainer", "network"])
@pytest.mark.parametrize("mode", ["invalid", "paper"])
def test_invalid_mode(path: str, mode: str) -> None:
    explainer = cast(Callable[..., NeonKMeansExplainer], NeonKMeansExplainer)
    network = cast(Callable[..., object], KMeansNetwork)
    with pytest.raises(ValueError):
        if path == "explainer":
            explainer(DATA, CENTERS, LABELS, propagation=mode).fit_explain()
        else:
            network(1, WEIGHTS, BIAS, propagation=mode)


@pytest.mark.parametrize(
    "midpoints",
    [
        None,
        np.zeros(2),
        np.zeros((3, 1)),
        np.zeros((2, 2)),
        np.full((3, 2), np.nan),
        np.full((3, 2), np.inf),
    ],
)
def test_invalid_standalone_midpoints(midpoints: NDArray[np.floating] | None) -> None:
    with pytest.raises(ValueError):
        if midpoints is None:
            network = KMeansNetwork(1, WEIGHTS, BIAS, propagation="new")
        else:
            network = KMeansNetwork(
                1, WEIGHTS, BIAS, propagation="new", midpoints=midpoints
            )
        network.forward(DATA[0]).backward(DATA[0], 1.0)


def test_propagation_is_keyword_only() -> None:
    # Dynamic call signatures intentionally exercise invalid positional inputs.
    explainer = cast(Callable[..., object], NeonKMeansExplainer)
    network = cast(Callable[..., object], KMeansNetwork)
    with pytest.raises(TypeError):
        explainer(DATA, CENTERS, LABELS, None, "new")
    with pytest.raises(TypeError):
        network(1, WEIGHTS, BIAS, None, None, "new")


@pytest.mark.parametrize("path", ["explainer", "network"])
@pytest.mark.parametrize(
    "centers",
    [[[0.0, 0.0]], [[0.0, 0.0], [2.0, 2.0]], [[0.0, 0.0], [1.0, 1.0]]],
    ids=["one-center", "tie", "wrong-label"],
)
def test_undefined_positive_margin_domain(
    path: str, centers: list[list[float]]
) -> None:
    c, x = np.array(centers), np.array([1.0, 1.0])
    with pytest.raises(ValueError):
        if path == "explainer":
            NeonKMeansExplainer(
                x[None, :], c, np.array([0]), propagation="new"
            ).fit_explain()
        else:
            KMeansNetwork(
                0,
                2 * (c[0] - c),
                np.sum(c**2, axis=1),
                propagation="new",
                midpoints=(c[0] + c) / 2,
            ).forward(x).backward(x, 1.0)


def test_batch_softmax_underflow_near_boundary_and_one_far() -> None:
    data = np.vstack((np.tile([1.0 - 1e-8, 1.0 - 1e-8], (1024, 1)), [0.25, 0.25]))
    centers = np.array([[0.0, 0.0], [2.0, 2.0], [4.0, 0.0]])
    labels = np.zeros(len(data), dtype=np.int32)
    _, outputs, beta = _reference(data, centers, labels)
    assert beta * outputs[-1] > 1000.0
    _new_scores(data, centers, labels, rtol=1e-7)
