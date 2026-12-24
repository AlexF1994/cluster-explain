"""Public forward contracts shared by standalone and batch NEON paths."""

from typing import Literal

import numpy as np
import pytest

from cxplain.neon import KMeansNetwork, NeonKMeansExplainer


@pytest.mark.parametrize("mode", ["legacy", "new"])
def test_standalone_and_batch_preserve_positive_margins(
    mode: Literal["legacy", "new"],
) -> None:
    centers = np.array([[0.0], [2.0], [5.0]])
    data = np.array([[0.0], [2.0], [1.0 - 2**-40], [5.0]])
    labels = np.array([0, 1, 0, 2])
    fitted = NeonKMeansExplainer(data, centers, labels, propagation=mode).fit()
    for x, label, cached in zip(data, labels, fitted.networks, strict=True):
        distances = np.sum((x - centers) ** 2, axis=1)
        expected = np.min(np.delete(distances, label)) - distances[label]
        network = KMeansNetwork(
            int(label),
            2 * (centers[label] - centers),
            np.sum(centers**2, axis=1) - np.sum(centers[label] ** 2),
            propagation=mode,
            midpoints=(centers[label] + centers) / 2 if mode == "new" else None,
        ).forward(x)
        np.testing.assert_allclose(network.hidden_layer, cached.hidden_layer)
        np.testing.assert_allclose(network.output, expected, rtol=1e-12, atol=0)
        np.testing.assert_allclose(cached.output, expected, rtol=1e-12, atol=0)
    assert 0 < fitted.networks[2].output < 1e-10


@pytest.mark.parametrize("mode", ["legacy", "new"])
@pytest.mark.parametrize("path", ["standalone", "batch"])
@pytest.mark.parametrize(
    "centers,x",
    [
        ([[0.0], [2.0]], 1.0),
        ([[0.0], [2.0]], 1.5),
        ([[0.0], [0.0], [2.0]], 0.0),
    ],
    ids=["tie", "wrong-assignment", "duplicate-assigned"],
)
def test_invalid_margins_do_not_commit_forward_state(
    mode: Literal["legacy", "new"],
    path: str,
    centers: list[list[float]],
    x: float,
) -> None:
    c = np.array(centers)
    if path == "batch":
        model = NeonKMeansExplainer(np.array([[x]]), c, np.array([0]), propagation=mode)
        with pytest.raises(ValueError, match="ties and non-nearest assignments"):
            model.fit()
        assert not model.is_fitted
        assert model.networks == []
    else:
        network = KMeansNetwork(
            0,
            2 * (c[0] - c),
            np.sum(c**2, axis=1),
            propagation=mode,
            midpoints=(c[0] + c) / 2 if mode == "new" else None,
        )
        with pytest.raises(ValueError, match="ties and non-nearest assignments"):
            network.forward(np.array([x]))
        assert network.hidden_layer is None
        assert network.output is None


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_standalone_margins_are_rejected(bad: float) -> None:
    network = KMeansNetwork(0, np.zeros((2, 1)), np.array([0.0, bad]))
    with pytest.raises(ValueError):
        network.forward(np.zeros(1))
    assert network.hidden_layer is None
    assert network.output is None
