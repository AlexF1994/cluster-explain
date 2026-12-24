"""Public contracts for scoped NEON arithmetic errors and NumPy settings."""

from typing import Literal

import numpy as np
import pytest

from cxplain.neon import KMeansNetwork, NeonKMeansExplainer


@pytest.mark.parametrize("mode", ["legacy", "new"])
@pytest.mark.parametrize("underflow", ["ignore", "raise"])
def test_success_restores_error_settings(
    mode: Literal["legacy", "new"], underflow: str
) -> None:
    with np.errstate(over="ignore", invalid="warn", divide="ignore", under=underflow):
        before = np.geterr()
        data = np.array([[1.0, 2.0]])
        fitted = NeonKMeansExplainer(
            data,
            np.array([[0.0, 0.0], [4.0, 4.0]]),
            np.array([0]),
            propagation=mode,
        ).fit()
        fitted.explain()
        network = fitted.networks[0]
        network.forward(data[0]).backward(data[0], beta=1e300)
        assert np.geterr() == before


@pytest.mark.parametrize("operation", ["norms", "forward", "fit", "legacy", "new"])
def test_arithmetic_failures_restore_settings_and_identify_operation(
    operation: str,
) -> None:
    with np.errstate(all="ignore"):
        before = np.geterr()
        fitted = None
        quantity = {
            "norms": "center norms",
            "forward": "margins",
            "fit": "margins",
            "legacy": "Legacy NEON relevance",
            "new": "New NEON relevance",
        }[operation]
        with pytest.raises(ValueError, match=quantity) as caught:
            if operation == "norms":
                NeonKMeansExplainer(
                    np.ones((1, 2)), np.full((2, 2), 1e200), np.array([0])
                )
            elif operation == "forward":
                KMeansNetwork(
                    0, np.array([[0.0, 0.0], [1e308, 1e308]]), np.zeros(2)
                ).forward(np.array([2.0, 2.0]))
            elif operation == "fit":
                fitted = NeonKMeansExplainer(
                    np.full((1, 2), 1e160),
                    np.array([[0.0, 0.0], [1e150, 1e150]]),
                    np.array([0]),
                )
                fitted.fit()
            elif operation == "legacy":
                network = KMeansNetwork(
                    0, np.array([[0.0], [4.0], [-4.0]]), np.array([0.0, 1e300, 2e300])
                )
                x = np.array([-1 / 3 + 1e-15])
                network.forward(x).backward(x, beta=1e-300)
            else:
                network = KMeansNetwork(
                    0,
                    np.array([[0.0], [1e308]]),
                    np.array([0.0, 1.0]),
                    propagation="new",
                    midpoints=np.array([[0.0], [-2.0]]),
                )
                network.forward(np.zeros(1)).backward(np.zeros(1), beta=1.0)
        assert np.geterr() == before
        # BLAS may return infinity without raising; final finiteness checks must remain.
        if operation != "forward":
            assert isinstance(caught.value.__cause__, FloatingPointError)
        if fitted is not None:
            assert not fitted.is_fitted
            assert fitted.networks == []


@pytest.mark.parametrize("mode", ["legacy", "new"])
def test_domain_failure_is_not_relabelled_as_arithmetic_overflow(
    mode: Literal["legacy", "new"],
) -> None:
    with np.errstate(all="warn"):
        before = np.geterr()
        fitted = NeonKMeansExplainer(
            np.ones((1, 2)),
            np.array([[0.0, 0.0], [2.0, 2.0]]),
            np.array([0]),
            propagation=mode,
        )
        with pytest.raises(ValueError, match="ties") as caught:
            fitted.fit()
        assert caught.value.__cause__ is None
        assert not fitted.is_fitted
        assert np.geterr() == before
