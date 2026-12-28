"""Oracle checks for ExKMC's minimum-mistake threshold search."""

from itertools import product

import numpy as np
import pytest

from cxplain.exkmc_helpers import get_min_mistakes_cut


def _mistakes(X, y, centers, col, threshold) -> int:
    """Count observations whose side differs from their assigned center."""
    points_left = X[:, col] <= threshold
    centers_left = centers[y, col] <= threshold
    return int(np.count_nonzero(points_left != centers_left))


def _candidate_cuts(X, centers, valid_centers, valid_cols):
    """Enumerate all cuts that split observations and valid centers."""
    candidates = []
    valid_center_mask = np.asarray(valid_centers, dtype=bool)
    valid_center_values = centers[valid_center_mask]
    for col, enabled in enumerate(valid_cols):
        if not enabled:
            continue
        thresholds = np.unique(np.concatenate((X[:, col], valid_center_values[:, col])))
        for threshold in thresholds:
            points_left = X[:, col] <= threshold
            centers_left = valid_center_values[:, col] <= threshold
            if not points_left.any() or points_left.all():
                continue
            if not centers_left.any() or centers_left.all():
                continue
            candidates.append((int(col), float(threshold)))
    return candidates


def _oracle(X, y, centers, valid_centers, valid_cols):
    """Return the deterministic minimum-mistake cut (col, threshold, mistakes)."""
    scored = [
        (_mistakes(X, y, centers, col, threshold), col, threshold)
        for col, threshold in _candidate_cuts(X, centers, valid_centers, valid_cols)
    ]
    if not scored:
        return None
    mistakes, col, threshold = min(scored)
    return col, threshold, mistakes


def _assert_matches_oracle(X, y, centers, valid_centers, valid_cols) -> None:
    expected = _oracle(X, y, centers, valid_centers, valid_cols)
    actual = get_min_mistakes_cut(X, y, centers, valid_centers, valid_cols)
    if expected is None:
        assert actual is None
        return
    assert actual is not None
    col, threshold, mistakes = expected
    assert (actual.col, actual.threshold) == (col, threshold)
    assert _mistakes(X, y, centers, actual.col, actual.threshold) == mistakes


def test_sweep_finds_zero_mistake_cut_after_two_observations_on_right() -> None:
    X = np.array(
        [
            [7.0, 7.0],
            [4.0, 1.0],
            [1.0, 2.0],
            [4.0, 1.0],
            [3.0, 0.0],
            [4.0, 0.0],
            [5.0, 0.0],
            [1.0, 1.0],
        ]
    )
    y = np.array([2, 0, 1, 0, 0, 0, 0, 1])
    centers = np.array([[6.0, 0.0], [3.0, 4.0], [4.0, 5.0]])
    valid_centers = np.ones(3, dtype=np.int32)
    valid_cols = np.ones(2, dtype=np.int32)
    _assert_matches_oracle(X, y, centers, valid_centers, valid_cols)


@pytest.mark.parametrize("valid_cols", [[0, 1], [1, 0], [1, 1]])
def test_valid_column_and_tied_values_match_oracle(valid_cols: list[int]) -> None:
    X = np.array(
        [[0.0, 0.0], [1.0, 1.0], [1.0, 1.0], [2.0, 0.0], [3.0, 2.0], [4.0, 1.0]]
    )
    y = np.array([0, 0, 0, 1, 1, 1])
    centers = np.array([[0.5, 0.5], [3.5, 1.5]])
    _assert_matches_oracle(
        X, y, centers, np.ones(2, dtype=np.int32), np.array(valid_cols, dtype=np.int32)
    )


def test_valid_center_mask_excludes_invalid_center_values() -> None:
    X = np.array([[0.0], [0.5], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    centers = np.array([[0.0], [10.0], [3.0]])
    _assert_matches_oracle(X, y, centers, np.array([1, 0, 1]), np.ones(1, dtype=int))


@pytest.mark.parametrize("shape", [(2, 1), (3, 1)])
def test_no_nonempty_split_returns_none(shape: tuple[int, int]) -> None:
    X = np.arange(shape[0], dtype=float).reshape(shape)
    y = np.zeros(shape[0], dtype=int)
    centers = np.array([[0.0]])
    assert get_min_mistakes_cut(X, y, centers, np.ones(1), np.ones(1)) is None


def test_random_small_cases_match_brute_force_oracle() -> None:
    rng = np.random.default_rng(20261223)
    checked = 0
    for n_obs, n_centers, n_features in product(range(2, 8), range(2, 5), range(1, 4)):
        for _ in range(8):
            X = rng.integers(-2, 4, size=(n_obs, n_features)).astype(float)
            centers = rng.integers(-2, 4, size=(n_centers, n_features)).astype(float)
            y = rng.integers(0, n_centers, size=n_obs)
            valid_centers = rng.integers(0, 2, size=n_centers, dtype=np.int32)
            if valid_centers.sum() < 2:
                valid_centers[: min(2, n_centers)] = 1
            valid_cols = rng.integers(0, 2, size=n_features, dtype=np.int32)
            if valid_cols.sum() == 0:
                valid_cols[0] = 1
            _assert_matches_oracle(X, y, centers, valid_centers, valid_cols)
            checked += 1
    assert checked > 100
