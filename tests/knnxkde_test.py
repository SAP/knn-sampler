"""Numeric and behavioral tests for the KNNxKDE distance/sampling core."""

import numpy as np
import pytest
from sklearn.metrics.pairwise import euclidean_distances, nan_euclidean_distances

from src.imputation.knnxkde import (
    KNNxKDE,
    nan_std_euclidean_distances,
    select_givers,
    select_receivers,
)


def sample_matrix() -> np.ndarray:
    """Three complete donors and one receiver missing the second feature."""
    return np.array(
        [
            [0.0, 0.0],
            [1.0, 1.0],
            [2.0, 2.0],
            [1.0, np.nan],
        ]
    )


def test_select_receivers_and_givers():
    data = sample_matrix()
    pattern = np.array([False, True])
    np.testing.assert_array_equal(select_receivers(data, pattern), [3])
    np.testing.assert_array_equal(select_givers(data, pattern), [0, 1, 2])
    np.testing.assert_array_equal(
        select_receivers(data, np.array([False, False])), [0, 1, 2]
    )


def test_nan_std_euclidean_distances_on_complete_data():
    rng = np.random.default_rng(0)
    data = rng.normal(size=(6, 3))
    sigmas = np.nanstd(data, axis=0)
    expected = np.sqrt(euclidean_distances(data, data, squared=True))
    np.testing.assert_allclose(
        nan_std_euclidean_distances(data, data, sigmas), expected, atol=1e-7
    )


def test_nan_std_euclidean_distances_adds_missing_feature_variance():
    """With unit sigmas, a missing Y coordinate contributes sigma^2 = 1."""
    data = sample_matrix()
    receivers = data[3:]
    givers = data[:3]
    # sklearn rescales observed-coordinate distances for missing dimensions;
    # kNNxKDE instead adds the variance of each unobserved coordinate.
    assert not np.allclose(
        nan_std_euclidean_distances(receivers, givers, np.ones(2)) ** 2,
        nan_euclidean_distances(receivers, givers, squared=True),
    )
    np.testing.assert_allclose(
        nan_std_euclidean_distances(receivers, givers, np.ones(2)) ** 2,
        [[2.0, 1.0, 2.0]],
        atol=1e-12,
    )


def test_nan_std_euclidean_distances_constant_sigma_column_is_ignored():
    receivers = np.array([[0.0, 7.0, np.nan]])
    givers = np.array([[1.0, 7.0, 2.0], [3.0, 7.0, 4.0]])
    sigmas = np.array([1.0, 0.0, 1.0])
    dist = nan_std_euclidean_distances(receivers, givers, sigmas)
    assert np.isfinite(dist).all()
    np.testing.assert_allclose(dist, [[np.sqrt(2.0), np.sqrt(10.0)]], atol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"h": -0.01},
        {"tau": 0.0},
        {"tau": -1.0},
        {"metric": "invalid"},
    ],
)
def test_invalid_constructor_options_raise_value_error(kwargs):
    with pytest.raises(ValueError):
        KNNxKDE(**kwargs)


@pytest.mark.parametrize("nb_draws", [0, -1])
def test_invalid_nb_draws_raises(nb_draws):
    estimator = KNNxKDE()
    with pytest.raises(ValueError, match="nb_draws must be >= 1"):
        estimator.impute_samples(sample_matrix(), nb_draws=nb_draws)
    with pytest.raises(ValueError, match="nb_draws must be >= 1"):
        estimator.impute_mean(sample_matrix(), nb_draws=nb_draws)


@pytest.mark.parametrize("metric", ["nan_eucl", "nan_std_eucl"])
def test_impute_samples_is_reproducible_and_does_not_touch_global_rng(metric):
    data = sample_matrix()
    estimator = KNNxKDE(h=0.01, tau=0.2, metric=metric)
    global_state_before = np.random.get_state()

    first = estimator.impute_samples(data, nb_draws=20, random_state=7)
    second = estimator.impute_samples(data, nb_draws=20, random_state=7)
    other = estimator.impute_samples(data, nb_draws=20, random_state=8)

    assert set(first) == {(3, 1)}
    assert first.keys() == second.keys() == other.keys()
    np.testing.assert_array_equal(first[(3, 1)], second[(3, 1)])
    assert not np.array_equal(first[(3, 1)], other[(3, 1)])
    assert np.random.get_state()[1].tolist() == global_state_before[1].tolist()


def test_impute_mean_fills_missing_cell_with_finite_mean():
    data = sample_matrix()
    result = KNNxKDE(h=0.0, tau=0.2).impute_mean(data, nb_draws=50, random_state=7)
    assert result.shape == data.shape
    assert np.isfinite(result).all()
    assert not np.isnan(result[3, 1])
    assert 0.0 <= result[3, 1] <= 2.0


def test_local_distribution_returns_normalized_weights_and_donor_values():
    data = sample_matrix()
    distrib = KNNxKDE(tau=0.2).local_distribution(data)
    assert set(distrib) == {(3, 1)}
    weights, values = distrib[(3, 1)]
    np.testing.assert_allclose(weights.sum(), 1.0)
    np.testing.assert_array_equal(values, [0.0, 1.0, 2.0])


def test_patterns_without_suitable_donors_are_left_unchanged():
    data = np.array([[np.nan, 1.0], [np.nan, 2.0]])
    estimator = KNNxKDE()
    assert estimator.impute_samples(data, random_state=7) == {}
    mean_result = estimator.impute_mean(data, random_state=7)
    np.testing.assert_array_equal(np.isnan(mean_result), np.isnan(data))
    np.testing.assert_allclose(mean_result[~np.isnan(data)], data[~np.isnan(data)])
    assert estimator.local_distribution(data) == {}
