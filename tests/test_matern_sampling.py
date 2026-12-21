"""Regression checks for the legacy Matérn and exponential RFF entry points."""

import numpy as np
import pytest

from gpsampler.maths import k_mat
from gpsampler.samplers import (
    kernel_matrix,
    rff,
    sample_direct_from_x,
    sample_mat_rff_from_x,
    sample_rff_from_x,
)


def test_default_exponential_dataset_uses_all_pairs(monkeypatch):
    # The CLI's D used to be reduced to 2049 weights for 2048 real features.
    monkeypatch.setattr(rff, "_module_rng", np.random.default_rng(1))
    x, y = rff.generate_rff_data(
        3, np.zeros(10), np.ones(10) / 10, .1, 1., 1., 330_000, "exp"
    )
    rng = np.random.default_rng(1)
    rng.multivariate_normal(np.zeros(10), np.eye(10) / 10, 3)
    expected, _ = sample_direct_from_x(x, 1., .1, .5, "ordinary", 165_000, rng)
    np.testing.assert_allclose(y, expected, atol=1e-12)


def test_legacy_gamma_argument_preserves_feature_count_and_scale():
    x = np.array([[0.], [.25], [.75]])
    expected, _ = sample_direct_from_x(
        x, .4, 0., 1.5, "ordinary", 37, np.random.default_rng(3), signal_var=2.5
    )
    assert np.linalg.norm(expected) > 0
    for G in (None, 1, 161):
        y, cov = sample_mat_rff_from_x(
            x, 2.5, 0., .4, np.random.default_rng(3), 74, G=G, nu=1.5
        )
        assert np.isnan(cov)  # streaming sampler omits the dense covariance
        np.testing.assert_allclose(y, expected, atol=1e-12)


@pytest.mark.parametrize("D", [-2, 0, 3])
def test_invalid_feature_count_rejected(D):
    args = (np.zeros((2, 1)), 1., .01, .5, np.random.default_rng(0), D)
    with pytest.raises(ValueError, match="positive and even"):
        sample_rff_from_x(*args, kernel_type="exp")
    with pytest.raises(ValueError, match="positive and even"):
        sample_mat_rff_from_x(*args, G=1, nu=1.5)


@pytest.mark.parametrize("kernel,nu", [("exp", .5), ("matern", 1.5)])
def test_two_point_covariance_at_one_lengthscale(kernel, nu):
    x = np.array([[0., 0.], [.3, .4]])
    rng = np.random.default_rng(110)
    samples = np.array([
        sample_rff_from_x(x, 1., .1, .5, rng, 32, kernel_type=kernel, nu=nu)[0]
        for _ in range(8000)
    ])
    corr = np.exp(-1) if nu == .5 else (1 + np.sqrt(3)) * np.exp(-np.sqrt(3))
    target = np.array([[1.1, corr], [corr, 1.1]])
    products = samples[:, :, None] * samples[:, None, :]
    se = products.std(axis=0, ddof=1) / np.sqrt(len(samples))
    np.testing.assert_array_less(np.abs(products.mean(axis=0) - target), 5 * se)


def test_generic_matern_handles_duplicate_points():
    x = np.array([[1.], [0.], [1.]])
    with np.errstate(invalid="raise"):
        unit = kernel_matrix(x, "matern", .3, nu=1.)
        scaled = k_mat(x, x, 2.5, .3, nu=1.)
    assert unit[0, 2] == 1. and scaled[0, 2] == 2.5
    np.testing.assert_allclose(scaled, 2.5 * unit)
    np.testing.assert_array_equal(unit[0], unit[2])
