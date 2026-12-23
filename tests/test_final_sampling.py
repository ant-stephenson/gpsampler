"""Numerical equivalence of the Fourier factors used in the final benchmark."""
import numpy as np
import pytest

from sweeps.final_sampling import feature_matrix, streaming


@pytest.fixture
def inputs():
    rng = np.random.default_rng(4319)
    x = rng.standard_normal((9, 1))
    omega = rng.standard_normal((7, 1))
    amp = rng.uniform(0.05, 0.6, len(omega))
    weights = rng.standard_normal((2 * len(omega), 4))
    noise = 0.1 * rng.standard_normal((len(x), weights.shape[1]))
    return x, omega, amp, weights, noise


@pytest.mark.parametrize("block_size", [1, 3, 7, 16])
def test_cached_feature_matrix_and_covariance(inputs, block_size):
    x, omega, amp, _, _ = inputs
    z = feature_matrix(x, omega, amp, block_size)
    phase = x @ omega.T
    expected = np.concatenate([np.cos(phase) * amp, np.sin(phase) * amp], axis=1)
    assert z.dtype == np.float64
    assert z.shape == (len(x), 2 * len(omega))
    np.testing.assert_allclose(z, expected, rtol=1e-13, atol=1e-14)

    # The covariance of the latent process excludes observation noise.
    lags = x[:, 0, None] - x[:, 0]
    kernel = np.cos(lags[:, :, None] * omega[:, 0]) @ (amp ** 2)
    np.testing.assert_allclose(z @ z.T, kernel, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("block_size", [1, 3, 7, 16])
@pytest.mark.parametrize("draws", [1, 4])
def test_streaming_matches_cached_and_sequential_draws(inputs, block_size, draws):
    x, omega, amp, weights, noise = inputs
    weights = weights[:, :draws].copy()
    noise = noise[:, :draws].copy()
    w0, e0 = weights.copy(), noise.copy()
    expected = feature_matrix(x, omega, amp, block_size) @ w0 + e0

    batch = streaming(x, omega, amp, weights, noise, block_size)
    assert batch.shape == (len(x), draws)
    np.testing.assert_allclose(batch, expected, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(weights, w0)
    np.testing.assert_array_equal(noise, e0)

    for j in range(draws):
        y = streaming(x, omega, amp, weights[:, j], noise[:, j], block_size)
        assert y.shape == (len(x),)
        np.testing.assert_allclose(y, batch[:, j], rtol=1e-13, atol=1e-13)
        np.testing.assert_array_equal(weights[:, j], w0[:, j])
        np.testing.assert_array_equal(noise[:, j], e0[:, j])
