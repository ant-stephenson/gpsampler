"""Independent reference laws and end-to-end checks for paired Fourier draws."""

import math

import numpy as np
import pytest
from scipy.stats import norm, t
from scipy.special import gamma as gammafn

from gpsampler import DirectProposal, sample_direct_from_x
from gpsampler.maths import k_mat, k_se


METHODS = [("ordinary", 1.5), ("ordinary", np.inf), ("radial", 1.5),
           ("radial_scaled", 1.5), ("inflated", np.inf)]
X = np.array([[0., 0.], [1., 0.], [0., 1.]])


def _rho_corrected(n, noise_var, nu, d, ell):
    """Corrected Matérn radius: rho = (c_p * N)^{1/a}."""
    a = 2 * nu + d
    kappa0 = math.sqrt(2 * nu) / ell
    cp = gammafn(nu + d / 2) * kappa0**(2 * nu) / (math.pi**(d / 2) * gammafn(nu))
    N = n / noise_var
    return (cp * N)**(1 / a)


def _rho_unscaled(n, noise_var, nu, d):
    """Old (uncorrected) radius: rho = N^{1/a}."""
    return (n / noise_var)**(1 / (2 * nu + d))


@pytest.mark.parametrize("method", ["radial", "radial_scaled", "radial_unscaled"])
@pytest.mark.parametrize("nu", [0.5, 1.5, 2.5])
def test_radial_density_matches_student_t(method, nu):
    ell = 0.3
    law = DirectProposal(X[:, :1], ell, 0.01, nu, method)
    n, d = 3, 1
    if method == "radial":
        rho = _rho_corrected(n, 0.01, nu, d, ell)
    elif method == "radial_unscaled":
        rho = _rho_unscaled(n, 0.01, nu, d)
    else:  # radial_scaled
        rho = _rho_unscaled(n, 0.01, nu, d) * ell**(-2 * nu / (2 * nu + d))
    assert law.rho == pytest.approx(rho, rel=1e-12)
    w = rho * np.array([-2., -0.1, 1., 1.1, 5.])
    u = np.abs(w) / rho
    q = np.where(u <= 1, u**-0.5, u**(-2*nu - 1)) / (2 * rho * (2 + 1/(2*nu)))
    p = ell * t.pdf(w * ell, 2 * nu)
    np.testing.assert_allclose(np.exp(law.log_ratio(w[:, None])), p / q, rtol=1e-12)
    # The ratio stays bounded and positive arbitrarily far into the tail.
    far = law.log_ratio(np.array([[1e120], [1e220]]))
    assert np.isfinite(far).all()
    assert far[0] == pytest.approx(far[1])
    assert np.isneginf(law.log_ratio(np.zeros((1, 1)))[0])


def test_radial_sampling_in_three_dimensions():
    law = DirectProposal(np.ones((4, 3)), 0.5, 0.1, 1.5, "radial")
    w, _ = law.draw(50_000, np.random.default_rng(13))
    radius = np.linalg.norm(w, axis=1)
    direction = w / radius[:, None]
    np.testing.assert_allclose(direction.T @ direction / len(w), np.eye(3) / 3, atol=.008)
    u = radius / law.rho
    inside = u <= 1
    assert inside.mean() == pytest.approx(2/3, abs=.01)
    assert np.mean(u[inside] < .5) == pytest.approx(.5**1.5, abs=.01)
    assert np.mean(u[~inside] > 2) == pytest.approx(2**-3, abs=.01)


def test_inflated_uses_corrected_variance():
    """V = max(1, log N) for the corrected 'inflated' proposal."""
    x = np.array([[0., 0.], [-3., 4.]])
    law = DirectProposal(x, 2., 0.04, np.inf, "inflated")
    V = max(1.0, math.log(2 / 0.04))  # log(N) = log(50)
    assert law.V == pytest.approx(V, rel=1e-14)
    # L is still computed for the certificate
    xc = x - x.mean(axis=0)
    R2 = np.max(np.sum((xc / 2.)**2, axis=1))
    L = max(1, math.ceil((3 * R2 + math.log(50)) / math.log(2)))
    assert law.L == L
    scale = math.sqrt(V)
    w, log_ratio = law.draw(30_000, np.random.default_rng(123))
    np.testing.assert_allclose((2*w).std(axis=0), scale, rtol=.03)
    expected = (norm.logpdf(2*w) - norm.logpdf(2*w, scale=scale)).sum(axis=1)
    np.testing.assert_allclose(log_ratio, expected, atol=1e-12)


def test_inflated_old_uses_legacy_variance():
    """inflated_old uses V = 2L+1 (the old formula) for ablation."""
    x = np.array([[0., 0.], [-3., 4.]])
    law = DirectProposal(x, 2., 0.04, np.inf, "inflated_old")
    xc = x - x.mean(axis=0)
    R2 = np.max(np.sum((xc / 2.)**2, axis=1))
    L = max(1, math.ceil((3 * R2 + math.log(50)) / math.log(2)))
    assert law.L == L
    assert law.V == pytest.approx(2 * L + 1)


def test_inflated_at_low_noise_recovers_unit_weights():
    """When noise_var is large enough that log(N) < 1, V = 1 and weights = 1."""
    x = np.array([[0.], [1.]])
    law = DirectProposal(x, 1., 10., np.inf, "inflated")
    assert law.V == 1.0
    w, log_ratio = law.draw(100, np.random.default_rng(7))
    np.testing.assert_allclose(log_ratio, 0., atol=1e-15)


@pytest.mark.parametrize("method,nu", METHODS)
def test_weighted_features_reproduce_unit_scale_kernel(method, nu):
    ell = .8
    law = DirectProposal(X, ell, .01, nu, method)
    w, log_ratio = law.draw(120_000, np.random.default_rng(42))
    phase = X @ w.T
    c, s = np.cos(phase), np.sin(phase)
    weight = np.exp(log_ratio) / len(w)
    gram = (c * weight) @ c.T + (s * weight) @ s.T
    target = k_se(X, X, 1., ell) if np.isinf(nu) else k_mat(X, X, 1., ell, nu)
    np.testing.assert_allclose(gram, target, atol=.03)


@pytest.mark.parametrize("method,nu", METHODS)
def test_streamed_draw_replays_explicit_pairs(method, nu):
    m = 17
    law = DirectProposal(X, .8, .01, nu, method)
    w, log_ratio = law.draw(m, np.random.default_rng(10))
    blocks = list(law.iter_blocks(m, np.random.default_rng(10), block_size=5))
    assert [len(omega) for omega, _ in blocks] == [5, 5, 5, 2]
    np.testing.assert_array_equal(np.vstack([omega for omega, _ in blocks]), w)
    a = np.sqrt(np.exp(log_ratio) / m)
    np.testing.assert_allclose(np.concatenate([amp for _, amp in blocks]), a, atol=1e-15)
    phase = X @ w.T
    phi = np.stack((a * np.cos(phase), a * np.sin(phase)), axis=-1).reshape(len(X), 2*m)
    rng = np.random.default_rng(123)
    expected = .1 * rng.standard_normal(len(X)) + phi @ rng.standard_normal(2*m)
    for size in (1, 5, 256):
        y, approx = sample_direct_from_x(
            X, .8, .01, nu, method, m, np.random.default_rng(10), block_size=size,
            response_rng=np.random.default_rng(123),
        )
        np.testing.assert_allclose(y, expected, atol=1e-12)
        assert np.isnan(approx)


def test_ordinary_zero_noise_and_signal_scaling():
    def draw(scale, size):
        return sample_direct_from_x(X, 1., 0., .5, "ordinary", 111,
                                    np.random.default_rng(42), size, signal_var=scale)[0]

    y = draw(1., 12)
    assert np.linalg.norm(y) > 0
    np.testing.assert_allclose(draw(4., 50), 2*y, atol=1e-12)


@pytest.mark.parametrize("ell,noise_var,nu,method", [
    (1., .1, np.inf, "radial"), (1., .1, 1.5, "inflated"), (1., 0., 1.5, "radial"),
    (1., .1, 1.5, "other"), (1., -.1, 1.5, "ordinary"), (0., .1, 1.5, "ordinary"),
    (np.nan, .1, 1.5, "radial"), (1., .1, -1., "radial"),
])
def test_invalid_proposals(ell, noise_var, nu, method):
    with pytest.raises(ValueError):
        DirectProposal(X, ell, noise_var, nu, method)


def test_invalid_counts():
    law = DirectProposal(X, 1., 0.1, 1.5, "radial")
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError, match="block_size"):
        list(law.iter_blocks(2, rng, block_size=0))
    for m in (0, 1.5, -1):
        with pytest.raises(ValueError, match="positive integer"):
            law.draw(m, rng)


# -- Manuscript reference values -----------------------------------------------

def test_corrected_matern_radius_matches_manuscript():
    """Check rho values from diagnostics/variance.csv seed 2."""
    n, ell, noise = 1024, 0.1, 0.01
    x = np.random.default_rng(2).standard_normal((n, 1))
    # nu=3/2: rho = angular_scale = 135.664...
    law32 = DirectProposal(x, ell, noise, 1.5, "radial")
    assert law32.rho == pytest.approx(135.664, rel=1e-3)
    # nu=5/2: rho = 88.666...
    law52 = DirectProposal(x, ell, noise, 2.5, "radial")
    assert law52.rho == pytest.approx(88.666, rel=1e-3)


def test_corrected_se_variance_matches_manuscript():
    """V = max(1, log(1024/0.01)) = log(102400) ~ 11.537."""
    x = np.random.default_rng(2).standard_normal((1024, 1))
    law = DirectProposal(x, 0.1, 0.01, np.inf, "inflated")
    assert law.V == pytest.approx(11.5366, rel=1e-3)


def test_radial_unscaled_reproduces_old_radius():
    """radial_unscaled gives the old N^{1/a} radius for backward compat."""
    law = DirectProposal(X[:, :1], 0.3, 0.01, 1.5, "radial_unscaled")
    rho_old = (len(X) / 0.01)**(1 / (2*1.5 + 1))
    assert law.rho == pytest.approx(rho_old, rel=1e-14)
