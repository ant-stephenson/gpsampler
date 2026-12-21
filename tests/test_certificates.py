"""Tests for certificate bound computations (Appendix E/F)."""

import math

import numpy as np
import pytest

from gpsampler.samplers.certificates import matern_bound, se_bound, sufficient_count


@pytest.fixture
def x_seed2():
    x = np.random.default_rng(2).standard_normal(1024)
    x -= x.mean()
    return x[:, None]


@pytest.fixture
def x_seed42():
    x = np.random.default_rng(42).standard_normal(1024)
    x -= x.mean()
    return x[:, None]


class TestMaternBound:
    def test_seed2_nu32(self, x_seed2):
        result = matern_bound(x_seed2, 0.1, 0.01, 1.5)
        assert result['rho'] == pytest.approx(135.664, rel=1e-3)
        assert result['B'] == pytest.approx(3684.26, rel=1e-2)
        assert result['u_opt'] == pytest.approx(1.769, rel=1e-2)
        assert result['B_at_u1'] == pytest.approx(26801.49, rel=1e-2)

    def test_seed2_nu52(self, x_seed2):
        result = matern_bound(x_seed2, 0.1, 0.01, 2.5)
        assert result['rho'] == pytest.approx(88.666, rel=1e-3)
        assert result['B'] == pytest.approx(12465.13, rel=1e-2)
        assert result['u_opt'] == pytest.approx(1.829, rel=1e-2)
        assert result['B_at_u1'] == pytest.approx(800204.55, rel=5e-2)

    def test_seed42_nu32(self, x_seed42):
        result = matern_bound(x_seed42, 0.1, 0.01, 1.5)
        assert result['B'] == pytest.approx(3665.81, rel=1e-2)
        assert result['u_opt'] == pytest.approx(1.760, rel=1e-2)

    def test_u_equals_one_gives_B_at_u1(self, x_seed2):
        result = matern_bound(x_seed2, 0.1, 0.01, 1.5, u=1.0)
        assert result['B'] == pytest.approx(result['B_at_u1'], rel=1e-6)

    def test_raises_on_invalid_params(self):
        x = np.ones((10, 1))
        with pytest.raises(ValueError):
            matern_bound(x, 0.1, 0.01, -1.5)
        with pytest.raises(ValueError):
            matern_bound(x, 0.0, 0.01, 1.5)


class TestSEBound:
    def test_seed2(self, x_seed2):
        result = se_bound(x_seed2, 0.1, 0.01)
        assert result['V'] == pytest.approx(11.537, rel=1e-3)
        assert result['U'] == pytest.approx(8561, rel=1e-3)
        assert result['B'] == pytest.approx(1588.40, rel=1e-2)

    def test_seed42(self, x_seed42):
        result = se_bound(x_seed42, 0.1, 0.01)
        assert result['V'] == pytest.approx(11.537, rel=1e-3)
        assert result['B'] == pytest.approx(1830.72, rel=1e-2)

    def test_raises_on_invalid_params(self):
        x = np.ones((10, 1))
        with pytest.raises(ValueError):
            se_bound(x, 0.0, 0.01)


class TestSufficientCount:
    def test_monotone_in_eps(self):
        m1 = sufficient_count(100, 0.1, 0.05)
        m2 = sufficient_count(100, 0.2, 0.05)
        assert m1['m_mcdiarmid'] > m2['m_mcdiarmid']

    def test_monotone_in_B(self):
        m1 = sufficient_count(100, 0.1, 0.05)
        m2 = sufficient_count(200, 0.1, 0.05)
        assert m2['m_mcdiarmid'] > m1['m_mcdiarmid']

    def test_variance_bound_with_known_vq(self):
        result = sufficient_count(100, 0.1, 0.05, v_q=50.0)
        assert result['m_variance'] is not None
        assert result['m_variance'] > 0

    def test_raises_on_invalid(self):
        with pytest.raises(ValueError):
            sufficient_count(100, 0.0, 0.05)
        with pytest.raises(ValueError):
            sufficient_count(100, 0.1, 0.0)
        with pytest.raises(ValueError):
            sufficient_count(-1, 0.1, 0.05)
