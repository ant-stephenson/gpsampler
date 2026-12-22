"""Verification tests for joint_tv and imhof_sf_dof.

Covers all five mandated checks from the experiment prompt plus
unit tests for imhof_sf_dof consistency with the existing imhof_sf.
"""
import math

import numpy as np
import pytest
from scipy import stats

from gpsampler.bayes_validation import (
    gaussian_bayes_error,
    imhof_sf,
    imhof_sf_dof,
    joint_tv,
    TVIntegrationError,
)


# -----------------------------------------------------------------------
# imhof_sf_dof unit tests
# -----------------------------------------------------------------------

class TestImhofSfDof:
    """imhof_sf_dof must reproduce imhof_sf at dof=1."""

    @pytest.mark.parametrize("coeffs,x", [
        ([1.5, -0.5, 2.0], 0.5),
        ([1.5, -0.5, 2.0], 1.0),
        ([1.5, -0.5, 2.0], 3.0),
        ([0.3, 0.7], 0.0),
        ([0.3, 0.7], 2.0),
        ([-1.0, 2.0, -0.5, 1.5], 0.8),
    ])
    def test_matches_dof1(self, coeffs, x):
        p1, e1 = imhof_sf(coeffs, x)
        p2, e2 = imhof_sf_dof(coeffs, x, dof=1)
        assert abs(p1 - p2) < 1e-12, f"p1={p1}, p2={p2}"

    @pytest.mark.parametrize("dof", [1, 2, 5, 10, 32])
    def test_equal_coeffs_vs_chi2(self, dof):
        """When all coefficients equal c, sum is c * chi^2_{k*n}."""
        c_val = 1.7
        n = 4
        coeffs = [c_val] * n
        x = 5.0
        p, _ = imhof_sf_dof(coeffs, x, dof=dof)
        expected = float(stats.chi2.sf(x / c_val, dof * n))
        assert abs(p - expected) < 1e-10, f"p={p}, expected={expected}"

    def test_empty_coeffs(self):
        p, e = imhof_sf_dof([], 0.0, dof=5)
        assert p == 0.5 and e == 0.0

    def test_all_positive_x_negative(self):
        p, e = imhof_sf_dof([1.0, 2.0], -1.0, dof=3)
        assert p == 1.0

    def test_dof_must_be_positive(self):
        with pytest.raises(ValueError, match="positive integer"):
            imhof_sf_dof([1.0], 0.5, dof=0)


# -----------------------------------------------------------------------
# Check 1: identical covariances give zero for every k
# -----------------------------------------------------------------------

class TestIdenticalZero:
    @pytest.mark.parametrize("k", [1, 2, 4, 8, 16, 32])
    def test_identity_eigenvalues(self, k):
        lambdas = np.ones(8)
        result = joint_tv(lambdas, k)
        assert result["tv"] < 1e-10
        assert result["tv_err"] == 0.0
        assert result["x_sq"] == 0.0

    def test_near_identity(self):
        """Eigenvalues very close to 1 should give near-zero TV."""
        lambdas = np.ones(8) + 1e-14 * np.arange(8)
        result = joint_tv(lambdas, 4)
        assert result["tv"] < 1e-6


# -----------------------------------------------------------------------
# Check 2: single variance ratio 1.4 reference values
# -----------------------------------------------------------------------

def _chi2_cdf(k, x):
    """Chi-square CDF using the same method as check_bounds.py / variance_example.py."""
    z = x / 2
    if k % 2:
        p = math.erf(math.sqrt(z))
    else:
        p = 1 - math.exp(-z)
    a = 0.5 if k % 2 else 1.0
    while a < k / 2:
        p -= math.exp(-z) * z ** a / math.gamma(a + 1)
        a += 1
    return p


def _tv_ratio_1_4(k):
    """TV for a single eigenvalue d=1.4 at draw count k."""
    d = 1.4
    x = k * math.log(d) / (d - 1)
    return _chi2_cdf(k, d * x) - _chi2_cdf(k, x)


class TestSingleRatio:
    """Check 2: T_1=0.08122499, T_2=0.12320033, T_32=0.49645777."""

    @pytest.mark.parametrize("k,expected", [
        (1, 0.08122499),
        (2, 0.12320033),
        (32, 0.49645777),
    ])
    def test_reference_values(self, k, expected):
        result = joint_tv(np.array([1.4]), k)
        assert abs(result["tv"] - expected) < 5e-6, \
            f"k={k}: got {result['tv']}, expected {expected}"

    @pytest.mark.parametrize("k", [1, 2, 4, 8, 14, 16, 32])
    def test_cross_check_with_chi2(self, k):
        """Verify joint_tv matches the analytic chi-square formula."""
        expected = _tv_ratio_1_4(k)
        result = joint_tv(np.array([1.4]), k)
        assert abs(result["tv"] - expected) < 1e-5, \
            f"k={k}: got {result['tv']}, formula gives {expected}"


# -----------------------------------------------------------------------
# Check 3: block-diagonal covariance comparison
# -----------------------------------------------------------------------

class TestBlockDiagonal:
    """Compare joint_tv against explicit kn x kn gaussian_bayes_error."""

    @pytest.mark.parametrize("k", [1, 2, 4])
    def test_small_mixed_spectrum(self, k):
        """Eigenvalues both above and below one."""
        lambdas = np.array([0.5, 1.2, 1.8, 3.0])
        n = len(lambdas)
        # Build kn x kn block-diagonal covariances.
        # A = I_kn, Ahat = diag(lambdas repeated k times).
        A_block = np.eye(k * n)
        Ahat_block = np.diag(np.tile(lambdas, k))
        ref = gaussian_bayes_error(A_block, Ahat_block)
        result = joint_tv(lambdas, k)
        margin = ref["tv_err"] + result["tv_err"] + 1e-8
        assert abs(result["tv"] - ref["tv"]) < margin, \
            f"k={k}: joint_tv={result['tv']}, block_diag={ref['tv']}, margin={margin}"

    def test_k1_matches_original(self):
        """At k=1, joint_tv must agree with gaussian_bayes_error."""
        lambdas = np.array([0.7, 1.0, 1.5, 2.0])
        A = np.eye(len(lambdas))
        Ahat = np.diag(lambdas)
        ref = gaussian_bayes_error(A, Ahat)
        result = joint_tv(lambdas, 1)
        margin = ref["tv_err"] + result["tv_err"] + 1e-8
        assert abs(result["tv"] - ref["tv"]) < margin

    @pytest.mark.parametrize("k", [1, 2])
    def test_two_eigenvalues(self, k):
        """Small n=2 case for fast validation."""
        lambdas = np.array([0.8, 1.5])
        n = len(lambdas)
        A_block = np.eye(k * n)
        Ahat_block = np.diag(np.tile(lambdas, k))
        ref = gaussian_bayes_error(A_block, Ahat_block)
        result = joint_tv(lambdas, k)
        margin = ref["tv_err"] + result["tv_err"] + 1e-8
        assert abs(result["tv"] - ref["tv"]) < margin


# -----------------------------------------------------------------------
# Check 4: paired Monte Carlo consistency
# -----------------------------------------------------------------------

class TestPairedMC:
    """Pr(S <= c < R) with same chi-squared draws."""

    @pytest.mark.parametrize("k", [1, 4, 16])
    def test_paired_estimate(self, k):
        lambdas = np.array([0.8, 1.3, 2.0, 0.6, 1.5])
        result = joint_tv(lambdas, k)

        # Paired MC estimate using same U_j for both quadratic forms.
        rng = np.random.default_rng(42)
        c_S = 1 - 1 / lambdas          # (1 - 1/d_j)
        c_R = lambdas - 1              # (d_j - 1)
        c_val = k * float(np.log(lambdas).sum())
        n_mc = 200_000
        hits = 0
        for _ in range(n_mc):
            U = rng.chisquare(k, size=len(lambdas))
            S = float(c_S @ U)
            R = float(c_R @ U)
            if S <= c_val < R:
                hits += 1
        mc_tv = hits / n_mc
        mc_se = math.sqrt(mc_tv * (1 - mc_tv) / n_mc) if n_mc > 1 else 0.0
        tolerance = 5 * mc_se + result["tv_err"] + 1e-6
        assert abs(result["tv"] - mc_tv) < tolerance, \
            f"k={k}: joint_tv={result['tv']}, mc={mc_tv}±{mc_se}"


# -----------------------------------------------------------------------
# Check 5: monotonicity in k and affinity bounds
# -----------------------------------------------------------------------

class TestMonotonicityAndBounds:
    """T_k nondecreasing in k, satisfying 1-exp(-kb) <= T_k <= sqrt(1-exp(-2kb))."""

    @pytest.mark.parametrize("lambdas", [
        np.array([0.7, 1.5, 2.0]),
        np.array([0.5, 1.2, 1.8, 3.0]),
        np.array([1.4]),
    ])
    def test_monotonicity_and_bounds(self, lambdas):
        b = 0.25 * float(np.sum(np.log1p((lambdas - 1) ** 2 / (4 * lambdas))))
        prev_tv = 0.0
        for k in [1, 2, 4, 8, 16, 32]:
            result = joint_tv(lambdas, k)
            tv = result["tv"]
            err = result["tv_err"]

            # Monotonicity: T_k >= T_{k-1} (within numerical error).
            assert tv >= prev_tv - err - 1e-8, \
                f"k={k}: tv={tv} < prev={prev_tv}"
            prev_tv = tv

            # Lower bound: 1 - exp(-kb).
            lower = 1 - math.exp(-k * b)
            assert tv >= lower - err - 1e-6, \
                f"k={k}: tv={tv} < lower bound {lower}"

            # Upper bound: sqrt(1 - exp(-2kb)).
            arg = -2 * k * b
            upper = math.sqrt(1 - math.exp(arg)) if arg > -700 else 1.0
            assert tv <= upper + err + 1e-6, \
                f"k={k}: tv={tv} > upper bound {upper}"

    def test_b_matches_returned_value(self):
        lambdas = np.array([0.8, 1.3, 2.0])
        result = joint_tv(lambdas, 4)
        b_expected = 0.25 * float(np.sum(np.log1p((lambdas - 1) ** 2 / (4 * lambdas))))
        assert abs(result["b"] - b_expected) < 1e-14


# -----------------------------------------------------------------------
# k=1 matches gaussian_bayes_error on a random covariance pair
# -----------------------------------------------------------------------

class TestK1Consistency:
    def test_random_covariance_pair(self):
        """Build a random SPD pair, verify joint_tv(lambdas, 1) matches."""
        rng = np.random.default_rng(123)
        n = 6
        A_half = rng.standard_normal((n, n))
        A = A_half @ A_half.T + 0.5 * np.eye(n)
        B_half = rng.standard_normal((n, n))
        B = B_half @ B_half.T + 0.5 * np.eye(n)
        ref = gaussian_bayes_error(A, B)
        result = joint_tv(ref["lambdas"], 1)
        margin = ref["tv_err"] + result["tv_err"] + 1e-8
        assert abs(result["tv"] - ref["tv"]) < margin


# -----------------------------------------------------------------------
# Edge cases
# -----------------------------------------------------------------------

class TestEdgeCases:
    def test_invalid_eigenvalues(self):
        with pytest.raises(ValueError, match="positive"):
            joint_tv(np.array([0.0, 1.0]), 1)

    def test_invalid_k(self):
        with pytest.raises(ValueError, match="positive integer"):
            joint_tv(np.array([1.5]), 0)

    def test_large_mismatch_gives_tv_near_one(self):
        """Very large eigenvalue ratio should give TV close to 1."""
        lambdas = np.array([100.0])
        result = joint_tv(lambdas, 4)
        assert result["tv"] > 0.99
