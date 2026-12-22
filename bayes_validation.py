"""Bayesian-decision-process validation for GP prior samplers.

Public API
----------
imhof_sf             : survival function of a weighted chi-squared sum (Imhof 1961)
gaussian_bayes_error : numerical Bayes error between two zero-mean Gaussians
realised_cov_rff     : analytic realised covariance for RFF samplers
realised_cov_ciq     : analytic realised covariance for CIQ samplers
summarise_tv         : conditional TV successes and confidence limits for one design
certify              : test a fixed feature budget using independent random setups

Guards
------
G1  compute-don't-estimate    : use Imhof quadrature, never Monte-Carlo-estimate p*
G2  realised-analytic-cov     : use K̂_ξ built from realised features, not sample cov
G3  gaussianity-precondition  : non-Gaussian samplers (e.g. Lanczos) cannot be certified
G4  high-probability-framing  : report (1 − δ) upper quantile of TV, not mean
G5  clopper-pearson-intervals : certify only when conservative CP lower bound implies pass
G6  historical diagnostic     : compare TV quantile with the estimated mean minus two SEs
G7  adversarial-corroboration : separate classifier two-sample test (not part of cert path)
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import numpy.typing as npt
from scipy import integrate, linalg, stats


# ---------------------------------------------------------------------------
# Imhof (1961) quadrature — Guard G1 (compute, don't estimate)
# ---------------------------------------------------------------------------

class TVIntegrationError(ArithmeticError):
    """The requested numerical precision could not be achieved."""


def _check_tol(tol: float, minimum: float = 1e-14) -> None:
    if not minimum <= tol < 1:
        raise ValueError(f"tol must be in [{minimum:g}, 1)")


def imhof_sf(
    coeffs: npt.ArrayLike,
    x: float,
    *,
    tol: float = 1e-9,
) -> Tuple[float, float]:
    r"""Survival probability for Σ cⱼ χ²₁,ⱼ with independent variates.

    The second value estimates absolute numerical error. A failed inversion
    raises TVIntegrationError. At a point mass use the Imhof midpoint value.
    """
    _check_tol(tol, 5e-15)
    c = np.asarray(coeffs, dtype=float)
    if not np.isfinite(x) or not np.isfinite(c).all():
        raise ValueError("Coefficients and threshold must be finite")
    c = c[c != 0]
    if not c.size:
        return (0.5 if x == 0 else float(x < 0)), 0.0
    if np.all(c == c[0]):
        tail = stats.chi2.sf if c[0] > 0 else stats.chi2.cdf
        return float(tail(float(x) / float(c[0]), c.size)), 0.0
    if x <= 0 and c.min() > 0:
        return 1.0, 0.0
    if x >= 0 and c.max() < 0:
        return 0.0, 0.0

    # The integral can be concentrated near zero or far from it. Rescale
    # both sides of the event before selecting any integration limits.
    scale = float(np.max(np.abs(c)))
    c = c / scale
    x = float(x) / scale
    # |Q| ≤ χ²_n in this coupling. Markov's inequality at exponent 1/4
    # bounds either far tail by 2^(n/2) exp(-|x|/4).
    if abs(x) >= 2 * c.size * np.log(2) - 4 * np.log(tol):
        return float(x < 0), tol

    def polar(u):
        cu = c * u
        phase = 0.5 * np.arctan(cu).sum()
        amplitude = np.exp(-0.25 * np.log1p(cu * cu).sum())
        return phase, amplitude

    def kernel(u):
        phase, amplitude = polar(u)
        return np.sin(phase - 0.5 * x * u) * amplitude

    error = 0.0

    def quad(f, lo, hi, **kwargs):
        nonlocal error
        result = integrate.quad(f, lo, hi, epsabs=tol / 4, epsrel=0,
                                full_output=True, limit=300, **kwargs)
        if len(result) > 3 or not np.isfinite(result[:2]).all():
            message = result[3] if len(result) > 3 else "Non-finite result"
            raise TVIntegrationError(f"Imhof inversion failed: {message}")
        error += result[1]
        return result[0]

    # Imhof integrand sin(phase - x*u/2) * amplitude / u. For u ≥ 1,
    # log(1+c_j²u²) ≥ c_j² log(1+u²) by concavity. Thus the integral
    # beyond U is bounded by 2 U^(-C/2)/C, where C = sum(c_j²) ≥ 1.
    limit = np.exp(2 * np.log(8 / tol) / (c @ c))
    freq = abs(x) / 2
    split = limit if freq == 0 else min(limit, max(1.0, 8 / freq))
    value = quad(lambda u: kernel(u) / u, 0, 1)
    if split > 1:
        value += quad(lambda s: kernel(np.exp(s)), 0, np.log(split))
    if split == limit:
        error += tol / 4
    else:
        # In the oscillatory tail, t = |x|u/2 leaves two smooth amplitudes
        # for QUADPACK's Fourier integrator, even for very small |x|.
        def envelope(t, trig):
            phase, amplitude = polar(t / freq)
            return trig(phase) * amplitude / t

        for name, trig, sign in (("cos", np.sin, 1), ("sin", np.cos, -np.sign(x))):
            value += sign * quad(lambda t: envelope(t, trig), split * freq, np.inf,
                                 weight=name, wvar=1.0)

    p = 0.5 + value / np.pi
    error /= np.pi
    if error > tol or not -tol <= p <= 1 + tol:
        raise TVIntegrationError(f"Imhof estimate outside tolerance: p={p}, error={error}")
    return float(np.clip(p, 0, 1)), float(error)


def imhof_sf_dof(
    coeffs: npt.ArrayLike,
    x: float,
    dof: int = 1,
    *,
    tol: float = 1e-9,
) -> Tuple[float, float]:
    r"""Survival probability for Σ cⱼ χ²_{k,j} with k = *dof* per mode.

    Generalises :func:`imhof_sf`: each mode j contributes a chi-squared
    variate with *dof* degrees of freedom.  For ``dof=1`` the result is
    identical to ``imhof_sf``.  The characteristic function is
    Π_j (1 − 2i cⱼ t)^{−k/2}.
    """
    _check_tol(tol, 5e-15)
    k = int(dof)
    if k < 1:
        raise ValueError("dof must be a positive integer")
    c = np.asarray(coeffs, dtype=float)
    if not np.isfinite(x) or not np.isfinite(c).all():
        raise ValueError("Coefficients and threshold must be finite")
    c = c[c != 0]
    n = c.size
    if not n:
        return (0.5 if x == 0 else float(x < 0)), 0.0
    if np.all(c == c[0]):
        tail = stats.chi2.sf if c[0] > 0 else stats.chi2.cdf
        return float(tail(float(x) / float(c[0]), k * n)), 0.0
    if x <= 0 and c.min() > 0:
        return 1.0, 0.0
    if x >= 0 and c.max() < 0:
        return 0.0, 0.0

    scale = float(np.max(np.abs(c)))
    c = c / scale
    x = float(x) / scale
    # Markov at exponent 1/4: Pr(X > x) ≤ 2^{kn/2} exp(-x/4).
    # Requires |x| ≥ 2kn log(2) − 4 log(tol).
    if abs(x) >= 2 * k * n * np.log(2) - 4 * np.log(tol):
        return float(x < 0), tol

    half_k = k / 2.0
    quarter_k = k / 4.0

    def polar(u):
        cu = c * u
        phase = half_k * np.arctan(cu).sum()
        amplitude = np.exp(-quarter_k * np.log1p(cu * cu).sum())
        return phase, amplitude

    def kernel(u):
        phase, amplitude = polar(u)
        return np.sin(phase - 0.5 * x * u) * amplitude

    error = 0.0

    def quad(f, lo, hi, **kwargs):
        nonlocal error
        result = integrate.quad(f, lo, hi, epsabs=tol / 4, epsrel=0,
                                full_output=True, limit=300, **kwargs)
        if len(result) > 3 or not np.isfinite(result[:2]).all():
            message = result[3] if len(result) > 3 else "Non-finite result"
            raise TVIntegrationError(f"Imhof inversion failed: {message}")
        error += result[1]
        return result[0]

    # Tail bound: for u >= 1, log(1+c_j²u²) >= c_j² log(1+u²).
    # The integral beyond U decays as U^(-kC/2) with C = sum(c_j²).
    css = float(c @ c)
    limit = np.exp(2 * np.log(8 / tol) / (k * css))
    freq = abs(x) / 2
    split = limit if freq == 0 else min(limit, max(1.0, 8 / freq))
    value = quad(lambda u: kernel(u) / u, 0, 1)
    if split > 1:
        value += quad(lambda s: kernel(np.exp(s)), 0, np.log(split))
    if split == limit:
        error += tol / 4
    else:
        def envelope(t, trig):
            phase, amplitude = polar(t / freq)
            return trig(phase) * amplitude / t

        for name, trig, sign in (("cos", np.sin, 1), ("sin", np.cos, -np.sign(x))):
            value += sign * quad(lambda t: envelope(t, trig), split * freq, np.inf,
                                 weight=name, wvar=1.0)

    p = 0.5 + value / np.pi
    error /= np.pi
    if error > tol or not -tol <= p <= 1 + tol:
        raise TVIntegrationError(f"Imhof estimate outside tolerance: p={p}, error={error}")
    return float(np.clip(p, 0, 1)), float(error)


# ---------------------------------------------------------------------------
# Exact Bayes error between two zero-mean Gaussians
# ---------------------------------------------------------------------------

def gaussian_bayes_error(
    K_xi: np.ndarray,
    Khat_xi: np.ndarray,
    *,
    tol: float = 1e-9,
) -> Dict[str, Any]:
    r"""Bayes error between two centred Gaussians with equal prior weights.

    K_xi must be positive definite and Khat_xi positive semidefinite.
    Returns p_star, tv = 1 - 2*p_star, generalised eigenvalues (lambdas),
    and p_star_err and tv_err. Errors estimate numerical inversion uncertainty
    only. They exclude matrix roundoff and are not rigorous error bounds.
    TVIntegrationError signals an unresolved inversion.
    """
    _check_tol(tol)
    K_xi = np.asarray(K_xi, dtype=float)
    Khat_xi = np.asarray(Khat_xi, dtype=float)
    if (K_xi.ndim != 2 or not K_xi.size or K_xi.shape[0] != K_xi.shape[1]
            or Khat_xi.shape != K_xi.shape):
        raise ValueError("Covariances must be nonempty square matrices of equal size")
    for matrix in (K_xi, Khat_xi):
        if not np.isfinite(matrix).all() or not np.allclose(
            matrix, matrix.T, rtol=1e-10, atol=1e-13 * np.max(np.abs(matrix))
        ):
            raise ValueError("Expected finite, symmetric covariance matrices")

    L = linalg.cholesky(K_xi, lower=True)

    def report(tv, error):
        return {"p_star": (1 - tv) / 2, "tv": tv, "p_star_err": error / 2,
                "tv_err": error, "lambdas": lambdas}

    if np.array_equal(K_xi, Khat_xi):
        lambdas = np.ones(len(L))
        return report(0.0, 0.0)

    # Generalised eigenvalues of (Khat_xi, K_xi) after whitening.
    Y = linalg.solve_triangular(L, Khat_xi, lower=True)
    A = linalg.solve_triangular(L, Y.T, lower=True)
    lambdas = linalg.eigvalsh((A + A.T) / 2)
    roundoff = len(L) * np.finfo(float).eps * np.max(np.abs(lambdas))
    if lambdas[0] < -roundoff:
        raise ValueError("Khat_xi must be positive semidefinite")
    if lambdas[0] <= 0:
        # A singular Gaussian is supported on a null set of the target.
        lambdas = lambdas.clip(min=0)
        return report(1.0, 0.0)

    # Gaussian affinity bounds 1-TV from above. Avoid overflowing reciprocal
    # eigenvalues or trying to resolve exponentially small overlap.
    logs = np.log(lambdas)
    affinity = float(np.exp(-0.5 * np.log(np.cosh(logs / 2)).sum()))
    if affinity <= tol:
        return report(1.0, affinity)

    # Twice the log likelihood ratio, evaluated under each law. Form the
    # small difference once so both tails agree as lambdas approach one.
    diff = lambdas - 1
    threshold = float(logs.sum())
    p1, err1 = imhof_sf(diff / lambdas, threshold, tol=tol / 2)
    p2, err2 = imhof_sf(diff, threshold, tol=tol / 2)
    tv = p2 - p1
    if not -tol <= tv <= 1 + tol:
        raise TVIntegrationError(f"Inconsistent likelihood-ratio probabilities: TV={tv}")
    return report(float(np.clip(tv, 0, 1)), err1 + err2)


def joint_tv(
    lambdas: npt.ArrayLike,
    k: int,
    *,
    tol: float = 1e-9,
) -> Dict[str, Any]:
    r"""Joint TV for k independent draws sharing one frequency map.

    Given positive generalised eigenvalues d_j of (K̂_Ω + λI, K + λI),
    compute the total variation between k-fold products of zero-mean
    Gaussians with these covariance ratios.

    For independent U_j ~ χ²_k define (using the same convention as
    :func:`gaussian_bayes_error`, which omits the factor ½ from both
    weights and threshold):

        S = Σ_j (1 − 1/d_j) U_j
        R = Σ_j (d_j − 1) U_j
        c = Σ_j log(d_j)
        T_k = Pr(S ≤ kc) − Pr(R ≤ kc)

    Returns a dict with *tv*, *tv_err*, *k*, *lambdas*, *x_sq* (= Σ(d_j−1)²)
    and *b* (= ¼ Σ log(1 + (d_j−1)²/(4d_j))).
    """
    _check_tol(tol)
    lambdas = np.asarray(lambdas, dtype=float)
    if not np.all(lambdas > 0) or not np.all(np.isfinite(lambdas)):
        raise ValueError("Eigenvalues must be finite and positive")
    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer")

    logs = np.log(lambdas)
    diff = lambdas - 1

    # Diagnostic quantities.
    x_sq = float(np.sum(diff ** 2))
    # Affinity exponent: b = ¼ Σ log(1 + (d−1)²/(4d)).
    # Use log1p for stability when d ≈ 1.
    b = 0.25 * float(np.sum(np.log1p(diff ** 2 / (4 * lambdas))))

    def _report(tv_val, err_val):
        return {"tv": tv_val, "tv_err": err_val, "k": int(k),
                "lambdas": lambdas, "x_sq": x_sq, "b": b}

    # Exact maps: all eigenvalues equal to one.
    if np.allclose(lambdas, 1.0, rtol=1e-14, atol=1e-14):
        return _report(0.0, 0.0)

    # Affinity bound: TV ≤ √(1 − exp(−2kb)).  If exp(−kb) ≤ tol the
    # overlap is negligible and TV is effectively one.
    if k * b > -np.log(tol):
        return _report(1.0, float(np.exp(-k * b)))

    threshold = float(logs.sum())
    c_S = diff / lambdas   # 1 − 1/d_j
    c_R = diff              # d_j − 1

    p_S, err_S = imhof_sf_dof(c_S, k * threshold, dof=k, tol=tol / 2)
    p_R, err_R = imhof_sf_dof(c_R, k * threshold, dof=k, tol=tol / 2)
    tv = p_R - p_S
    err = err_S + err_R
    if not -tol <= tv <= 1 + tol:
        raise TVIntegrationError(
            f"Inconsistent joint TV: {tv} at k={k}")
    return _report(float(np.clip(tv, 0, 1)), float(err))


# ---------------------------------------------------------------------------
# Realised-covariance adapters  (Guard G2)
# ---------------------------------------------------------------------------

def realised_cov_rff(Phi: np.ndarray, sigma_xi2: float) -> np.ndarray:
    """Analytic realised covariance for an RFF sampler.

    For a sampler that draws y = Φ w + ε  (w ~ N(0, I_D), ε ~ N(0, σ²_ξ I)),
    the exact — not estimated — realised observation covariance is

        K̂_ξ = ΦΦᵀ + σ²_ξ I.

    Parameters
    ----------
    Phi : (n, D) ndarray
        RFF feature matrix (already scaled by √σ_f so that Cov(Φw) ≈ σ_f K).
    sigma_xi2 : float
        Observation noise variance σ²_ξ.

    Returns
    -------
    (n, n) ndarray
    """
    Phi = np.asarray(Phi, dtype=float)
    n = Phi.shape[0]
    return Phi @ Phi.T + sigma_xi2 * np.eye(n)


def realised_cov_ciq(M: np.ndarray, eta: float, sigma_xi2: float) -> np.ndarray:
    """Analytic realised covariance for a CIQ sampler with noise-split η.

    For a CIQ sampler the output is f̂ + ξ where ξ ~ N(0, (1-η) σ²_ξ I) and
    Cov(f̂) = M Mᵀ.  The exact realised observation covariance is therefore

        K̂_ξ = M Mᵀ + (1 − η) σ²_ξ I.

    Parameters
    ----------
    M : (n, n) ndarray
        CIQ operator applied to the identity, i.e. M[:, j] = CIQ(eⱼ).
    eta : float
        Noise-split parameter η ∈ (0, 1).
    sigma_xi2 : float
        Observation noise variance σ²_ξ.

    Returns
    -------
    (n, n) ndarray
    """
    M = np.asarray(M, dtype=float)
    n = M.shape[0]
    return M @ M.T + (1.0 - eta) * sigma_xi2 * np.eye(n)


# ---------------------------------------------------------------------------
# Internal helpers for certify
# ---------------------------------------------------------------------------

def _clopper_pearson(k: int, n: int, alpha: float) -> Tuple[float, float]:
    """Conservative Clopper–Pearson binomial confidence interval.

    Returns (lower, upper) such that P(lower ≤ p ≤ upper) ≥ 1 − α.
    """
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def _two_sample_classifier(
    samples_p: np.ndarray,
    samples_q: np.ndarray,
    *,
    n_cv: int = 5,
    rng: Optional[np.random.Generator] = None,
) -> float:
    """Adversarial two-sample test via cross-validated logistic-regression classifier.

    Concatenates R samples from p and R from q, labels them 0/1, and trains a
    logistic-regression classifier on degree-2 polynomial features.  Returns the
    cross-validated balanced accuracy.

    An accuracy near ½ indicates indistinguishability; near 1 indicates the
    distributions are easily separable.  Used for Guard G7.

    Parameters
    ----------
    samples_p, samples_q : (R, n) ndarray
        R draws from each distribution.
    n_cv : int
        Number of cross-validation folds.
    rng : Generator, optional
        Random state for cross-validation splitting.

    Returns
    -------
    float
        Cross-validated balanced accuracy ∈ [0, 1].
    """
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, cross_val_score
        from sklearn.preprocessing import PolynomialFeatures
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Guard G7 requires scikit-learn: pip install scikit-learn"
        ) from exc

    R = samples_p.shape[0]
    X = np.vstack([samples_p, samples_q])
    y = np.concatenate([np.zeros(R, dtype=int), np.ones(R, dtype=int)])

    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_feat = poly.fit_transform(X)

    seed = int(rng.integers(2**31)) if rng is not None else 0
    cv = StratifiedKFold(n_splits=n_cv, shuffle=True, random_state=seed)
    clf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
    scores = cross_val_score(clf, X_feat, y, cv=cv, scoring="balanced_accuracy")
    return float(scores.mean())


# ---------------------------------------------------------------------------
# G3 exception
# ---------------------------------------------------------------------------

class NonGaussianSamplerError(ValueError):
    """Raised by certify when the sampler output is known to be non-Gaussian.

    Guard G3: total-variation certification from the realised covariance alone
    is invalid for non-Gaussian samplers (e.g. Lanczos, whose Krylov basis
    depends on the same random vector u used to form the sample).
    """


# ---------------------------------------------------------------------------
# Certification — Guards G1–G7
# ---------------------------------------------------------------------------

def _check_target(eps, delta, alpha):
    if not 0 <= eps <= 1 or not 0 < delta < 1 or not 0 < alpha < 1:
        raise ValueError("Require eps in [0, 1], delta and alpha in (0, 1)")


def summarise_tv(
    tvs: npt.ArrayLike,
    tv_errors: npt.ArrayLike,
    *,
    eps: float,
    delta: float,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Evaluate a fixed budget on independent feature sets for one design.

    The target is Pr(TV ≤ eps | X) ≥ 1 − delta. The empirical quantile and
    mean describe the point estimates. Pass/fail decisions use the numerical
    error estimates. A non-finite result or an interval crossing eps is
    unresolved and prevents certification. Quadrature errors are estimates,
    so the confidence statement assumes the numerical decisions are valid.

    cp_lo and cp_hi are a two-sided (1 − alpha) Clopper–Pearson interval.
    cp_lower and cp_upper are separate one-sided (1 − alpha) limits. To be
    conservative, unresolved cases count as failures for lower limits and
    passes for upper limits. Use fresh confirmation trials after tuning.
    """
    _check_target(eps, delta, alpha)
    tvs = np.asarray(tvs, dtype=float)
    errors = np.asarray(tv_errors, dtype=float)
    if tvs.ndim != 1 or not tvs.size or tvs.shape != errors.shape:
        raise ValueError("tvs and tv_errors must be matching nonempty vectors")
    if np.any((tvs < 0) | (tvs > 1)) or np.any(errors < 0):
        raise ValueError("TV must lie in [0, 1] and errors must be nonnegative")
    R = len(tvs)
    valid = np.isfinite(tvs) & np.isfinite(errors)
    passed = int(np.sum(valid & (np.minimum(1, tvs + errors) <= eps)))
    failed = int(np.sum(valid & (tvs - errors > eps)))
    unresolved = R - passed - failed
    possible = R - failed
    lo = _clopper_pearson(passed, R, alpha)[0]
    hi = _clopper_pearson(possible, R, alpha)[1]
    lower = (float(stats.beta.ppf(alpha, passed, R - passed + 1))
             if passed else 0.0)
    upper = (float(stats.beta.isf(alpha, possible + 1, failed))
             if failed else 1.0)
    if unresolved:
        status = "unresolved"
    elif lower >= 1 - delta:
        status = "certified"
    elif upper < 1 - delta:
        status = "failed"
    else:
        status = "insufficient_evidence"

    return {
        "status": status,
        "certified": status == "certified",
        "pass_count": passed,
        "fail_count": failed,
        "unresolved_count": unresolved,
        "pass_rate": passed / R,
        "tv_quantile": float(np.quantile(tvs, 1 - delta)),
        "tv_mean": float(np.mean(tvs)),
        "cp_lo": lo,
        "cp_hi": hi,
        "cp_lower": lower,
        "cp_upper": upper,
        "eps": eps,
        "delta": delta,
        "alpha": alpha,
        "R": R,
    }


def conditional_tv_paired(
    d_i: npt.ArrayLike,
    n_samples: int,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    r"""Estimate conditional TV via the paired Bernoulli identity.

    For generalised eigenvalues d_i of (Khat+lambdaI, A), define
        b   = 0.5 * sum(log d_i)
        S0  = 0.5 * sum((1 - 1/d_i) * Z_i^2)
        S1  = 0.5 * sum((d_i - 1) * Z_i^2)
    with iid Z_i ~ N(0,1). TV = Pr(S0 <= b < S1) since S1 >= S0 pointwise
    when the SAME normals are used.

    Returns tv (estimate), tv_se (standard error), n_samples.
    """
    d_i = np.asarray(d_i, dtype=float)
    if not np.all(d_i > 0) or not np.all(np.isfinite(d_i)):
        raise ValueError("Eigenvalues d_i must be finite and positive")
    if n_samples < 1:
        raise ValueError("n_samples must be positive")

    b = 0.5 * np.sum(np.log(d_i))
    # Coefficients for the quadratic forms
    c0 = 0.5 * (1 - 1 / d_i)       # coeffs for S0
    c1 = 0.5 * (d_i - 1)            # coeffs for S1

    hits = 0
    for _ in range(n_samples):
        z2 = rng.standard_normal(len(d_i))**2
        s0 = float(c0 @ z2)
        s1 = float(c1 @ z2)
        if s0 <= b < s1:
            hits += 1

    tv = hits / n_samples
    tv_se = np.sqrt(tv * (1 - tv) / n_samples) if n_samples > 1 else 0.0
    return {"tv": tv, "tv_se": tv_se, "n_samples": n_samples}


def certify(
    sampler: Callable[..., Tuple[np.ndarray, np.ndarray]],
    theta: Dict[str, Any],
    K_xi: np.ndarray,
    *,
    R: int,
    eps: float,
    delta: float,
    alpha: float = 0.05,
    tol: float = 1e-9,
    is_gaussian: bool = True,
    include_g7: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    """Test Pr(TV ≤ eps | X) ≥ 1 − delta at confidence 1 − alpha.

    Fix the design and budget before calling. Each sampler(**theta) call
    must redraw an independent setup and return (y, Khat_xi) with the
    conditional analytic covariance, including noise. Repeated response
    draws on the same features do not count as independent trials. The
    Gaussian model must hold after conditioning on the setup. Finite
    right-hand-side-dependent Krylov iterations generally violate this.

    Returns the fields of summarise_tv plus per-trial tvs, tv_errors and
    p_stars, with NaNs denoting failed inversions. The legacy g6_ok and
    optional g7_accuracy diagnostics do not affect certification.
    """
    if not is_gaussian:
        raise NonGaussianSamplerError(
            "G3: covariance-based TV certification requires conditional Gaussianity."
        )
    if not isinstance(R, (int, np.integer)) or R <= 0:
        raise ValueError("R must be a positive integer")
    _check_target(eps, delta, alpha)
    _check_tol(tol)
    K_xi = np.asarray(K_xi, dtype=float)
    tvs = np.full(R, np.nan)
    tv_errors = np.full(R, np.nan)
    p_stars = np.full(R, np.nan)
    samples = []
    for r in range(R):
        y, Khat_xi = sampler(**theta)
        if include_g7:
            samples.append(np.asarray(y, dtype=float))
        Khat_xi = np.asarray(Khat_xi, dtype=float)
        if not np.isfinite(Khat_xi).all():
            raise ValueError(
                f"G2 violation on realisation {r}: expected a finite analytic covariance."
            )
        try:
            res = gaussian_bayes_error(K_xi, Khat_xi, tol=tol)
        except TVIntegrationError:
            continue  # Keep the unresolved trial in the denominator.
        tvs[r] = res["tv"]
        tv_errors[r] = res["tv_err"]
        p_stars[r] = res["p_star"]

    report = summarise_tv(tvs, tv_errors, eps=eps, delta=delta, alpha=alpha)

    # Retain the historical comparison as a descriptive diagnostic only.
    # An upper quantile can legitimately be smaller than the mean.
    sem = np.std(tvs, ddof=1) / np.sqrt(R) if R > 1 else 0.0
    g6_ok = bool(report["tv_quantile"] >= report["tv_mean"] - 2 * sem - 1e-9)
    g7_accuracy = None
    if include_g7:
        rng = rng if rng is not None else np.random.default_rng()
        true_samples = rng.multivariate_normal(np.zeros(K_xi.shape[0]), K_xi, R)
        g7_accuracy = _two_sample_classifier(true_samples, np.asarray(samples), rng=rng)
    return dict(report, tvs=tvs, tv_errors=tv_errors, p_stars=p_stars,
                g6_ok=g6_ok, g7_accuracy=g7_accuracy)
