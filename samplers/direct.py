"""Independent paired Fourier features for ordinary and direct spectral sampling.

Methods
-------
'ordinary'          spectrum q=p; for SE or Matérn with any nu.
'radial'            corrected Matérn proposal with rho=(c_p N)^{1/a}.
'radial_unscaled'   old Matérn proposal with rho=N^{1/a} (ablation only).
'radial_scaled'     old sensitivity variant: rho multiplied by ell^{-2nu/(2nu+d)}.
'inflated'          SE proposal with V=max(1, log N).
'inflated_old'      old SE proposal with V=2L+1 (ablation only).
"""

from __future__ import annotations

import math
from typing import Iterator, Optional, Tuple

import numpy as np

from ._utils import spectral_sampler

_RADIAL_METHODS = ("radial", "radial_scaled", "radial_unscaled")
_INFLATED_METHODS = ("inflated", "inflated_old")


def _positive_count(value, name):
    if (not isinstance(value, (int, np.integer))
            or isinstance(value, bool) or value <= 0):
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _substream(rng):
    # Separate the draws that would otherwise interleave differently when
    # changing the streaming block size. Compatible with NumPy 1.23.
    return np.random.default_rng(rng.integers(2**32, size=4, dtype=np.uint32))


class DirectProposal:
    """Frequency law for an (n, d) design with observation variance noise_var.

    Finite nu denotes a Matérn kernel. Set nu=inf for the squared exponential.
    'ordinary' draws from the spectrum of either kernel. 'radial' implements
    the corrected direct proposal with rho = (c_p N)^{1/a}. 'inflated' uses
    V = max(1, log N). The old formulas are available as 'radial_unscaled'
    and 'inflated_old' for ablation comparisons. 'radial_scaled' is a separate
    sensitivity variant with radius multiplied by ell**(-2*nu/(2*nu+d)).
    Counts m always denote independent frequency pairs (2*m real columns).
    """

    def __init__(self, x: np.ndarray, ell: float, noise_var: float, nu: float,
                 method: str):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or not x.size or not np.isfinite(x).all():
            raise ValueError("x must be a finite nonempty (n, d) matrix")
        self.n, self.d = x.shape
        if not (0 < ell < math.inf and nu > 0):
            raise ValueError("ell must be finite and positive, nu positive")
        if not (0 <= noise_var < math.inf) or (noise_var == 0 and method != "ordinary"):
            raise ValueError("noise_var must be finite and positive (zero allowed for ordinary)")
        self.ell, self.noise_var, self.nu = float(ell), float(noise_var), float(nu)
        self.method = method
        self.rho: Optional[float] = None
        self.V: Optional[float] = None
        self.L: Optional[int] = None
        if method == "ordinary":
            return
        log_n_over_noise = math.log(self.n) - math.log(noise_var)
        if method in _INFLATED_METHODS and math.isinf(nu):
            # Certificate quantities (L and U=2L+1) use centred R.
            xc = x - x.mean(axis=0)
            R2 = float(np.max(np.sum((xc / ell)**2, axis=1)))
            self.L = max(1, math.ceil((3 * R2 + log_n_over_noise) / math.log(2)))
            if method == "inflated":
                # Corrected: V = max(1, log N). The old 2L+1 is now only
                # for the certificate bound, not the proposal variance.
                self.V = max(1.0, log_n_over_noise)
            else:
                # inflated_old: legacy V = 2L+1 for ablation.
                self.V = float(2 * self.L + 1)
        elif method in _RADIAL_METHODS and math.isfinite(nu):
            a = 2 * nu + self.d
            self._log_kappa2 = math.log(2 * nu) - 2 * math.log(ell)
            if method == "radial":
                # Corrected: rho = (c_p * N)^{1/a}.
                # c_p = Gamma(nu+d/2) * kappa0^{2nu} / (pi^{d/2} * Gamma(nu))
                log_cp = (math.lgamma(a / 2) - math.lgamma(nu)
                          + nu * self._log_kappa2
                          - (self.d / 2) * math.log(math.pi))
                log_rho = (log_cp + log_n_over_noise) / a
            elif method == "radial_unscaled":
                # Old: rho = N^{1/a} (ablation).
                log_rho = log_n_over_noise / a
            else:
                # radial_scaled: old sensitivity variant.
                log_rho = log_n_over_noise / a
                log_rho -= (2 * nu / a) * math.log(ell)
            self.rho = math.exp(log_rho)
            self._inner_prob = (2 / self.d) / (2 / self.d + 1 / (2 * nu))
            # log(c_p * Z * rho**d) after cancelling the pi**(d/2) factors.
            self._log_const = (
                math.lgamma(a / 2) - math.lgamma(nu) + nu * self._log_kappa2
                + math.log(2) - math.lgamma(self.d / 2)
                + math.log(2 / self.d + 1 / (2 * nu)) + self.d * log_rho
            )
        else:
            raise ValueError(
                "Expected ordinary, radial/radial_unscaled/radial_scaled for "
                "finite nu, or inflated/inflated_old for nu=inf")

    def log_ratio(self, omega: np.ndarray) -> np.ndarray:
        """Evaluate log(p/q) at angular frequencies of shape (m, d)."""
        omega = np.asarray(omega, dtype=float)
        if omega.ndim != 2 or omega.shape[1] != self.d or not np.isfinite(omega).all():
            raise ValueError(f"omega must be a finite matrix with {self.d} columns")
        if self.method == "ordinary":
            return np.zeros(len(omega))
        if self.V is not None:
            with np.errstate(over="ignore"):
                norm2 = np.sum((self.ell * omega)**2, axis=1)
            return 0.5 * (self.d * math.log(self.V) - (1 - 1 / self.V) * norm2)

        # hypot and logaddexp avoid squaring a large power-law tail draw.
        # At zero the limiting weight is zero.
        with np.errstate(divide="ignore"):
            log_r = np.log(np.hypot.reduce(omega, axis=1))
        log_t = log_r - math.log(self.rho)
        a = 2 * self.nu + self.d
        log_g = np.where(log_t <= 0, -self.d / 2 * log_t, -a * log_t)
        return self._log_const - a / 2 * np.logaddexp(self._log_kappa2, 2 * log_r) - log_g

    def _frequencies(self, m, rng, scales):
        if self.rho is None:
            omega = spectral_sampler(m, self.d, "rbf", self.ell, rng=rng)
            if self.V is not None:
                omega *= math.sqrt(self.V)
            elif math.isfinite(self.nu):
                # One common chi-square scale per row for the multivariate t.
                u = scales.chisquare(2 * self.nu, size=(m, 1))
                omega *= np.sqrt(2 * self.nu / u)
            return omega

        direction = rng.standard_normal((m, self.d))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        coin, u = scales.random((m, 2)).T
        # Guard endpoints: u in (0,1) avoids zero radius (inner) and
        # infinite radius (tail). numpy Generator.random() returns [0,1),
        # so u=0 is possible; clip to a safe open interval.
        u = np.clip(u, np.finfo(float).tiny, 1 - np.finfo(float).eps)
        exponent = np.where(coin < self._inner_prob, 2 / self.d, -1 / (2 * self.nu))
        radius = self.rho * u**exponent
        return direction * radius[:, None]

    def draw(self, m: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        """Draw m independent frequencies and return (omega, log(p/q))."""
        m = _positive_count(m, "m")
        omega = self._frequencies(m, rng, _substream(rng))
        return omega, self.log_ratio(omega)

    def iter_blocks(self, m: int, rng: np.random.Generator,
                    block_size: int = 256) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """Yield (omega, sqrt(p/(q*m))) blocks using the full budget m."""
        m = _positive_count(m, "m")
        block_size = _positive_count(block_size, "block_size")
        scales = _substream(rng)
        for start in range(0, m, block_size):
            omega = self._frequencies(min(m - start, block_size), rng, scales)
            yield omega, np.exp(0.5 * (self.log_ratio(omega) - math.log(m)))


def sample_direct_from_x(
    x: np.ndarray, ell: float, noise_var: float, nu: float, method: str,
    m: int, rng: np.random.Generator, block_size: int = 256, *,
    response_rng: Optional[np.random.Generator] = None,
    signal_var: float = 1.0,
) -> Tuple[np.ndarray, float]:
    """Return a noisy GP draw and the np.nan covariance placeholder.

    Memory is linear in n for fixed block size and dimension. Supply a separate
    response_rng to replay a fixed setup via DirectProposal.iter_blocks with
    the same setup seed, independently changing Gaussian weights and noise.
    signal_var scales the kernel only. The manuscript uses signal_var=1.
    """
    x = np.asarray(x, dtype=float)
    proposal = DirectProposal(x, ell, noise_var, nu, method)
    if not 0 <= signal_var < math.inf:
        raise ValueError("signal_var must be nonnegative and finite")
    if response_rng is None:
        response_rng = _substream(rng)
    elif response_rng is rng:
        raise ValueError("response_rng must be separate from the setup rng")
    y = math.sqrt(noise_var) * response_rng.standard_normal(proposal.n)
    for omega, amplitude in proposal.iter_blocks(m, rng, block_size):
        g = math.sqrt(signal_var) * amplitude[:, None] * response_rng.standard_normal((len(omega), 2))
        phase = x @ omega.T
        y += np.cos(phase) @ g[:, 0] + np.sin(phase) @ g[:, 1]
    return y, np.nan
