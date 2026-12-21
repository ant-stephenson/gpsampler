"""Appendix F per-frequency diagnostics on a fixed, moderate-size design."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.special import expit

from gpsampler.samplers._utils import kernel_matrix
from gpsampler.samplers.direct import DirectProposal
from gpsampler.samplers.lrff import nystrom_factor, recursive_rls


def _forms(chol, cosine, sine):
    """Return u* A^-1 u and |u^T A^-1 u|² for each column of u = c + i s."""
    c = solve_triangular(chol, cosine, lower=True, check_finite=False)
    s = solve_triangular(chol, sine, lower=True, check_finite=False)
    cc = np.einsum("ij,ij->j", c, c)
    ss = np.einsum("ij,ij->j", s, s)
    cs = np.einsum("ij,ij->j", c, s)
    return cc + ss, (cc - ss)**2 + 4 * cs**2


class VarianceDiagnostic:
    """Exact design summaries and Monte Carlo estimates of v_q/r².

    The dense K and lower Cholesky factor of A = K + noise_var I are
    shared across different integration methods. Use nu=inf for SE.
    """

    def __init__(self, x: np.ndarray, ell: float, noise_var: float, nu: float):
        if not 0 < noise_var < np.inf:
            raise ValueError("noise_var must be finite and positive for whitening")
        self.x = np.array(x, dtype=np.float64, copy=True)
        self._ordinary = DirectProposal(self.x, ell, noise_var, nu, "ordinary")
        self.ell, self.noise_var, self.nu = float(ell), float(noise_var), float(nu)
        kind = "rbf" if np.isinf(nu) else "matern"
        self.K = kernel_matrix(self.x, kind=kind, ell=ell, nu=nu)
        self.chol = cholesky(self.K + noise_var * np.eye(len(self.x)), lower=True)
        mu = np.maximum(np.linalg.eigvalsh(self.K), 0.0)
        visible = mu / (mu + noise_var)
        self.r = float(visible.sum())
        self.h = float(visible @ visible)

    def _sketch(self, rng):
        """Build one sketch, testing both matrix inequalities on this setup."""
        landmarks = recursive_rls(self.K, lam=self.noise_var, rng=rng)
        B = nystrom_factor(self.K, landmarks)
        approx = B @ B.T
        spectrum = np.linalg.eigvalsh(self.K - approx)
        lo, hi = float(spectrum[0]), float(spectrum[-1])
        # Unit diagonal bounds the kernel norm by n.
        tol = 100 * np.finfo(float).eps * len(self.x)
        chol = cholesky(approx + self.noise_var * np.eye(len(self.x)), lower=True)
        # E_p[alpha_tilde] = tr(A_tilde^-1 E_p[M]). No finite proposal pool.
        normalizer = float(np.trace(cho_solve((chol, True), self.K)))
        return chol, {
            "sketch_rank": len(landmarks),
            "sketch_residual": max(abs(lo), abs(hi)),
            "sketch_min_eig": lo,
            "sketch_pass": bool(lo >= -tol and hi <= self.noise_var + tol),
            "normalizer": normalizer,
        }

    def _frequencies(self, proposal, count, rng, integration):
        """Return draws, log(p/base) and the change of measure base/t."""
        omega, log_weight = proposal.draw(count, rng)
        if integration == "native":
            return omega, log_weight, np.ones(count)
        if integration != "mixture":
            raise ValueError("integration must be native or mixture")

        # For integration only, t = (base + s)/2. The auxiliary s covers
        # important frequencies that may be rare under the base law.
        se = np.isinf(self.nu)
        aux = DirectProposal(self.x, self.ell / 2 if se else self.ell,
                             self.noise_var, self.nu, "ordinary" if se else "radial_scaled")
        mask = rng.random(count) < 0.5
        if mask.any():
            omega[mask] = aux.draw(int(mask.sum()), rng)[0]
            log_weight[mask] = proposal.log_ratio(omega[mask])
        if se:
            # s has twice the standard deviation of the ordinary Gaussian.
            log_p_s = proposal.d * np.log(2) - 0.375 * np.sum((omega * self.ell)**2, axis=1)
        else:
            log_p_s = aux.log_ratio(omega)
        return omega, log_weight, 2 * expit(log_p_s - log_weight)

    def estimate(self, method: str, n_freq: int, rng: np.random.Generator,
                 sketch_rng=None, block_size: int = 256, *, integration="native") -> dict:
        """Integrate over n_freq independent frequencies, conditional on X.

        The base law is q for direct methods and p for the oracle and
        Nyström. Mixture integration adds an auxiliary law with probability
        1/2 and corrects the integrand by base/t. This leaves q unchanged.
        For Nyström,
        pass a separate sketch_rng to keep the sketch fixed across integration
        replicates. The reported standard errors describe integration alone.

        The centred estimator uses E_q[w alpha] = r. The raw estimator
        reports the conventional second moment minus h. Both are normalised
        by r². Trace ratio estimates E_q[w alpha]/r (target one).
        """
        if not isinstance(n_freq, (int, np.integer)) or n_freq < 2:
            raise ValueError("n_freq must be at least two for an integration SE")
        if not isinstance(block_size, (int, np.integer)) or block_size < 1:
            raise ValueError("block_size must be a positive integer")
        leverage = method in ("oracle", "nystrom")
        proposal = self._ordinary if leverage or method == "ordinary" else (
            DirectProposal(self.x, self.ell, self.noise_var, self.nu, method)
        )
        omega, log_weight, base_over_t = self._frequencies(proposal, n_freq, rng, integration)
        info = dict(sketch_rank=None, sketch_residual=None, sketch_min_eig=None,
                    sketch_pass=None, normalizer=None)
        if method == "nystrom":
            sketch_chol, info = self._sketch(rng if sketch_rng is None else sketch_rng)
        elif method == "oracle":
            info["normalizer"] = self.r

        centred, raw, trace = np.empty((3, n_freq))
        offset = self.h / self.r**2
        for start in range(0, n_freq, block_size):
            idx = slice(start, start + block_size)
            phase = self.x @ omega[idx].T
            c, s = np.cos(phase), np.sin(phase)
            alpha, gamma_sq = _forms(self.chol, c, s)
            if leverage:
                score = _forms(sketch_chol, c, s)[0] if method == "nystrom" else alpha
                q_over_p = score / info["normalizer"]
                weight = 1 / q_over_p
                correction = base_over_t[idx] * q_over_p
            else:
                correction = base_over_t[idx]
                weight = np.exp(log_weight[idx])

            # v/r² = 1/2 - h/r² + E_q[(w alpha/r - 1)² + |w gamma/r|²]/2.
            # The nonnegative remainder avoids cancellation near the oracle.
            t = weight * alpha / self.r
            g2 = (weight / self.r)**2 * gamma_sq
            centred[idx] = 0.5 - offset + 0.5 * correction * ((t - 1)**2 + g2)
            raw[idx] = 0.5 * correction * (t**2 + g2) - offset
            trace[idx] = correction * t

        if not all(np.isfinite(a).all() for a in (centred, raw, trace)):
            raise FloatingPointError(f"non-finite {method} variance integrand")
        mean = float(centred.mean())
        return dict(
            v_over_r2=mean, v=mean * self.r**2,
            mc_se=float(centred.std(ddof=1) / np.sqrt(n_freq)),
            trace_ratio=float(trace.mean()),
            raw_v_over_r2=float(raw.mean()),
            raw_mc_se=float(raw.std(ddof=1) / np.sqrt(n_freq)),
            **info,
        )
