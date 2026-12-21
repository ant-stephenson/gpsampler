"""Computable bound certificates for direct frequency proposals.

These are DIAGNOSTIC functions that compute sufficient feature counts from
the manuscript's theorems. They do not allocate features automatically.
Compare bounds in log space where relevant.

Manuscript references: Theorem 3.1, Theorem 4.1/4.2, Appendix E/F.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np


def matern_bound(x: np.ndarray, ell: float, noise_var: float, nu: float,
                 *, u: Optional[float] = None) -> Dict[str, float]:
    r"""Matérn certificate bound B_{q_Mat} from Theorem 4.1 and Appendix E.

    Returns B, u_opt, B_at_u1, rho, Z, C_chi, W, and constituent terms.
    Uses angular frequency with unit signal variance throughout.

    Parameters
    ----------
    x : (n, d) array
        Input design, centred (subtract mean before calling).
    ell : float
        Kernel lengthscale.
    noise_var : float
        Observation noise variance lambda.
    nu : float
        Matérn smoothness (finite, positive).
    u : float, optional
        Cutoff dilation. If None, use u_opt from the bound optimisation.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    n, d = x.shape
    if not (0 < ell < math.inf and 0 < nu < math.inf and 0 < noise_var < math.inf):
        raise ValueError("ell, nu, and noise_var must be finite and positive")
    N = n / noise_var
    a = 2 * nu + d
    kappa0 = math.sqrt(2 * nu) / ell
    log_kappa2 = math.log(2 * nu) - 2 * math.log(ell)

    # c_p = Gamma(nu+d/2) * kappa0^{2nu} / (pi^{d/2} * Gamma(nu))
    log_cp = (math.lgamma(a / 2) - math.lgamma(nu)
              + nu * log_kappa2 - (d / 2) * math.log(math.pi))
    cp = math.exp(log_cp)

    # rho = (c_p * N)^{1/a}
    log_rho = (log_cp + math.log(N)) / a
    rho = math.exp(log_rho)

    # Z = |S^{d-1}| * (2/d + 1/(2*nu))
    # |S^{d-1}| = 2*pi^{d/2}/Gamma(d/2)
    Z = 2 * math.exp((d / 2) * math.log(math.pi) - math.lgamma(d / 2)) * (2 / d + 1 / (2 * nu))

    # b, W, J for the pointwise envelope
    b = d + 4 * nu
    xc = x - x.mean(axis=0)
    W = 1.0 + float(np.mean(np.sum(np.abs(xc)**b, axis=1))) if d == 1 else \
        1.0 + float(np.mean(np.linalg.norm(xc, axis=1)**b))
    J = math.ceil(b / 4)

    # D_j and C_chi
    root_moment = math.exp(math.lgamma((d + a) / 2) - math.lgamma(d / 2)) ** (1 / a)
    D_vals = []
    for j in range(1, J + 1):
        bracket = 1 + math.sqrt(j) * root_moment / kappa0
        D_j = bracket**a / math.sqrt(4 * math.pi * j) ** d if d == 1 else \
              bracket**a * (4 * math.pi * j)**(-d / 2)
        D_vals.append(D_j)
    C_chi = sum(math.comb(J, j) * math.sqrt(D_vals[j - 1]) for j in range(1, J + 1))**2

    # u_opt = max(1, (b*W/(d*C_chi))^{1/(d+b)})
    if u is None:
        u_opt = max(1.0, (b * W / (d * C_chi))**(1 / (d + b)))
    else:
        u_opt = float(u)

    B_at_u = Z * rho**d * max(1.0, C_chi * u_opt**d + W * u_opt**(-b))
    B_at_u1 = Z * rho**d * max(1.0, C_chi + W)

    return dict(
        B=B_at_u, u_opt=u_opt, B_at_u1=B_at_u1, rho=rho,
        Z=Z, C_chi=C_chi, W=W, J=J, D_vals=D_vals,
        cp=cp, kappa0=kappa0, a=a, b=b, N=N,
    )


def se_bound(x: np.ndarray, ell: float, noise_var: float) -> Dict[str, float]:
    r"""SE certificate bound B_{q_SE} from Theorem 4.2 and Appendix F.

    Returns B, L, U, V, R and constituent terms.

    Parameters
    ----------
    x : (n, d) array
        Input design, centred (subtract mean before calling).
    ell : float
        Kernel lengthscale.
    noise_var : float
        Observation noise variance lambda.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    n, d = x.shape
    if not (0 < ell < math.inf and 0 < noise_var < math.inf):
        raise ValueError("ell and noise_var must be finite and positive")
    N = n / noise_var
    log_N = math.log(N)
    V = max(1.0, log_N)

    xc = x - x.mean(axis=0)
    R = float(np.max(np.linalg.norm(xc, axis=1))) / ell
    L = max(1, math.ceil((3 * R**2 + log_N) / math.log(2)))
    U = 2 * L + 1
    e = math.e
    B = e * (e + 1) * (L + 1)**d * (V / U)**(d / 2)

    return dict(B=B, L=L, U=U, V=V, R=R, N=N)


def sufficient_count(B: float, eps: float, delta_omega: float,
                     *, v_q: Optional[float] = None) -> Dict[str, object]:
    r"""Sufficient feature count m from Theorem 3.1.

    With B >= B_q the sufficient count is
        ceil[9 B^2 (1 + sqrt(log(1/delta_omega)))^2 / (4 eps^2)]
    or if v_q is known,
        ceil[9 (sqrt(v_q) + B sqrt(log(1/delta_omega)))^2 / (4 eps^2)]

    Parameters
    ----------
    B : float
        Envelope bound B_q (from matern_bound or se_bound).
    eps : float
        Target conditional TV tolerance.
    delta_omega : float
        Setup failure probability.
    v_q : float, optional
        Known per-frequency variance v_q. If None, uses B*r bound.
    """
    if not (0 < eps <= 1 and 0 < delta_omega < 1 and B > 0):
        raise ValueError("eps in (0,1], delta_omega in (0,1), B > 0")
    log_inv_delta = math.log(1 / delta_omega)
    if v_q is not None and v_q < 0:
        raise ValueError("v_q must be nonnegative")
    # McDiarmid bound (always available)
    m_mcdiarmid = math.ceil(9 * B**2 * (1 + math.sqrt(log_inv_delta))**2 / (4 * eps**2))
    # Variance bound (if v_q is known)
    m_variance = None
    if v_q is not None:
        m_variance = math.ceil(9 * v_q / (4 * eps**2 * delta_omega))
        # Also the sharper McDiarmid with known v_q
        m_sharp = math.ceil(
            9 * (math.sqrt(v_q) + B * math.sqrt(log_inv_delta))**2 / (4 * eps**2))
    else:
        m_sharp = m_mcdiarmid

    return dict(
        m_mcdiarmid=m_mcdiarmid,
        m_variance=m_variance,
        m_sharp=m_sharp,
        B=B, eps=eps, delta_omega=delta_omega, v_q=v_q,
    )
