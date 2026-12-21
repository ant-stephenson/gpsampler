"""Independent references for the manuscript's per-frequency diagnostic."""

import numpy as np
import pytest
from scipy.integrate import quad

from gpsampler.samplers.direct import DirectProposal
from sweeps.variance import VarianceDiagnostic


@pytest.mark.parametrize("method,nu", [
    ("ordinary", 0.5), ("radial", 1.5), ("radial_scaled", 2.5),
    ("inflated", np.inf), ("oracle", 1.5), ("nystrom", 1.5),
])
def test_dense_reference(monkeypatch, method, nu):
    """Check both estimates against explicit whitened rank-two matrices."""
    x = np.random.default_rng(12).normal(size=(8, 2))
    ell, noise, count = 0.8, 0.1, 31
    diag = VarianceDiagnostic(x, ell, noise, nu)
    K = diag.K
    A = K + noise * np.eye(len(K))
    H = np.linalg.solve(A, K)
    r, h = np.trace(H), np.trace(H @ H)
    np.testing.assert_allclose([diag.r, diag.h], [r, h], rtol=1e-12)

    leverage = method in ("oracle", "nystrom")
    law = DirectProposal(x, ell, noise, nu, "ordinary" if leverage else method)
    omega, log_w = law.draw(count, np.random.default_rng(5))
    score_matrix = A
    if method == "nystrom":
        idx = np.array([0, 3, 7])
        monkeypatch.setattr("sweeps.variance.recursive_rls", lambda *a, **kw: idx)
        approx = K[:, idx] @ np.linalg.solve(K[np.ix_(idx, idx)], K[idx])
        score_matrix = approx + noise * np.eye(len(K))
    Z = np.trace(np.linalg.solve(score_matrix, K))

    root_inv = np.linalg.inv(np.linalg.cholesky(A))
    centred, raw, trace = [], [], []
    for freq, lw in zip(omega, log_w):
        phases = x @ freq
        M = np.cos(phases[:, None] - phases[None, :])
        score = np.trace(np.linalg.solve(score_matrix, M))
        w = Z / score if leverage else np.exp(lw)
        correction = 1 / w if leverage else 1
        Y = w * root_inv @ M @ root_inv.T / r
        second = np.linalg.norm(Y, "fro")**2
        centred.append(0.5 - h/r**2 + correction * (second - np.trace(Y) + 0.5))
        raw.append(correction * second - h/r**2)
        trace.append(correction * np.trace(Y))

    result = diag.estimate(method, count, np.random.default_rng(5), block_size=7)
    assert result["v_over_r2"] == pytest.approx(np.mean(centred))
    assert result["v"] == pytest.approx(r**2 * np.mean(centred))
    assert result["v_over_r2"] >= 0.5 - h/r**2
    assert result["mc_se"] == pytest.approx(np.std(centred, ddof=1) / np.sqrt(count))
    assert result["raw_v_over_r2"] == pytest.approx(np.mean(raw))
    assert result["raw_mc_se"] == pytest.approx(np.std(raw, ddof=1) / np.sqrt(count))
    assert result["trace_ratio"] == pytest.approx(np.mean(trace))
    if leverage:
        assert result["normalizer"] == pytest.approx(Z)
    if method == "nystrom":
        assert result["sketch_rank"] == len(idx)
        assert result["sketch_pass"] is False
        assert result["sketch_residual"] == pytest.approx(np.linalg.norm(K - approx, 2))
        assert abs(result["sketch_min_eig"]) < 1e-12


def test_full_sketch_is_oracle():
    x = np.linspace(-1, 1, 16)[:, None]
    diag = VarianceDiagnostic(x, 0.4, 0.01, 1.5)
    # Default recursion keeps every landmark for n <= 128.
    result = diag.estimate("nystrom", 500, np.random.default_rng(3),
                           sketch_rng=np.random.default_rng(27), block_size=100)
    oracle = diag.estimate("oracle", 500, np.random.default_rng(3), block_size=33)
    assert result["sketch_pass"] is True
    assert result["sketch_rank"] == len(x)
    assert result["normalizer"] == pytest.approx(diag.r)
    for key in ("v_over_r2", "raw_v_over_r2", "trace_ratio", "mc_se"):
        assert result[key] == pytest.approx(oracle[key], rel=1e-10)


@pytest.mark.parametrize("integration", ["native", "mixture"])
def test_inflated_against_quadrature(integration):
    # Two inputs, ell=1, so K and M share the sum/difference eigenvectors.
    x = np.array([[0.0], [1.0]])
    noise = 0.3
    diag = VarianceDiagnostic(x, 1.0, noise, np.inf)
    eig = 1 + np.array([1, -1]) * np.exp(-0.5)
    visible = eig / (eig + noise)
    # Corrected: V = max(1, log(N)) where N = n/noise_var.
    V = max(1.0, np.log(len(x) / noise))
    scale = np.sqrt(V)

    def integrand(w):
        p2_over_q = scale / np.sqrt(2 * np.pi) * np.exp(-(1 - 0.5 / scale**2) * w**2)
        m = 1 + np.array([1, -1]) * np.cos(w)
        return p2_over_q * np.sum((m / (eig + noise))**2)

    moment = 2 * quad(integrand, 0, np.inf)[0]
    truth = (moment - visible @ visible) / visible.sum()**2
    result = diag.estimate("inflated", 16_384, np.random.default_rng(79), integration=integration)
    assert abs(result["v_over_r2"] - truth) < 5 * result["mc_se"]
    assert abs(result["raw_v_over_r2"] - truth) < 5 * result["raw_mc_se"]


@pytest.mark.parametrize("method", ["ordinary", "radial", "oracle", "nystrom"])
def test_mixture_change_of_measure(method):
    x = np.array([[-0.2], [0.0], [0.3]])
    diag = VarianceDiagnostic(x, 0.35, 0.15, 1.5)
    a, b = [diag.estimate(method, 65536, np.random.default_rng(seed), integration=mode)
            for seed, mode in enumerate(["native", "mixture"])]
    for field, se in [("v_over_r2", "mc_se"), ("raw_v_over_r2", "raw_mc_se")]:
        assert abs(a[field] - b[field]) < 5 * np.hypot(a[se], b[se])
    assert b["trace_ratio"] == pytest.approx(1, abs=0.025)


def test_invalid_integration_sizes():
    with pytest.raises(ValueError, match="noise_var"):
        VarianceDiagnostic(np.zeros((2, 1)), 1, 0.0, 1.5)
    diag = VarianceDiagnostic(np.zeros((2, 1)), 1, 0.1, np.inf)
    rng = np.random.default_rng(123)
    with pytest.raises(ValueError, match="n_freq"):
        diag.estimate("ordinary", 1, rng)
    with pytest.raises(ValueError, match="block_size"):
        diag.estimate("ordinary", 2, rng, block_size=0)
