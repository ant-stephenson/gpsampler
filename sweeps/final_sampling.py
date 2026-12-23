"""Sampling paths for the final experiment. All methods include observation noise."""
from __future__ import annotations

import math
import time

import numpy as np

from gpsampler.samplers.direct import DirectProposal
from .run_manuscript import seed, target_1d

BLOCK = 256
NOISE = .01
STREAM = "final-joint-v1"


def feature_matrix(x, omega, amp, block_size=BLOCK):
    """Store the true n by 2m factor once. Only the phase block is temporary."""
    m = len(omega)
    z = np.empty((len(x), 2*m), dtype=np.float64, order="F")
    for start in range(0, m, block_size):
        end = min(start+block_size, m)
        idx = slice(start, end)
        phase = omega[idx] @ x.T
        for offset, trig in ((0, np.cos), (m, np.sin)):
            dest = z[:, start+offset:end+offset].T
            trig(phase, out=dest)
            dest *= amp[idx, None]
    return z


def streaming(x, omega, amp, weights, noise, block_size=BLOCK):
    """One response or a block of responses, without storing the full factor."""
    m = len(omega)
    y = noise.copy()
    for start in range(0, m, block_size):
        end = min(start+block_size, m)
        idx = slice(start, end)
        phase = omega[idx] @ x.T
        scale = amp[idx] if weights.ndim == 1 else amp[idx, None]
        for offset, trig in ((0, np.cos), (m, np.sin)):
            coefficients = scale * weights[start+offset:end+offset]
            y += trig(phase).T @ coefficients
    return y


def frequencies(x, nu, method, m, rng):
    p = DirectProposal(x, 1., NOISE, nu, method)
    omega, lw = p.draw(m, rng)
    return omega, np.exp(.5*(lw-math.log(m)))


def prepare(x, nu, method, m, path, rng):
    if path == "cholesky":
        return (np.linalg.cholesky(target_1d(x, nu)),)
    omega, amp = frequencies(x, nu, method, m, rng)
    if path == "cached":
        return (feature_matrix(x, omega, amp),)
    if path != "streaming" and path != "blocked":
        raise ValueError(f"Unknown path {path}")
    return omega, amp


def draw(x, m, path, state, rng, noise_rng, k=None):
    """None selects a vector. Otherwise draw all k columns together."""
    n = len(x)
    width = n if path == "cholesky" else 2*m
    w = rng.standard_normal(width if k is None else (k, width)).T
    if path == "cholesky":
        return state[0] @ w  # Noise already included in the factor.
    noise = math.sqrt(NOISE)*noise_rng.standard_normal(n if k is None else (k, n)).T
    if path == "cached":
        return state[0] @ w + noise
    return streaming(x, state[0], state[1], w, noise)


def check_paths(nu, method):
    """Deterministic preflight. Share all randomness across the Fourier paths."""
    rng = np.random.default_rng(seed(STREAM, "check", nu))
    x = rng.standard_normal((23, 1))
    m = BLOCK+7
    omega, amp = frequencies(x, nu, method, m, rng)
    z = feature_matrix(x, omega, amp)
    # Independent check from the weighted cosine of the pairwise lags.
    cov = np.cos((x-x.T)[:, :, None]*omega[:, 0]) @ (amp**2)
    np.testing.assert_allclose(z @ z.T, cov, rtol=1e-10, atol=1e-10)
    L = prepare(x, nu, method, 0, "cholesky", rng)[0]
    np.testing.assert_allclose(L @ L.T, target_1d(x, nu), atol=1e-12)
    reference = None
    for path, cache in (("cached", (z,)), ("streaming", (omega, amp)),
                        ("blocked", (omega, amp)), ("cholesky", (L,))):
        def trial(batch):
            w, noise = np.random.default_rng(10), np.random.default_rng(11)
            if batch:
                return draw(x, m, path, cache, w, noise, 5)
            return np.column_stack([draw(x, m, path, cache, w, noise) for _ in range(5)])
        a, b = trial(True), trial(False)
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)
        if reference is None:
            reference = a
        elif path != "cholesky":
            np.testing.assert_allclose(a, reference, atol=1e-10, rtol=1e-10)


def benchmark(job):
    """Isolated process per design / kernel / budget / path / mode."""
    import resource

    n, nu, ds, method, m, path, mode, ks, trials = job
    x = np.random.default_rng(ds).standard_normal((n, 1))
    rows = []
    for rep in range(-1, trials):
        # Same law, frequencies, coefficients and noise across Fourier paths.
        # Replicate -1 is a full-size setup warm-up with one response.
        sid = seed(STREAM, "time", n, nu, ds, method, m, rep)
        setup_rng = np.random.default_rng(sid)
        start = time.perf_counter()
        cache = prepare(x, nu, method, m, path, setup_rng)
        setup = time.perf_counter()-start
        base = dict(n=n, nu=nu, design_seed=ds, method=method, m=m, path=path,
                    mode=mode, trial=rep, setup_seed=sid, setup_s=setup,
                    retained_bytes=sum(a.nbytes for a in cache))
        # Vectors arrive sequentially. A batch at each k is a separate
        # multiplication from the same prepared factor, charged setup once.
        order = list(ks) if rep >= 0 else [1]
        if mode == "batch":
            np.random.default_rng(seed(sid, "order")).shuffle(order)
        total = setup
        for k in order:
            if mode == "batch" or k == 1:
                w = np.random.default_rng(seed(sid, "coefficients"))
                noise = np.random.default_rng(seed(sid, "noise"))
            start = time.perf_counter()
            y = draw(x, m, path, cache, w, noise, None if mode == "sequential" else k)
            elapsed = time.perf_counter()-start
            if not np.isfinite(y).all():
                raise FloatingPointError(f"Invalid response for {job}")
            total = total+elapsed if mode == "sequential" else setup+elapsed
            if rep >= 0:
                # Save small checksums outside the timer to verify the full-size paths.
                col = y if mode == "sequential" else y[:, -1]
                rows.append(dict(base, k=k, draw_s=elapsed, total_s=total,
                                 last_sum=float(col.sum()), last_norm=float(np.linalg.norm(col))))
            del y
        del cache  # Do not retain the old factor while constructing the next.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    for row in rows:
        row["peak_rss_mib"] = peak
    return rows
