"""Time draws at certified Fourier budgets with exact reference samplers.

python -m sweeps.draw_cost budgets.csv --outdir experiments/cost --reuse

Input designs are fixed standard Gaussian samples. The timer starts with X
and a seeded generator. It includes all subsequent randomness and noise.
No TV validation runs in this process. Peak allocation is measured separately
using tracemalloc, including NumPy buffers but excluding untracked native
workspaces. A process-wide high water mark is recorded only in the manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
import tracemalloc
from pathlib import Path

import numba
import numpy as np
import pandas as pd
from scipy.linalg import cholesky
from scipy.spatial.distance import cdist
from scipy.special import gammainc
from threadpoolctl import threadpool_info, threadpool_limits

from gpsampler.samplers.direct import DirectProposal, sample_direct_from_x
from .fourier import DIRECT, _manifest, _seed, _write_csv

DESIGN = ["n", "d", "design_seed", "nu", "ell", "noise_var"]
CASE = DESIGN + ["method", "m"]


def _cholesky_setup(x, ell, noise_var, nu):
    # Closed forms avoid evaluating Bessel functions for half-integer nu.
    dist = cdist(x, x)
    if nu == 1.5:
        dist *= math.sqrt(3) / ell
        K = (1 + dist) * np.exp(-dist)
    else:
        K = np.exp(-0.5 * (dist / ell)**2)
    K.flat[::len(x) + 1] += noise_var
    return cholesky(K.T, lower=True, overwrite_a=True, check_finite=False)


def _markov_setup(x, ell):
    """Exact 1D Matérn 3/2 transitions for state (f, ell*f'/sqrt(3))."""
    order = np.argsort(x[:, 0], kind="stable")
    h = np.diff(x[order, 0]) * (math.sqrt(3) / ell)
    a = np.exp(-h)
    # F = exp(-h) [[1+h, h], [-h, 1-h]], stationary covariance I.
    # Innovation covariance Q = I - F F^T. gammainc avoids cancellation
    # in Q00 = 1 - exp(-2h)(1 + 2h + 2h²) for nearly coincident inputs.
    q00 = gammainc(3, 2*h)
    l00 = np.sqrt(q00)
    l10 = np.divide(2*(h*a)**2, l00, out=np.zeros_like(h), where=l00 > 0)
    l11 = np.sqrt(np.maximum(0., q00 + 4*h*a*a - l10*l10))
    return order, np.column_stack((a, h*a, l00, l10, l11))


@numba.njit
def _add_markov(order, coeff, z, y):
    """Add a latent trajectory to noise y, restoring the input order."""
    f, v = z[0]
    y[order[0]] += f
    for i in range(1, len(y)):
        a, b, l00, l10, l11 = coeff[i - 1]
        u, w = z[i]
        shift = b * (f + v)
        f, v = a*f + shift + l00*u, a*v - shift + l10*u + l11*w
        y[order[i]] += f
    return y


def _prepare(x, c, rng):
    if c.method == "cholesky":
        return (_cholesky_setup(x, c.ell, c.noise_var, c.nu),)
    if c.method == "markov":
        return _markov_setup(x, c.ell)
    law = DirectProposal(x, c.ell, c.noise_var, c.nu, c.method)
    omega, log_weight = law.draw(c.m, rng)
    return omega, np.exp(0.5*(log_weight - math.log(c.m)))


def _draw(x, c, rng, block_size, cached=None):
    if cached is None:
        if c.method in DIRECT:
            return sample_direct_from_x(x, c.ell, c.noise_var, c.nu, c.method,
                                        c.m, rng, block_size)[0]
        cached = _prepare(x, c, rng)
    if c.method == "cholesky":
        # The factor already includes the observation variance.
        return cached[0] @ rng.standard_normal(c.n)
    y = math.sqrt(c.noise_var) * rng.standard_normal(c.n)
    if c.method == "markov":
        return _add_markov(*cached, rng.standard_normal((c.n, 2)), y)

    # Reuse frequencies and amplitudes, recomputing the trigonometric
    # functions in blocks to avoid storing the full n by 2m feature matrix.
    omega, amp = cached
    for start in range(0, c.m, block_size):
        idx = slice(start, start + block_size)
        phase = x @ omega[idx].T
        g = amp[idx, None] * rng.standard_normal((phase.shape[1], 2))
        y += np.cos(phase) @ g[:, 0] + np.sin(phase) @ g[:, 1]
    return y


def _cases(budgets):
    source = pd.read_csv(budgets, float_precision="round_trip")
    rows = source.loc[source.status == "certified", CASE + ["eps"]].drop_duplicates()
    if rows.empty:
        raise ValueError("No certified budgets to time")
    for key in ("n", "d", "design_seed", "m"):
        value = pd.to_numeric(rows[key], errors="raise")
        if not (np.isfinite(value) & (value >= int(key != "design_seed")) & (value % 1 == 0)).all():
            raise ValueError(f"Invalid {key}")
        rows[key] = value.astype("int64")
    if (not rows.nu.isin([1.5, np.inf]).all() or not rows.method.isin(DIRECT).all()
            or ((rows.method == "inflated") & (rows.nu != np.inf)).any()
            or (rows.method.isin(["radial", "radial_scaled"]) & (rows.nu != 1.5)).any()):
        raise ValueError("Expected Matérn 3/2 or SE and a compatible Fourier method")
    if not all((np.isfinite(rows[k]) & (rows[k] > 0)).all() for k in ["ell", "noise_var", "eps"]):
        raise ValueError("Expected finite positive ell, noise_var and eps")

    # m=0 is an internal sentinel for exact draws. A single timing can
    # serve several tolerances. Only summary.csv expands these references.
    chol = rows[DESIGN + ["eps"]].drop_duplicates().assign(method="cholesky", m=0)
    markov = chol[(chol.d == 1) & (chol.nu == 1.5)].assign(method="markov")
    joined = pd.concat([rows, chol, markov], ignore_index=True)
    return joined.groupby(CASE, as_index=False).agg({"eps": tuple})


def _benchmark(c, args):
    x = np.random.default_rng(c.design_seed).standard_normal((c.n, c.d))
    key = {k: getattr(c, k) for k in CASE}
    key["nu"] = "inf" if math.isinf(c.nu) else c.nu
    case_id = f"{_seed('draw_cost', key):012x}"
    base = _seed(args.seed, case_id)
    if not c.m:
        key["m"] = None
    key.update(case_id=case_id, status="certified" if c.m else "exact")
    for mode in (["fresh", "reuse"] if args.reuse else ["fresh"]):
        cached = None
        setup_seed = None
        if mode == "reuse":
            setup_seed = _seed(base, "fixed")
            cached = _prepare(x, c, np.random.default_rng(setup_seed))
        info = dict(key, mode=mode, fixed_setup_seed=setup_seed,
                    retained_bytes=sum(a.nbytes for a in cached) if cached else 0)

        # Warm up imports, BLAS and the compiled scalar recurrence first.
        _draw(x, c, np.random.default_rng(_seed(base, mode, "warm")), args.block_size, cached)
        timings = []
        for rep in range(args.repeats):
            seed = _seed(base, mode, rep)
            rng = np.random.default_rng(seed)
            start = time.perf_counter_ns()
            y = _draw(x, c, rng, args.block_size, cached)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if not np.isfinite(y).all():
                raise FloatingPointError(f"Non-finite response for {case_id}")
            timings.append(dict(info, replicate=rep, draw_seed=seed, ms=elapsed))
            del y

        # Count incremental allocations above X, RNG and any retained setup.
        # Never instrument the time trials themselves.
        mem_seed = _seed(base, mode, "memory")
        rng = np.random.default_rng(mem_seed)
        tracemalloc.start()
        try:
            _draw(x, c, rng, args.block_size, cached)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        q1, median, q3 = np.quantile([t["ms"] for t in timings], [.25, .5, .75])
        stats = dict(info, median_ms=median, q25_ms=q1, q75_ms=q3, iqr_ms=q3-q1,
                     peak_alloc_bytes=peak, memory_seed=mem_seed, repeats=args.repeats)
        yield timings, [dict(stats, eps=eps) for eps in c.eps]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("budgets", type=Path)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--reuse", action="store_true", help="Also measure draws from a fixed setup")
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.block_size < 1 or args.seed < 0:
        parser.error("Positive counts and a nonnegative seed required")
    cases = _cases(args.budgets)
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Expected an empty experiment directory at {out}")

    # Record the upstream implementation and the timing harness separately.
    cfg = argparse.Namespace(experiment="draw_cost", seed=args.seed, repeats=args.repeats,
                             reuse=args.reuse, block_size=args.block_size,
                             nu=sorted(cases.nu.unique()), design="gaussian", input_var=1.)
    manifest = _manifest(cfg)
    manifest.update(budgets_sha256=hashlib.sha256(args.budgets.read_bytes()).hexdigest(),
                    harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    os=platform.platform(), processor=platform.processor(), numba=numba.__version__,
                    peak_alloc_bytes="separate tracemalloc draw, excludes retained setup and untracked native workspaces",
                    retained_bytes="setup array storage, excludes X and Python objects")
    trials, summary = [], []
    with threadpool_limits(limits=1, user_api="blas"):
        manifest["blas"] = [{k: r[k] for k in ("internal_api", "version", "num_threads")}
                            for r in threadpool_info() if r["user_api"] == "blas"]
        # Shuffle cases to reduce systematic time-order effects.
        for case in cases.sample(frac=1, random_state=args.seed % 2**32).itertuples(index=False):
            for times, stats in _benchmark(case, args):
                trials.extend(times)
                summary.extend(stats)
    try:
        import psutil
        manifest["process_peak_wset_bytes"] = getattr(psutil.Process().memory_info(), "peak_wset", None)
    except ImportError:
        pass
    for rows, name in ((trials, "trials"), (summary, "summary")):
        frame = pd.DataFrame(rows)
        for col in ("m", "fixed_setup_seed"):
            frame[col] = frame[col].astype("Int64")
        _write_csv(frame, out / f"{name}.csv")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    print(f"{len(cases)} unique cases, {len(trials)} timed draws in {out}")


if __name__ == "__main__":
    main()
