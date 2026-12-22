"""Joint TV experiment — repeated GP draws sharing one Fourier map.

Measures how T_k (joint TV across k draws) grows with draw count k and
how the frequency budget m must increase to keep T_k ≤ 0.10 for ≥ 95%
of random maps.  Three kernel / proposal combinations at n=512, 1-D:
  - SE kernel / inflated proposal  (m0 = 2 005)
  - Matérn-5/2 / radial proposal   (m0 = 7 997)
  - Matérn-3/2 / radial proposal   (m0 = 24 222)

Submit via::

    sbatch run_joint_tv.sh <output_dir>

Requires SLURM_JOB_ID.  Uses ``multiprocessing.get_context("fork")``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy

from gpsampler.bayes_validation import (
    TVIntegrationError,
    gaussian_bayes_error,
    imhof_sf_dof,
    joint_tv,
    summarise_tv,
)
from gpsampler.samplers.direct import DirectProposal

from .fast_cov import CosineGrid
from .fourier import realised_covariance
from .variance import VarianceDiagnostic

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Frozen one-draw budgets at n=512, z=4 (from B_calibration/frozen_budgets.csv).
M0 = {
    (math.inf, "inflated"): 2005,
    (2.5, "radial"): 7997,
    (1.5, "radial"): 24222,
}

N = 512
D_INPUT = 1
ELL = 1.0
NOISE = 0.01
DESIGN_SEEDS = [3101, 3102, 3103]
K_VALUES = [1, 2, 4, 8, 16, 32]
N_MAPS = 100
MASTER_SEED = 920431
EPS = 0.10
GRID_SIZE = 131072  # CosineGrid FFT size for 1-D designs

CPUS = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
SOURCE_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Seed derivation (matches sweeps/fourier.py convention)
# ---------------------------------------------------------------------------

def _seed(*parts):
    digest = hashlib.sha256(
        json.dumps(parts, sort_keys=True).encode()
    ).digest()
    return int.from_bytes(digest[:6], "big")


def seed(*args):
    return _seed(MASTER_SEED, "joint_tv",
                 *(a.item() if isinstance(a, np.generic) else a for a in args))

# ---------------------------------------------------------------------------
# m grid: m = ceil(m0 · 2^{j/2}) for j = -6, ..., 10
# ---------------------------------------------------------------------------

J_VALUES = list(range(-6, 11))  # 17 values


def m_grid(m0):
    """Return sorted unique m values."""
    ms = sorted({math.ceil(m0 * 2.0 ** (j / 2)) for j in J_VALUES})
    return ms

# ---------------------------------------------------------------------------
# CSV / manifest helpers
# ---------------------------------------------------------------------------

def save(path, rows):
    df = pd.DataFrame(rows)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)
    return df


def manifest(root, settings):
    files = ("sweeps/joint_tv.py", "sweeps/fast_cov.py", "sweeps/variance.py",
             "samplers/direct.py", "bayes_validation.py")
    source = hashlib.sha256()
    for name in files:
        source.update((SOURCE_ROOT / name).read_text(encoding="utf-8").encode())
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=SOURCE_ROOT, text=True,
            stderr=subprocess.DEVNULL,
        ).strip() if (SOURCE_ROOT / ".git").exists() else None
    except (OSError, subprocess.CalledProcessError):
        revision = None
    meta = dict(
        settings=settings,
        revision=revision,
        source_sha256=source.hexdigest(),
        job=os.environ.get("SLURM_JOB_ID"),
        host=platform.node(),
        cpus=CPUS,
        python=sys.version,
        numpy=np.__version__,
        scipy=scipy.__version__,
        pandas=pd.__version__,
        master_seed=MASTER_SEED,
        n=N, d=D_INPUT, ell=ELL, noise_var=NOISE,
        design_seeds=DESIGN_SEEDS,
        k_values=K_VALUES,
        n_maps=N_MAPS,
        m0={f"{nu}/{method}": m for (nu, method), m in M0.items()},
    )
    (root / "manifest.json").write_text(
        json.dumps(meta, indent=2, default=str), encoding="utf-8")

# ---------------------------------------------------------------------------
# Worker: one (design_seed, nu, method) case — all m values and maps
# ---------------------------------------------------------------------------

def case_worker(job):
    """Process all m-values and maps for one (design_seed, nu, method) case.

    Returns a list of row dicts and optionally a spectra dict (map_key → lambdas).
    """
    ds, nu, method, m_values, save_spectra, n_maps = job
    x = np.random.default_rng(ds).standard_normal((N, D_INPUT))
    diag = VarianceDiagnostic(x, ELL, NOISE, nu)
    A0 = diag.K + NOISE * np.eye(N)
    law = DirectProposal(x, ELL, NOISE, nu, method)
    grid = CosineGrid(x, GRID_SIZE)
    m0 = M0[nu, method]

    base = dict(
        nu="inf" if math.isinf(nu) else nu,
        method=method,
        n=N, d=D_INPUT, ell=ELL, noise_var=NOISE,
        design_seed=ds,
        r=diag.r, h=diag.h,
        rho=law.rho, V=law.V,
        m0=m0,
    )

    rows = []
    spectra = {}  # (ds, nu_str, method, m, map_index) → lambdas

    for m in m_values:
        for map_idx in range(n_maps):
            sid = seed(ds, nu, method, m, map_idx)
            rng = np.random.default_rng(sid)
            start = time.perf_counter()

            # Draw one map.
            w, lw = law.draw(m, rng)

            # Build realised covariance.
            amp = np.exp(0.5 * (lw - math.log(m)))
            Ahat = grid.covariance(w, amp, NOISE)

            # Generalised eigenvalues (computed once per map).
            try:
                ref = gaussian_bayes_error(A0, Ahat, tol=1e-9)
                lambdas = ref["lambdas"]
                ref_tv = ref["tv"]
                ref_err = ref["tv_err"]
                error_msg = ""
            except (TVIntegrationError, np.linalg.LinAlgError) as exc:
                # Fallback: try explicit covariance near boundary.
                try:
                    Ahat_ex = realised_covariance(x, law, m,
                                                  np.random.default_rng(sid), 512)
                    ref = gaussian_bayes_error(A0, Ahat_ex, tol=1e-10)
                    lambdas = ref["lambdas"]
                    ref_tv = ref["tv"]
                    ref_err = ref["tv_err"]
                    error_msg = f"fallback: {exc}"
                except Exception as exc2:
                    lambdas = None
                    ref_tv = np.nan
                    ref_err = np.nan
                    error_msg = str(exc2)

            if lambdas is None:
                for k in K_VALUES:
                    rows.append(dict(
                        base, m=m, D=2 * m, k=k,
                        map_seed=sid, map_index=map_idx,
                        tv=np.nan, tv_err=np.nan,
                        status="error",
                        x_sq=np.nan, kx_sq=np.nan, mx_sq=np.nan,
                        b=np.nan, kb=np.nan,
                        elapsed_s=time.perf_counter() - start,
                        error=error_msg,
                    ))
                continue

            x_sq = float(np.sum((lambdas - 1) ** 2))
            b = 0.25 * float(np.sum(np.log1p((lambdas - 1) ** 2 / (4 * lambdas))))

            if save_spectra:
                nu_str = "inf" if math.isinf(nu) else str(nu)
                spectra[(ds, nu_str, method, m, map_idx)] = lambdas

            # Evaluate joint TV for each k.
            for k in K_VALUES:
                t0 = time.perf_counter()
                try:
                    result = joint_tv(lambdas, k, tol=1e-9)
                    tv_val = result["tv"]
                    tv_err = result["tv_err"]
                    err = ""
                except TVIntegrationError as exc:
                    tv_val = np.nan
                    tv_err = np.nan
                    err = str(exc)

                if np.isfinite(tv_val):
                    status = "pass" if tv_val + tv_err <= EPS else (
                        "fail" if tv_val - tv_err > EPS else "unresolved")
                else:
                    status = "error" if err else "unresolved"

                rows.append(dict(
                    base, m=m, D=2 * m, k=k,
                    map_seed=sid, map_index=map_idx,
                    tv=tv_val, tv_err=tv_err,
                    status=status,
                    x_sq=x_sq, kx_sq=k * x_sq, mx_sq=m * x_sq,
                    b=b, kb=k * b,
                    elapsed_s=time.perf_counter() - t0,
                    error=err,
                ))

            # Verify k=1 matches gaussian_bayes_error within tolerance.
            k1_row = next((r for r in rows if r["k"] == 1
                           and r["m"] == m and r["map_index"] == map_idx
                           and r["map_seed"] == sid), None)
            if (k1_row and np.isfinite(k1_row["tv"]) and np.isfinite(ref_tv)):
                margin = k1_row["tv_err"] + ref_err + 1e-8
                if abs(k1_row["tv"] - ref_tv) > margin:
                    k1_row["error"] = (
                        f"k=1 mismatch: joint_tv={k1_row['tv']:.8g}, "
                        f"gaussian_bayes={ref_tv:.8g}, margin={margin:.2e}")

    return rows, spectra

# ---------------------------------------------------------------------------
# Parallel runner (follows run_manuscript.py pattern)
# ---------------------------------------------------------------------------

def run_cases(path, jobs, ctx, workers=CPUS):
    """Submit all cases to a pool and write results incrementally."""
    jobs = list(jobs)
    partial = path.with_suffix(".partial.csv")
    all_spectra = {}

    with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=ctx) as pool:
        futures = {pool.submit(case_worker, job): job for job in jobs}
        columns = None
        with partial.open("w", newline="") as out:
            for i, future in enumerate(as_completed(futures), 1):
                try:
                    rows, spectra = future.result()
                except Exception:
                    print(f"  FAILED case {futures[future]}", flush=True)
                    raise
                all_spectra.update(spectra)
                df = pd.DataFrame(rows)
                if columns is None:
                    columns = list(df)
                df.to_csv(out, columns=columns, header=(i == 1), index=False)
                if i % 3 == 0 or i == len(jobs):
                    out.flush()
                    ds, nu, method = futures[future][:3]
                    nu_str = "inf" if math.isinf(nu) else str(nu)
                    print(f"  {i}/{len(jobs)} completed  "
                          f"({nu_str}/{method}/ds={ds})", flush=True)

    partial.replace(path)
    trials = pd.read_csv(path, float_precision="round_trip")
    return trials, all_spectra

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def summarise(trials, root):
    """Per (design, kernel, method, m, k): pass/fail counts and statistics."""
    group_cols = ["nu", "method", "design_seed", "m", "k"]
    rows = []
    for key, frame in trials.groupby(group_cols):
        nu, method, ds, m, k = key
        m0 = M0.get((float("inf") if nu == "inf" else nu, method), np.nan)
        good = frame[frame.tv.notna()]
        n_pass = int((good.tv + good.tv_err <= EPS).sum())
        n_fail = int((good.tv - good.tv_err > EPS).sum())
        n_unresolved = len(frame) - n_pass - n_fail
        rows.append(dict(
            nu=nu, method=method, design_seed=ds,
            m=m, D=2 * m, k=k, m0=m0,
            m_over_m0=m / m0 if m0 else np.nan,
            n_maps=len(frame),
            n_pass=n_pass, n_fail=n_fail, n_unresolved=n_unresolved,
            pass_rate=n_pass / len(frame) if len(frame) else np.nan,
            tv_median=good.tv.median() if len(good) else np.nan,
            tv_p95=good.tv.quantile(0.95) if len(good) else np.nan,
            tv_max=good.tv.max() if len(good) else np.nan,
            mx_sq_mean=good.mx_sq.mean() if len(good) else np.nan,
            b_mean=good.b.mean() if len(good) else np.nan,
        ))
    summary = save(root / "summary.csv", rows)
    return summary

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import argparse
    import multiprocessing as mp

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output_dir", type=Path,
                        help="Job output directory (created by run_joint_tv.sh)")
    parser.add_argument("--smoke", action="store_true",
                        help="Quick smoke test: 1 design, 1 kernel, 2 m-values, 5 maps")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print job list and exit")
    parser.add_argument("--no-spectra", action="store_true",
                        help="Skip saving eigenvalue spectra")
    args = parser.parse_args()

    root = args.output_dir
    if "SLURM_JOB_ID" not in os.environ and not args.smoke:
        parser.error("Submit run_joint_tv.sh with sbatch, or use --smoke for local testing.")

    if args.dry_run:
        ctx = None
    elif sys.platform == "win32":
        ctx = mp.get_context("spawn")
    else:
        ctx = mp.get_context("fork")
    root.mkdir(parents=True, exist_ok=True)

    # Smoke test overrides.
    if args.smoke:
        design_seeds = [3101]
        kernels = [(math.inf, "inflated")]
        n_maps_override = 5
        k_values = K_VALUES
    else:
        design_seeds = DESIGN_SEEDS
        kernels = list(M0.keys())
        n_maps_override = N_MAPS
        k_values = K_VALUES

    save_spectra = not args.no_spectra

    # Build job list: one job per (design_seed, nu, method).
    jobs = []
    for ds in design_seeds:
        for (nu, method) in kernels:
            m0 = M0[nu, method]
            m_values = m_grid(m0)
            if args.smoke:
                m_values = [m0, m_values[-1]]  # just m0 and max
            jobs.append((ds, nu, method, m_values, save_spectra, n_maps_override))

    # Total map evaluations.
    total_maps = sum(len(j[3]) * n_maps_override for j in jobs)
    total_evals = total_maps * len(k_values)
    settings = dict(
        design_seeds=design_seeds,
        kernels=[(float("inf") if math.isinf(nu) else nu, method) for nu, method in kernels],
        n_maps=n_maps_override,
        k_values=k_values,
        j_values=J_VALUES,
        smoke=args.smoke,
        total_maps=total_maps,
        total_evaluations=total_evals,
    )

    if args.dry_run:
        print(f"Cases: {len(jobs)}")
        for j in jobs:
            ds, nu, method, m_values, _ = j
            print(f"  ds={ds} nu={nu} method={method}: "
                  f"{len(m_values)} m-values × {n_maps_override} maps "
                  f"× {len(k_values)} k-values "
                  f"= {len(m_values) * n_maps_override * len(k_values)} rows")
        print(f"Total evaluations: {total_evals}")
        return

    manifest(root, settings)
    print(f"Joint TV experiment: {len(jobs)} cases, "
          f"{total_maps} maps, {total_evals} evaluations", flush=True)
    (root / "STATUS").write_text("RUNNING\n")

    start = time.perf_counter()
    try:
        trials, spectra = run_cases(root / "trials.csv", jobs, ctx)
    except BaseException:
        (root / "STATUS").write_text("FAILED\n")
        raise

    elapsed_trials = time.perf_counter() - start
    print(f"\nTrials complete in {elapsed_trials / 60:.1f} min  "
          f"({len(trials)} rows)", flush=True)

    # Save spectra.
    if spectra:
        spectra_dir = root / "spectra"
        spectra_dir.mkdir(exist_ok=True)
        for (ds, nu_str, method, m, map_idx), lambdas in spectra.items():
            fname = f"ds{ds}_nu{nu_str}_{method}_m{m}_i{map_idx}.npz"
            np.savez_compressed(spectra_dir / fname, lambdas=lambdas)
        print(f"Saved {len(spectra)} spectra to {spectra_dir}", flush=True)

    # Summary.
    summary = summarise(trials, root)
    print(f"Summary: {len(summary)} rows", flush=True)

    # Stage times.
    save(root / "stage_times.csv",
         [dict(stage="trials", seconds=elapsed_trials)])

    # Brief report.
    report_lines = ["# Joint TV Experiment\n"]
    report_lines.append(f"Job: {os.environ.get('SLURM_JOB_ID', 'local')}\n")
    report_lines.append(f"Trials: {len(trials)} rows, "
                        f"{elapsed_trials / 60:.1f} min\n")

    # Quick highlights per kernel.
    for (nu, method) in kernels:
        nu_str = "inf" if math.isinf(nu) else str(nu)
        m0 = M0[nu, method]
        sub = summary[(summary.nu.astype(str) == nu_str) & (summary.method == method)]
        report_lines.append(f"\n## {nu_str} / {method} (m0 = {m0})\n")
        for k in k_values:
            at_m0 = sub[(sub.m == m0) & (sub.k == k)]
            if len(at_m0):
                median_tv = at_m0.tv_median.median()
                mean_pass = at_m0.pass_rate.mean()
                report_lines.append(
                    f"- k={k:2d} at m0: median TV = {median_tv:.4f}, "
                    f"mean pass rate = {mean_pass:.2f}\n")

    (root / "REPORT.md").write_text("".join(report_lines), encoding="utf-8")
    (root / "STATUS").write_text("COMPLETE\n")
    print(f"\nDone. See {root / 'REPORT.md'}")


if __name__ == "__main__":
    main()
