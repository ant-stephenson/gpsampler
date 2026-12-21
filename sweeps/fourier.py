"""Gaussian-design experiments for the direct Fourier proposals.

Run from the repository root with python -m sweeps.fourier {variance,tv} --help.
Each output directory holds one experiment, with one raw row per setup.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from gpsampler.bayes_validation import TVIntegrationError, gaussian_bayes_error, summarise_tv
from gpsampler.samplers.direct import DirectProposal
from .variance import VarianceDiagnostic

DIRECT = ("ordinary", "radial", "inflated", "radial_scaled")
REFERENCES = ("oracle", "nystrom")
DESIGN = ["design", "input_var", "d", "n", "nu", "ell", "noise_var"]
ROOT = Path(__file__).resolve().parents[1]


def _methods(nu, methods):
    for method in methods:
        if method in REFERENCES or method == "ordinary":
            yield method
        elif (method == "inflated") == math.isinf(nu):
            yield method


def _seed(*parts):
    # Stable identifiers independent of loop order, worker count or later grid additions.
    digest = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).digest()
    return int.from_bytes(digest[:6], "big")  # exact even in CSV readers using doubles


def _manifest(args):
    settings = {k: v for k, v in vars(args).items() if k not in ("outdir", "resume")}
    settings["nu"] = ["inf" if math.isinf(v) else v for v in args.nu]
    files = ("sweeps/fourier.py", "sweeps/variance.py", "samplers/direct.py",
             "samplers/_utils.py", "samplers/lrff.py", "bayes_validation.py")
    source = hashlib.sha256()
    for name in files:
        source.update((ROOT / name).read_text(encoding="utf-8").encode())
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL,
        ).strip() if (ROOT / ".git").exists() else None
    except (OSError, subprocess.CalledProcessError):
        revision = None
    return dict(settings=settings, revision=revision, source_sha256=source.hexdigest(),
                python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__,
                scipy=scipy.__version__, dtype="float64", signal_var=1.0,
                frequency_units="angular", columns_per_pair=2)


def _write_csv(df, path, *, checkpoint=False):
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    if checkpoint:
        # Write the checksum first. An interrupted save without its CSV
        # can safely be retried from the same deterministic seeds.
        path.with_suffix(".sha256").write_text(
            hashlib.sha256(tmp.read_bytes()).hexdigest(), encoding="ascii")
    tmp.replace(path)


def realised_covariance(x, proposal, m, rng, block_size):
    """Noisy conditional covariance, using the same blocks as the streamed draw."""
    Ahat = proposal.noise_var * np.eye(len(x))
    for omega, a in proposal.iter_blocks(m, rng, block_size):
        phase = x @ omega.T
        c = np.cos(phase) * a
        s = np.sin(phase) * a
        Ahat += c @ c.T + s @ s.T
    return Ahat


def _trials(args, design):
    """Yield rows for one fixed design, with independent RNGs for each setup."""
    rng = np.random.default_rng(design["design_seed"])
    shape = (design["n"], design["d"])
    if args.design == "gaussian":
        x = rng.standard_normal(shape) * np.sqrt(design["input_var"])
    else:
        x = rng.uniform(size=shape)
    diag = VarianceDiagnostic(x, design["ell"], args.noise_var, design["nu"])
    common = dict(design, r=diag.r, h=diag.h)
    if args.experiment == "tv":
        A = diag.K + args.noise_var * np.eye(len(x))
    for method in _methods(diag.nu, args.methods):
        proposal = None if method in REFERENCES else DirectProposal(
            x, diag.ell, diag.noise_var, diag.nu, method)
        for m, rep in product(getattr(args, "m", [None]), range(args.replicates)):
            seed = _seed(args.seed, args.experiment, design, method, m, rep)
            row = dict(common, method=method, replicate=rep, setup_seed=seed,
                       rho=proposal.rho if proposal else None,
                       L=proposal.L if proposal else None)
            setup = np.random.default_rng(seed)
            if args.experiment == "variance":
                sketch_seed = _seed(seed, "sketch") if method == "nystrom" else None
                sketch_rng = np.random.default_rng(sketch_seed) if sketch_seed is not None else None
                metrics = diag.estimate(method, args.n_freq, setup, sketch_rng, args.block_size,
                                        integration=args.integration)
                yield dict(row, n_freq=args.n_freq, sketch_seed=sketch_seed, **metrics)
            else:
                Ahat = realised_covariance(x, proposal, m, setup, args.block_size)
                row.update(m=m, D=2*m)
                try:
                    res = gaussian_bayes_error(A, Ahat, tol=args.tol)
                    yield dict(row, tv=res["tv"], tv_err=res["tv_err"], error="")
                except TVIntegrationError as exc:
                    # Keep failed inversions in the denominator for every tolerance.
                    yield dict(row, tv=np.nan, tv_err=np.nan, error=str(exc))


def _summary(args, raw):
    if args.experiment == "tv":
        keys = DESIGN + ["design_seed", "method", "m", "D", "r", "h"]
        rows = []
        for key, group in raw.groupby(keys):
            for eps in args.eps:
                stats = summarise_tv(group.tv.to_numpy(), group.tv_err.to_numpy(),
                                     eps=eps, delta=args.delta, alpha=args.alpha)
                rows.append(dict(zip(keys, key), **stats))
        return pd.DataFrame(rows)

    # Weight each design equally. Separate integration error from across-design SD.
    keys = DESIGN + ["method", "n_freq"]
    per_x = raw.groupby(keys + ["design_seed"])[["r", "h", "v_over_r2"]].mean()
    summary = per_x.groupby(keys).agg(
        designs=("r", "size"), r=("r", "mean"), r_sd=("r", "std"),
        h=("h", "mean"), v_over_r2=("v_over_r2", "mean"),
        v_over_r2_sd=("v_over_r2", "std"))
    groups = raw.assign(mc_var=raw.mc_se**2, failed=raw.sketch_pass.eq(False)).groupby(keys)
    summary["mc_se_mean"] = np.sqrt(groups.mc_var.sum()) / groups.size()
    summary["trace_ratio"] = groups.trace_ratio.mean()
    summary["sketch_residual_max"] = groups.sketch_residual.max()
    summary["sketch_failures"] = groups.failed.sum().where(
        summary.index.get_level_values("method") == "nystrom")
    return summary.reset_index()


def run(args):
    """Checkpoint each complete design. Only resume identical, intact runs."""
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.json"
    manifest = _manifest(args)
    if path.exists():
        if not args.resume:
            raise FileExistsError(f"{path} exists. Choose a fresh directory or use --resume.")
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Experiment settings, revision or dependencies changed. Use a new directory.")
    else:
        if any(out.iterdir()):
            raise ValueError(f"Expected an empty experiment directory at {out}")
        path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")

    cases = out / "designs"
    cases.mkdir(exist_ok=True)
    frames = []
    for d, n, nu, ell, seed in product(args.d, args.n, args.nu, args.ell, args.design_seeds):
        design = dict(design=args.design, input_var=args.input_var, d=d, n=n, nu=nu,
                      ell=ell, noise_var=args.noise_var, design_seed=seed)
        part = cases / f"{_seed(design):012x}.csv"
        if not (args.resume and part.exists()):
            print(f"d={d} n={n} nu={nu} ell={ell} design_seed={seed}", flush=True)
            data = pd.DataFrame(_trials(args, design))
            _write_csv(data, part, checkpoint=True)
        checksum = part.with_suffix(".sha256")
        if not checksum.exists() or checksum.read_text(encoding="ascii") != hashlib.sha256(
                part.read_bytes()).hexdigest():
            raise ValueError(f"Invalid checkpoint checksum {part}")
        data = pd.read_csv(part, float_precision="round_trip")
        expected = [_seed(args.seed, args.experiment, design, method, m, rep)
                    for method in _methods(nu, args.methods)
                    for m, rep in product(getattr(args, "m", [None]), range(args.replicates))]
        if data.setup_seed.tolist() != expected or any(
                not data[key].eq(value).all() for key, value in design.items()):
            raise ValueError(f"Invalid or incomplete checkpoint {part}")
        frames.append(data)
    raw = pd.concat(frames, ignore_index=True)
    _write_csv(raw, out / "trials.csv")
    _write_csv(_summary(args, raw), out / "summary.csv")
    return out


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="experiment", required=True)
    variance = sub.add_parser("variance", help="Estimate the Appendix F variance diagnostic")
    variance.add_argument("--n-freq", type=int, default=10000,
                          help="Independent integration frequencies per replicate")
    variance.add_argument("--integration", choices=["mixture", "native"], default="mixture",
                          help="Integration law only. Does not change the tested proposal.")
    tv = sub.add_parser("tv", help="Conditional TV success on each fixed design")
    tv.add_argument("--m", type=int, nargs="+", default=[128, 512], help="Frequency pairs")
    tv.add_argument("--eps", type=float, nargs="+", default=[0.1])
    tv.add_argument("--delta", type=float, default=0.05, help="Target setup failure probability")
    tv.add_argument("--alpha", type=float, default=0.05, help="Binomial interval error level")
    tv.add_argument("--tol", type=float, default=1e-9, help="Absolute quadrature tolerance")
    for p in (variance, tv):
        refs = REFERENCES if p is variance else ()
        p.add_argument("--outdir", required=True, type=Path)
        p.add_argument("--resume", action="store_true")
        p.add_argument("--design", choices=["gaussian", "uniform"], default="gaussian")
        p.add_argument("--input-var", type=float, help="Gaussian coordinate variance (default 1)")
        p.add_argument("--design-seeds", type=int, nargs="+", default=[0, 1, 42])
        p.add_argument("--seed", type=int, default=0, help="Setup stream seed")
        p.add_argument("--replicates", type=int, default=1 if p is variance else 50)
        p.add_argument("--methods", choices=DIRECT + refs, nargs="+")
        p.add_argument("--n", type=int, nargs="+", default=[256] if p is variance else [64])
        p.add_argument("--d", type=int, nargs="+", default=[1])
        p.add_argument("--nu", type=float, nargs="+", default=[1.5, math.inf],
                       help="Matérn smoothness or inf for squared exponential")
        p.add_argument("--ell", type=float, nargs="+", default=[0.1, 1.0])
        p.add_argument("--noise-var", type=float, default=0.01)
        p.add_argument("--block-size", type=int, default=256)

    args = parser.parse_args(argv)
    if args.design == "uniform" and args.input_var is not None:
        parser.error("--input-var is only for Gaussian designs")
    if args.input_var is None:
        args.input_var = 1.0 if args.design == "gaussian" else 1/12
    counts = [*args.n, *args.d, args.replicates, args.block_size, *getattr(args, "m", [])]
    if min(counts) <= 0 or getattr(args, "n_freq", 2) < 2:
        parser.error("Counts must be positive and --n-freq at least two")
    if min(args.seed, *args.design_seeds) < 0:
        parser.error("Seeds must be nonnegative")
    if not all(0 < v < math.inf for v in [*args.ell, args.input_var, args.noise_var]):
        parser.error("Lengthscales and variances must be positive and finite")
    if not all(nu > 0 for nu in args.nu):
        parser.error("Smoothness must be positive or inf")
    if args.experiment == "tv" and not all(0 < v < 1 for v in [*args.eps, args.delta, args.alpha]):
        parser.error("eps, delta and alpha must lie in (0, 1)")
    if args.experiment == "tv" and not 1e-14 <= args.tol < 1:
        parser.error("--tol must lie in [1e-14, 1)")
    if any(len(v) != len(set(v)) for v in vars(args).values() if isinstance(v, list)):
        parser.error("Duplicate grid values or seeds would repeat a trial")
    if args.methods is None:
        defaults = ["ordinary", "radial", "inflated"]
        if args.experiment == "variance":
            defaults.extend(REFERENCES)
        args.methods = [m for m in defaults if any(m in _methods(nu, defaults) for nu in args.nu)]
    active = [set(_methods(nu, args.methods)) for nu in args.nu]
    if not all(active) or set.union(*active) != set(args.methods):
        parser.error("Every method and kernel must have a compatible counterpart")
    return args


if __name__ == "__main__":
    print(run(parse_args()))
