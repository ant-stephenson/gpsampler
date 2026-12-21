"""Two-stage conditional TV study for the Gaussian 1D pilot kernels.

Screen geometric frequency budgets independently at each fixed X. Freeze
the selected m per tolerance, then use a disjoint stream for confirmation.
The confidence limits apply pointwise to the selected budget given screening.
"""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import perf_counter

import numpy as np
import pandas as pd

from gpsampler import DirectProposal, TVIntegrationError, gaussian_bayes_error, summarise_tv
from .fourier import _seed, _write_csv, _manifest, realised_covariance
from .variance import VarianceDiagnostic
from .fast_cov import CosineGrid

# Log2 endpoints at n=64,128,256, specified ahead of screening. Include the
# same m for both tolerances. The corrected rho (with c_p factor) is much
# larger than the old radius for Matérn, so the direct-proposal budgets
# shift. The old ranges are preserved as _RANGES_V1 for reference.
_RANGES_V1 = {
    (1.5, 1., 'ordinary'): [(12, 18), (13, 18), (14, 18)],
    (1.5, 1., 'radial'): [(8, 13), (9, 14), (10, 15)],
    (1.5, .1, 'ordinary'): [(11, 18), (13, 18), (15, 18)],
    (1.5, .1, 'radial'): [(14, 18), (15, 18), (16, 18)],
    (1.5, .1, 'radial_scaled'): [(10, 16), (11, 17), (12, 18)],
    (np.inf, 1., 'ordinary'): [(8, 16), (9, 17), (10, 18)],
    (np.inf, 1., 'inflated'): [(6, 12), (7, 13), (7, 13)],
    (np.inf, .1, 'ordinary'): [(10, 17), (11, 18), (12, 18)],
    (np.inf, .1, 'inflated'): [(12, 18), (13, 18), (14, 18)],
}
# V2 ranges: adjusted for corrected rho = (c_p*N)^{1/a} and V = max(1,log N).
# Matérn radial budgets shift lower because v_q/r^2 is now O(1) not O(n/r).
# SE inflated budgets shift lower because V < 2L+1 at typical parameters.
# Added nu=2.5 entries. radial_unscaled uses old radius (ablation).
RANGES = {
    (1.5, 1., 'ordinary'): [(12, 18), (13, 18), (14, 18)],
    (1.5, 1., 'radial'): [(6, 12), (7, 13), (8, 14)],
    (1.5, .1, 'ordinary'): [(11, 18), (13, 18), (15, 18)],
    (1.5, .1, 'radial'): [(8, 14), (9, 15), (10, 16)],
    (1.5, .1, 'radial_unscaled'): [(14, 18), (15, 18), (16, 18)],
    (1.5, .1, 'radial_scaled'): [(10, 16), (11, 17), (12, 18)],
    (2.5, 1., 'ordinary'): [(12, 18), (13, 18), (14, 18)],
    (2.5, 1., 'radial'): [(6, 12), (7, 13), (8, 14)],
    (2.5, .1, 'ordinary'): [(12, 18), (14, 18), (15, 18)],
    (2.5, .1, 'radial'): [(8, 14), (9, 15), (10, 16)],
    (np.inf, 1., 'ordinary'): [(8, 16), (9, 17), (10, 18)],
    (np.inf, 1., 'inflated'): [(5, 11), (6, 12), (7, 13)],
    (np.inf, .1, 'ordinary'): [(10, 17), (11, 18), (12, 18)],
    (np.inf, .1, 'inflated'): [(8, 14), (9, 15), (10, 16)],
}
TOLERANCES = (.1, .2)
MARGIN = 1e-6  # numerical guard for the accelerated path, not a statistical SE


def _grid(n, nu, ell, method):
    lo, hi = RANGES[nu, ell, method][(64, 128, 256).index(n)]
    return [2**i for i in range(lo, hi+1)]


def _choice(rows, target=.95):
    """One further doubling after first empirical pass, up to the grid cap."""
    grid = sorted(rows, key=lambda r: r['m'])
    first = next((i for i, row in enumerate(grid) if row['pass_rate'] >= target), None)
    meta = dict(screen_max_m=grid[-1]['m'], screen_first_pass_m=None, screen_prev_m=None)
    if first is None:
        return None, meta
    meta['screen_first_pass_m'] = grid[first]['m']
    if first:
        meta['screen_prev_m'] = grid[first-1]['m']
    return grid[min(len(grid)-1, first+1)]['m'], meta


def _summary(frame, eps):
    return summarise_tv(frame.tv.to_numpy(), frame.tv_err.to_numpy(),
                        eps=eps, delta=.05, alpha=.05)


def _trial(x, A, law, grid, m, seed):
    start = perf_counter()
    omega, lw = law.draw(m, np.random.default_rng(seed))
    cov = grid.covariance(omega, np.exp(.5*(lw-np.log(m))), law.noise_var)
    try:
        result = gaussian_bayes_error(A, cov, tol=1e-9)
        margin = MARGIN
        if any(abs(result['tv']-eps) <= margin+result['tv_err'] for eps in TOLERANCES):
            cov = realised_covariance(x, law, m, np.random.default_rng(seed), 512)
            result = gaussian_bayes_error(A, cov, tol=1e-10)
            margin = 0.
        return dict(tv=result['tv'], tv_err=result['tv_err']+margin,
                    guard=margin, error='', validation_s=perf_counter()-start)
    except TVIntegrationError as exc:
        return dict(tv=np.nan, tv_err=np.nan, guard=MARGIN, error=str(exc),
                    validation_s=perf_counter()-start)


def _case(args, case):
    n, nu, ell, method, design_seed = case
    x = np.random.default_rng(design_seed).standard_normal((n, 1))
    law = DirectProposal(x, ell, .01, nu, method)
    diag = VarianceDiagnostic(x, ell, .01, nu)
    A = diag.K + .01*np.eye(n)
    size = (131072 if ell == .1 else 32768)
    if method == 'radial_scaled':
        size *= 2
    grid = CosineGrid(x, size)
    base = dict(n=n, d=1, nu=nu, ell=ell, noise_var=.01, design='gaussian', input_var=1.,
                design_seed=design_seed, method=method, r=diag.r, h=diag.h,
                rho=law.rho, L=law.L, grid_size=size)
    pieces, stats = [], []

    def evaluate(stage, ms, reps):
        path = args.outdir / 'cases' / f'{_seed(case):012x}-{stage}.csv'
        tasks = [(m, rep, _seed('budgets', stage, args.seed, case, m, rep))
                 for m, rep in product(ms, range(reps))]
        if not (args.resume and path.exists()):
            data = pd.DataFrame([dict(base, stage=stage, m=m, D=2*m, replicate=rep,
                                      setup_seed=seed, **_trial(x, A, law, grid, m, seed))
                                 for m, rep, seed in tasks])
            _write_csv(data, path, checkpoint=True)
        sha = path.with_suffix('.sha256')
        if not sha.is_file() or sha.read_text() != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f'Corrupt trial checkpoint {path}')
        frame = pd.read_csv(path, float_precision='round_trip')
        if list(frame[['m','replicate','setup_seed']].itertuples(index=False,name=None)) != tasks:
            raise ValueError(f'Checkpoint does not match trial schedule {path}')
        pieces.append(frame)
        return frame

    screen = evaluate('screen', _grid(n, nu, ell, method), args.screen)
    selected = {}
    for eps in TOLERANCES:
        rows = [dict(base, m=m, D=2*m, stage='screen', **_summary(g, eps))
                for m, g in screen.groupby('m')]
        stats.extend(rows)
        selected[eps] = _choice(rows)
    budgets = []
    ms = sorted({m for m, _ in selected.values() if m is not None})
    if ms:
        confirm = evaluate('confirm', ms, args.confirm)
    for eps, (m, meta) in selected.items():
        if m is None:
            row = dict(base, m=None, D=None, eps=eps, status='right_censored', certified=False,
                       R=0, pass_count=None, cp_lower=None, stage='confirm')
        else:
            row = dict(base, m=m, D=2*m, stage='confirm',
                       **_summary(confirm[confirm.m == m], eps))
            stats.append(row)
        budgets.append(dict(row, **meta))
    return pd.concat(pieces, ignore_index=True), stats, budgets


def run(args):
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)
    meta = _manifest(args)
    meta['settings'].pop('workers')
    meta.update(noise_var=.01, input_var=1., d=1, alpha=.05, delta=.05,
                eps=list(TOLERANCES), tol=1e-9, guard=MARGIN, grid_max=2**18,
                selection='Double the first m with empirical success >= 0.95, capped by grid maximum')
    meta['driver_sha256'] = {name: hashlib.sha256(Path(__file__).with_name(name).read_text(
        encoding='utf-8').encode()).hexdigest() for name in ('budgets.py','fast_cov.py')}
    manifest = out / 'manifest.json'
    if manifest.exists():
        if not args.resume:
            raise FileExistsError(manifest)
        previous = json.loads(manifest.read_text())
        # A copy outside Git may have no HEAD. Always require identical source hashes.
        if not previous['revision'] or not meta['revision']:
            meta['revision'] = previous['revision']
        if previous != meta:
            raise ValueError('Settings or implementation changed')
    else:
        if any(out.iterdir()):
            raise ValueError('Use a fresh run directory')
        manifest.write_text(json.dumps(meta, indent=2, allow_nan=False))
    (out/'cases').mkdir(exist_ok=True)
    jobs = [(n, nu, ell, method, seed)
            for n, (nu, ell, method), seed in product(args.n, RANGES, args.design_seeds)
            if nu in args.nu and ell in args.ell]
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_case, args, case): case for case in jobs}
        for count, f in enumerate(as_completed(futures), 1):
            key = futures[f]
            results[key] = f.result()
            print(count, '/', len(jobs), key, flush=True)
    trials = pd.concat([results[j][0] for j in jobs], ignore_index=True)
    if not trials.setup_seed.is_unique:
        raise ValueError('Repeated setup seed')
    _write_csv(trials, out/'trials.csv')
    for i, name in [(1, 'summary'), (2, 'budgets')]:
        data = pd.DataFrame([r for j in jobs for r in results[j][i]])
        _write_csv(data, out/f'{name}.csv')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--outdir', type=Path, required=True)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--n', type=int, nargs='+', choices=[64,128,256], default=[64,128,256])
    p.add_argument('--nu', type=float, nargs='+', choices=[1.5,2.5,np.inf], default=[1.5,2.5,np.inf])
    p.add_argument('--ell', type=float, nargs='+', choices=[.1,1.], default=[.1,1.])
    p.add_argument('--design-seeds', type=int, nargs='+', default=[101,202,303])
    p.add_argument('--seed', type=int, default=1941)
    p.add_argument('--screen', type=int, default=20)
    p.add_argument('--confirm', type=int, default=100)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args(argv)
    if min(args.screen, args.confirm, args.workers) < 1 or min(args.design_seeds) < 0:
        p.error('Positive counts and nonnegative design seeds required')
    if any(len(set(v)) < len(v) for v in vars(args).values() if isinstance(v, list)):
        p.error('Duplicate grid entries')
    return args


if __name__ == '__main__':
    run(parse_args())
