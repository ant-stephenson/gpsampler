"""Matched Gaussian-design variance and shell diagnostics for Section 6.

Examples from a checkout with the parent on PYTHONPATH and BLAS threads = 1:
    python -m sweeps.mechanism --outdir experiments/mechanism --workers 3
    python -m sweeps.mechanism --outdir experiments/mechanism --resume
"""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import betainc, betaincinv, gammaln, logsumexp

from gpsampler.samplers.direct import DirectProposal
from .fourier import _manifest, _seed, _write_csv
from .variance import VarianceDiagnostic, _forms


def _radial_mass(law, lo, hi):
    """Mass of a spherical shell under one of the direct radial laws."""
    d, nu = law.d, law.nu
    inner = 4*nu / (4*nu+d)

    def cdf(x):
        t = x / law.rho
        if t <= 1:
            return inner * t**(d/2)
        return 1 - (1-inner) * t**(-2*nu)

    return cdf(hi) - cdf(lo)


def _shell(diag, laws, count, rng, block_size):
    """Sample exactly from p conditional on rho <= ||omega|| <= 2 rho.

    For the ordinary multivariate t, B = k²/(k²+||omega||²) follows
    Beta(nu,d/2), k² = 2nu/ell². Inverting this lower tail avoids
    subtracting two CDFs close to one. Directions remain uniform.
    """
    d, nu = diag.x.shape[1], diag.nu
    rho = laws['radial'].rho
    k2 = 2*nu / diag.ell**2
    left, right = betainc(nu, d/2, k2 / (k2 + rho**2*np.array([4., 1.])))
    mass = right - left
    if not mass > 0:
        raise ArithmeticError("Unresolved shell mass")
    b = betaincinv(nu, d/2, rng.uniform(left, right, size=count))
    omega = rng.standard_normal((count, d))
    omega *= (np.sqrt(k2 * (1-b) / b) / np.linalg.norm(omega, axis=1))[:, None]
    alpha = np.empty(count)
    for i in range(0, count, block_size):
        idx = slice(i, i+block_size)
        phase = diag.x @ omega[idx].T
        alpha[idx] = _forms(diag.chol, np.cos(phase), np.sin(phase))[0]
    share = mass * alpha / diag.r
    return dict(shell_radius=rho, shell_p=mass,
                shell_q=_radial_mass(laws['radial'], rho, 2*rho),
                shell_scaled_q=_radial_mass(laws['radial_scaled'], rho, 2*rho),
                shell_leverage=share.mean(), shell_se=share.std(ddof=1)/np.sqrt(count),
                shell_alpha_over_n=alpha.mean() / len(diag.x))


def _log_student(omega, nu, ell):
    d = omega.shape[1]
    s = np.sum((omega*ell)**2, axis=1) / (2*nu)
    return (gammaln(nu+d/2)-gammaln(nu)+d*np.log(ell)
            - d/2*np.log(2*np.pi*nu) - (nu+d/2)*np.log1p(s))


def _stratified(diag, laws, count, rng):
    """Four equal-sized strata, with t the equal mixture over all four.

    Matérn strata are p, both radial laws and a multivariate Cauchy with
    scale rho' to cover rare high frequencies. For SE use p, inflated
    and two strata of a Gaussian with twice the ordinary standard deviation.
    The integration law changes no tested proposal.
    """
    se = np.isinf(diag.nu)
    aux = DirectProposal(diag.x, diag.ell/2 if se else 1/laws['radial_scaled'].rho,
                         diag.noise_var, np.inf if se else 0.5, 'ordinary')
    strata = list(laws.values()) + [aux] * (4-len(laws))
    omega = np.vstack([law.draw(count//4, rng)[0] for law in strata])
    log_q_p = {name: -law.log_ratio(omega) for name, law in laws.items()}
    if se:
        log_aux_p = 0.375*np.sum((omega*diag.ell)**2, axis=1) - omega.shape[1]*np.log(2)
    else:
        log_aux_p = _log_student(omega, 0.5, aux.ell) - _log_student(omega, diag.nu, diag.ell)
    terms = list(log_q_p.values()) + [log_aux_p] * (4-len(laws))
    log_t_p = logsumexp(terms, axis=0) - np.log(4)
    return omega, log_q_p, log_t_p


def _strata_se(v):
    return np.sqrt(v.reshape(4, -1).var(axis=1, ddof=1).mean() / v.size)


def _estimate(diag, sketch_chol, normalizer, laws, count, rng, block_size):
    """Share the expensive inversions across all methods on each setup."""
    omega, log_q_p, log_t_p = _stratified(diag, laws, count, rng)
    alpha, gamma2, proxy = np.empty((3, count))
    for i in range(0, count, block_size):
        idx = slice(i, i+block_size)
        phase = diag.x @ omega[idx].T
        c, s = np.cos(phase), np.sin(phase)
        alpha[idx], gamma2[idx] = _forms(diag.chol, c, s)
        proxy[idx] = _forms(sketch_chol, c, s)[0]

    r = diag.r
    log_q_p['oracle'] = np.log(alpha/r)
    log_q_p['nystrom'] = np.log(proxy/normalizer)
    trace = np.exp(-log_t_p) * alpha/r
    offset = diag.h/r**2
    for method, ratio in log_q_p.items():
        # Compute q/t directly. For SE, p/q can underflow deep in the tail.
        q_t = np.exp(ratio - log_t_p)
        w_r = np.exp(-ratio) / r
        a, g2 = alpha*w_r, gamma2*w_r**2
        v = 0.5 - offset + 0.5*q_t*((a-1)**2+g2)
        raw = 0.5*q_t*(a**2+g2) - offset
        if not (np.isfinite(v).all() and np.isfinite(raw).all() and np.isfinite(trace).all()):
            raise ArithmeticError("Non-finite integration result")
        yield dict(method=method, v_over_r2=v.mean(), mc_se=_strata_se(v),
                   raw_v_over_r2=raw.mean(), raw_mc_se=_strata_se(raw),
                   v_over_nr=v.mean()*r/len(diag.x),
                   trace_ratio=trace.mean(), trace_se=_strata_se(trace))


def _case(args, case):
    n, d, nu, ell, design_seed = case
    x = np.random.default_rng(design_seed).standard_normal((n, d))
    diag = VarianceDiagnostic(x, ell, args.noise_var, nu)
    methods = ['ordinary', 'inflated'] if np.isinf(nu) else ['ordinary', 'radial', 'radial_scaled']
    laws = {m: DirectProposal(x, ell, args.noise_var, nu, m) for m in methods}
    sketch_seed = _seed('mechanism', args.seed, case, 'sketch')
    chol, info = diag._sketch(np.random.default_rng(sketch_seed))
    base = dict(n=n, d=d, nu=nu, ell=ell, noise_var=args.noise_var,
                design_seed=design_seed, r=diag.r, h=diag.h, h_over_r=diag.h/diag.r,
                n_freq=args.n_freq, sketch_seed=sketch_seed, **info)
    for rep in range(args.replicates):
        seed = _seed('mechanism', args.seed, case, rep)
        row = dict(base, replicate=rep, integration_seed=seed)
        if np.isfinite(nu):
            shell_seed = _seed(seed, 'shell')
            row.update(shell_seed=shell_seed, shell_freq=args.shell_freq,
                       **_shell(diag, laws, args.shell_freq, np.random.default_rng(shell_seed),
                                args.block_size))
        for result in _estimate(diag, chol, info['normalizer'], laws,
                                args.n_freq, np.random.default_rng(seed), args.block_size):
            method = result['method']
            law = laws.get(method)
            yield dict(row, rho=law.rho if law else None, L=law.L if law else None, **result)


def _checkpoint(job):
    args, case = job
    path = args.outdir/'designs'/f'{_seed(case):012x}.csv'
    if not (args.resume and path.exists()):
        _write_csv(pd.DataFrame(_case(args, case)), path, checkpoint=True)
    check = path.with_suffix('.sha256')
    if not check.exists() or check.read_text(encoding='ascii') != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError(f'Corrupt checkpoint {path}')
    data = pd.read_csv(path, float_precision='round_trip')
    if (len(data) != args.replicates*(4 if np.isinf(case[2]) else 5)
            or data.duplicated(['replicate', 'method']).any()
            or any(not data[k].eq(v).all() for k, v in zip(
                ['n', 'd', 'nu', 'ell', 'design_seed'], case))):
        raise ValueError(f'Unexpected rows in {path}')
    return data


def _run(args):
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)
    manifest = _manifest(args)
    manifest['settings'].pop('workers')
    manifest.update(design='standard Gaussian', integration='stratified mixture',
                    estimator_sha256=hashlib.sha256(Path(__file__).read_text(
                        encoding='utf-8').split('\ndef _report(')[0].encode()).hexdigest())
    if manifest['revision'] is None:
        manifest['revision'] = args.parent_revision
    file = out/'manifest.json'
    if file.exists():
        if not args.resume or json.loads(file.read_text(encoding='utf-8')) != manifest:
            raise ValueError("Existing experiment requires --resume and identical settings")
    elif any(out.iterdir()):
        raise FileExistsError(out)
    else:
        file.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding='utf-8')
    (out/'designs').mkdir(exist_ok=True)
    jobs = [(args, case) for case in product(args.n, args.d, args.nu, args.ell, args.design_seeds)]
    frames = []
    with ProcessPoolExecutor(args.workers) as pool:
        for j, frame in enumerate(pool.map(_checkpoint, jobs), 1):
            frames.append(frame)
            if j % len(args.design_seeds) == 0:
                print(j, 'of', len(jobs), jobs[j-1][1], flush=True)
    raw = pd.concat(frames, ignore_index=True)
    _write_csv(raw, out/'trials.csv')
    _report(raw, out)


def _parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--outdir', required=True, type=Path)
    p.add_argument('--n', type=int, default=[256, 512, 1024, 2048], nargs='+')
    p.add_argument('--d', type=int, default=[1, 2], nargs='+')
    p.add_argument('--nu', type=float, default=[0.5, 1.5, 2.5, np.inf], nargs='+')
    p.add_argument('--ell', type=float, default=[0.1, 1.], nargs='+')
    p.add_argument('--noise-var', type=float, default=0.01)
    p.add_argument('--design-seeds', type=int, default=[101, 202, 303], nargs='+')
    p.add_argument('--seed', type=int, default=719)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--n-freq', type=int, default=4096)
    p.add_argument('--shell-freq', type=int, default=512)
    p.add_argument('--replicates', type=int, default=2)
    p.add_argument('--block-size', type=int, default=256)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--parent-revision', help='Parent Git revision for copied checkouts')
    a = p.parse_args(argv)
    if (min(a.workers, a.replicates, a.block_size, *a.n, *a.d) < 1
            or min(a.seed, *a.design_seeds) < 0 or not all(x > 0 for x in a.nu)
            or not all(0 < x < np.inf for x in [*a.ell, a.noise_var])
            or a.n_freq % 4 or a.n_freq < 8 or a.shell_freq < 2):
        p.error('Check dimensions, counts, scales, seeds and four equal frequency strata')
    if any(len(x) != len(set(x)) for x in (a.n, a.d, a.nu, a.ell, a.design_seeds)):
        p.error('Duplicate grid values')
    return a


def _report(raw, out):
    """Summarise per-design means, then combine independent integrations."""
    keys = ['d', 'ell', 'nu', 'n', 'method']
    units = ['r', 'h', 'h_over_r', 'v_over_r2', 'v_over_nr', 'raw_v_over_r2', 'trace_ratio']
    raw = raw.assign(mc_nr=raw.mc_se*raw.r/raw.n)
    per_x = raw.groupby(keys + ['design_seed'])[units].mean()
    grouped = per_x.groupby(keys)
    result = grouped.mean().join(grouped.std().add_suffix('_sd'))
    result['designs'] = grouped.size()
    trials = raw.groupby(keys)
    result['replicates'] = trials.replicate.nunique()
    result['n_freq'] = trials.n_freq.first()
    for field in ['mc_se', 'mc_nr', 'trace_se', 'raw_mc_se']:
        result[field + '_mean'] = trials[field].apply(lambda x: np.linalg.norm(x)/len(x))
    sketches = raw[raw.method == 'nystrom'].drop_duplicates(keys + ['design_seed'])
    result['sketch_residual_max'] = sketches.groupby(keys).sketch_residual.max()
    result['sketch_failures'] = sketches.sketch_pass.eq(False).groupby(
        [sketches[k] for k in keys]).sum()
    summary = result.reset_index()
    _write_csv(summary, out/'summary.csv')
    shell_data = raw[(raw.method == 'ordinary') & np.isfinite(raw.nu)]
    if not shell_data.empty:
        groups = keys[:-1]
        units = ['shell_radius', 'shell_p', 'shell_q', 'shell_scaled_q',
                 'shell_leverage', 'shell_alpha_over_n']
        per_x = shell_data.groupby(groups + ['design_seed'])[units].mean()
        sx = per_x.groupby(groups)
        shells = sx.mean().join(sx[['shell_leverage', 'shell_alpha_over_n']].std().add_suffix('_sd'))
        shells['designs'] = sx.size()
        shell_trials = shell_data.groupby(groups)
        shells['replicates'] = shell_trials.replicate.nunique()
        shells['shell_freq'] = shell_trials.shell_freq.first()
        shells['shell_se_mean'] = shell_trials.shell_se.apply(lambda x: np.linalg.norm(x)/len(x))
        shells = shells.reset_index()
        _write_csv(shells, out/'shells.csv')
        _plot_panels(shells, out, 'shells')
    _plot_panels(summary, out, 'variance')
    _plot_panels(summary[summary.method == 'ordinary'], out, 'effective-dimension')
    print(out)


def _plot_panels(data, out, name):
    """One column per matched dimension and lengthscale, sample sizes on x."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, NullLocator

    columns = sorted(set(zip(data.d, data.ell)))
    kernels = sorted(data.nu.unique())
    sizes = sorted(data.n.unique())
    by_kernel = name == 'effective-dimension'
    rows = ['h_over_r', 'v_over_nr'] if by_kernel else kernels
    colors = ['#006493', '#bd4d00', '#008060', '#914280', '#3d4148']
    markers = ['o', 's', '^', 'D', '+']
    kernel = lambda nu: 'SE' if np.isinf(nu) else f'Matérn {int(2*nu)}/2'
    labels = [kernel(k) for k in kernels] if by_kernel else (
        ['Spectrum', 'Radial', 'Scaled radial', 'Leverage share'] if name == 'shells'
        else ['Ordinary', 'Direct', 'Scaled radial', 'Nyström', 'Oracle'])
    title = {'shells': r'Mass in the shell $[\rho,2\rho]$',
             'variance': r'Mean normalised variance $v_q/r^2$',
             'effective-dimension': 'Visible modes and ordinary Matérn variance'}[name]
    fig, ax = plt.subplots(len(rows), len(columns), squeeze=False,
                           figsize=(max(7.6, 3.3*len(columns)), 2.3*len(rows)+1.45))
    handles = {}
    for i, row in enumerate(rows):
        for j, (d, ell) in enumerate(columns):
            a = ax[i, j]
            subset = data[(data.d == d) & (data.ell == ell)].sort_values('n')
            if by_kernel:
                series = [(subset[subset.nu == k], row, None if i == 0 else 'mc_nr_mean')
                          for k in kernels]
                ytitle = [r'$h/r$', r'$v_p/(nr)$'][i]
            else:
                subset = subset[subset.nu == row]
                ytitle = kernel(row)
                if name == 'shells':
                    series = [(subset, field, 'shell_se_mean' if field == 'shell_leverage' else None)
                              for field in ('shell_p', 'shell_q', 'shell_scaled_q', 'shell_leverage')]
                else:
                    series = [(subset[subset.method == m], 'v_over_r2', 'mc_se_mean')
                              for m in ('ordinary', 'inflated' if np.isinf(row) else 'radial',
                                        'radial_scaled', 'nystrom', 'oracle')]
            for k, (group, y, err) in enumerate(series):
                if (group.empty or (by_kernel and i == 1 and np.isinf(kernels[k]))
                        or (not by_kernel and k == 2 and ell == 1)):
                    continue
                line = a.errorbar(group.n, group[y], yerr=group[err] if err else None,
                                  color=colors[k % 5], lw=1.4, capsize=1.8, elinewidth=.8,
                                  linestyle='--' if k == 2 else '-', marker=markers[k % 5],
                                  markersize=5.5 if k >= 3 else 4, markerfacecolor='white')
                handles[k] = line
            if i == 0:
                a.set_title(rf'$d={d}$, $\ell={ell:g}$', fontsize=11)
            if j == 0:
                a.set_ylabel(ytitle, fontsize=11)
            if len(sizes) > 1:
                a.set_xscale('log', base=2)
            a.set_xticks(sizes, [str(n) for n in sizes], fontsize=8)
            a.xaxis.set_minor_locator(NullLocator())
            span = a.dataLim.ymax / max(a.dataLim.ymin, 1e-15)
            if span >= 9 and a.dataLim.ymin > 0:
                a.set_yscale('log')
            else:
                a.yaxis.set_major_locator(MaxNLocator(nbins=5))
            a.tick_params(axis='y', labelsize=8)
            a.spines[['right', 'top']].set_visible(False)
            a.grid(axis='y', alpha=.23)
    fig.suptitle(title, fontsize=15, y=1-.09/fig.get_figheight())
    fig.legend([handles[k] for k in sorted(handles)], [labels[k] for k in sorted(handles)],
               loc='upper center', bbox_to_anchor=(.5, 1-.34/fig.get_figheight()),
               ncol=min(5, len(handles)), frameon=False)
    footer = 'Input count n   ·   Bars show ±1 integration SE   ·   Vertical scales vary'
    if not by_kernel:
        footer += '   ·   Scaled and original radial coincide at ℓ = 1'
    fig.text(.5, .12/fig.get_figheight(), footer, ha='center', fontsize=9)
    fig.tight_layout(rect=(.005, .29/fig.get_figheight(), .995, 1-.8/fig.get_figheight()))
    for fmt in ['png', 'pdf']:
        fig.savefig(out/f'{name}.{fmt}', dpi=145)
    plt.close(fig)


if __name__ == '__main__':
    _run(_parse())
