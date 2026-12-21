"""Cost comparisons restricted to methods confirmed on the same design."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .draw_cost import DESIGN
from .fourier import _write_csv

METHODS = {
    'ordinary': ('Ordinary', '#116596'), 'radial': ('Radial', '#c34b0a'),
    'radial_scaled': ('Scaled radial', '#008269'), 'inflated': ('Inflated SE', '#7e519e'),
    'cholesky': ('Cholesky', '#38424d'), 'markov': ('Markov', '#af4680')
}


def paired_costs(data):
    """Retain per-X measurements. Only compute a ratio if both methods exist."""
    keys = DESIGN + ['eps', 'mode']
    if data.duplicated(keys + ['method']).any():
        raise ValueError('Repeated timing for one comparison')
    if not data.status.isin(['certified', 'exact']).all():
        raise ValueError('Expected confirmed budgets or exact draws')
    table = data.copy()
    table['peak_plus_setup_bytes'] = table.peak_alloc_bytes + table.retained_bytes
    for ref in ['ordinary', 'cholesky', 'markov']:
        match = table.loc[table.method == ref, keys + ['median_ms', 'm']]
        match = match.rename(columns={'median_ms': ref + '_ms', 'm': ref + '_m'})
        table = table.merge(match, on=keys, how='left', validate='m:1')
        table['time_over_' + ref] = table.median_ms / table[ref + '_ms']
    table['budget_over_ordinary'] = table.m / table.ordinary_m
    return table


def _plot(data, path):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator

    tests = sorted(set(zip(data.nu, data.ell)))
    ns = sorted(data.n.unique())
    metrics = [('median_ms', 'Time per draw (ms)', 1),
               ('peak_plus_setup_bytes', 'Peak plus setup (KiB)', 1024)]
    fig, axes = plt.subplots(2, len(tests), figsize=(max(7, 3.1*len(tests)), 6.25),
                             squeeze=False, sharey='row')
    for j, (nu, ell) in enumerate(tests):
        sel = data[(data.nu == nu) & (data.ell == ell)]
        for k, (field, label, scale) in enumerate(metrics):
            ax = axes[k, j]
            for idx, (method, (_, color)) in enumerate(METHODS.items()):
                values = sel[sel.method == method].groupby('n')[field]
                avg = values.median().reindex(ns) / scale
                if not avg.notna().any():
                    continue
                offsets = np.arange(len(ns)) + (idx-2.5)*.048
                span = [avg - values.min().reindex(ns)/scale,
                        values.max().reindex(ns)/scale - avg]
                ax.errorbar(offsets, avg, yerr=span, color=color, lw=1.3, capsize=2,
                            marker='o', markersize=4, markeredgewidth=.8)
            ax.set_yscale('log')
            ax.set_xlim(-.4, len(ns)-.6)
            ax.set_xticks(np.arange(len(ns)), labels=ns)
            ax.yaxis.set_minor_locator(NullLocator())
            ax.grid(axis='y', alpha=.25)
            ax.spines[['top','right']].set_visible(False)
            if k == 0:
                kernel = 'SE' if np.isinf(nu) else 'Matérn 3/2'
                ax.set_title(rf'{kernel}    $\ell={ell:g}$', fontsize=11)
            else:
                ax.set_xlabel('Number of inputs')
            if not j:
                ax.set_ylabel(label)
    first = data.iloc[0]
    title = 'Fresh draw' if first['mode'] == 'fresh' else 'Draw using a fixed setup'
    fig.suptitle(rf'{title} at $\varepsilon={first.eps:g}$', fontsize=14, weight='bold')
    handles = [Line2D([], [], color=color, label=name, marker='o', markersize=4)
               for method, (name, color) in METHODS.items() if method in set(data.method)]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5,.94),
               ncol=min(6,len(handles)), frameon=False, fontsize=9)
    fig.text(.5,.025, 'Medians and ranges over available designs. Fourier results require '
             'independent confirmation. Missing points have no confirmed budget.',
             ha='center', fontsize=8.5)
    fig.tight_layout(rect=(0,.05,1,.91))
    for suffix in ['.pdf','.png']:
        fig.savefig(str(path)+suffix, dpi=145, bbox_inches='tight')
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cost_dir', type=Path)
    args = p.parse_args(argv)
    out = args.cost_dir
    table = paired_costs(pd.read_csv(out/'summary.csv', float_precision='round_trip'))
    _write_csv(table, out/'paired.csv')
    groups = ['mode','eps','nu','ell','n','method']
    summary = table.groupby(groups).agg(
        designs=('design_seed','size'), median_ms=('median_ms','median'),
        min_ms=('median_ms','min'), max_ms=('median_ms','max'),
        peak_alloc_bytes=('peak_alloc_bytes','median'),
        retained_bytes=('retained_bytes','median'),
        matched_ordinary=('ordinary_ms','count'),
        time_over_ordinary=('time_over_ordinary','median'),
        time_over_cholesky=('time_over_cholesky','median'),
        time_over_markov=('time_over_markov','median'))
    _write_csv(summary.reset_index(), out/'by-method.csv')
    for (mode, eps), group in table.groupby(['mode','eps']):
        _plot(group, out/f'{mode}-eps{eps:g}')


if __name__ == '__main__':
    main()
