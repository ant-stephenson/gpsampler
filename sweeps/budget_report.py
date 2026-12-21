"""Plot conditional TV screens, independent confirmation and normalised budgets.

Run python -m sweeps.budget_report RUN_DIR after the budget experiments.
A confirmed budget certifies one fixed comparison, not minimality on a grid.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, PercentFormatter
from matplotlib.transforms import ScaledTranslation


KEY = ["d", "design_seed", "n", "nu", "ell", "noise_var", "method", "eps"]
STYLE = {
    "ordinary": ("Ordinary", "#116596"),
    "radial": ("Radial", "#c34b0a"),
    "radial_scaled": ("Scaled radial", "#008269"),
    "inflated": ("Inflated SE", "#7e519e"),
}


def _load(run):
    """Keep one planned confirmation per comparison, even with shared tolerances."""
    summary = pd.read_csv(run / "summary.csv", float_precision="round_trip")
    budgets = pd.read_csv(run / "budgets.csv", float_precision="round_trip")
    if (summary.empty or budgets.empty or summary.duplicated(KEY + ["stage", "m"]).any()
            or budgets.duplicated(KEY).any()):
        raise ValueError("Empty or duplicate TV comparison")
    if not set(summary.method) <= STYLE.keys() or not set(summary.stage) <= {"screen", "confirm"}:
        raise ValueError("Unexpected method or trial stage")
    if any(summary[c].nunique(dropna=False) != 1 for c in ["d", "noise_var", "alpha", "delta"]):
        raise ValueError("Use one dimension, noise variance, confidence and target per run")
    if ((summary.m <= 0).any() or (summary.R <= 0).any() or (budgets.r <= 0).any()
            or not np.isfinite(budgets.r).all()
            or not np.allclose(summary.pass_count / summary.R, summary.pass_rate)
            or not ((summary.cp_lo >= 0) & (summary.cp_hi <= 1)
                    & (summary.cp_lo <= summary.pass_rate)
                    & (summary.cp_hi >= summary.pass_rate)).all()):
        raise ValueError("Invalid trial counts, probabilities or effective dimension")

    screen = summary[summary.stage == "screen"]
    grouped = screen.groupby(KEY).m.agg(["min", "max"])
    ix = budgets.set_index(KEY).index
    passes = screen[screen.pass_rate >= 1 - screen.delta]
    first = passes.groupby(KEY).m.min().reindex(ix)
    if (not ix.sort_values().equals(grouped.index)
            or not np.array_equal(grouped.loc[ix, "max"], budgets.screen_max_m)
            or not np.allclose(first, budgets.screen_first_pass_m, equal_nan=True)):
        raise ValueError("Screen grid inconsistent with budgets.csv")
    censored = budgets.status.eq("right_censored")
    if not budgets.m.isna().equals(censored) or not budgets.screen_first_pass_m.isna().equals(censored):
        raise ValueError("Censored comparisons must leave the confirmation budget blank")
    # A confirmation can report both eps values even when only one was selected.
    chosen = budgets.loc[~censored, KEY + ["m", "status", "pass_count", "R", "cp_lower", "r"]]
    confirm = chosen.merge(summary[summary.stage == "confirm"], on=KEY + ["m"], how="left",
                           validate="1:1", suffixes=("_budget", ""))
    if (not confirm.status.eq(confirm.status_budget).all() or any(
            not np.allclose(confirm[k], confirm[k + "_budget"])
            for k in ["pass_count", "R", "cp_lower", "r"])):
        raise ValueError("Missing or inconsistent independent confirmation")
    budgets["screen_min_m"] = grouped.loc[ix, "min"].to_numpy()
    budgets["screen_bracket"] = np.select(
        [budgets.screen_first_pass_m.isna(), budgets.screen_first_pass_m.eq(budgets.screen_min_m)],
        ["right_censored", "left_censored"], default="bracketed")
    return screen, confirm, budgets


def _normalise(budgets):
    """Keep proposed, certified and censored budgets in disjoint estimate columns."""
    out = budgets.copy()
    ordinary = out.method.eq("ordinary")
    out["denominator"] = np.select(
        [ordinary & np.isfinite(out.nu), ~ordinary], ["nr", "r^2"], default="")
    denom = np.where(ordinary, out.n * out.r, out.r**2)
    factor = (out.eps**2 / denom).where(out.denominator != "")
    out["normalised_m"] = out.m * factor
    out["certified_m"] = out.m.where(out.status == "certified")
    out["normalised_certified_m"] = out.certified_m * factor
    out["normalised_screen_max_m"] = out.screen_max_m * factor
    out["normalised_censor_m"] = out.normalised_screen_max_m.where(out.status == "right_censored")
    return out


def _kernel(nu):
    if np.isinf(nu):
        return "Squared exponential"
    label = f"{int(2*nu)}/2" if (2*nu) % 2 == 1 else f"{nu:g}"
    return f"Matérn {label}"


def _shift(ax, dx):
    # Small display offsets separate superposed markers without changing m.
    return ax.transData + ScaledTranslation(dx / 72, 0, ax.figure.dpi_scale_trans)


def _figure(rows, cols, title, methods, marker_legend, note):
    fig, axes = plt.subplots(rows, cols, figsize=(max(7, 3.65*cols), 2.13*rows + 1.95),
                             squeeze=False, sharex=True, sharey=True)
    height = fig.get_figheight()
    fig.subplots_adjust(left=.09, right=.98, bottom=.88/height, top=1-1.1/height,
                        wspace=.13, hspace=.34)
    fig.text(.5, 1-.22/height, title, weight="bold", fontsize=12, va="center", ha="center")
    lines = [Line2D([], [], color=STYLE[m][1], lw=2, label=STYLE[m][0]) for m in methods]
    fig.legend(handles=lines + marker_legend, ncol=len(lines) + len(marker_legend),
               loc="upper center", bbox_to_anchor=(.5, 1-.34/height), frameon=False,
               columnspacing=1.25, handletextpad=.45, handlelength=1.55, fontsize=9)
    fig.text(.5, .15/height, note, fontsize=8.5, ha="center", color="#364754")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#a0adb5")
        ax.grid(axis="y", color="#e1e6ea")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=5, labelsize=9)
    return fig, axes


def _symbol(marker, label, fill=True):
    return Line2D([], [], linestyle="none", marker=marker, color="#34424c",
                  markerfacecolor="#34424c" if fill else "white", markersize=6, label=label)


def _save(fig, path):
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=175, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def _curves(screen, confirm, budgets, out):
    first = screen.iloc[0]
    sizes, epsilons = sorted(screen.n.unique()), sorted(screen.eps.unique())
    methods = [m for m in STYLE if m in set(screen.method)]
    target = 1 - first.delta
    confidence = 1 - first.alpha
    title = (rf"{_kernel(first.nu)}     $\ell={first.ell:g}$     $d={first.d}$"
             rf"     Design seed {first.design_seed}")
    markers = [_symbol("o", "Screen", False), _symbol("D", "Certified"),
               _symbol("D", "Unconfirmed", False), _symbol(">", "Right censored")]
    note = (f"Bars show pointwise {confidence:.0%} exact intervals.  Diamonds use fresh trials.  "
            f"The one-sided {confidence:.0%} lower limit must reach the dashed target ({target:.0%}).")
    fig, axes = _figure(len(epsilons), len(sizes), title, methods, markers, note)
    lo, hi = np.log2(screen.m.min()), np.log2(max(screen.m.max(), confirm.m.max()))
    step = max(1, int(np.ceil((hi-lo)/4)))
    ticks = np.arange(np.floor(hi), np.ceil(lo)-1, -step)[::-1]
    for i, eps in enumerate(epsilons):
        for j, n in enumerate(sizes):
            ax = axes[i, j]
            ax.set_title(rf"$n={n}$     $\varepsilon={eps:g}$", fontsize=10, pad=7)
            ax.axhline(target, lw=1, color="#495461", ls=(0, (4, 2)))
            for k, method in enumerate(methods):
                color = STYLE[method][1]
                offset = _shift(ax, 3.4 * (k - (len(methods)-1)/2))
                for sample, trial in ((screen, False), (confirm, True)):
                    rows = sample[(sample.n == n) & (sample.eps == eps)
                                  & (sample.method == method)].sort_values("m")
                    if rows.empty:
                        continue
                    passed = trial and rows.status.iloc[0] == "certified"
                    y = rows.pass_rate
                    errors = [y - rows.cp_lo, rows.cp_hi - y]
                    ax.errorbar(rows.m, y, yerr=errors, color=color, transform=offset,
                                fmt="D" if trial else "o-", markersize=6 if trial else 4,
                                elinewidth=1.1, linewidth=1.45, capsize=1.7, zorder=4 if trial else 2,
                                markerfacecolor=color if passed else "white", markeredgewidth=1.15)
                cap = budgets[(budgets.n == n) & (budgets.eps == eps) &
                              (budgets.method == method) & (budgets.status == "right_censored")]
                if not cap.empty:
                    point = screen[(screen.n == n) & (screen.eps == eps) &
                                   (screen.method == method) & (screen.m == cap.screen_max_m.iloc[0])]
                    ax.plot(point.m, point.pass_rate, ">", color=color, ms=6, zorder=5,
                            transform=offset)
            ax.set_xscale("log", base=2)
            ax.set_xticks(2.**ticks, [rf"$2^{{{int(t)}}}$" for t in ticks])
            pad = max(.32, .08 * (hi-lo))
            ax.set_xlim(2**(lo-pad), 2**(hi+pad))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_yticks(np.arange(5) * .25)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_ylim(-.055, 1.065)
            if j == 0:
                ax.set_ylabel("Pass rate")
    fig.text(.53, .41/fig.get_figheight(), r"Frequency pairs $m$   (log scale)", ha="center")
    _save(fig, out / f"curves-seed{first.design_seed}-nu{first.nu:g}-ell{first.ell:g}")


def _scaling(data, out):
    data = data[data.denominator != ""]
    if data.empty:
        return
    methods = [m for m in STYLE if m in set(data.method)]
    sizes = sorted(data.n.unique())
    ells, epsilons = sorted(data.ell.unique()), sorted(data.eps.unique())
    first = data.iloc[0]
    title = (rf"Normalised frequency budgets     $d={first.d}$     Design seed {first.design_seed}")
    markers = [_symbol("o", "Certified"), _symbol("o", "Unconfirmed", False),
               _symbol("^", "Right censored")]
    note = (r"Ordinary Matérn uses $m\varepsilon^2/(nr)$.  Direct laws use $m\varepsilon^2/r^2$."
            "  Triangles show the search cap.  Ordinary SE has no proposed normalisation.")
    fig, axes = _figure(len(ells), len(epsilons), title, methods, markers, note)
    # Display offsets bypass automatic data bounds. Include every candidate
    # and each censored screen cap in the shared logarithmic range.
    values = data.normalised_m.fillna(data.normalised_censor_m)
    pad = max(1.25, (values.max()/values.min())**.08)
    for i, ell in enumerate(ells):
        for j, eps in enumerate(epsilons):
            ax = axes[i, j]
            ax.set_title(rf"$\ell={ell:g}$     $\varepsilon={eps:g}$", fontsize=10, pad=7)
            part = data[(data.ell == ell) & (data.eps == eps)]
            for (method, nu), rows in part.groupby(["method", "nu"]):
                rows = rows.sort_values("n")
                color = STYLE[method][1]
                offset = _shift(ax, 4.5 * (methods.index(method) - (len(methods)-1)/2))
                ax.plot(rows.n, rows.normalised_certified_m, "o-", lw=1.4, color=color,
                        markersize=5.5, transform=offset)
                ax.plot(rows.n, rows.normalised_m.where(rows.status != "certified"),
                        "o", color=color, markerfacecolor="white", transform=offset)
                ax.plot(rows.n, rows.normalised_censor_m, "^", color=color, transform=offset)
            ax.set_yscale("log")
            ax.set_ylim(values.min()/pad, values.max()*pad)
            ax.set_xticks(sizes)
            ax.set_xlim(min(sizes)-.22*max(sizes[-1]-sizes[0], 1),
                        max(sizes)+.22*max(sizes[-1]-sizes[0], 1))
            if j == 0:
                ax.set_ylabel("Normalised budget")
    fig.text(.53, .41/fig.get_figheight(), r"Design size $n$", ha="center")
    _save(fig, out / f"scaling-seed{first.design_seed}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--outdir", type=Path)
    args = parser.parse_args(argv)
    screen, confirm, budgets = _load(args.run_dir)
    ratios = _normalise(budgets)
    out = args.outdir or args.run_dir / "report"
    out.mkdir(parents=True, exist_ok=True)
    ratios.to_csv(out / "normalised-budgets.csv", index=False)
    for (seed, nu, ell), rows in screen.groupby(["design_seed", "nu", "ell"]):
        def matched(frame):
            return frame[(frame.design_seed == seed) & (frame.nu == nu) & (frame.ell == ell)]
        _curves(rows, matched(confirm), matched(budgets), out)
    for _, rows in ratios.groupby("design_seed"):
        _scaling(rows, out)
    print(out)


if __name__ == "__main__":
    main()
