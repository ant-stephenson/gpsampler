"""Publication-quality figures for the joint TV experiment.

Usage::

    python figures/joint_tv_figures.py <experiment_dir> [--out <figure_dir>]

Produces three figures, each with 3 columns (SE, Mat 5/2, Mat 3/2).

**Figure 1**: 95th percentile T_k vs k for fixed/sqrt/linear budgets.
**Figure 2**: Setup success rate vs m/k, coloured by k.
**Figure 3**: m_hat vs k (log-log) with bootstrap CIs and slope-1 reference.

Output: PDF + PNG in <figure_dir> (default: <experiment_dir>/figures/).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

# ---------------------------------------------------------------------------
# Layout constants
# ---------------------------------------------------------------------------

KERNELS = [
    ("inf", "inflated", r"SE / inflated ($m_0 = 2005$)"),
    ("2.5", "radial", r"Mat\'ern 5/2 / radial ($m_0 = 7997$)"),
    ("1.5", "radial", r"Mat\'ern 3/2 / radial ($m_0 = 24222$)"),
]

M0 = {
    ("inf", "inflated"): 2005,
    ("2.5", "radial"): 7997,
    ("1.5", "radial"): 24222,
}

EPS = 0.10
K_VALUES = [1, 2, 4, 8, 16, 32]
DESIGN_SEEDS = [3101, 3102, 3103]
DESIGN_MARKERS = {3101: "o", 3102: "s", 3103: "^"}
DESIGN_COLORS = {3101: "#006D69", 3102: "#172F45", 3103: "#B64726"}

RULE_STYLES = {
    "fixed": dict(color="#B64726", ls="-", marker="o", label="Fixed $m_0$"),
    "sqrt_k": dict(color="#476176", ls="--", marker="s", label=r"$\sqrt{k}\,m_0$"),
    "linear": dict(color="#006D69", ls="-.", marker="^", label="$k\,m_0$"),
}

K_COLORS = {
    1: "#006D69", 2: "#2A8A85", 4: "#476176",
    8: "#6B4C8A", 16: "#B64726", 32: "#D4341D",
}


def _setup_rc():
    """Minimal matplotlib RC for publication quality."""
    plt.rcParams.update({
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "lines.linewidth": 1.2,
        "lines.markersize": 4,
    })


def _kernel_subset(df, nu_str, method):
    return df[(df.nu.astype(str) == nu_str) & (df.method == method)]

# ---------------------------------------------------------------------------
# Figure 1: T_k p95 vs k for three budget rules
# ---------------------------------------------------------------------------

def figure1(budgets, out):
    """95th percentile T_k vs k for fixed / sqrt / linear budgets."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True)

    for col, (nu_str, method, title) in enumerate(KERNELS):
        ax = axes[col]
        sub = _kernel_subset(budgets, nu_str, method)

        for rule, style in RULE_STYLES.items():
            rsub = sub[sub.rule == rule]
            if rsub.empty:
                continue
            # Average across designs.
            agg = rsub.groupby("k").agg(
                tv_p95=("tv_p95", "mean"),
                pass_rate=("pass_rate", "mean"),
            ).reindex(K_VALUES)
            ax.plot(K_VALUES, agg.tv_p95, **style, ms=4, lw=1.2)

        ax.axhline(EPS, color="#B64726", ls=":", lw=0.8, alpha=0.7)
        ax.set_xscale("log", base=2)
        ax.set_xticks(K_VALUES)
        ax.set_xticklabels([str(k) for k in K_VALUES])
        ax.set_xlabel("Number of draws $k$")
        ax.set_title(title)
        if col == 0:
            ax.set_ylabel("95th percentile $T_k$")
            ax.legend(loc="upper left", framealpha=0.8)

    fig.tight_layout()
    fig.savefig(out / "fig1_budget_rules.pdf")
    fig.savefig(out / "fig1_budget_rules.png")
    plt.close(fig)
    print(f"  Figure 1 -> {out / 'fig1_budget_rules.pdf'}")

# ---------------------------------------------------------------------------
# Figure 2: Setup success rate vs m/k, coloured by k
# ---------------------------------------------------------------------------

def figure2(summary, out):
    """Pass rate vs m/k, coloured by k."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True)

    for col, (nu_str, method, title) in enumerate(KERNELS):
        ax = axes[col]
        sub = _kernel_subset(summary, nu_str, method)

        for k in K_VALUES:
            ksub = sub[sub.k == k]
            if ksub.empty:
                continue
            # Average pass_rate across designs per m.
            agg = ksub.groupby("m").pass_rate.mean().reset_index()
            m_over_k = agg.m / k
            ax.plot(m_over_k, agg.pass_rate,
                    color=K_COLORS.get(k, "gray"), marker=".", ms=3,
                    lw=0.8, alpha=0.8, label=f"$k={k}$")

        ax.axhline(0.95, color="#B64726", ls=":", lw=0.8, alpha=0.7)
        ax.set_xscale("log")
        ax.set_xlabel("$m / k$")
        ax.set_title(title)
        if col == 0:
            ax.set_ylabel("Setup success rate")
        if col == 2:
            ax.legend(loc="lower right", fontsize=6, ncol=2, framealpha=0.8)

    fig.tight_layout()
    fig.savefig(out / "fig2_success_vs_mk.pdf")
    fig.savefig(out / "fig2_success_vs_mk.png")
    plt.close(fig)
    print(f"  Figure 2 -> {out / 'fig2_success_vs_mk.pdf'}")

# ---------------------------------------------------------------------------
# Figure 3: m_hat vs k (log-log) with bootstrap CIs
# ---------------------------------------------------------------------------

def figure3(growth, out):
    """m_hat vs k (log-log), bootstrap error bars, slope-1 reference."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=False)

    for col, (nu_str, method, title) in enumerate(KERNELS):
        ax = axes[col]
        sub = _kernel_subset(growth, nu_str, method)
        mhat = sub[(sub.k > 0) & sub.m_hat.notna()]
        slopes = sub[sub.k == -1].dropna(subset=["slope"])

        for ds in DESIGN_SEEDS:
            dsub = mhat[mhat.design_seed == ds]
            if dsub.empty:
                continue
            ax.plot(dsub.k, dsub.m_hat,
                    marker=DESIGN_MARKERS[ds], color=DESIGN_COLORS[ds],
                    ms=5, lw=1.0, label=f"ds={ds}")

            # Mark censored points.
            cens = dsub[dsub.censored]
            if len(cens):
                ax.plot(cens.k, cens.m_hat, "x", color="red", ms=6, mew=1.5)

        # Slope-1 reference line anchored at (1, m_hat_1).
        m1_values = mhat[mhat.k == 1].m_hat.values
        if len(m1_values):
            m1 = np.median(m1_values)
            k_ref = np.array([1, 32])
            ax.plot(k_ref, m1 * k_ref, "k--", lw=0.7, alpha=0.5,
                    label="slope = 1")

        # Annotate fitted slope.
        if len(slopes):
            slope_mean = slopes.slope.mean()
            slope_lo = slopes.slope_lo.mean()
            slope_hi = slopes.slope_hi.mean()
            ax.text(0.05, 0.95,
                    f"slope = {slope_mean:.2f}\n[{slope_lo:.2f}, {slope_hi:.2f}]",
                    transform=ax.transAxes, fontsize=7, va="top",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(K_VALUES)
        ax.set_xticklabels([str(k) for k in K_VALUES])
        ax.set_xlabel("Number of draws $k$")
        ax.set_title(title)
        if col == 0:
            ax.set_ylabel(r"$\hat{m}_k$ (smallest passing $m$)")
            ax.legend(loc="upper left", fontsize=6, framealpha=0.8)

    fig.tight_layout()
    fig.savefig(out / "fig3_growth.pdf")
    fig.savefig(out / "fig3_growth.png")
    plt.close(fig)
    print(f"  Figure 3 -> {out / 'fig3_growth.pdf'}")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment_dir", type=Path,
                        help="Directory with analysis CSVs")
    parser.add_argument("--out", type=Path, default=None,
                        help="Figure output directory (default: <experiment_dir>/figures)")
    args = parser.parse_args()

    root = args.experiment_dir
    out = args.out or root / "figures"
    out.mkdir(parents=True, exist_ok=True)

    _setup_rc()

    # Load data files.
    budgets_path = root / "budget_comparison.csv"
    summary_path = root / "summary.csv"
    growth_path = root / "growth.csv"

    print("Generating joint TV figures...")

    if budgets_path.exists():
        budgets = pd.read_csv(budgets_path, float_precision="round_trip")
        figure1(budgets, out)
    else:
        print("  Skipping Figure 1: budget_comparison.csv not found")

    if summary_path.exists():
        summary = pd.read_csv(summary_path, float_precision="round_trip")
        figure2(summary, out)
    else:
        print("  Skipping Figure 2: summary.csv not found")

    if growth_path.exists():
        growth = pd.read_csv(growth_path, float_precision="round_trip")
        figure3(growth, out)
    else:
        print("  Skipping Figure 3: growth.csv not found")

    print(f"Figures saved to {out}")


if __name__ == "__main__":
    main()
