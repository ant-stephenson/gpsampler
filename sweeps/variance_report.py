"""Regenerate a variance figure and table from a complete Fourier sweep."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .fourier import _methods, _summary


def _load(folder):
    cfg = argparse.Namespace(**json.loads(
        (folder / "manifest.json").read_text(encoding="utf-8"))["settings"])
    if cfg.experiment != "variance":
        raise ValueError("Expected a variance experiment")
    raw = pd.read_csv(folder / "trials.csv", float_precision="round_trip")
    keys = ["d", "n", "nu", "ell", "design_seed", "method", "replicate"]
    expected = {
        (d, n, nu, ell, seed, method, rep)
        for d, n, nu, ell, seed in product(
            cfg.d, cfg.n, map(float, cfg.nu), cfg.ell, cfg.design_seeds)
        for method in _methods(nu, cfg.methods)
        for rep in range(cfg.replicates)
    }
    if len(raw) != len(expected) or set(raw[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError("Incomplete or duplicate trial grid in trials.csv")
    for key in ("design", "input_var", "noise_var", "n_freq"):
        if not raw[key].eq(getattr(cfg, key)).all():
            raise ValueError(f"{key} does not match the manifest")
    values = raw[["r", "h", "v_over_r2", "mc_se", "trace_ratio"]].to_numpy()
    sketches = raw[raw.method == "nystrom"]
    if (not np.isfinite(values).all() or (values < 0).any()
            or not sketches.sketch_pass.isin([True, False]).all()
            or not np.isfinite(sketches.sketch_residual).all()):
        raise ValueError("Missing or invalid variance diagnostics")
    summary = _summary(cfg, raw)
    summary["replicates"] = cfg.replicates
    summary["integration"] = getattr(cfg, "integration", "native")
    return summary


def _kernel(nu):
    return "SE" if np.isinf(nu) else f"Matérn {nu:g}"


def _plot(data, out):
    import matplotlib.pyplot as plt

    d = data.d.min()
    frame = data[data.d == d]
    panels = [m for m in ("Ordinary", "Direct", "Nyström") if m in set(frame.panel)]
    if not panels:
        panels = list(frame.panel.unique())
    fig, axes = plt.subplots(1, len(panels), squeeze=False,
                             figsize=(max(5, 3.45 * len(panels)), 3.55))
    colors = ("#0066a3", "#c04905", "#007e60", "#914280", "#655643")
    legend = {}
    ns = sorted(frame.n.unique())
    for ax, title in zip(axes[0], panels):
        panel = frame[frame.panel == title]
        for i, nu in enumerate(sorted(frame.nu.unique())):
            curve = panel[panel.nu == nu].sort_values("n")
            if curve.empty:
                continue
            line, = ax.plot(curve.n, curve.v_over_r2, color=colors[i % len(colors)],
                            marker="os^DvP"[i % 6], markersize=5, linewidth=1.6)
            legend[nu] = line
        if len(ns) > 1:
            ax.set_xscale("log", base=2)
        ax.set_xticks(ns, [str(n) for n in ns], rotation=40 if len(ns) > 5 else 0)
        ax.xaxis.set_minor_locator(plt.NullLocator())
        y = panel.v_over_r2
        if y.min() > 0 and y.max() / y.min() >= 8:
            ax.set_yscale("log")
        ax.set(title=title, xlabel="Design size $n$")
        ax.grid(axis="y", alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel(r"Mean $v_q/r^2$")
    fig.legend([legend[k] for k in sorted(legend)], [_kernel(k) for k in sorted(legend)],
               loc="upper center", ncol=min(4, len(legend)), frameon=False)
    row = frame.iloc[0]
    fig.text(.5, .02, rf"$d={d}$, $\ell={row.ell:g}$, noise variance ${row.noise_var:g}$"
             f"   ·   {row.designs} design(s) per point", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .055, 1, .89 - .07 * ((len(legend) - 1) // 4)))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"variance.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _latex(data):
    row = data.iloc[0]
    panels = [p for p in ("Ordinary", "Direct", "Nyström", "Oracle", "Scaled radial")
              if p in set(data.panel)]
    caption = (rf"Normalised variance $v_q/r^2$ at $n={row.n}$, $\ell={row.ell:g}$ "
               rf"and noise variance ${row.noise_var:g}$. ")
    if row.designs > 1:
        caption += rf"Mean $\pm$ sample SD across {row.designs} designs. "
    else:
        caption += "One design per cell. "
    if "Direct" in panels:
        caption += "Direct uses radial sampling for Matérn and inflation for SE. "
    if "Nyström" in panels:
        count = (data.panel == "Nyström").sum() * row.designs * row.replicates
        caption += f"Nyström residual checks failed in {int(data.sketch_failures.sum())} of {count} sketches."
    lines = [r"\begin{table}[t]", r"\centering\small", r"\caption{" + caption.strip() + "}",
             r"\label{tab:variance}", r"\setlength{\tabcolsep}{3pt}",
             (r"\resizebox{\linewidth}{!}{%" if len(panels) >= 3 else ""),
             r"\begin{tabular}{cl" + "r" * (1 + len(panels)) + "}", r"\toprule",
             " & ".join(["$d$", "Kernel", "$r$", *panels]) + r" \\", r"\midrule"]

    def cell(mean, sd):
        spread = "" if pd.isna(sd) else rf" \pm {sd:.2g}"
        return f"${mean:.3g}{spread}$"

    for (d, nu), group in data.groupby(["d", "nu"]):
        first = group.iloc[0]
        values = {r.panel: cell(r.v_over_r2, r.v_over_r2_sd) for r in group.itertuples()}
        fields = [str(d), _kernel(nu), cell(first.r, first.r_sd)]
        fields.extend(values.get(p, "--") for p in panels)
        lines.append(" & ".join(fields) + r" \\")
    end = r"\end{tabular}" + ("}" if len(panels) >= 3 else "")
    return "\n".join(lines + [r"\bottomrule", end, r"\end{table}", ""])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--ell", type=float, help="Lengthscale (default smallest)")
    parser.add_argument("--table-n", type=int, help="Table design size (default largest)")
    parser.add_argument("--outdir", type=Path)
    args = parser.parse_args(argv)
    summary = _load(args.run_dir)
    ell = summary.ell.min() if args.ell is None else args.ell
    n = summary.n.max() if args.table_n is None else args.table_n
    summary["panel"] = summary.method.map({
        "ordinary": "Ordinary", "radial": "Direct", "inflated": "Direct",
        "nystrom": "Nyström", "oracle": "Oracle", "radial_scaled": "Scaled radial"})
    data = summary[summary.ell == ell]
    table = data[data.n == n]
    if table.empty:
        parser.error("Selected --ell and --table-n are absent from this run")
    out = args.outdir or args.run_dir / f"report-ell{ell:g}-n{n}"
    out.mkdir(parents=True, exist_ok=True)
    _plot(data, out)
    table.to_csv(out / "variance-table.csv", index=False)
    (out / "variance-table.tex").write_text(_latex(table), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
