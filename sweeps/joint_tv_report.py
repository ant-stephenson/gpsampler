"""Analysis of joint TV experiment results.

Usage::

    python -m sweeps.joint_tv_report <experiment_dir>

Reads ``trials.csv`` and ``summary.csv`` from the experiment directory and
produces:

- ``budget_comparison.csv`` — fixed/sqrt/linear budget rules per (design, kernel, k)
- ``growth.csv``           — smallest passing m per k, log-log slope estimate
- ``mechanism.csv``        — m * mean(x^2) stability, kx^2 / kb distributions
- ``audit_check.csv``      — verify note's implications from one-draw medians
- ``ANALYSIS.md``          — human-readable summary

"""

from __future__ import annotations

import argparse
import math
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Constants (must match sweeps/joint_tv.py)
# ---------------------------------------------------------------------------

M0 = {
    ("inf", "inflated"): 2005,
    ("2.5", "radial"): 7997,
    ("1.5", "radial"): 24222,
}

EPS = 0.10
K_VALUES = [1, 2, 4, 8, 16, 32]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def clopper_pearson(k, n, alpha=0.05):
    """One-sided Clopper-Pearson 95% lower and upper bounds on success rate."""
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def closest_m(m_values, target):
    """Find the m in m_values closest to target."""
    return min(m_values, key=lambda m: abs(m - target))

# ---------------------------------------------------------------------------
# 4a. Fixed vs growing budget comparison
# ---------------------------------------------------------------------------

def budget_comparison(trials, root):
    """For each (design, kernel, k), compare fixed/sqrt/linear budget rules."""
    group_cols = ["nu", "method", "design_seed"]
    rows = []

    for (nu, method, ds), frame in trials.groupby(group_cols):
        nu_str = str(nu)
        m0 = M0.get((nu_str, method), np.nan)
        if np.isnan(m0):
            continue
        available_m = sorted(frame.m.unique())

        for k in K_VALUES:
            kf = frame[frame.k == k]
            if kf.empty:
                continue

            rules = {
                "fixed": m0,
                "sqrt_k": math.ceil(math.sqrt(k) * m0),
                "linear": math.ceil(k * m0),
            }

            for rule_name, target_m in rules.items():
                actual_m = closest_m(available_m, target_m)
                sub = kf[kf.m == actual_m]
                if sub.empty:
                    continue

                good = sub[sub.tv.notna()]
                n_total = len(sub)
                n_pass = int((good.tv + good.tv_err <= EPS).sum())
                n_fail = int((good.tv - good.tv_err > EPS).sum())
                n_unresolved = n_total - n_pass - n_fail
                cp_lo, cp_hi = clopper_pearson(n_pass, n_total)

                if cp_lo >= 0.95:
                    status = "confirmed"
                elif cp_hi < 0.95:
                    status = "rejected"
                else:
                    status = "inconclusive"

                rows.append(dict(
                    nu=nu, method=method, design_seed=ds,
                    k=k, rule=rule_name,
                    target_m=target_m, actual_m=actual_m,
                    m_over_m0=actual_m / m0,
                    n_maps=n_total, n_pass=n_pass,
                    n_fail=n_fail, n_unresolved=n_unresolved,
                    pass_rate=n_pass / n_total if n_total else np.nan,
                    cp_lower=cp_lo, cp_upper=cp_hi,
                    tv_median=good.tv.median() if len(good) else np.nan,
                    tv_p95=good.tv.quantile(0.95) if len(good) else np.nan,
                    status=status,
                ))

    df = pd.DataFrame(rows)
    df.to_csv(root / "budget_comparison.csv", index=False)
    return df

# ---------------------------------------------------------------------------
# 4b. Growth estimation
# ---------------------------------------------------------------------------

def growth_estimation(trials, root, n_bootstrap=1000):
    """Find smallest passing m per k, fit log-log slope with bootstrap."""
    group_cols = ["nu", "method", "design_seed"]
    rows = []

    for (nu, method, ds), frame in trials.groupby(group_cols):
        nu_str = str(nu)
        m0 = M0.get((nu_str, method), np.nan)
        if np.isnan(m0):
            continue

        m_hat = {}  # k -> smallest m with >= 95/100 passes
        for k in K_VALUES:
            kf = frame[frame.k == k]
            for m in sorted(kf.m.unique()):
                sub = kf[kf.m == m]
                good = sub[sub.tv.notna()]
                n_pass = int((good.tv + good.tv_err <= EPS).sum())
                if n_pass >= 95 and len(sub) >= 100:
                    m_hat[k] = int(m)
                    break

        m_hat_1 = m_hat.get(1, np.nan)

        for k in K_VALUES:
            censored = k not in m_hat
            mh = m_hat.get(k, np.nan)
            ratio = mh / (k * m_hat_1) if (not censored and np.isfinite(m_hat_1)
                                            and m_hat_1 > 0) else np.nan
            rows.append(dict(
                nu=nu, method=method, design_seed=ds,
                k=k, m_hat=mh, m0=m0,
                m_hat_over_m0=mh / m0 if np.isfinite(mh) else np.nan,
                m_hat_over_k_m1=ratio,
                censored=censored,
            ))

        # Log-log slope fit: log(m_hat) vs log(k) for uncensored points.
        uncensored = [(k, m_hat[k]) for k in K_VALUES if k in m_hat and k > 1]
        if len(uncensored) >= 2 and 1 in m_hat:
            log_k = np.array([np.log(k) for k, _ in uncensored])
            log_m = np.array([np.log(m) for _, m in uncensored])
            slope, intercept = np.polyfit(log_k, log_m, 1)

            # Bootstrap: resample maps and re-estimate m_hat per k.
            rng = np.random.default_rng(42)
            slopes = []
            for _ in range(n_bootstrap):
                m_hat_boot = {}
                for k in K_VALUES:
                    kf = frame[frame.k == k]
                    for m in sorted(kf.m.unique()):
                        sub = kf[kf.m == m]
                        good = sub[sub.tv.notna()]
                        # Resample maps.
                        idx = rng.choice(len(good), size=len(good), replace=True)
                        boot_pass = int((good.tv.values[idx] +
                                         good.tv_err.values[idx] <= EPS).sum())
                        if boot_pass >= 95 and len(sub) >= 100:
                            m_hat_boot[k] = int(m)
                            break
                boot_unc = [(k, m_hat_boot[k]) for k in K_VALUES
                            if k in m_hat_boot and k > 1]
                if len(boot_unc) >= 2:
                    bk = np.array([np.log(k) for k, _ in boot_unc])
                    bm = np.array([np.log(m) for _, m in boot_unc])
                    slopes.append(np.polyfit(bk, bm, 1)[0])

            slope_lo = np.percentile(slopes, 2.5) if slopes else np.nan
            slope_hi = np.percentile(slopes, 97.5) if slopes else np.nan
        else:
            slope = intercept = slope_lo = slope_hi = np.nan

        # Add slope row.
        rows.append(dict(
            nu=nu, method=method, design_seed=ds,
            k=-1, m_hat=np.nan, m0=m0,
            m_hat_over_m0=np.nan, m_hat_over_k_m1=np.nan,
            censored=False,
            slope=slope, slope_lo=slope_lo, slope_hi=slope_hi,
            intercept=intercept,
        ))

    df = pd.DataFrame(rows)
    df.to_csv(root / "growth.csv", index=False)
    return df

# ---------------------------------------------------------------------------
# 4c. Mechanism check
# ---------------------------------------------------------------------------

def mechanism_check(trials, root):
    """Check that m * mean(x^2) is stable and T_k ~ sqrt(k) * x."""
    rows = []
    group_cols = ["nu", "method", "design_seed", "m"]

    for (nu, method, ds, m), frame in trials.groupby(group_cols):
        k1 = frame[frame.k == 1]
        good = k1[k1.tv.notna()]
        if good.empty:
            continue
        mx_sq_mean = good.mx_sq.mean()
        b_mean = good.b.mean()
        x_sq_mean = good.x_sq.mean()
        rows.append(dict(
            nu=nu, method=method, design_seed=ds, m=int(m),
            mx_sq_mean=mx_sq_mean,
            x_sq_mean=x_sq_mean,
            b_mean=b_mean,
            n_maps=len(good),
        ))

    df = pd.DataFrame(rows)
    df.to_csv(root / "mechanism.csv", index=False)

    # T_k vs sqrt(k) * x scatter data.
    scatter_rows = []
    for _, row in trials.iterrows():
        if np.isfinite(row.tv) and np.isfinite(row.x_sq):
            scatter_rows.append(dict(
                nu=row.nu, method=row.method, design_seed=row.design_seed,
                m=row.m, k=row.k, map_index=row.map_index,
                tv=row.tv,
                sqrt_k_x=math.sqrt(row.k) * math.sqrt(row.x_sq),
                kb=row.kb,
            ))
    scatter = pd.DataFrame(scatter_rows)
    scatter.to_csv(root / "tv_vs_sqrt_kx.csv", index=False)

    return df

# ---------------------------------------------------------------------------
# 4d. Audit check — verify note's implications
# ---------------------------------------------------------------------------

def product_lower(k, gap, N=10000):
    """TV(P^k, Q^k) lower bound when TV(P,Q) >= gap/N."""
    coeff = [comb(k, j) for j in range(k + 1)]
    denom = N ** k
    best = denom
    for i in range(N - gap + 1):
        a, b = i + 1, i + gap
        numerator = 0
        for j, c in enumerate(coeff):
            diff = b ** j * (N - b) ** (k - j) - a ** j * (N - a) ** (k - j)
            numerator += c * max(0, diff)
        best = min(best, numerator)
    return Fraction(best, denom)


def audit_check(trials, root):
    """Verify the note's implications from one-draw TV medians."""
    rows = []

    # From check_bounds.py: (k, gap/10000, joint_lower_bound*100000, group)
    checks = [
        (8,  0.0460, "Matern"),
        (14, 0.0345, "All"),
        (16, 0.0340, "All"),
        (32, 0.0340, "All"),
    ]

    group_cols = ["nu", "method", "design_seed"]
    for (nu, method, ds), frame in trials.groupby(group_cols):
        k1 = frame[(frame.k == 1) & frame.tv.notna()]
        if k1.empty:
            continue
        nu_str = str(nu)
        m0 = M0.get((nu_str, method), np.nan)
        if np.isnan(m0):
            continue

        # Get k=1 medians at m0.
        at_m0 = k1[k1.m == m0]
        if at_m0.empty:
            continue
        tv1_median = float(at_m0.tv.median())

        for target_k, threshold, group in checks:
            # Does the median exceed the threshold?
            exceeds = tv1_median >= threshold
            # Compute the lower bound.
            gap = int(threshold * 10000)
            lower = float(product_lower(target_k, gap))

            # Check actual joint TV at m0 for this k.
            at_m0_k = frame[(frame.m == m0) & (frame.k == target_k) & frame.tv.notna()]
            actual_median = float(at_m0_k.tv.median()) if len(at_m0_k) else np.nan

            rows.append(dict(
                nu=nu, method=method, design_seed=ds,
                target_k=target_k,
                tv1_median=tv1_median,
                threshold=threshold,
                exceeds_threshold=exceeds,
                lower_bound=lower,
                actual_tv_median=actual_median,
                prediction_confirmed=(exceeds and actual_median > EPS)
                    if np.isfinite(actual_median) else np.nan,
            ))

    df = pd.DataFrame(rows)
    df.to_csv(root / "audit_check.csv", index=False)
    return df

# ---------------------------------------------------------------------------
# Main report
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment_dir", type=Path,
                        help="Directory with trials.csv from joint_tv sweep")
    args = parser.parse_args()

    root = args.experiment_dir
    trials = pd.read_csv(root / "trials.csv", float_precision="round_trip")
    print(f"Loaded {len(trials)} rows from {root / 'trials.csv'}")

    # 4a: Budget comparison.
    budgets = budget_comparison(trials, root)
    print(f"Budget comparison: {len(budgets)} rows -> budget_comparison.csv")

    # 4b: Growth estimation.
    growth = growth_estimation(trials, root)
    print(f"Growth estimation: {len(growth)} rows -> growth.csv")

    # 4c: Mechanism check.
    mech = mechanism_check(trials, root)
    print(f"Mechanism check: {len(mech)} rows -> mechanism.csv")

    # 4d: Audit check.
    audit = audit_check(trials, root)
    print(f"Audit check: {len(audit)} rows -> audit_check.csv")

    # Write human-readable report.
    lines = ["# Joint TV Analysis\n\n"]

    # Budget comparison highlights.
    lines.append("## Budget Rule Comparison\n\n")
    for rule in ("fixed", "sqrt_k", "linear"):
        sub = budgets[budgets.rule == rule]
        if sub.empty:
            continue
        lines.append(f"### {rule} budget\n\n")
        lines.append("| nu | method | k | pass_rate | status | tv_p95 |\n")
        lines.append("|---|---|---|---|---|---|\n")
        # Aggregate across designs.
        for (nu, method, k), grp in sub.groupby(["nu", "method", "k"]):
            pr = grp.pass_rate.mean()
            st = grp.status.mode().iloc[0] if len(grp) else "?"
            p95 = grp.tv_p95.mean()
            lines.append(f"| {nu} | {method} | {k} | {pr:.2f} | {st} | {p95:.4f} |\n")
        lines.append("\n")

    # Growth estimation highlights.
    lines.append("## Growth Estimation\n\n")
    slope_rows = growth[growth.k == -1].dropna(subset=["slope"])
    if len(slope_rows):
        lines.append("| nu | method | design | slope | 95% CI |\n")
        lines.append("|---|---|---|---|---|\n")
        for _, row in slope_rows.iterrows():
            lines.append(f"| {row.nu} | {row.method} | {int(row.design_seed)} "
                         f"| {row.slope:.3f} | [{row.slope_lo:.3f}, {row.slope_hi:.3f}] |\n")
        lines.append("\n")

    m_hat_rows = growth[(growth.k > 0) & growth.m_hat.notna()]
    if len(m_hat_rows):
        lines.append("### m_hat per k (smallest m with >= 95% passes)\n\n")
        lines.append("| nu | method | design | k | m_hat | m_hat/(k*m1) | censored |\n")
        lines.append("|---|---|---|---|---|---|---|\n")
        for _, row in m_hat_rows.iterrows():
            ratio = f"{row.m_hat_over_k_m1:.3f}" if np.isfinite(row.m_hat_over_k_m1) else "N/A"
            lines.append(f"| {row.nu} | {row.method} | {int(row.design_seed)} "
                         f"| {int(row.k)} | {int(row.m_hat)} | {ratio} "
                         f"| {row.censored} |\n")
        lines.append("\n")

    # Audit check highlights.
    lines.append("## Audit Check\n\n")
    if len(audit):
        confirmed = audit.prediction_confirmed.sum()
        total = audit.prediction_confirmed.notna().sum()
        lines.append(f"Predictions confirmed: {int(confirmed)}/{int(total)}\n\n")

    (root / "ANALYSIS.md").write_text("".join(lines), encoding="utf-8")
    print(f"\nAnalysis written to {root / 'ANALYSIS.md'}")


if __name__ == "__main__":
    main()
