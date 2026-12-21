"""Follow-ups to Bristol job 20965661. Submit with run_followups.sh.

H confirms the exact half-budget screen points with independent maps.
I completes ordinary comparisons, J tests locked grids on new designs.
K validates larger direct budgets and L times paired draws in isolation.
M rechecks the one flagged ordinary SE integral by direct quadrature.
The driver does not require the old results directory.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import platform
import sys
import time
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy
from scipy.stats import beta

from sweeps import run_manuscript as base

SE = math.inf
KERNELS, SMALL, EPS = base.KERNELS, base.SIZES, base.EPS
PILOT, ORIGINAL = base.PILOT, base.TEST
NEW = tuple(range(3101, 3165))
PAIRED = NEW[:3]
LARGE = (512, 1024, 2048, 4096, 8192)
REPS = {512: 300, 1024: 300, 2048: 300, 4096: 60}
MAX_M = 2**24  # Allows 8*n*r0/0.1**2 for ordinary Matern 3/2 at n=512.
DIRECT_C = 2**-2.5
POWERS = {1.5: (1, 2, 3), SE: (3, 4, 5, 6)}
PREFIX = "followups-20965661-v1"
KEY = ["n", "nu", "design_seed"]
save = base.save

# Frozen inputs from B_calibration/frozen_budgets.csv and E_fourier_grid/all_grids.csv.
# (nu, n) -> pilot r0, grid half-width at 0.10, width at 0.20.
# Mesh 0.5. Smallest tested width passing all eight original designs.
FROZEN = {
    (1.5, 64): (18.843195624289088, 64, 64),
    (1.5, 128): (24.488519085973955, 64, 64),
    (1.5, 256): (31.126322168488905, 128, 128),
    (1.5, 512): (37.01564378663393, 128, 128),
    (2.5, 64): (12.73519410202875, 32, 32),
    (2.5, 128): (15.823707860866207, 32, 32),
    (2.5, 256): (18.948346794774857, 64, 32),
    (2.5, 512): (21.268800155339328, 64, 64),
    (SE, 64): (7.289852508691967, 16, 8),
    (SE, 128): (8.597569911206609, 16, 16),
    (SE, 256): (9.465544882981941, 16, 16),
    (SE, 512): (10.648737993354684, 16, 16),
}


def pilot_r(n, nu):
    if n <= 512:
        return FROZEN[nu, n][0]
    growth = math.log(n)/math.log(512) if nu == SE else (n/512)**(1/(2*nu+1))
    return FROZEN[nu, 512][0] * growth


def width(n, nu, eps):
    j = 1 if eps == .1 else 2
    if n <= 512:
        return FROZEN[nu, n][j]
    # Appendix G growth anchored to the original grid, with no new tuning.
    growth = math.log(n)/math.log(512)
    if nu != SE:
        growth *= (n/512)**(1/(2*nu))
    return math.ceil(FROZEN[nu, 512][j] * growth)


def count(n, nu, method, eps, c, fraction=1.):
    # Match the original floating-point operation order, rounding only once.
    scale = base.scale(n, nu, method, pilot_r(n, nu))
    return math.ceil((4 if eps == .1 else 1)*fraction*(c*scale/.2**2))


def tv_job(tag, n, nu, ds, method, m, reps, z, calibrated=True):
    return (PREFIX+"-"+tag, n, 1, nu, 1., ds, method, m, reps, pilot_r(n, nu), z, calibrated)


def direct_jobs(half):
    jobs = []
    sizes, seeds, levels = (SMALL, ORIGINAL, EPS) if half else (tuple(REPS), PAIRED, (.1,))
    for n, nu, ds, eps in product(sizes, KERNELS, seeds, levels):
        method = base.methods(nu)[1]
        m = count(n, nu, method, eps, DIRECT_C, .5 if half else 1.)
        # z indexes the two tolerances within this schedule. H already halves m.
        jobs.append(tv_job("H" if half else "K", n, nu, ds, method, m,
                           300 if half else REPS[n], 4 if eps == .1 else 1))
    return jobs


def pilot_jobs():
    jobs = []
    for nu, js in POWERS.items():
        # Reuse the same realised map for both thresholds when counts coincide.
        for n, ds, j in product(SMALL[:3], PILOT, sorted(set(js) | {p+2 for p in js})):
            m = count(n, nu, "ordinary", .2, 2.**j)
            jobs.append(tv_job("I-pilot", n, nu, ds, "ordinary", m, 20, j, False))
    return jobs


def ordinary_jobs(choices):
    jobs = []
    for n, nu, ds, eps in product(SMALL, KERNELS, ORIGINAL, EPS):
        # Only this Matern 5/2 cell was missing in D. The other 56 passed.
        if nu == 2.5 and (n != 512 or eps != .1):
            continue
        c, ok = choices[nu]
        m = count(n, nu, "ordinary", eps, c)
        jobs.append(tv_job("I-confirm", n, nu, ds, "ordinary", m, 300,
                           4 if eps == .1 else 1, ok))
    return jobs


def run_maps(path, tag, jobs, workers):
    if any(job[7] > MAX_M for job in jobs):
        raise ValueError("Schedule exceeds the follow-up memory cap")
    schedule = pd.DataFrame(jobs, columns=["stream","n","d","nu","ell","design_seed",
                            "method","m","maps","r0","z","calibrated"])
    save(path/(tag+"_schedule.csv"), schedule)
    raw = base.run_cases(path/(tag+"_maps.csv"), base.tv_case, jobs, workers=workers)
    if (len(raw) != schedule.maps.sum() or raw.capped.any() or raw.setup_seed.isna().any()
            or not raw.setup_seed.is_unique):
        raise RuntimeError(f"Unexpected count or repeated setup in {tag}")
    screen = tag == "pilot"
    table = base.tv_summary(raw, primary=not screen)
    if not screen:
        table = table[table.primary].copy()
        if len(table) != len(jobs):
            raise RuntimeError(f"Incomplete primary results for {tag}")
        table["m_eps2_r0sq"] = table.m*table.eps**2/table.r0**2
        table["nominal_fraction"] = .5 if tag == "half" else 1.
    save(path/(tag+"_results.csv"), table)
    return table


def complete_ordinary(path, workers):
    block = run_maps(path, "pilot", pilot_jobs(), workers)
    block["power"] = block.z-2*(block.eps == .1).astype(int)
    choices = {2.5: (math.sqrt(2.), True)}
    scores = []
    for nu, powers in POWERS.items():
        good = set()
        for j in powers:
            group = block[(block.nu == nu) & (block.power == j)]
            if len(group) != 12 or not (group.R == 20).all():
                raise RuntimeError("Incomplete pilot grid")
            worst = int(group.pass_count.min())
            scores.append(dict(nu=nu, c=2.**j, worst_of_20=worst))
            if worst >= 19:
                good.add(j)
        pairs = [j for j in powers if j in good and j+1 in good]
        choices[nu] = (2.**(pairs[0]+.5) if pairs else 2.**max(powers), bool(pairs))
    save(path/"pilot_scores.csv", scores)
    save(path/"frozen_choices.csv", [dict(nu=k, c=c, calibrated=ok,
         origin="20965661" if k == 2.5 else "new pilot") for k, (c, ok) in choices.items()])
    # A missing pair produces descriptive results only, even with 300 fresh maps.
    return run_maps(path, "ordinary", ordinary_jobs(choices), workers)


def grid_jobs():
    small = list(product(SMALL, KERNELS, NEW))
    return small + list(product((1024, 2048, 4096), KERNELS, PAIRED))


def grid_case(job):
    """One fixed mesh per size/kernel/tolerance, no held-out search or retries on M."""
    n, nu, ds = job
    x = np.random.default_rng(ds).standard_normal((n, 1))
    A = base.target_1d(x, nu)
    rows, previous = [], {}
    for eps in EPS if n <= 512 else (.1,):
        M = width(n, nu, eps)
        if M not in previous:
            start = time.perf_counter()
            const, omega, amp = base.grid_setup(n, nu, M, .5)
            phase = x @ omega.T
            cos, sin = np.cos(phase)*amp, np.sin(phase)*amp
            Ah = const**2 + cos @ cos.T + sin @ sin.T
            Ah.flat[::n+1] += .01
            result = base.evaluate_tv(A, Ah)
            if not np.isfinite(result["tv"]) or any(
                    abs(result["tv"]-e) <= result["tv_err"] for e in EPS):
                result = base.evaluate_tv(A, Ah, 1e-10)
            previous[M] = dict(result, validation_s=time.perf_counter()-start)
        result = previous[M]
        tv, err = result["tv"], result["tv_err"]
        status = "passed" if tv+err <= eps else "failed" if tv-err > eps else "unresolved"
        rows.append(dict(n=n, nu=nu, design_seed=ds, eps=eps, ag=.5, M=M,
                         real_features=2*M+1, status=status,
                         rule="frozen" if n <= 512 else "extrapolated", **result))
    return rows


def grid_holdout(path, workers):
    jobs = grid_jobs()
    rules = {(n, nu, eps): width(n, nu, eps) for n, nu, _ in jobs
             for eps in (EPS if n <= 512 else (.1,))}
    save(path/"rules.csv", [dict(n=n, nu=nu, eps=eps, M=M, ag=.5)
                             for (n, nu, eps), M in rules.items()])
    data = base.run_cases(path/"evaluations.csv", grid_case, jobs, workers=min(4, workers))
    if len(data) != 1563 or data.duplicated(KEY+["eps"]).any():
        raise RuntimeError("Incomplete grid validation")
    data["passed"] = data.status == "passed"
    stats = data.groupby(["rule","n","nu","eps","M","real_features"]).agg(
        designs=("status","size"), passed=("passed","sum"), worst_tv=("tv","max"),
        unresolved=("status",lambda s: (s=="unresolved").sum())).reset_index()
    save(path/"by_rule.csv", stats)
    # A single Bernoulli observation per new design sequence, across all 24 frozen rules.
    design = data[data.rule == "frozen"].groupby("design_seed").agg(
        passed_all=("passed","all"), rules=("status","size")).reset_index()
    if len(design) != 64 or not (design.rules == 24).all():
        raise RuntimeError("Missing design or locked grid")
    save(path/"by_design.csv", design)
    k = int(design.passed_all.sum())
    lower = beta.ppf(.05,k,65-k) if k else 0.
    return data, f"{k}/64 new sequences passed all 24 fixed rules. One-sided design lower bound {lower:.4f}."


def large_validation(path, workers):
    jobs = direct_jobs(False)
    parts = []
    for n in REPS:
        subset = [j for j in jobs if j[1] == n]
        # Keep the dense eigensystems within the single node allocation.
        limit = 4 if n == 4096 else 8
        parts.append(run_maps(path, f"n{n}", subset, min(workers,limit)))
    return save(path/"combined.csv",pd.concat(parts,ignore_index=True))


def benchmark(job):
    """One timed case in an isolated process. Never construct dense K for a feature draw."""
    import resource
    n, nu, ds, label, method, m, status = job
    x = np.random.default_rng(ds).standard_normal((n,1))
    sid = base.seed(PREFIX, "timing", *job)
    rng = np.random.default_rng(sid)
    config = SimpleNamespace(n=n,nu=nu,ell=1.,noise_var=.01,m=m,method=method)

    def prepare():
        if method == "grid":
            return base.grid_setup(n,nu,m,.5)
        if method == "cholesky":
            return (np.linalg.cholesky(base.target_1d(x, nu)),)
        return base._prepare(x, config, rng)

    def draw(cache=None):
        if cache is None and method in ("cholesky","grid"):
            cache = prepare()
        if method == "grid":
            a0, w, amp = cache
            return base._draw(x, config, rng, 256, (w,amp)) + a0*rng.standard_normal()
        return base._draw(x, config, rng, 256, cache)

    def timed(fn):
        start = time.perf_counter()
        value = fn()
        dt = time.perf_counter()-start
        if isinstance(value,np.ndarray) and not np.isfinite(value).all():
            raise FloatingPointError(f"Invalid draw for {job}")
        return dt

    # Time generating the covariance and factoring it as part of a fresh Cholesky draw.
    # The separate setup measurements describe preparation for cached draws.
    timed(draw)
    timed(lambda: draw(prepare()))
    rows = []
    for rep in range(5):
        setup, fresh = timed(prepare), timed(draw)
        rows.append(dict(n=n,nu=nu,design_seed=ds,label=label,method=method,
                         m=m,accuracy=status,timing_seed=sid,rep=rep,setup_s=setup,first_s=fresh))
    fixed = prepare()
    for row in rows:
        row["repeat_s"] = timed(lambda: draw(fixed))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.
    for row in rows:
        row["peak_rss_mib"] = peak
    return rows


def check_se(path):
    """Recheck the one imprecise ordinary-SE integral from the original C table."""
    n, ds = 2048, 2107
    x = np.random.default_rng(ds).standard_normal((n,1))
    diag = base.VarianceDiagnostic(x,1.,.01,SE)
    nodes, weights = np.polynomial.legendre.leggauss(12)
    rows = []
    for panels in (32,64,128):
        # Integrate p(w) over positive angular frequencies and double by symmetry.
        step = 12./panels
        w = (np.arange(panels)[:,None]+.5+.5*nodes).ravel()*step
        dw = np.tile(weights,panels)*step
        measure = dw*np.exp(-.5*w*w)/math.sqrt(2*math.pi)
        alpha,gamma2 = base.forms(diag,w[:,None])
        raw = .5*(measure @ (alpha**2+gamma2))-diag.h
        v = raw/diag.r**2
        rows.append(dict(n=n,nu=SE,design_seed=ds,panels=panels,r=diag.r,
                         v_over_r2=v,trace_ratio=measure@alpha/diag.r,
                         tail_bound=(n/.01/diag.r)**2*math.erfc(12/math.sqrt(2)),
                         prior_rounded=117.46,prior_mc_se_rounded=2.37))
    result = save(path/"refinement.csv",rows)
    final, previous = rows[-1],rows[-2]
    stable = (abs(final["v_over_r2"]-previous["v_over_r2"]) < 1.e-5
              and abs(final["trace_ratio"]-1.) < 1.e-6)
    return result, (f"Ordinary SE, seed 2107. Refinement and trace checks "
                    f"{'passed' if stable else 'need inspection'}. Prior values are rounded.")


def lookup(frame):
    return {(r.n,r.nu,r.design_seed): r for r in frame[frame.eps==.1].itertuples()}


def timing_jobs(half, ordinary, grid, large):
    jobs = []
    halves, regular, grids, validated = map(lookup, (half,ordinary,grid,large))
    for n, nu, ds in product(SMALL[1:], KERNELS, ORIGINAL):
        key = (n,nu,ds)
        method = base.methods(nu)[1]
        # Full direct and the earlier Matern 5/2 cells passed the source job.
        jobs.append((*key,"full",method,count(n,nu,method,.1,DIRECT_C),"prior_confirmed"))
        jobs.append((*key,"cholesky","cholesky",0,"exact"))
        h = halves[key]
        if h.status=="confirmed":
            jobs.append((*key,"half",method,int(h.m),h.status))
        if nu==2.5 and n<=256:
            jobs.append((*key,"ordinary","ordinary",
                         count(n,nu,"ordinary",.1,math.sqrt(2.)),"prior_confirmed"))
        elif regular[key].status=="confirmed":
            jobs.append((*key,"ordinary","ordinary",int(regular[key].m),"confirmed"))
    # Evaluate every large budget, retaining the accuracy label even when not confirmed.
    for n, nu, ds in product(LARGE, KERNELS, PAIRED):
        key = (n,nu,ds)
        jobs.append((*key,"cholesky","cholesky",0,"exact"))
        if nu==1.5:
            jobs.append((*key,"markov","markov",0,"exact"))
        method = base.methods(nu)[1]
        m = count(n,nu,method,.1,DIRECT_C)
        M = width(n,nu,.1)
        direct_status = grid_status = "timing_only"
        if n in REPS:
            if m != validated[key].m or M != grids[key].M:
                raise RuntimeError("Validation and timing budgets differ")
            direct_status, grid_status = validated[key].status, grids[key].status
        jobs.append((*key,"direct",method,m,direct_status))
        jobs.append((*key,"grid","grid",M,grid_status))
    np.random.default_rng(base.seed(PREFIX,"order")).shuffle(jobs)
    return jobs


def timings(path, jobs):
    save(path/"schedule.csv",pd.DataFrame(jobs,columns=KEY+["label","method","m","accuracy"]))
    # Never overlap timing with pooled validation. One fresh process per case.
    with base.CTX.Pool(1, maxtasksperchild=1) as pool, (path/"trials.csv").open("w",newline="") as out:
        for i,rows in enumerate(pool.imap(benchmark,jobs,chunksize=1),1):
            pd.DataFrame(rows).to_csv(out,index=False,header=i==1)
            out.flush()
            if i%10==0 or i==len(jobs):
                print(f"  timing {i}/{len(jobs)}")
    raw = pd.read_csv(path/"trials.csv")
    group = raw.groupby(KEY+["label","method","m","accuracy"])
    summary = group[["setup_s","first_s","repeat_s","peak_rss_mib"]].median()
    for q in (.25,.75):
        summary[f"first_q{int(q*100)}_s"] = group.first_s.quantile(q)
    table = summary.reset_index()
    for name in ("cholesky","ordinary","markov"):
        baseline = table[table.label==name][KEY+["first_s","repeat_s"]]
        table = table.merge(baseline,on=KEY,how="left",suffixes=("","_base"),validate="many_to_one")
        for col in ("first","repeat"):
            table[f"{col}_over_{name}"] = table[col+"_s"]/table.pop(col+"_s_base")
    table["matched"] = table.accuracy.isin(["confirmed","prior_confirmed","passed","exact"])
    save(path/"paired.csv",table)
    small = table[table.design_seed.isin(ORIGINAL)&table.label.isin(["full","half"])].copy()
    small["ordinary_speedup"] = 1/small.first_over_ordinary
    save(path/"iid_comparisons.csv",small.groupby(["nu","n","label"]).agg(
        timed=("m","size"),matched_pairs=("ordinary_speedup","count"),
        median_speedup=("ordinary_speedup","median")).reset_index())
    big = table[table.design_seed.isin(PAIRED)].copy()
    big["matched_first_ratio"] = big.first_over_cholesky.where(big.matched)
    big["matched_win"] = big.matched & (big.first_over_cholesky<1.)
    comparison = big.groupby(["nu","n","label"]).agg(
        m=("m","first"),designs=("m","size"),matched=("matched","sum"),
        wins=("matched_win","sum"),first_ms=("first_s",lambda s:1000*s.median()),
        all_ratio=("first_over_cholesky","median"),
        matched_ratio=("matched_first_ratio","median"),
        repeat_ratio=("repeat_over_cholesky","median"),
        peak_mib=("peak_rss_mib","max")).reset_index()
    save(path/"crossover.csv",comparison)
    return comparison[comparison.label=="direct"]


def by_status(df):
    return df.groupby(["nu","n","eps","status"]).size().unstack(fill_value=0).reset_index()


def report(root, directory, summary, message, seconds):
    summary = save(directory/"summary.csv",summary)
    lines = summary.to_string(index=False,float_format=lambda x:f"{x:.4g}")
    files = " · ".join(f"[{p.name}]({directory.name}/{p.name})"
                       for p in sorted(directory.glob("*.csv")))
    with (root/"REPORT.md").open("a",encoding="utf-8") as out:
        out.write(f"\n## {directory.name}\n\n{message}\n\n")
        out.write(f"Elapsed {seconds/60:.2f} minutes.\n\n```\n{lines}\n```\n\n{files}\n")
    (directory/"DONE").write_text(message,encoding="utf-8")
    print(f"  {message}\n  {seconds/60:.2f} minutes")


def manifest():
    rules = []
    for n, nu in product(SMALL+LARGE[1:],KERNELS):
        method = base.methods(nu)[1]
        for eps in EPS if n<=512 else (.1,):
            rules.append(dict(n=n,nu=nu,eps=eps,r0=pilot_r(n,nu),method=method,
                full_m=count(n,nu,method,eps,DIRECT_C),
                half_m=count(n,nu,method,eps,DIRECT_C,.5) if n<=512 else None,
                ag=.5,M=width(n,nu,eps)))
    return pd.DataFrame(rules)


def main(root):
    workers = base.CPUS
    # run_manuscript sets its context only when executed as a script.
    # Use the same Linux context and apply this job's higher cap to forked workers.
    base.CTX = mp.get_context("fork")
    base.CAP = MAX_M
    meta = dict(job=os.environ["SLURM_JOB_ID"],source_job="20965661",host=platform.node(),
                python=sys.version,numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,
                cpus=workers,max_frequencies=MAX_M,master=base.MASTER,stream=PREFIX,
                original=ORIGINAL,pilot=PILOT,new_designs=NEW,timing_designs=PAIRED,
                validation_maps=REPS,timing_repeats=5,noise_variance=.01,ell=1.)
    (root/"manifest.json").write_text(json.dumps(meta,indent=2))
    save(root/"fixed_rules.csv",manifest())
    (root/"REPORT.md").write_text(
        "# GP sampling follow-ups\n\n"
        "Source job 20965661. All designs are one-dimensional with unit lengthscale and "
        "noise variance 0.01. H and I reuse designs with fresh feature maps. "
        "J and K use new designs. Setup confidence limits are pointwise and assume "
        "correct numerical classification. Grid holdout counts measure variation across designs.\n")
    stages = []
    for name in ("H_half","I_ordinary","J_grid","K_large_tv","L_cost","M_quadrature"):
        path = root/name
        path.mkdir()
        (root/"STATUS").write_text(f"RUNNING {name}\n")
        print(f"\n========== {name} ==========")
        start = time.perf_counter()
        if name=="H_half":
            half = run_maps(path,"half",direct_jobs(True),workers)
            summary = by_status(half)
            message = "Half budgets use 300 new maps on each of 192 fixed designs and tolerances."
        elif name=="I_ordinary":
            ordinary = complete_ordinary(path,workers)
            summary = by_status(ordinary)
            message = ("Fresh ordinary pilots and confirmation. Includes the eight capped Matérn 5/2 "
                       "cases. The other 56 Matérn 5/2 confirmations remain in job 20965661.")
        elif name=="J_grid":
            grid,message = grid_holdout(path,workers)
            summary = pd.read_csv(path/"by_rule.csv")
        elif name=="K_large_tv":
            large = large_validation(path,workers)
            summary = by_status(large)
            message = ("Frozen full counts, tolerance 0.10. Sizes through 2048 use 300 maps per case. "
                       "At 4096 all 60 maps must pass to confirm. Size 8192 is timing only.")
        elif name=="M_quadrature":
            summary,message = check_se(path)
        else:
            summary = timings(path,timing_jobs(half,ordinary,grid,large))
            message = ("Fresh draw ratios below 1 favour the direct law over Cholesky. "
                       "Use matched_ratio for comparisons at validated accuracy. Check matched out of "
                       "three designs before interpreting a crossover. all_ratio and repeat_ratio include "
                       "unverified timings. Peak RSS includes imports and warm-ups. See crossover.csv for "
                       "grids and exact baselines, iid_comparisons.csv for ordinary comparisons.")
        dt = time.perf_counter()-start
        stages.append(dict(stage=name,seconds=dt))
        save(root/"stage_times.csv",stages)
        report(root,path,summary,message,dt)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir",type=Path,nargs="?")
    parser.add_argument("--plan",action="store_true",help="Print the fixed rules without running experiments.")
    args = parser.parse_args()
    if args.plan:
        print(manifest().to_string(index=False))
    elif not args.output_dir or "SLURM_JOB_ID" not in os.environ:
        parser.error("Submit run_followups.sh with sbatch, or use --plan.")
    else:
        main(args.output_dir)
