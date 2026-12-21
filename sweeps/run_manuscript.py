"""Run manuscript stages A-G via run_manuscript.sh on a Slurm compute node."""

import argparse
import json, math, multiprocessing as mp, os, platform, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy
from scipy.stats import chi2
from gpsampler import (DirectProposal, gaussian_bayes_error, conditional_tv_paired,
                       TVIntegrationError, summarise_tv, matern_bound, se_bound, sufficient_count)
from sweeps.variance import VarianceDiagnostic, _forms
from sweeps.fourier import _seed, realised_covariance
from sweeps.fast_cov import CosineGrid
from sweeps.draw_cost import _prepare, _draw

CPUS = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
PILOT, TEST = (1101, 1102), tuple(range(2101, 2109))
KERNELS, SIZES = (1.5, 2.5, math.inf), (64, 128, 256, 512)
EPS, CAP, MASTER = (0.1, 0.2), 2**20, 73021
KEY = ["n", "d", "nu", "ell", "noise_var", "design_seed", "method"]
FIXED = ["n", "nu", "design_seed"]


def seed(*args):
    return _seed(MASTER, *(a.item() if isinstance(a,np.generic) else a for a in args))


def methods(nu):
    return ("ordinary", "inflated" if math.isinf(nu) else "radial")


def save(path, data):
    df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    df.to_csv(path, index=False)
    return df


def run_cases(path, fn, jobs, workers=CPUS):
    """Record completed work in a partial CSV even if a later worker fails."""
    jobs = list(jobs)
    print(f"  {path.name}  {len(jobs)} cases")
    partial = path.with_suffix(".partial.csv")
    with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=CTX) as pool:
        futures = {pool.submit(fn, job): job for job in jobs}
        with partial.open("w", newline="") as out:
            for i, future in enumerate(as_completed(futures), 1):
                try:
                    rows = future.result()
                except Exception:
                    print("Failed case", futures[future])
                    raise
                # Every case in the same table returns a fixed set of columns.
                df = pd.DataFrame(rows)
                if i == 1:
                    columns = list(df)
                if set(df) != set(columns):
                    raise ValueError(f"Unexpected columns for {futures[future]}")
                df.to_csv(out, columns=columns, header=i == 1, index=False)
                if i % 25 == 0 or i == len(jobs):
                    out.flush()
                    print(f"  {i}/{len(jobs)} completed")
    partial.replace(path)
    return pd.read_csv(path, float_precision="round_trip")


def evaluate_tv(A, Ah, tol=1e-9):
    try:
        result = gaussian_bayes_error(A, Ah, tol=tol)
        return dict(tv=result["tv"], tv_err=result["tv_err"],
                    frob2=np.sum((result["lambdas"]-1)**2), error="")
    except (TVIntegrationError, np.linalg.LinAlgError) as exc:
        return dict(tv=np.nan, tv_err=np.nan, frob2=np.nan, error=str(exc))


# A. Independent quadrature targets from the revised manuscript, including CDF at t=0.25.
# Columns: seed, nu, r, h, angular scale, ordinary/direct/oracle v/r^2, three CDFs, B.
TARGETS = [
    (2, 1.5, 224.58146034829952, 176.8039422227272, 135.66427255046403,
     36.55862954467596, 0.5843772385322443, 0.49783588273664287,
     0.9572757099875657, 0.42857142857142866, 0.28116511429488705, 3684.2645883302025),
    (2, 2.5, 146.49293610023187, 123.26602020407472, 88.66603837872236,
     41.33718379964073, 0.5899951535007434, 0.4961627492249649,
     0.9225462625856266, 0.45454545454545453, 0.2912536641597381, 12465.130182292394),
    (2, math.inf, 73.85169375109353, 68.98525379997159, 33.965632618262156,
     28.87535962207561, 0.610433213107263, 0.4908462789884406,
     0.6041970587092748, 0.1974126513658474, 0.22868609814855037, 1588.3985181878504),
    (42, 1.5, 220.40108561844306, 173.3020920044446, 135.66427255046403,
     38.11121903963272, 0.5850805249199242, 0.49780041198311836,
     0.9572757099875653, 0.4285714285714283, 0.2794981031929124, 3665.8136874972574),
    (42, 2.5, 143.11339926872222, 120.48931929693981, 88.66603837872236,
     43.160938224512954, 0.5850110159623074, 0.49608251101781653,
     0.9225462625856266, 0.45454545454545453, 0.29687756729113723, 12774.506830208815),
    (42, math.inf, 72.40312999905211, 67.81188926275536, 33.965632618262156,
     28.46842532283262, 0.6080191741224027, 0.4907425028163128,
     0.6041970587092748, 0.19741265136584732, 0.2399650472495892, 1830.7211656587556),
]


def reference():
    rule, weights = np.polynomial.legendre.leggauss(12)
    t = np.unique(np.r_[np.arange(51)/20, .01, .02, .03, .04, .075])
    rows, curves = [], []
    for ds, nu, r, h, scale, *target in TARGETS:
        x = np.random.default_rng(ds).standard_normal((1024, 1))
        diag = VarianceDiagnostic(x, .1, .01, nu)
        q = DirectProposal(x, .1, .01, nu, methods(nu)[1])
        se = math.isinf(nu)
        bound = se_bound(x, .1, .01) if se else matern_bound(x, .1, .01, nu)
        radius = math.sqrt(q.V)/.1 if se else q.rho
        T = 10*radius if se else (8192 if nu == 1.5 else 2048)
        edges = np.r_[t*radius, T]
        estimates = []
        for factor in (1.8, 1.0):
            nodes, coeff, ends = [], [], [0]
            for lo, hi in zip(edges, edges[1:]):
                panels = math.ceil((hi-lo)*max(1, np.ptp(x))/(factor*12*.88))
                root = lo == 0 and not se
                if root:
                    hi, panels = math.sqrt(hi), 2*panels
                knots, step = np.linspace(lo, hi, panels+1, retstep=True)
                u = (knots[:-1, None]+.5*step*(1+rule)).ravel()
                nodes.append(u*u if root else u)
                coeff.append(np.tile(step*weights, panels)*(2*u if root else 1))
                ends.append(ends[-1]+len(u))
            w, dw = np.concatenate(nodes), np.concatenate(coeff)
            if se:
                p = .1/np.sqrt(2*np.pi)*np.exp(-.5*(.1*w)**2)
            else:
                p = bound["cp"]*(2*nu/.1**2+w*w)**(-nu-.5)
            alpha, gamma2 = forms(diag, w[:, None])
            ratios = np.vstack([np.ones_like(w), np.exp(q.log_ratio(w[:, None])), diag.r/alpha])
            densities = p/ratios
            raw = ratios @ (.5*dw*p*(alpha**2+gamma2))/diag.r**2-diag.h/diag.r**2
            centred = .5-diag.h/diag.r**2 + .5*(densities*(
                (ratios*alpha/diag.r-1)**2+gamma2*(ratios/diag.r)**2)) @ dw
            estimates.append(raw)
        cdf = np.c_[np.zeros(3), np.cumsum(densities*dw, axis=1)][:, ends[:-1]]
        for u, vals in zip(t, cdf.T):
            curves.append(dict(design_seed=ds, nu=nu, t=u,
                               ordinary=vals[0], direct=vals[1], oracle=vals[2]))
        delta = np.max(np.abs(estimates[1]-estimates[0]))
        cdf_err = np.max(abs(cdf[:, t == .25].ravel()-target[3:6]))
        ok = (np.allclose([diag.r, diag.h, radius, bound["B"]], [r,h,scale,target[-1]], rtol=1e-7)
              and np.max(abs(raw-target[:3])) < 5e-5 and cdf_err < 5e-5 and delta < 5e-4
              and np.max(abs(raw-centred)) < 5e-5 and np.max(abs(densities@dw-1)) < 5e-5
              and raw.min() >= .5-diag.h/diag.r**2-.001)
        rows.append(dict(design_seed=ds,nu=nu,r=diag.r,h=diag.h,scale=radius,
                         ordinary=raw[0],direct=raw[1],oracle=raw[2],max_cdf_error=cdf_err,
                         refinement=delta,B=bound["B"],U=bound.get("U"),V=q.V,
                         u_opt=bound.get("u_opt"),B_at_u1=bound.get("B_at_u1"),passed=ok))
    save(A/"cdf.csv", curves)
    checks = save(A/"reference.csv", rows)
    tv = []
    for ds, diag in enumerate(([1.]*8, [1.5]*8, [.5, 1., 1.5, 2.])):
        a = gaussian_bayes_error(np.eye(len(diag)), np.diag(diag))
        sim = conditional_tv_paired(a["lambdas"], 50000, np.random.default_rng(seed("A", ds)))
        expected = [0., chi2.cdf(24*math.log(1.5),8)-chi2.cdf(16*math.log(1.5),8), sim["tv"]][ds]
        tv.append(dict(case=ds,tv=a["tv"],expected=expected,paired=sim["tv"],
                       passed=abs(a["tv"]-expected) < (1e-6 if ds<2 else .015)))
    tvchecks = save(A/"tv_checks.csv", tv)
    if not checks.passed.all() or not tvchecks.passed.all():
        raise ArithmeticError("Reference checks failed. Review stage A before proceeding.")
    return "Six reference cases and three TV checks passed."


def forms(diag, omega):
    alpha, gamma2 = np.empty((2,len(omega)))
    for i in range(0,len(omega),256):
        sl = slice(i, i+256)
        phase = diag.x @ omega[sl].T
        alpha[sl], gamma2[sl] = _forms(diag.chol, np.cos(phase), np.sin(phase))
    return alpha, gamma2


# B0, C and G share the same integration and shell diagnostics.
def variance_case(job):
    from sweeps.mechanism import _stratified, _strata_se, _shell
    n,d,nu,ell,noise,ds,legacy = job
    x = np.random.default_rng(ds).standard_normal((n,d))
    diag = VarianceDiagnostic(x, ell, noise, nu)
    r,h = diag.r, diag.h
    se = math.isinf(nu)
    direct, old = methods(nu)[1], ("inflated_old" if se else "radial_unscaled")
    bound = se_bound(x,ell,noise) if se else matern_bound(x,ell,noise,nu)
    # The old SE law needs a broad integration stratum. The auxiliary radial
    # stratum only improves integration coverage and is not a tested method.
    names = list(methods(nu))
    if not se:
        names.append("radial_scaled")
    elif legacy:
        names.append(old)
    laws = {m: DirectProposal(x,ell,noise,nu,m) for m in names}
    base = dict(n=n,d=d,nu=nu,ell=ell,noise_var=noise,design_seed=ds,r=r,h=h,
                h_over_r=h/r,r_over_n=r/n,floor=.5-h/r**2,
                r_scaled=r/(math.log(n)**d if se else n**(d/(2*nu+d))))
    for count in (4096,16384):
        rows = []
        for rep in range(2):
            key = (n,d,nu,ell,noise,ds,rep,count)
            sid = seed("integration", *key)
            omega, qp, tp = _stratified(diag,laws,count,np.random.default_rng(sid))
            info = dict(base,replicate=rep,integration_seed=sid,n_freq=count)
            if not se:
                qp.pop("radial_scaled")
                sh = seed("shell", *key)
                info.update(shell_seed=sh,shell_freq=count//8,
                            **_shell(diag,laws,count//8,np.random.default_rng(sh),256))
                if legacy:
                    qp[old] = -DirectProposal(x,ell,noise,nu,old).log_ratio(omega)
            alpha,gamma2 = forms(diag,omega)
            qp["oracle"] = np.log(alpha/r)
            trace = np.exp(-tp)*(alpha/r)
            for method,log_qp in qp.items():
                law = None if method=="oracle" else DirectProposal(x,ell,noise,nu,method)
                qt = np.exp(.5*(log_qp-tp))
                wt = np.exp(-.5*(log_qp+tp))/r
                a,g = alpha*wt,gamma2*wt**2
                v = .5-h/r**2 + .5*((a-qt)**2+g)
                raw = .5*(a**2+g)-h/r**2
                if not np.isfinite([v,raw,trace,qt]).all():
                    raise ArithmeticError(f"Nonfinite variance for {job} {method}")
                err = _strata_se(v)
                flag = (err>.05*abs(v.mean()) or abs(trace.mean()-1)>3*_strata_se(trace)+1e-10
                        or abs((v-raw).mean())>3*_strata_se(v-raw)+1e-10)
                row = dict(info,method=method,v_over_r2=v.mean(),v=v.mean()*r*r,
                           v_over_nr=v.mean()*r/n,mc_se=err,imprecise=flag,
                           raw_v_over_r2=raw.mean(),raw_mc_se=_strata_se(raw),
                           trace_ratio=trace.mean(),trace_se=_strata_se(trace),
                           rho=getattr(law,"rho",None),V=getattr(law,"V",None))
                if method == direct:
                    row.update({k: bound[k] for k in ("L","U","u_opt","B_at_u1","W") if k in bound})
                Bq = {"ordinary": n/noise, direct: bound["B"], "oracle": r}.get(method)
                if Bq is not None:
                    row.update(B=Bq,B_over_r=Bq/r)
                    for eps in EPS:
                        for label,b in (("B",Bq),("u1",row.get("B_at_u1"))):
                            if b is not None:
                                m = sufficient_count(b,eps,.05)["m_mcdiarmid"]
                                row[f"log10_m_{label}_{eps}"] = math.log10(m)
                rows.append(row)
        if not any(row["imprecise"] for row in rows):
            break
    return rows


def integrate(path, jobs):
    # Use two workers for dense reference calculations, independent of TV parallelism.
    with ProcessPoolExecutor(min(2,CPUS), mp_context=CTX) as pool:
        data = []
        for i, rows in enumerate(pool.map(variance_case,jobs),1):
            data.extend(rows)
            if i%50 == 0:
                print(f"  {i}/{len(jobs)} designs integrated")
    df = save(path/"integrations.csv",data)
    by_x = df.groupby(KEY,as_index=False).agg(
        r=("r","first"),h=("h","first"),h_over_r=("h_over_r","first"),
        r_scaled=("r_scaled","first"),v=("v","mean"),v_over_r2=("v_over_r2","mean"),
        v_over_nr=("v_over_nr","mean"),imprecise=("imprecise","max"),
        mc_se=("mc_se",lambda s: np.linalg.norm(s)/len(s)))
    save(path/"by_design.csv",by_x)
    totals = by_x.groupby([k for k in KEY if k!="design_seed"]).agg(
        designs=("r","size"),median_r=("r","median"),median_h_over_r=("h_over_r","median"),
        median_scaled_r=("r_scaled","median"),median_v_over_r2=("v_over_r2","median"),
        min_v_over_r2=("v_over_r2","min"),max_v_over_r2=("v_over_r2","max"),
        median_v_over_nr=("v_over_nr","median"),flagged=("imprecise","sum"))
    save(path/"summary.csv",totals.reset_index())
    return by_x


# One task per map budget. Both thresholds use exactly the same independent maps.
def tv_case(job):
    stage,n,d,nu,ell,ds,method,m,reps,r0,z,calibrated = job
    x = np.random.default_rng(ds).standard_normal((n,d))
    diag = VarianceDiagnostic(x,ell,.01,nu)
    A0 = diag.K+.01*np.eye(n)
    law = DirectProposal(x,ell,.01,nu,method)
    grid = CosineGrid(x,131072 if ell==.1 or nu==.5 else 32768) if d==1 else None
    base = dict(n=n,d=d,nu=nu,ell=ell,noise_var=.01,design_seed=ds,method=method,
                r=diag.r,h=diag.h,r0=r0,z=z,m=m,D=2*m,rho=law.rho,V=law.V,
                planned=reps,calibrated=calibrated,capped=m>CAP)
    if m>CAP:
        return [dict(base,rep=-1,setup_seed=None,tv=np.nan,tv_err=np.nan,frob2=np.nan,
                     error="above cap",direct_check=False,check_gap=np.nan,validation_s=0.)]
    rows = []
    for i in range(reps):
        start = time.perf_counter()
        sid = seed(stage,n,d,nu,ell,ds,method,m,i)
        gap = np.nan
        if grid:
            w,lw = law.draw(m,np.random.default_rng(sid))
            Ah = grid.covariance(w,np.exp(.5*(lw-math.log(m))),.01)
            result = evaluate_tv(A0,Ah)
            result["tv_err"] += 1e-6
        audit = stage=="B" and ds==PILOT[0] and i==0 and m<=4096
        explicit = (not grid or audit or not np.isfinite(result["tv"]) or
                    any(abs(result["tv"]-e)<=result["tv_err"] for e in EPS))
        if explicit:
            Ah = realised_covariance(x,law,m,np.random.default_rng(sid),512)
            exact = evaluate_tv(A0,Ah,1e-10)
            if grid:
                gap = abs(result["tv"]-exact["tv"])
                if gap>result["tv_err"]+exact["tv_err"]:
                    raise ArithmeticError(f"Accelerated TV guard failed for {job}, seed {sid}")
            result = exact
        rows.append(dict(base,rep=i,setup_seed=sid,direct_check=explicit,check_gap=gap,
                         validation_s=time.perf_counter()-start,**result))
    return rows


def tv_summary(trials, primary=False):
    rows = []
    for _,frame in trials.groupby(KEY+["m"]):
        row = frame.iloc[0]
        meta = {k:row[k] for k in KEY+["m","D","r","r0","z","calibrated","planned"]}
        for eps in EPS:
            fixed = primary and ((row.z==1 and eps==.2) or (row.z==4 and eps==.1))
            base = dict(meta,eps=eps,primary=fixed,m_eps2_r2=row.m*eps**2/row.r**2,
                        m_eps2_nr=row.m*eps**2/(row.n*row.r))
            if row.capped:
                rows.append(dict(base,status="capped",R=0))
                continue
            if len(frame)!=row.planned or frame.setup_seed.nunique()!=len(frame):
                raise ValueError(f"Incomplete or repeated trials {meta}")
            s = summarise_tv(frame.tv.to_numpy(),frame.tv_err.to_numpy(),eps=eps,delta=.05)
            s.pop("certified")
            s["pass_rate_upper"] = 1-s["fail_count"]/len(frame)
            s["tv_median"] = frame.tv.median() if frame.tv.notna().any() else np.nan
            s["m_mean_frob2"] = row.m*frame.frob2.mean()
            s["status"] = ("descriptive" if not fixed or not row.calibrated else
                           "confirmed" if s["cp_lower"]>=.95 else
                           "rejected" if s["cp_upper"]<.95 else "inconclusive")
            rows.append({**base,**s})
    return pd.DataFrame(rows)


def scale(n,nu,method,r):
    return n*r if method=="ordinary" and math.isfinite(nu) else r*r


def screen_jobs(stage,specs,exponents):
    jobs = []
    for n,d,nu,ell,ds,r0 in specs:
        for method in methods(nu):
            for j in exponents[nu,method]:
                m = math.ceil(2.**j*scale(n,nu,method,r0)/.2**2)
                jobs.append((stage,n,d,nu,ell,ds,method,m,20,r0,j,False))
    return jobs


def ladder(kernels):
    return {(nu,m):list(range(-4,4) if m=="ordinary" else range(-7,1))
            for nu in kernels for m in methods(nu)}


def calibration():
    jobs = [(n,1,nu,1.,.01,ds,False) for n,nu,ds in product(SIZES[:3],KERNELS,PILOT)]
    by_x = integrate(B,jobs)
    r0 = by_x.groupby(["n","nu"]).r.median().to_dict()
    for nu in KERNELS:
        r0[512,nu] = r0[256,nu]*(math.log(512)/math.log(256) if math.isinf(nu)
                                 else 2**(1/(2*nu+1)))
    specs = [(n,1,nu,1.,ds,r0[n,nu]) for n,nu,ds in product(SIZES[:3],KERNELS,PILOT)]
    exps = ladder(KERNELS)
    trials = run_cases(B/"initial_maps.csv",tv_case,screen_jobs("B",specs,exps))
    for trial_round in range(2):
        stats = tv_summary(trials)
        stats["power"] = stats.z - 2*(stats.eps==.1).astype(int)
        extra, choices = {}, []
        for (nu,method), powers in exps.items():
            block = stats[(stats.nu==nu)&(stats.method==method)&(stats.R==20)]
            common = block.groupby("power").pass_count.agg(["size","min"])
            scores = common.loc[common["size"]==12,"min"].to_dict()
            if not scores:
                raise RuntimeError(f"No common feasible pilot coefficient for {nu}, {method}")
            good = {j for j,v in scores.items() if v>=19}
            pair = sorted(j for j in good if j+1 in good)
            extend = []
            if min(scores) in good:
                extend += [min(powers)-2,min(powers)-1]
            if not pair:
                extend += [max(powers)+1,max(powers)+2]
            extra[nu,method] = extend
            c = 2.**(pair[0]+.5 if pair else max(scores))
            for n in SIZES:
                r = r0[n,nu]
                choices.append(dict(n=n,nu=nu,method=method,r0=r,c=c,calibrated=bool(pair),
                                    base_m=c*scale(n,nu,method,r)/.2**2))
        if trial_round or not any(extra.values()):
            break
        more = run_cases(B/"extension_maps.csv",tv_case,screen_jobs("B",specs,extra))
        trials = pd.concat([trials,more],ignore_index=True)
    save(B/"screen.csv",stats)
    save(B/"covariance_checks.csv",trials[trials.direct_check])
    lookup = save(B/"frozen_budgets.csv",choices)
    checked = trials.check_gap.notna().sum()
    if not checked:
        raise ArithmeticError("Pilot has no successful covariance cross-checks")
    return f"{checked} cross-checks. {int(lookup.calibrated.sum()/4)}/6 laws bracketed."


def held_out():
    lookup = pd.read_csv(B/"frozen_budgets.csv",float_precision="round_trip")
    parts = []
    for tag,ns in [("first_pair",[128,256]),("range",[64,512])]:
        jobs = []
        for b in lookup[lookup.n.isin(ns)].itertuples():
            for ds,z in product(TEST,(.25,.5,1.,2.,4.)):
                jobs.append(("D",b.n,1,b.nu,1.,ds,b.method,math.ceil(z*b.base_m),
                             300 if z in (1.,4.) else 40,b.r0,z,b.calibrated))
        trials = run_cases(D/(tag+"_maps.csv"),tv_case,jobs)
        parts.append(tv_summary(trials,True))
    results = pd.concat(parts,ignore_index=True)
    diag = pd.read_csv(C/"by_design.csv")
    results = results.merge(diag[KEY+["v"]],on=KEY,how="left",validate="many_to_one")
    results["moment_ratio"] = results.m_mean_frob2/results.v
    results["r_over_r0"] = results.r/results.r0
    save(D/"all_budgets.csv",results)
    primary = save(D/"primary.csv",results[results.primary])
    counts = primary.groupby(["n","nu","method","eps","status"]).size().unstack(fill_value=0)
    save(D/"summary.csv",counts.reset_index())
    if len(primary)!=384 or (primary.groupby(["n","nu","method","eps"]).size()!=8).any():
        raise RuntimeError("Incomplete held-out design coverage")
    return "Primary pointwise outcomes  " + str(primary.status.value_counts().to_dict())


# E. Deterministic Fourier nodes. Combine the two signs, count zero once.
def target_1d(x,nu):
    t = np.abs(x-x.T)
    if math.isinf(nu):
        K = np.exp(-.5*t*t)
    else:
        t *= math.sqrt(2*nu)
        K = (1+t+(t*t/3 if nu==2.5 else 0))*np.exp(-t)
    K.flat[::len(x)+1] += .01
    return K


def grid_setup(n,nu,M,ag):
    R = 2*math.sqrt(2*math.log(2*n/.05))
    step = 2*np.pi*ag/R
    w = step*np.arange(M+1)
    if math.isinf(nu):
        p = np.exp(-.5*w*w)/math.sqrt(2*np.pi)
    else:
        cp = math.gamma(nu+.5)*(2*nu)**nu/(math.sqrt(np.pi)*math.gamma(nu))
        p = cp*(2*nu+w*w)**(-nu-.5)
    if not np.all(np.isfinite(p)&(p>=0)):
        raise ArithmeticError("Invalid grid weights")
    return math.sqrt(step*p[0]),w[1:,None],np.sqrt(2*step*p[1:])


def grid_case(job):
    n,nu,ds = job
    x = np.random.default_rng(ds).standard_normal((n,1))
    A0 = target_1d(x,nu)
    R = 2*math.sqrt(2*math.log(2*n/.05))
    rows = []
    for ag,j in product((.5,.25,.125),range(2,13)):
        start = time.perf_counter()
        M = 2**j
        a0,omega,amp = grid_setup(n,nu,M,ag)
        phase = x @ omega.T
        c,s = np.cos(phase)*amp,np.sin(phase)*amp
        Ah = a0*a0+c @ c.T+s @ s.T
        mass = a0*a0+amp @ amp
        signed = np.r_[-omega[::-1,0],0.,omega[:,0]]
        weights = np.r_[amp[::-1]**2/2,a0*a0,amp**2/2]
        ref = np.cos((x-x[0])*signed) @ weights
        if max(abs(Ah[0]-ref).max(),abs(Ah.diagonal()-mass).max())>1e-10:
            raise ArithmeticError("Inconsistent signed grid covariance")
        Ah.flat[::n+1] += .01
        row = dict(n=n,nu=nu,design_seed=ds,ag=ag,M=M,
                   real_features=2*M+1,mass=mass,in_box=np.ptp(x)<=R)
        row.update(evaluate_tv(A0,Ah))
        if not np.isfinite(row["tv"]) or any(abs(row["tv"]-e)<=row["tv_err"] for e in EPS):
            row.update(evaluate_tv(A0,Ah,1e-10))
        row["elapsed_s"] = time.perf_counter()-start
        rows.append(row)
    return rows


def grids():
    data = run_cases(E/"all_grids.csv",grid_case,product(SIZES,KERNELS,TEST))
    selected = []
    for key,g in data.groupby(FIXED):
        for eps in EPS:
            ok = g[g.tv+g.tv_err<=eps].sort_values(["M","tv","ag"])
            row = dict(zip(FIXED,key))
            row.update(eps=eps,tau=2*.01*eps/(3*key[0]),search_s=g.elapsed_s.sum(),
                       unresolved=int((~np.isfinite(g.tv) | ((g.tv-eps).abs()<=g.tv_err)).sum()),
                       status="no_pass" if ok.empty else "passed")
            for col in ("M","ag","real_features","tv","tv_err"):
                row[col] = np.nan if ok.empty else ok.iloc[0][col]
            selected.append(row)
    out = save(E/"selected.csv",selected)
    iid = pd.read_csv(D/"primary.csv")
    paired = iid.merge(out,on=FIXED+["eps"],suffixes=("_iid","_grid"))
    paired["feature_ratio"] = (paired.D/paired.real_features).where(paired.status_iid=="confirmed")
    save(E/"grid_vs_iid.csv",paired)
    return f"{(out.status=='passed').sum()}/{len(out)} design and tolerance combinations passed."


# F. Use a separate process per case, with no concurrent sweep workers.
def time_case(job):
    import resource
    n,nu,ds,method,m,ag = job
    x = np.random.default_rng(ds).standard_normal((n,1))
    c = SimpleNamespace(n=n,nu=nu,ell=1.,noise_var=.01,m=m,method=method)
    sid = seed("F",*job)
    rng = np.random.default_rng(sid)
    key = dict(n=n,nu=nu,design_seed=ds,method=method,m=m,ag=ag,seed=sid)

    def setup():
        if method=="grid":
            return grid_setup(n,nu,m,ag)
        if method=="cholesky":
            return (np.linalg.cholesky(target_1d(x,nu)),)
        return _prepare(x,c,rng)

    def draw(cache=None):
        if cache is None and method in ("grid","cholesky"):
            cache = setup()
        if method=="grid":
            a0,w,amp = cache
            return _draw(x,c,rng,256,(w,amp))+a0*rng.standard_normal()
        return _draw(x,c,rng,256,cache)

    def timed(fn):
        start = time.perf_counter()
        value = fn()
        elapsed = time.perf_counter()-start
        if isinstance(value,np.ndarray) and not np.isfinite(value).all():
            raise FloatingPointError(f"Invalid draw for {job}")
        return elapsed

    timed(draw)
    fixed = setup()
    timed(lambda: draw(fixed))
    del fixed
    rows = [dict(key,rep=i,setup_s=timed(setup),first_s=timed(draw)) for i in range(10)]
    fixed = setup()
    for i in range(30):
        if i>=10:
            rows.append(dict(key,rep=i,setup_s=np.nan,first_s=np.nan))
        rows[i]["repeat_s"] = timed(lambda: draw(fixed))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    for row in rows:
        row["peak_rss_mib"] = peak
    return rows


def costs():
    iid = pd.read_csv(D/"primary.csv")
    grid = pd.read_csv(E/"selected.csv")
    queue = []
    for n,nu,ds in product(SIZES[1:],KERNELS,TEST):
        queue.append((n,nu,ds,"cholesky",0,None))
        if nu==1.5:
            queue.append((n,nu,ds,"markov",0,None))
    for b in iid[(iid.n>=128)&(iid.eps==.1)].itertuples():
        if b.status=="confirmed":
            queue.append((b.n,b.nu,b.design_seed,b.method,int(b.m),None))
    for g in grid[(grid.n>=128)&(grid.eps==.1)].itertuples():
        if g.status=="passed":
            queue.append((g.n,g.nu,g.design_seed,"grid",int(g.M),g.ag))
    np.random.default_rng(seed("order")).shuffle(queue)
    save(F/"schedule.csv",[dict(zip(FIXED+["method","m","ag"],j)) for j in queue])
    # Pool replacement after one task resets the Linux high-water memory counter.
    with CTX.Pool(1,maxtasksperchild=1) as pool, (F/"trials.csv").open("w",newline="") as stream:
        for i,rows in enumerate(pool.imap(time_case,queue,chunksize=1),1):
            pd.DataFrame(rows).to_csv(stream,index=False,header=i==1)
            stream.flush()
            if i%10==0:
                print(f"  {i}/{len(queue)} timed")
    raw = pd.read_csv(F/"trials.csv")
    grouped = raw.groupby(FIXED+["method","m"])
    summary = grouped[["setup_s","first_s","repeat_s","peak_rss_mib"]].median()
    for col in ("setup_s","first_s","repeat_s"):
        summary[col+"_q25"] = grouped[col].quantile(.25)
        summary[col+"_q75"] = grouped[col].quantile(.75)
    out = summary.reset_index()
    for method in ("cholesky","ordinary","markov"):
        base = out[out.method==method][FIXED+["first_s"]].rename(columns={"first_s":"base"})
        out = out.merge(base,on=FIXED,how="left")
        out["time_over_"+method] = out.first_s/out.pop("base")
    search = grid[grid.eps==.1][FIXED+["search_s"]].assign(method="grid")
    out = out.merge(search,on=FIXED+["method"],how="left")
    out["first_with_search_s"] = out.first_s+out.search_s.fillna(0)
    save(F/"paired.csv",out)
    save(F/"summary.csv",out.groupby(["n","nu","method"]).agg(
        eligible=("first_s","size"),setup_s=("setup_s","median"),first_s=("first_s","median"),
        repeat_s=("repeat_s","median"),peak_rss_mib=("peak_rss_mib","max")).reset_index())
    return f"{len(queue)}/312 timing cases eligible at epsilon 0.10, including exact baselines."


def scaling():
    jobs = [(n,d,nu,e,.01,ds,d==1 and nu!=.5 and n in (256,1024))
            for n,d,nu,e,ds in product((128,256,512,1024,2048),(1,2),(.5,)+KERNELS,(.1,1.),TEST)]
    jobs.extend((64,1,nu,1.,.01,ds,False) for nu,ds in product(KERNELS,TEST))
    df = integrate(C,jobs)
    raw = pd.read_csv(C/"integrations.csv")
    shell = raw[(raw.method=="ordinary") & np.isfinite(raw.nu)]
    save(C/"shells.csv",shell[KEY+["replicate","shell_radius","shell_p","shell_q",
                                       "shell_leverage","shell_se","shell_alpha_over_n"]])
    return f"{len(jobs)} design cases. {int(df.imprecise.sum())} method estimates flagged after refinement."


def sensitivity():
    by_x = pd.read_csv(C/"by_design.csv")
    legacy = by_x[by_x.method.isin(["radial_unscaled","inflated_old"])].copy()
    legacy["method_new"] = np.where(legacy.nu==math.inf,"inflated","radial")
    new = by_x.rename(columns={"method":"method_new","v_over_r2":"new_v_over_r2"})
    keys = KEY[:-1]+["method_new"]
    compare = legacy.merge(new[keys+["new_v_over_r2"]],on=keys,validate="one_to_one")
    compare["old_over_new"] = compare.v_over_r2/compare.new_v_over_r2
    if len(compare)!=96:
        raise RuntimeError("Incomplete legacy comparison")
    save(G/"old_vs_new.csv",compare)
    noise = G/"noise"
    noise.mkdir()
    integrate(noise,[(n,1,nu,e,lam,ds,False) for n,nu,e,lam,ds in
                     product((256,1024),KERNELS,(.1,1.),(.001,.1),TEST[:4])])
    summaries = []
    for tag,d,ell,kernels in [("short",1,.1,KERNELS),("two_dimensions",2,1.,KERNELS),
                              ("rough",1,1.,(.5,))]:
        path = G/tag
        path.mkdir()
        specs = [(int(b.n),d,b.nu,ell,int(b.design_seed),b.r) for b in by_x.itertuples()
                 if b.method=="ordinary" and b.n in (128,256) and b.d==d and b.ell==ell
                 and b.nu in kernels and b.design_seed in TEST[:3]]
        trials = run_cases(path/"maps.csv",tv_case,screen_jobs(tag,specs,ladder(kernels)))
        summaries.append(save(path/"screen.csv",tv_summary(trials).assign(study=tag)))
    all_rows = pd.concat(summaries,ignore_index=True)
    save(G/"summary.csv",all_rows)
    return f"96 legacy comparisons, 96 noise cases, {int(all_rows.R.sum()/2)} exploratory maps."


def highlights(path):
    """Small tables for the job index. Stage CSVs retain the complete results."""
    if path==A:
        return pd.read_csv(A/"reference.csv")[["design_seed","nu","r","h","ordinary","direct","oracle","passed"]]
    if path==B:
        table = pd.read_csv(B/"frozen_budgets.csv")
        table["m_at_0.1"] = np.ceil(4*table.base_m).astype(int)
        return table[["n","nu","method","c","calibrated","m_at_0.1"]]
    if path==C:
        table = pd.read_csv(C/"summary.csv")
        return table[table.n==1024][["n","d","nu","ell","method","median_r",
                                     "median_h_over_r","median_v_over_r2","flagged"]]
    if path==E:
        table = pd.read_csv(E/"selected.csv")
        return table.groupby(["n","nu","eps"]).agg(
            tested=("status","size"),passed=("real_features","count"),
            median_passing_features=("real_features","median")).reset_index()
    if path==G:
        table = pd.read_csv(G/"summary.csv")
        table["above_95pct"] = table.pass_rate>=.95
        table["capped"] = table.status=="capped"
        return table.groupby(["study","nu","method","eps"]).agg(
            budgets=("status","size"),capped=("capped","sum"),
            empirical_pass_rate_at_least_95pct=("above_95pct","sum")).reset_index()
    return pd.read_csv(path/"summary.csv")


def main():
    stages = [
        (A,reference,"reference.csv","Reference quadrature and TV checks"),
        (B,calibration,"frozen_budgets.csv","Pilot and frozen budget coefficients"),
        (C,scaling,"summary.csv","Effective dimension and variance"),
        (D,held_out,"summary.csv","Held-out conditional TV"),
        (E,grids,"grid_vs_iid.csv","Deterministic grid comparison"),
        (F,costs,"paired.csv","Matched timing and peak process memory"),
        (G,sensitivity,"summary.csv","Legacy laws, noise and exploratory TV")]
    meta = dict(job=os.environ["SLURM_JOB_ID"],host=platform.node(),cpus=CPUS,
                python=sys.version,numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,
                master_seed=MASTER,pilot=PILOT,held_out=TEST,eps=EPS,cap=CAP,
                radial="rho=(cp*n/lambda)^(1/(2*nu+d))",inflated="V=max(1,log(n/lambda))")
    (ROOT/"manifest.json").write_text(json.dumps(meta,indent=2))
    report = ROOT/"REPORT.md"
    report.write_text("# GP sampling experiments\n\n"
        "Counts use paired frequencies. Grid counts include one constant mode. "
        "Noise levels are variances. TV outcomes are pointwise per design and budget. "
        "Capped points were skipped. Unbracketed pilot rules are descriptive only. "
        "Timing uses seconds and peak Linux process RSS in MiB, including imports and warm-ups.\n")
    elapsed = []
    for path,fn,summary,title in stages:
        path.mkdir()
        print(f"\n========== {path.name} | {title} ==========",flush=True)
        (ROOT/"STATUS").write_text("RUNNING "+path.name+"\n")
        start = time.perf_counter()
        try:
            message = fn()
        except BaseException:
            (path/"FAILED").write_text("See run.log for details.\n")
            raise
        seconds = time.perf_counter()-start
        elapsed.append(dict(stage=path.name,seconds=seconds))
        save(ROOT/"stage_times.csv",elapsed)
        print(f"{message}  Elapsed {seconds/60:.2f} min")
        links = [f"[{q.relative_to(path)}]({q.relative_to(ROOT)})" for q in sorted(path.rglob("*.csv"))]
        with report.open("a") as out:
            out.write(f"\n## {path.name[0]} · {title}\n\n{message} Elapsed {seconds/60:.2f} min.\n\n")
            out.write(f"[Main table]({path.name}/{summary})\n\n"+" · ".join(links)+"\n")
            table = highlights(path).to_string(index=False,float_format=lambda value:f"{value:.5g}")
            out.write("\n```\n"+table+"\n```\n")
        (path/"DONE").write_text(message+"\n")
    print(f"\nAll stages complete. Open {report}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Job directory created by run_manuscript.sh")
    ROOT = parser.parse_args().output_dir
    if "SLURM_JOB_ID" not in os.environ:
        parser.error("Submit run_manuscript.sh with sbatch from the gpsampler checkout.")
    CTX = mp.get_context("fork")
    A, B, C, D, E, F, G = [ROOT / name for name in (
        "A_reference", "B_calibration", "C_scaling", "D_joint_tv",
        "E_fourier_grid", "F_matched_cost", "G_sensitivity")]
    main()
