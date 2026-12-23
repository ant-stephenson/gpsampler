"""Pointwise accuracy and paired timing summaries for run_final."""
import json


import numpy as np
import pandas as pd

from gpsampler.bayes_validation import summarise_tv
from .joint_tv import save

BASE = ["n","nu","design_seed"]
CELL = BASE+["method","m"]
CASE = CELL+["path","mode"]
PER_K = CASE+["k"]
NAMES = {np.inf:"SE", 2.5:"Matérn 5/2", 1.5:"Matérn 3/2"}


def summarize_tv(raw):
    rows = []
    for ids,g in raw.groupby(CELL+["k"]):
        n = int(g.maps.iloc[0])
        if len(g)!=n or g.map_seed.nunique()!=n or set(g.map_index)!=set(range(n)):
            raise ValueError("Incomplete or repeated validation maps")
        s = summarise_tv(g.tv.to_numpy(),g.tv_err.to_numpy(),eps=.10,delta=.05)
        status = {"certified":"confirmed","failed":"rejected",
                  "insufficient_evidence":"inconclusive","unresolved":"unresolved"}[s["status"]]
        row = dict(zip(CELL+["k"],ids))
        row.update(m0=int(g.m0.iloc[0]),scale=int(g.scale.iloc[0]),D=2*int(g.m.iloc[0]),
                   status=status,passes=s["pass_count"],failures=s["fail_count"],
                   unresolved=s["unresolved_count"],maps=n,lower=s["cp_lower"],
                   upper=s["cp_upper"],tv95=s["tv_quantile"],median_tv=g.tv.median())
        rows.append(row)
    return pd.DataFrame(rows)


def time_summary(raw, tv, trials):
    """Medians before ratios. Fixed-budget controls require their own joint status."""
    if (raw.duplicated(PER_K+["trial"]).any()
            or not raw.groupby(PER_K).size().eq(trials).all()
            or not np.isfinite(raw[["total_s","draw_s","setup_s","last_sum","last_norm"]]).all().all()
            or not raw.total_s.gt(0).all()):
        raise ValueError("Missing, duplicate or invalid timing records")
    seq = raw[raw["mode"]=="sequential"].sort_values(CASE+["trial","k"])
    groups = seq.groupby(CASE+["trial"])
    if not (groups.cumcount()+1).eq(seq.k).all():
        raise ValueError("Missing prefix")
    np.testing.assert_allclose(seq.setup_s+groups.draw_s.cumsum(),seq.total_s)
    batch = raw[raw["mode"]=="batch"]
    np.testing.assert_allclose(batch.setup_s+batch.draw_s,batch.total_s)
    # Common normal variates and maps within a replicate. Compare the last
    # response of each prefix, allowing for different BLAS summation orders.
    checks = raw.groupby(CELL+["trial","k"])
    if checks.setup_seed.nunique().max()!=1:
        raise ValueError("Inconsistent paired seeds")
    for col in ("last_sum","last_norm"):
        np.testing.assert_allclose(raw[col],checks[col].transform("first"),atol=1e-7,rtol=1e-9)
    cached = raw[raw.path=="cached"]
    if not cached.retained_bytes.eq(16*cached.n*cached.m).all():
        raise ValueError("Incorrect cached factor size")
    med = raw.groupby(PER_K).agg(setup_s=("setup_s","median"),draw_s=("draw_s","median"),
        total_s=("total_s","median"),retained_bytes=("retained_bytes","max"),
        peak_rss_mib=("peak_rss_mib","max")).reset_index()
    med["retained_gib"] = med.retained_bytes/2**30
    # For batches this is amortised compute, not latency of the first output.
    raw_cost = (raw.total_s-raw.setup_s)/raw.k
    avg = raw.assign(per_draw_s=raw_cost).groupby(PER_K).per_draw_s.median().reset_index()
    med = med.merge(avg,on=PER_K,validate="one_to_one")
    by = BASE+["mode","k"]
    exact = med[med.path=="cholesky"][by+["total_s"]].rename(columns={"total_s":"chol_s"})
    med = med.merge(exact,on=by,validate="many_to_one",how="left")
    med = med.merge(tv[CELL+["k","status","scale","m0"]],on=CELL+["k"],
                    how="left",validate="many_to_one")
    med.loc[med.path=="cholesky","status"] = "exact"
    if med.status.isna().any() or med.chol_s.isna().any():
        raise ValueError("Unpaired timing or untested accuracy")
    med["speedup"] = med.chol_s/med.total_s
    med["matched"] = med.status.isin(["confirmed","exact"])
    med["matched_speedup"] = med.speedup.where(med.matched)
    med["budget"] = np.select([med.path=="cholesky",med.scale==med.k,med.scale==1],
                              ["exact","linear","fixed"],default="prefix")
    return med


def read(path):
    return pd.read_csv(path, float_precision="round_trip",low_memory=False)


def collect(root):
    tasks = [root/f"task-{i}" for i in range(3)]
    if any((f/"STATUS").read_text().strip()!="COMPLETE" for f in tasks):
        raise RuntimeError("All three design tasks must be complete")
    meta = [json.loads((f/"manifest.json").read_text(encoding="utf-8")) for f in tasks]
    if (any(len({item[key] for item in meta})!=1 for key in
            ["source","stream","array","smoke","max_k","eps"]) or
            [m["design_seed"] for m in meta]!=[3101,3102,3103]):
        raise ValueError("Incompatible tasks")
    smoke = meta[0]["smoke"]
    total = 2 if smoke else 100
    raw = pd.concat([read(f/"P_joint_tv"/"maps.csv") for f in tasks],ignore_index=True)
    expected = pd.concat([read(f/"schedule.csv") for f in tasks],ignore_index=True)
    if (len(expected)!=48 or len(raw)!=48*total*32
            or raw.map_seed.nunique()!=48*total or raw.duplicated(["map_seed","k"]).any()
            or set(raw.k)!=set(range(1,33))):
        raise ValueError("Unexpected map count or seed collision")
    tv = summarize_tv(raw)
    primary = tv[tv.scale==tv.k]
    if len(primary.merge(expected,on=CELL+["scale","maps","m0"],validate="one_to_one"))!=48:
        raise RuntimeError("Primary TV cases differ from the planned budgets")
    times = pd.concat([read(f/stage/"trials.csv") for f in tasks
                       for stage in ["Q_sequential","R_batch"]],ignore_index=True)
    if set(times.setup_seed).intersection(raw.map_seed):
        raise ValueError("Time and accuracy trials overlap")
    paired = time_summary(times,tv,2 if smoke else 5)
    save(root/"joint_tv.csv",tv)
    save(root/"primary.csv",primary)
    save(root/"paired.csv",paired)
    summary = paired.groupby(["nu","mode","budget","path","m","k"]).agg(
        designs=("design_seed","nunique"),confirmed=("matched","sum"),
        setup_s=("setup_s","median"),total_s=("total_s","median"),
        chol_s=("chol_s","median"),per_draw_s=("per_draw_s","median"),
        all_speedup=("speedup","median"),
        matched_speedup=("matched_speedup","median"),
        wins=("matched_speedup",lambda a:int((a>1).sum())),
        retained_gib=("retained_gib","max"),peak_mib=("peak_rss_mib","max")).reset_index()
    if not summary.designs.eq(3).all():
        raise RuntimeError("A timing comparison is missing designs")
    # Withhold the headline ratio if any design lacks joint confirmation.
    summary.loc[summary.confirmed<3,"matched_speedup"] = np.nan
    save(root/"timings.csv",summary)
    main = summary[summary.budget=="linear"]
    if len(main)!=64:
        raise RuntimeError("Incomplete linear timing grid")
    save(root/"matched_cost.csv",main)
    # Is storing Z worth the extra memory? Hold the realised Fourier law,
    # delivery mode and number of draws fixed in this comparison.
    ids = CELL+["mode","k","budget","matched"]
    columns = ["total_s","retained_gib","per_draw_s"]
    cached = paired[paired.path=="cached"][ids+columns]
    other = paired[paired.path.isin(["streaming","blocked"])][ids+["path"]+columns]
    reuse = other.merge(cached,on=ids,suffixes=("_blocks","_cached"),validate="one_to_one")
    if len(reuse)!=len(other) or len(reuse)!=len(cached):
        raise ValueError("Missing same-budget comparison")
    reuse["cache_speedup"] = reuse.total_s_blocks/reuse.total_s_cached
    reuse["compute_speedup"] = reuse.per_draw_s_blocks/reuse.per_draw_s_cached
    save(root/"cache_tradeoff.csv",reuse)
    # Summarise joint success vs length, without assuming monotonicity across m.
    curves = tv.groupby(["nu","scale","m","k"]).agg(
        confirmed=("status",lambda s:int((s=="confirmed").sum())),
        rejected=("status",lambda s:int((s=="rejected").sum())),
        unresolved=("unresolved","sum"),min_passes=("passes","min"),
        median_tv95=("tv95","median"),worst_tv95=("tv95","max")).reset_index()
    save(root/"growth.csv",curves)
    # Keep missing and non-monotone results visible. No interpolated minimum.
    frontier = []
    for (nu,ds,k),g in tv.groupby(["nu","design_seed","k"]):
        g = g.sort_values("m")
        accepted = g.loc[g.status=="confirmed","m"]
        smallest = accepted.min()
        frontier.append(dict(nu=nu,design_seed=ds,k=k,m0=g.m0.iloc[0],
            smallest_confirmed=smallest,largest_tested=g.m.max(),
            confirmed_count=len(accepted),no_confirmation=accepted.empty,
            smaller_inconclusive=((g.m<smallest)&g.status.isin(["inconclusive","unresolved"])).any(),
            larger_unconfirmed=((g.m>smallest)&(g.status!="confirmed")).any()))
    save(root/"tested_counts.csv",frontier)
    report(root,meta,curves,main,summary)
    (root/"STATUS").write_text("COMPLETE\n")
    print("Collected all three designs into",root/"REPORT.md")


def report(root, meta, curves, main, summary):
    def table(frame, fields):
        data = frame.copy()
        data["kernel"] = data.nu.map(NAMES)
        return "\n\n```\n"+data[fields].to_string(index=False,na_rep="--",
            float_format=lambda x:f"{x:.5g}")+"\n```\n"

    text = ["# Joint accuracy and sampling cost\n"]
    if meta[0]["smoke"]:
        text.append("**SMOKE TEST ONLY. Synthetic sizes and two maps per cell.**\n")
    text.append("The three design seeds are 3101, 3102 and 3103. Each array task "
                "times every method for one design on the same node. "
                "The joint TV target is 0.10. Confirmation requires a pointwise one-sided "
                "95% binomial lower bound of at least 0.95, conditional on the design. "
                "The count m is in frequency pairs. The real factor has 2m columns.\n")
    for t in meta:
        text.append(f"- Design {t['design_seed']} ran on {t['host']} in job {t['job']}.")
    text.append("\n## P. How many draws does a map support?\n\n"
                "The scale multiplies the original one-draw budget. Each row shows "
                "the number of confirmed or rejected designs out of three and the "
                "minimum pass count. All lengths for one map use the same spectrum. "
                "Compare scale = k with the fixed and square-root rules where available.")
    fields = ["kernel","k","scale","m","min_passes","confirmed","rejected",
              "unresolved","worst_tv95"]
    text.append(table(curves[curves.scale==curves.k],fields))
    text.append("### Fixed map count and smaller budgets")
    select = (((curves.scale==1)&curves.k.isin([2,4,8,16,32])) |
              (curves.scale**2==curves.k) | (curves.scale*2==curves.k)) & (curves.k>1)
    text.append(table(curves[select],fields))
    text.append("## Q and R. Total cost with m = k times the one-draw count\n\n"
                "Each total charges setup once. A speedup above one favours Fourier sampling. "
                "Ratios compare like delivery modes within each design, using trial medians. "
                "The median speedup is withheld unless every design confirmed. "
                "Wins count confirmed designs only. RSS includes the process and warm-up. "
                "A batch time includes all k draws and is not a marginal draw time.")
    fields = ["kernel","k","path","m","confirmed","wins","setup_s","total_s",
              "chol_s","matched_speedup","retained_gib","peak_mib"]
    for name in ["sequential","batch"]:
        text.append("### "+name.capitalize())
        text.append(table(main[main["mode"]==name].sort_values(["nu","k","path"]),fields))
    text.append("## Fixed-budget controls\n\nAll speedups here include unconfirmed cases. "
                "Use the confirmed column to check validity at that specific length.")
    controls = summary[(summary.budget=="fixed") & summary.k.isin([2,4,8,16,32])]
    text.append(table(controls,["kernel","k","mode","path","confirmed","all_speedup",
                                "matched_speedup"]))
    text.append("## Tables\n\n[All TV checks by design](joint_tv.csv) · "
                "[Primary TV checks](primary.csv) · [Growth by length](growth.csv) · "
                "[Primary timings](matched_cost.csv) · [Every timing](timings.csv) · "
                "[Paired comparisons](paired.csv) · [Cache comparison](cache_tradeoff.csv) · "
                "[Smallest confirmed tested counts](tested_counts.csv)\n\n"
                "The grid tests specified sufficient counts. A smaller count might also work. "
                "Setup confidence limits are pointwise. The three design ratios are descriptive. "
                "Numerical classifications assume the error estimates are adequate.")
    (root/"REPORT.md").write_text("\n".join(text), encoding="utf-8")
