"""TV checks and sequential sampling at n=8192, following job 20966120.

Use sbatch run_8192.sh. The --plan option prints the schedule without sampling.
"""
import argparse
from itertools import product
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy

from sweeps import run_followups as prev
from sweeps import run_manuscript as base

N, EPS, REPS, TRIALS, DRAWS = 8192, .1, 60, 5, 32
STREAM = "validation8192-20966120-v1"
DESIGNS = prev.PAIRED
KEY = prev.KEY
# Frozen in job 20966120, I_ordinary/frozen_choices.csv.
ORDINARY_C = {1.5: 2**1.5, 2.5: 2**.5, math.inf: 2**3.5}
# The last column is the positive grid half-width, not a frequency count for iid.
EXPECTED = {1.5: (96885, 171534010, 466), 2.5: (20151, 39114213, 161),
            math.inf: (4183, 267673, 24)}


def plan():
    rows = []
    for nu, ds in product(prev.KERNELS, DESIGNS):
        method = base.methods(nu)[1]
        full = prev.count(N, nu, method, EPS, prev.DIRECT_C)
        half = prev.count(N, nu, method, EPS, prev.DIRECT_C, .5)
        ordinary = prev.count(N, nu, "ordinary", EPS, ORDINARY_C[nu])
        width = prev.width(N, nu, EPS)
        if (full, ordinary, width) != EXPECTED[nu]:
            raise ValueError("Frozen 8192 budgets changed")
        cases = [("direct", method, full, REPS), ("half", method, half, REPS),
                 ("ordinary", "ordinary", ordinary, REPS), ("grid", "grid", width, 1),
                 ("cholesky", "cholesky", 0, 0)]
        if nu == 1.5:
            cases.append(("markov", "markov", 0, 0))
        for label, law, m, maps in cases:
            rows.append(dict(n=N, nu=nu, design_seed=ds, label=label, method=law, m=m,
                             real_features=2*m+int(label == "grid"), maps=maps,
                             draws_per_trial=2 if label == "ordinary" else DRAWS,
                             timing_job="optional array" if label == "ordinary" else "main"))
    return pd.DataFrame(rows)


def iid_jobs(schedule, label):
    return [(STREAM+"-"+label, r.n, 1, r.nu, 1., r.design_seed, r.method, r.m,
             r.maps, prev.pilot_r(r.n, r.nu), 4, True)
            for r in schedule[schedule.label == label].itertuples()]


def check_iid(raw, jobs, seen):
    counters = ["n", "nu", "design_seed", "method", "m"]
    expected = {(j[1], j[3], j[5], j[6], j[7]): j[8] for j in jobs}
    if (raw.capped.any() or raw.setup_seed.isna().any() or not raw.setup_seed.is_unique
            or seen.intersection(raw.setup_seed)
            or raw.groupby(counters).size().to_dict() != expected
            or len(raw) != sum(expected.values())
            or not raw.groupby(counters).rep.apply(lambda v: sorted(v) == list(range(REPS))).all()):
        raise RuntimeError("Incomplete, capped, unexpected or repeated TV maps")
    seen.update(raw.setup_seed)
    table = base.tv_summary(raw, primary=True)
    table = table[table.primary & (table.eps == EPS)].copy()
    if len(table) != len(jobs) or not table.R.eq(REPS).all():
        raise RuntimeError("Unexpected TV table")
    return table


def validate(path, schedule, workers):
    parts, seen = [], set()
    grid = base.run_cases(path/"grid.csv", prev.grid_case,
                          list(product([N], prev.KERNELS, DESIGNS)), workers=workers)
    if not grid.eps.eq(EPS).all() or not grid.ag.eq(.5).all():
        raise RuntimeError("Grid parameters changed")
    grid = grid.rename(columns={"M": "m"}).assign(label="grid", method="grid")
    parts.append(grid)
    # Separate pools release retained large arrays between rules. The ordinary law
    # has only three 171.5-million-frequency cases. Never materialise n by 2m.
    for label in ("direct", "half", "ordinary"):
        jobs = iid_jobs(schedule, label)
        raw = base.run_cases(path/(label+"_maps.csv"), base.tv_case, jobs, workers=workers)
        table = check_iid(raw, jobs, seen).assign(label=label)
        parts.append(base.save(path/(label+"_summary.csv"), table))
        print(label, table.status.value_counts().to_dict(), flush=True)
    columns = KEY+["label", "method", "m", "status"]
    accuracy = pd.concat([t[columns] for t in parts], ignore_index=True)
    expected = schedule[schedule.maps > 0]
    chk = expected.merge(accuracy, on=columns[:-1], how="outer", validate="one_to_one",
                         indicator=True)
    if not chk._merge.eq("both").all() or chk.status.isna().any():
        raise RuntimeError("Accuracy and timing schedules disagree")
    result = schedule.merge(accuracy, how="left", on=columns[:-1], validate="one_to_one")
    result.loc[result.maps == 0, "status"] = "exact"
    result["matched"] = result.status.isin(["passed", "confirmed", "exact"])
    return base.save(path/"accuracy.csv", result)


def sequence(job):
    """Time the actual sequence, retaining only the setup and the current draw."""
    import resource
    nu, ds, label, method, m, stop, trial_numbers = job
    x = np.random.default_rng(ds).standard_normal((N, 1))
    c = SimpleNamespace(n=N, nu=nu, ell=1., noise_var=.01, m=m, method=method)

    def prepare(rng):
        if method == "grid":
            return base.grid_setup(N, nu, m, .5)
        if method == "cholesky":
            # The older draw_cost shortcut does not handle Matérn 5/2.
            return (np.linalg.cholesky(base.target_1d(x, nu)),)
        return base._prepare(x, c, rng)

    def draw(cache, rng):
        if method == "grid":
            a0, w, amp = cache
            return base._draw(x, c, rng, 256, (w, amp)) + a0*rng.standard_normal()
        return base._draw(x, c, rng, 256, cache)

    rows = []
    # A short warm-up for the very large optional ordinary-RFF run.
    warm = np.random.default_rng(base.seed(STREAM, "warm", nu, ds, label))
    if label == "ordinary":
        tiny = SimpleNamespace(**dict(vars(c), m=256))
        base._draw(x, tiny, warm, 256, base._prepare(x, tiny, warm))
    else:
        draw(prepare(warm), warm)
    for trial in trial_numbers:
        sid = base.seed(STREAM, "sequence", nu, ds, label, trial)
        rng = np.random.default_rng(sid)
        start = time.perf_counter()
        cache = prepare(rng)
        setup = time.perf_counter()-start
        elapsed = setup
        for k in range(1, stop+1):
            start = time.perf_counter()
            y = draw(cache, rng)
            dt = time.perf_counter()-start
            elapsed += dt
            if y.shape != (N,) or not np.isfinite(y).all():
                raise FloatingPointError(f"Invalid draw {job} at {k}")
            rows.append(dict(n=N, nu=nu, design_seed=ds, label=label, method=method, m=m,
                             trial=trial, timing_seed=sid, draws=k, setup_s=setup,
                             draw_s=dt, cumulative_s=elapsed))
        del cache
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    for row in rows:
        row["peak_rss_mib"] = peak
    return rows


def timing_table(raw, schedule, trials, stop):
    keys = KEY+["label", "method", "m"]
    by = keys+["draws"]
    group = raw.groupby(by)
    if (raw.duplicated(by+["trial"]).any() or len(raw) != len(schedule)*stop*trials
            or set(raw.draws) != set(range(1, stop+1)) or not group.size().eq(trials).all()
            or not np.isfinite(raw.cumulative_s).all() or (raw.cumulative_s <= 0).any()):
        raise RuntimeError("Incomplete timing trials")
    agg = group.cumulative_s.median().reset_index()
    agg = agg.merge(schedule[keys+["status", "matched"]], on=keys, validate="many_to_one")
    if len(agg) != len(schedule)*stop:
        raise RuntimeError("Unexpected timing budget")
    dense = agg[agg.label == "cholesky"][KEY+["draws", "cumulative_s"]]
    paired = agg.merge(dense, on=KEY+["draws"], validate="many_to_one", suffixes=("", "_dense"))
    if len(paired) != len(agg):
        raise RuntimeError("Missing Cholesky reference")
    paired["speedup"] = paired.cumulative_s_dense / paired.cumulative_s
    paired["matched_speedup"] = paired.speedup.where(paired.matched)
    return paired


def time_sequences(path, schedule, trials, stop):
    jobs = [(r.nu, r.design_seed, r.label, r.method, r.m, stop, trials)
            for r in schedule.itertuples()]
    np.random.default_rng(base.seed(STREAM, "order")).shuffle(jobs)
    # One isolated case at a time, with no competing validation workers.
    rows = []
    with base.CTX.Pool(1, maxtasksperchild=1) as pool:
        for i, block in enumerate(pool.imap(sequence, jobs, chunksize=1), 1):
            rows.extend(block)
            pd.DataFrame(block).to_csv(path/"trials.csv", mode="a", index=False, header=i == 1)
            print(f"  sequence {i}/{len(jobs)}", flush=True)
    paired = timing_table(pd.DataFrame(rows), schedule, len(trials), stop)
    base.save(path/"paired.csv", paired)
    summary = paired.groupby(["nu", "label", "m", "draws"]).agg(
        designs=("speedup", "size"), matched=("matched", "sum"),
        total_s=("cumulative_s", "median"), speedup=("speedup", "median"),
        matched_speedup=("matched_speedup", "median"),
        matched_wins=("matched_speedup", lambda s: int((s > 1).sum()))).reset_index()
    return base.save(path/"summary.csv", summary)


def report(root, accuracy, summary, elapsed, extra):
    def block(frame):
        return "\n```\n"+frame.to_string(index=False, float_format=lambda x: f"{x:.5g}")+"\n```\n"
    text = ["# Sequential GP sampling at n = 8192\n",
            "Each sequence includes setup once. Speedup is paired Cholesky time divided "
            "by method time. Values above one favour the method. The implementation "
            "caches frequencies and amplitudes or an exact factor. All times are seconds.\n"]
    if extra:
        text.append("One optional ordinary timing task. Its paired baseline is local to "
                    "this task. For accuracy and five-trial medians use the collector.\n")
    else:
        text.append("## Accuracy\n\nThe TV target is 0.10 per draw on each fixed design. "
                    "Each iid rule uses 60 independent maps. Confirmation requires a "
                    "one-sided 95% lower bound of 0.95, hence all 60 must pass. "
                    "Each deterministic grid is checked once. Exact methods are references. "
                    "These are pointwise results. Joint TV across draws is untested.\n")
        text.append(block(accuracy.groupby(["nu", "label", "m", "status"]).size()
                          .reset_index(name="designs")))
        text.append("[Accuracy by design](N_validation/accuracy.csv) · "
                    "[TV details for the full rule](N_validation/direct_summary.csv)\n")
        text.append("## Sequential draws\n\nThe main timing table covers the original "
                    "large-size methods and half budgets. The additional ordinary "
                    "timing array is separate. Use matched_speedup only with all "
                    "three designs matched. See paired.csv for each individual design.\n")
    text.append(block(summary[summary.draws.isin([1, 2, 5, 6, 7, 10, 20, 31, 32])]))
    text.append("[All draw counts](O_sequences/summary.csv) · "
                "[Paired times](O_sequences/paired.csv) · [Trials](O_sequences/trials.csv)\n")
    text.append(block(pd.DataFrame(elapsed)))
    (root/"REPORT.md").write_text("\n".join(text), encoding="utf-8")


def collect(main, array):
    """Join the optional five repeats per design to the validation outcomes."""
    accuracy = pd.read_csv(main/"N_validation"/"accuracy.csv")
    selected = accuracy[accuracy.label.isin(["ordinary", "cholesky"])]
    raw = []
    for i in range(len(DESIGNS)*TRIALS):
        task = array/f"task-{i}"
        if (task/"STATUS").read_text().strip() != "COMPLETE":
            raise RuntimeError(f"Unfinished task {i}")
        t = pd.read_csv(task/"O_sequences"/"trials.csv")
        if not t.design_seed.eq(DESIGNS[i//TRIALS]).all() or not t.trial.eq(i%TRIALS).all():
            raise RuntimeError(f"Unexpected array index {i}")
        raw.append(t)
    paired = timing_table(pd.concat(raw, ignore_index=True), selected, TRIALS, 2)
    base.save(array/"paired.csv", paired)
    print(paired[paired.label == "ordinary"].to_string(index=False))


def main(root, extra):
    base.CTX = mp.get_context("fork")
    schedule = plan()
    workers = min(9, base.CPUS)
    base.CAP = max(t[1] for t in EXPECTED.values())  # isolated from the original drivers
    trials, stop = tuple(range(TRIALS)), DRAWS
    if extra:
        index = int(os.environ["SLURM_ARRAY_TASK_ID"])
        if not 0 <= index < len(DESIGNS)*TRIALS:
            raise ValueError("Expected array indices 0-14")
        ds = DESIGNS[index//TRIALS]
        schedule = schedule.loc[(schedule.design_seed == ds) &
                                schedule.label.isin(["ordinary", "cholesky"])].copy()
        trials, stop = (index % TRIALS,), 2
        schedule["draws_per_trial"] = stop
        schedule["timing_job"] = "optional array"
    base.save(root/"schedule.csv", schedule)
    meta = dict(job=os.environ["SLURM_JOB_ID"], host=platform.node(), python=sys.version,
                numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__,
                source_job="20966120", master=base.MASTER, stream=STREAM,
                designs=DESIGNS, eps=EPS, noise_variance=.01, ell=1., workers=workers,
                maps_per_iid_case=0 if extra else REPS, timing_trials=trials, draws=stop)
    (root/"manifest.json").write_text(json.dumps(meta, indent=2))
    elapsed = []
    if extra:
        accuracy = schedule.copy()
        accuracy["status"] = np.where(accuracy.label == "cholesky", "exact", "see main job")
        accuracy["matched"] = accuracy.label == "cholesky"
        timed = accuracy
    else:
        path = root/"N_validation"
        path.mkdir()
        start = time.perf_counter()
        accuracy = validate(path, schedule, workers)
        elapsed.append(dict(stage=path.name, seconds=time.perf_counter()-start))
        base.save(root/"stage_times.csv", elapsed)
        timed = accuracy[accuracy.timing_job == "main"]
    path = root/"O_sequences"
    path.mkdir()
    start = time.perf_counter()
    summary = time_sequences(path, timed, trials, stop)
    elapsed.append(dict(stage=path.name, seconds=time.perf_counter()-start))
    base.save(root/"stage_times.csv", elapsed)
    report(root, accuracy, summary, elapsed, extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, nargs="?")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--ordinary-times", action="store_true")
    modes.add_argument("--collect", type=Path, nargs=2, metavar=("MAIN_JOB", "ARRAY_DIR"))
    args = parser.parse_args()
    if args.plan:
        print(plan().to_string(index=False))
    elif args.collect:
        collect(*args.collect)
    elif not args.output_dir or "SLURM_JOB_ID" not in os.environ:
        parser.error("Submit run_8192.sh with sbatch, or use --plan.")
    else:
        main(args.output_dir, args.ordinary_times)
