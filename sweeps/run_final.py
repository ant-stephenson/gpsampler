"""Run with sbatch run_final.sh. No simulation is required for --plan or --collect."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import shutil
import sys
import time
from itertools import product

import numpy as np
import pandas as pd
import scipy
from threadpoolctl import threadpool_info

from gpsampler.bayes_validation import gaussian_bayes_error, joint_tv, TVIntegrationError
from .fast_cov import CosineGrid
from .final_sampling import BLOCK, STREAM, benchmark, check_paths, frequencies, seed, target_1d
from .final_report import collect, summarize_tv, time_summary
from .joint_tv import save

DESIGNS = (3101, 3102, 3103)
# Pairs (not real columns) frozen in job 20995590. A multiplier of one
# supplies both the baseline and the fixed-map control at every length.
RULES = {math.inf: ("inflated", 4183, (1, 2, 4, 5, 6, 8, 16, 32)),
         2.5: ("radial", 20151, (1, 2, 3, 4, 6, 8)),
         1.5: ("radial", 96885, (1, 2))}
EPS = .10
MARGIN = 1e-6
MAX_K = 32


def schedule(ds, smoke=False):
    n, reps, trials = (48, 2, 2) if smoke else (8192, 100, 5)
    records, jobs = [], []
    for nu, (law, full, targets) in RULES.items():
        m0 = 37 if smoke else full
        batch_k = tuple(sorted(set(targets) | {1, 2, 4, 8, 16, 32}))
        for scale in targets:
            m = m0*scale
            records.append(dict(n=n, nu=nu, design_seed=ds, method=law,
                                m0=m0, scale=scale, m=m, D=2*m, maps=reps,
                                cache_gib=n*2*m*8/2**30))
            for path, mode in (("streaming", "sequential"), ("cached", "sequential"),
                               ("blocked", "batch"), ("cached", "batch")):
                if mode == "sequential":
                    ks = tuple(range(1, 1+(MAX_K if scale==1 else scale)))
                else:
                    ks = batch_k if scale==1 else (scale,)
                jobs.append((n, nu, ds, law, m, path, mode, ks, trials))
        for mode, ks in (("sequential", tuple(range(1,MAX_K+1))), ("batch",batch_k)):
            jobs.append((n, nu, ds, "cholesky", 0, "cholesky", mode, ks, trials))
    np.random.default_rng(seed(STREAM,"schedule",ds)).shuffle(jobs)
    return pd.DataFrame(records), jobs


def eval_spectrum(A, Ah, fast):
    ref = gaussian_bayes_error(A, Ah, tol=1e-9 if fast else 1e-10)
    lam = ref["lambdas"]
    if not np.isfinite(lam).all() or np.any(lam <= 0):
        raise ArithmeticError("Invalid generalised eigenvalues")
    rows = []
    previous = 0.
    for k in range(1, MAX_K+1):
        v = joint_tv(lam, k, tol=1e-9 if fast else 1e-10)
        tv, err = v["tv"], v["tv_err"]
        if not (np.isfinite(tv) and 0<=tv<=1 and np.isfinite(err) and err>=0):
            raise ArithmeticError("Nonfinite TV or error")
        if k==1 and abs(tv-ref["tv"]) > err+ref["tv_err"]+1e-8:
            raise ArithmeticError("One-draw TV disagrees with the reference")
        # Check product affinity bounds and monotonicity on the same map.
        lower = -np.expm1(-k*v["b"])
        upper = np.sqrt(-np.expm1(-2*k*v["b"]))
        if tv+err+1e-8 < max(previous,lower) or tv-err-1e-8 > upper:
            raise ArithmeticError("Inconsistent joint TV")
        previous = max(previous,tv-err)
        rows.append((tv,err+(MARGIN if fast else 0.)))
    return lam, np.asarray(rows)


def validate_chunk(job):
    """One spectrum per fresh map. Persist a restartable group of ten maps."""
    case, start, stop, dest = job
    n, nu, ds, m = (case[key] for key in ("n","nu","design_seed","m"))
    x = np.random.default_rng(ds).standard_normal((n, 1))
    A = target_1d(x, nu)
    grid = CosineGrid(x, 131072)
    spectra, results, seeds, explicit, times, notes = [], [], [], [], [], []
    errors = (TVIntegrationError, np.linalg.LinAlgError, ArithmeticError, ValueError)
    for rep in range(start, stop):
        begin = time.perf_counter()
        sid = seed(STREAM, "tv", n, nu, ds, case["method"], m, rep)
        w, amp = frequencies(x, nu, case["method"], m, np.random.default_rng(sid))
        fast, note = True, ""
        try:
            lam, values = eval_spectrum(A, grid.covariance(w, amp, .01), True)
            if np.any(abs(values[:,0]-EPS)<=values[:,1]):
                fast, note = False, "borderline"
        except errors as exc:
            fast, note = False, str(exc)
        if not fast:
            # Reuse the actual map. Never redraw a difficult setup.
            Ah = np.zeros_like(A)
            for i in range(0, m, BLOCK):
                idx = slice(i, i+BLOCK)
                phase = x @ w[idx].T
                for trig in (np.cos, np.sin):
                    block = trig(phase)*amp[idx]
                    Ah += block @ block.T
            Ah.flat[::n+1] += .01
            try:
                lam, values = eval_spectrum(A, Ah, False)
            except errors as exc:
                # Preserve the map in the denominator, with unresolved decisions.
                note += " / explicit: "+str(exc)
                lam = np.full(n,np.nan)
                values = np.full((MAX_K,2),np.nan)
            del Ah
        spectra.append(lam)
        results.append(values)
        seeds.append(sid)
        explicit.append(not fast)
        notes.append(note)
        times.append(time.perf_counter()-begin)
    tmp = dest.with_suffix(".partial.npz")
    np.savez(tmp, eigenvalues=spectra, tv_and_err=results, seeds=seeds, explicit=explicit,
             seconds=times, note=notes, start=start, m=m, design_seed=ds, nu=nu)
    tmp.replace(dest)
    return dest.name


def chunks(schedule, directory, smoke):
    jobs = []
    for record in schedule.to_dict("records"):
        size = 2 if smoke else 10
        for start in range(0, record["maps"], size):
            name = f"nu{record['nu']}_m{record['m']}_i{start}.npz"
            jobs.append((record,start,min(start+size,record['maps']),directory/name))
    return jobs


def read_chunks(jobs):
    frames = []
    for case,start,stop,file in jobs:
        expected = [seed(STREAM,"tv",case["n"],case["nu"],case["design_seed"],
                         case["method"],case["m"],i) for i in range(start,stop)]
        with np.load(file, allow_pickle=False) as a:
            if (not np.array_equal(a["seeds"],expected) or
                    a["eigenvalues"].shape != (stop-start,case["n"]) or
                    a["tv_and_err"].shape != (stop-start,MAX_K,2)):
                raise ValueError(f"Invalid checkpoint {file}")
            values = a["tv_and_err"].reshape(-1,2)
            frame = pd.DataFrame(dict(**case, map_index=np.repeat(np.arange(start,stop),MAX_K),
                         map_seed=np.repeat(a["seeds"],MAX_K),
                         k=np.tile(np.arange(1, MAX_K+1),stop-start),
                         tv=values[:,0],tv_err=values[:,1],
                         explicit=np.repeat(a["explicit"],MAX_K),
                         note=np.repeat(a["note"],MAX_K),
                         map_seconds=np.repeat(a["seconds"],MAX_K)))
            frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    if data.duplicated(["map_seed","k"]).any():
        raise RuntimeError("Repeated map seed")
    return data


def run(root, smoke, resume):
    task = int(os.environ["SLURM_ARRAY_TASK_ID"])
    if task not in range(len(DESIGNS)):
        raise ValueError("Use array indices 0-2")
    ds = DESIGNS[task]
    folder = root/f"task-{task}"
    P = folder/"P_joint_tv"
    spectra = P/"spectra"
    spectra.mkdir(parents=True)
    workers = min(8,int(os.environ["SLURM_CPUS_PER_TASK"]))
    config, timing = schedule(ds,smoke)
    save(folder/"schedule.csv",config)
    save(folder/"timing_plan.csv",[dict(n=n,nu=nu,design_seed=ds,method=method,m=m,path=path,
        mode=mode,draws=" ".join(map(str,ks)),trials=reps)
        for n,nu,ds,method,m,path,mode,ks,reps in timing])
    digest = hashlib.sha256((folder/"source.sha256").read_bytes()).hexdigest()
    info = dict(source=digest,stream=STREAM,task=task,design_seed=ds,smoke=smoke,
                job=os.environ["SLURM_JOB_ID"],array=os.environ["SLURM_ARRAY_JOB_ID"],
                resume=resume,workers=workers,host=platform.node(),cpu=platform.processor(),
                python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
                pandas=pd.__version__,threads=threadpool_info(),block_size=BLOCK,
                eps=EPS,noise_variance=.01,signal_variance=1.,lengthscale=1.,max_k=MAX_K,
                numerical_margin=MARGIN,calibration_job="20995590")
    (folder/"manifest.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    for nu,(method,_,_) in RULES.items():
        check_paths(nu,method)
    print("Small-matrix covariance and output checks passed.")
    ctx = mp.get_context("fork")
    elapsed = []
    start = time.perf_counter()
    units = chunks(config,spectra,smoke)
    if resume is not None:
        old = root.parent/f"job-{resume}"/folder.name
        prior = json.loads((old/"manifest.json").read_text(encoding="utf-8"))
        if any(prior[f]!=info[f] for f in ("source","smoke","stream","design_seed")):
            raise RuntimeError("Incompatible validation checkpoints")
        for *_,dest in units:
            src = old/P.name/"spectra"/dest.name
            if src.is_file():
                shutil.copyfile(src,dest)
    remaining = [job for job in units if not job[-1].exists()]
    np.random.default_rng(seed(STREAM,"chunks",ds)).shuffle(remaining)
    print(f"P: {len(remaining)} of {len(units)} validation chunks to compute")
    if remaining:
        with ctx.Pool(workers) as pool:
            for i,filename in enumerate(pool.imap_unordered(validate_chunk,remaining),1):
                print(f"  {i}/{len(remaining)} {filename}",flush=True)
    data = read_chunks(units)
    save(P/"maps.csv",data)
    tv = summarize_tv(data)
    save(P/"summary.csv",tv)
    save(P/"primary.csv",tv[tv.k==tv.scale])
    elapsed.append(dict(stage=P.name,seconds=time.perf_counter()-start))
    save(folder/"stage_times.csv",elapsed)

    # Interleave Q and R in a reproducibly shuffled order to reduce drift.
    # A separate worker per case makes peak RSS comparable within a task.
    sub = {"sequential":folder/"Q_sequential", "batch":folder/"R_batch"}
    for path in sub.values():
        path.mkdir()
    start = time.perf_counter()
    trials = []
    with ctx.Pool(1,maxtasksperchild=1) as pool:
        for i,rows in enumerate(pool.imap(benchmark,timing,chunksize=1),1):
            dest = sub[rows[0]["mode"]]/"trials.csv"
            pd.DataFrame(rows).to_csv(dest,mode="a",index=False,header=not dest.exists())
            trials.extend(rows)
            print(f"  Q/R {i}/{len(timing)} {rows[0]['path']} m={rows[0]['m']}",flush=True)
    raw = pd.DataFrame(trials)
    if len(raw)!=sum(len(job[-2])*job[-1] for job in timing):
        raise RuntimeError("Incomplete timing schedule")
    paired = time_summary(raw,tv,int(timing[0][-1]))
    for mode,path in sub.items():
        save(path/"paired.csv",paired[paired["mode"]==mode])
    elapsed.append(dict(stage="Q_and_R",seconds=time.perf_counter()-start))
    save(folder/"stage_times.csv",elapsed)
    print("All local checks passed.")
    # Publish completion only after all task tables are closed.
    flag = folder/"STATUS.tmp"
    flag.write_text("COMPLETE\n")
    flag.replace(folder/"STATUS")
    # On a shared filesystem the last finisher builds the pooled report.
    # An atomic directory claim avoids duplicate simultaneous writers.
    for attempt in range(3):
        if all((root/f"task-{i}"/"STATUS").is_file() and
               (root/f"task-{i}"/"STATUS").read_text().strip()=="COMPLETE" for i in range(3)):
            try:
                (root/".collecting").mkdir()
            except FileExistsError:
                return
            try:
                collect(root)
            finally:
                (root/".collecting").rmdir()
            return
        time.sleep(2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path,nargs="?")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--collect", action="store_true")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--resume",type=int,metavar="ARRAY_ID")
    args = p.parse_args()
    if args.plan:
        plan,timings = schedule(DESIGNS[0],args.smoke)
        print(plan.drop(columns=["design_seed"]).to_string(index=False))
        print(f"Per design: {len(timings)} timing cases. Seeds: {DESIGNS}")
        print(f"Total: {3*plan.maps.sum()} maps, {3*plan.maps.sum()*MAX_K} joint TV values")
    elif not args.root:
        p.error("Use --plan, sbatch run_final.sh, or --collect results/final/job-ID")
    elif args.collect:
        collect(args.root)
    elif "SLURM_ARRAY_TASK_ID" not in os.environ:
        p.error("Use sbatch run_final.sh to run the experiment")
    else:
        run(args.root,args.smoke,args.resume)


if __name__ == "__main__":
    main()
