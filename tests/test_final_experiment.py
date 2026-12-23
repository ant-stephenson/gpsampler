"""Small synthetic checks. No cluster allocation or large GP run."""
from contextlib import nullcontext
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sweeps import run_final as r, final_report as report


def test_frozen_plan():
    ids = set()
    for ds in r.DESIGNS:
        plan, timing = r.schedule(ds)
        assert len(plan)==16 and plan.maps.sum()==1600
        assert plan.cache_gib.max()<24
        assert set(plan.m0)=={4183,20151,96885}
        assert set(plan.scale[plan.nu==np.inf])=={1,2,4,5,6,8,16,32}
        assert (plan.m==plan.m0*plan.scale).all()
        assert len(timing)==70
        for g in plan.itertuples():
            ids.update(r.seed(r.STREAM,"tv",g.n,g.nu,ds,g.method,g.m,i) for i in range(100))
    assert len(ids)==4800


def test_one_real_spectrum_and_restore(tmp_path):
    plan,_ = r.schedule(3101,True)
    job = r.chunks(plan.iloc[:1],tmp_path,True)[0]
    r.validate_chunk(job)
    frame = r.read_chunks([job])
    assert len(frame)==64 and frame.map_seed.nunique()==2
    assert np.isfinite(frame.tv).all()
    assert (frame.groupby("map_seed").tv.diff().dropna()>=-1e-8).all()
    with np.load(job[-1]) as f:
        for i,lam in enumerate(f["eigenvalues"]):
            result = r.joint_tv(lam,8)
            assert frame.query("map_index == @i and k == 8").tv.iloc[0]==pytest.approx(result["tv"])


def test_classification_and_incomplete_data():
    data = []
    for k, errors in [(1,1),(2,2),(3,25)]:
        for i in range(100):
            data.append(dict(n=8192,nu=1.5,design_seed=3101,method="radial",m=100,m0=100,
                scale=1,k=k,maps=100,map_seed=i,map_index=i,tv=.11 if i<errors else .08,
                tv_err=1e-6))
    raw = pd.DataFrame(data)
    assert report.summarize_tv(raw).status.tolist()==["confirmed","inconclusive","rejected"]
    with pytest.raises(ValueError):
        report.summarize_tv(raw.iloc[:-1])
    raw.loc[0,"tv"] = .1000001
    assert report.summarize_tv(raw).status.iloc[0]=="unresolved"


class _Pool:
    imap = staticmethod(lambda fn, jobs, chunksize=1: map(fn, jobs))
    imap_unordered = staticmethod(map)


def test_three_task_pipeline(tmp_path,monkeypatch):
    # Replace Slurm and worker processes. Keep all timings on tiny input arrays.
    # Fabricate two-map spectra for the report plumbing only.
    root=tmp_path/"job-400"
    monkeypatch.setattr(r.mp,"get_context",lambda *_:SimpleNamespace(
        Pool=lambda *a,**kw:nullcontext(_Pool())))
    monkeypatch.setitem(sys.modules,"resource",SimpleNamespace(RUSAGE_SELF=0,
        getrusage=lambda _:SimpleNamespace(ru_maxrss=1024)))
    monkeypatch.setattr(r.time,"sleep",lambda *_:None)
    monkeypatch.setattr(r,"eval_spectrum",lambda A,Ah,fast:
        (np.ones(len(A)), np.tile([.05,1e-6],(32,1))))
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID","400")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK","1")
    for i in range(3):
        monkeypatch.setenv("SLURM_ARRAY_TASK_ID",str(i))
        monkeypatch.setenv("SLURM_JOB_ID",str(400+i))
        folder=root/f"task-{i}"
        folder.mkdir(parents=True)
        (folder/"source.sha256").write_text("fixture")
        r.run(root,True,None)
    assert (root/"STATUS").read_text().strip()=="COMPLETE"
    assert "SMOKE TEST" in (root/"REPORT.md").read_text(encoding="utf8")
    primary = report.read(root/"matched_cost.csv")
    # Even two perfect maps do not confirm 95% reliability.
    assert len(primary)==64 and primary.matched_speedup.isna().all()
    assert len(report.read(root/"primary.csv"))==48
    p=report.read(root/"paired.csv")
    assert (p.chol_s>0).all()
    assert set(p.path)=={"cached","streaming","blocked","cholesky"}
    assert (p.loc[p.path=="cholesky","speedup"]==1).all()

    # Feed selective accuracy outcomes into the actual timing join.
    t=pd.concat([report.read(root/"task-0"/d/"trials.csv") for d in
                 ("Q_sequential","R_batch")],ignore_index=True)
    tv=report.read(root/"task-0"/"P_joint_tv"/"summary.csv")
    tv.loc[(tv.k==tv.scale),"status"]="confirmed"
    timed=report.time_summary(t,tv,2)
    assert timed[timed.budget=="linear"].matched.all()
    assert not timed[timed.budget=="fixed"].matched.any()
    with pytest.raises(ValueError):
        report.time_summary(t.iloc[:-1],tv,2)

    # A compatible restart can reuse every completed validation chunk.
    new=tmp_path/"job-500"
    dest=new/"task-2"
    dest.mkdir(parents=True)
    (dest/"source.sha256").write_text("fixture")
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID","500")
    monkeypatch.setattr(r,"validate_chunk",lambda *_:pytest.fail("recomputed a checkpoint"))
    r.run(new,True,400)
    assert (dest/"STATUS").read_text().strip()=="COMPLETE"
