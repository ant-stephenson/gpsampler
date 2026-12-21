"""End-to-end checks of the published experiment counts and checkpoints."""

import json

import numpy as np
import pandas as pd
import pytest

from gpsampler import DirectProposal, TVIntegrationError
from sweeps import fourier


def options(out, experiment, *args):
    return fourier.parse_args([experiment, "--outdir", str(out), "--n", "12",
                               "--ell", "0.4", "--design-seeds", "7", "9", *args])


def read(out, name="trials"):
    return pd.read_csv(out / (name + ".csv"), float_precision="round_trip")


@pytest.mark.parametrize("experiment", ["variance", "tv"])
def test_resume_requires_same_manifest_and_intact_data(tmp_path, experiment):
    args = options(tmp_path, experiment, *(
        ["--n-freq", "30"] if experiment == "variance" else ["--m", "64", "--replicates", "2"]))
    fourier.run(args)
    before = [p.read_bytes() for p in (tmp_path / "summary.csv", tmp_path / "trials.csv")]
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["settings"]["nu"] == [1.5, "inf"]
    assert manifest["settings"]["design"] == "gaussian"
    assert manifest["settings"]["input_var"] == 1
    assert len(manifest["source_sha256"]) == 64
    with pytest.raises(FileExistsError):
        fourier.run(args)
    args.resume = True
    args.seed = 1
    with pytest.raises(ValueError, match="settings"):
        fourier.run(args)
    args.seed = 0
    parts = list((tmp_path / "designs").glob("*.csv"))
    parts[0].unlink()  # unfinished case after interruption
    (tmp_path / "designs" / "unrequested.csv").write_text("corrupt")
    fourier.run(args)
    assert before == [p.read_bytes() for p in (tmp_path / "summary.csv", tmp_path / "trials.csv")]
    parts[1].write_bytes(parts[1].read_bytes().replace(b"ordinary", b"radial"))
    with pytest.raises(ValueError, match="checksum"):
        fourier.run(args)


def test_matched_designs_and_replicates(tmp_path):
    args = options(tmp_path, "variance", "--n-freq", "32", "--replicates", "2", "--input-var", "2")
    fourier.run(args)
    trials = read(tmp_path)
    summary = read(tmp_path, "summary")
    assert len(summary) == 8 and (summary.designs == 2).all()
    assert len(trials) == 32 and trials.setup_seed.is_unique
    assert trials[trials.method == "nystrom"].sketch_seed.nunique() == 8
    assert (trials.v_over_r2 >= 0.5 - trials.h / trials.r**2).all()
    assert (summary[summary.method == "nystrom"].sketch_failures == 0).all()
    for seed in [7, 9]:
        x = np.random.default_rng(seed).standard_normal((12, 1)) * np.sqrt(2)
        K = np.exp(-0.5 * ((x - x.T) / 0.4)**2)
        H = np.linalg.solve(K + 0.01 * np.eye(12), K)
        section = trials[(trials.design_seed == seed) & np.isinf(trials.nu)]
        np.testing.assert_allclose(section.r, np.trace(H))
        np.testing.assert_allclose(section.h, np.trace(H @ H))
        assert set(section.method) == {"ordinary", "inflated", "oracle", "nystrom"}


def test_tv_is_per_design_and_budget(tmp_path):
    args = options(tmp_path, "tv", "--nu", "1.5", "--replicates", "3", "--m", "12", "150",
                   "--eps", "0.1", "0.2", "--design", "uniform")
    fourier.run(args)
    trials, summary = read(tmp_path), read(tmp_path, "summary")
    assert len(trials) == 24 and trials.setup_seed.is_unique
    assert (trials.D == 2 * trials.m).all()
    assert len(summary) == 16 and (summary.R == 3).all()
    assert (summary.unresolved_count == 0).all()
    assert (summary.pass_count + summary.fail_count == 3).all()
    assert not summary.certified.any()
    assert set(summary.design_seed) == {7, 9}
    assert (trials.design == "uniform").all()
    args.methods.reverse()
    args.outdir = tmp_path / "reverse"
    fourier.run(args)
    pd.testing.assert_frame_equal(trials.set_index("setup_seed").sort_index(),
                                  read(args.outdir).set_index("setup_seed").sort_index())


def test_failure_is_recorded_for_every_tolerance(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise TVIntegrationError("failed to converge")

    monkeypatch.setattr(fourier, "gaussian_bayes_error", fail)
    args = options(tmp_path, "tv", "--nu", "inf", "--m", "10", "--replicates", "2",
                   "--eps", "0.1", "0.9")
    fourier.run(args)
    raw, summary = read(tmp_path), read(tmp_path, "summary")
    assert raw.tv.isna().all() and (raw.error == "failed to converge").all()
    assert (summary.status == "unresolved").all()
    assert (summary.unresolved_count == summary.R).all()


@pytest.mark.parametrize("nu,method", [(1.5, "radial"), (np.inf, "inflated")])
def test_blocked_covariance_includes_noise(nu, method):
    x = np.random.default_rng(0).normal(size=(6, 2))
    proposal = DirectProposal(x, 0.8, 0.2, nu, method)
    omega, lw = proposal.draw(41, np.random.default_rng(713))
    phase = x @ omega.T
    amplitude = np.sqrt(np.exp(lw) / 41)
    Phi = np.hstack([np.cos(phase) * amplitude, np.sin(phase) * amplitude])
    cov = fourier.realised_covariance(x, proposal, 41, np.random.default_rng(713), 7)
    np.testing.assert_allclose(cov, Phi @ Phi.T + 0.2 * np.eye(6), atol=1e-14)


@pytest.mark.parametrize("bad", [
    ["--m", "0"], ["--m", "8", "8"], ["--tol", "0"], ["--nu", "inf", "--methods", "radial"],
    ["--eps", "1"], ["--design", "uniform", "--input-var", "2"], ["--design-seeds", "1", "1"]
])
def test_invalid_grid(tmp_path, bad):
    with pytest.raises(SystemExit):
        options(tmp_path, "tv", *bad)
