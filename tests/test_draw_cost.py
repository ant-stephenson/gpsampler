"""Accuracy, timing separation and eligibility checks for the P1 benchmark."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gpsampler.samplers.direct import sample_direct_from_x
from sweeps import draw_cost


def test_markov_covariance_unsorted_duplicates_and_small_steps():
    # The columns of the linear map from independent innovations to output
    # give its exact covariance without simulation error.
    x = np.array([1., -.5, 1.00000001, -.5, 4., .08])[:, None]
    n, ell = len(x), .7
    setup = draw_cost._markov_setup(x, ell)
    transform = np.array([
        draw_cost._add_markov(*setup, u.reshape(n, 2), np.zeros(n)) for u in np.eye(2*n)
    ])
    h = np.sqrt(3) * np.abs(x - x.T) / ell
    np.testing.assert_allclose(transform.T @ transform, (1+h)*np.exp(-h), atol=2e-15)


@pytest.mark.parametrize("nu", [1.5, np.inf])
def test_cholesky_target_includes_observation_variance(nu):
    x = np.array([[2., 1.], [1., 2.], [2., 1.]])
    r = np.linalg.norm(x[:, None] - x[None, :], axis=2) / 0.4
    if np.isfinite(nu):
        expected = (1 + np.sqrt(3)*r)*np.exp(-np.sqrt(3)*r)
    else:
        expected = np.exp(-0.5*r**2)
    L = draw_cost._cholesky_setup(x, .4, .03, nu)
    np.testing.assert_allclose(L @ L.T, expected + .03*np.eye(3), atol=1e-14)


@pytest.mark.parametrize("nu,method", [(1.5, "ordinary"), (1.5, "radial"),
                                       (1.5, "radial_scaled"), (np.inf, "inflated")])
def test_reusing_frequencies_matches_streamed_draw(nu, method):
    x = np.random.default_rng(21).standard_normal((13, 1))
    c = SimpleNamespace(n=len(x), nu=nu, method=method, ell=.25, noise_var=.04, m=37)
    setup = draw_cost._prepare(x, c, np.random.default_rng(31))
    for seed in [11, 12]:
        cached = draw_cost._draw(x, c, np.random.default_rng(seed), 9, setup)
        expected, _ = sample_direct_from_x(x, c.ell, c.noise_var, c.nu, method, c.m,
                                          np.random.default_rng(31), 9,
                                          response_rng=np.random.default_rng(seed))
        np.testing.assert_allclose(cached, expected, atol=1e-12)


def test_only_certified_and_unique_cases_timed(tmp_path):
    inp, out = tmp_path / "budgets.csv", tmp_path / "cost"
    base = dict(n=12, d=1, design_seed=4, nu=1.5, ell=.5, noise_var=.01,
                method="radial", m=64, eps=.1, status="certified")
    rows = [base, base, dict(base, eps=.2), dict(base, status="failed", m=16),
            dict(base, method="ordinary", status="unresolved", m=None),
            dict(base, nu=np.inf, method="inflated", eps=.2, m=128)]
    pd.DataFrame(rows).to_csv(inp, index=False)
    args = [str(inp), "--outdir", str(out), "--repeats", "3", "--reuse"]
    draw_cost.main(args)
    summary = pd.read_csv(out / "summary.csv")
    trials = pd.read_csv(out / "trials.csv")
    cfg = json.loads((out / "manifest.json").read_text())
    assert cfg["settings"]["repeats"] == 3 and cfg["settings"]["reuse"]
    assert all(row["num_threads"] == 1 for row in cfg["blas"])
    assert trials.case_id.nunique() == 5  # 2 Fourier, 2 Cholesky, 1 Markov
    assert set(summary.method) == {"radial", "inflated", "cholesky", "markov"}
    assert (summary[summary.method == "radial"].m == 64).all()
    assert len(summary) == 16 and len(trials) == 30
    assert trials.draw_seed.is_unique and (summary.peak_alloc_bytes > 0).all()
    assert (summary[summary["mode"] == "fresh"].retained_bytes == 0).all()
    assert (summary[summary["mode"] == "reuse"].retained_bytes > 0).all()
    for r in summary.itertuples():
        group = trials[(trials.case_id == r.case_id) & (trials["mode"] == r.mode)]
        assert r.median_ms == pytest.approx(group.ms.median())
        assert r.iqr_ms == pytest.approx(group.ms.quantile(.75) - group.ms.quantile(.25))
    with pytest.raises(FileExistsError):
        draw_cost.main(args)


def test_no_certifications(tmp_path):
    inp = tmp_path / "budgets.csv"
    cols = draw_cost.CASE + ["eps", "status"]
    pd.DataFrame([[2, 1, 5, 1.5, .1, .01, "radial", 8, .1, "failed"]],
                 columns=cols).to_csv(inp, index=False)
    with pytest.raises(ValueError, match="No certified"):
        draw_cost._cases(inp)
