"""Synthetic screens and fresh trials for the P1 budget plots."""

from itertools import product

import numpy as np
import pandas as pd
import pytest

from sweeps.budget_report import _load, _normalise, main


def example(path, large=False):
    summary, budgets = [], []
    groups = [(1.5, "ordinary"), (1.5, "radial"), (1.5, "radial_scaled"),
              (np.inf, "inflated"), (np.inf, "ordinary")]
    for (nu, method), ell, n, eps in product(
            groups, [0.1, 1.] if large else [0.1], [64, 128, 256] if large else [64], [.1, .2]):
        if method == "radial_scaled" and ell == 1.:
            continue
        common = dict(d=1, design_seed=101, nu=nu, ell=ell, method=method, eps=eps,
                      n=n, r=np.sqrt(n), h=np.sqrt(n)-1., noise_var=.01)
        trial = dict(common, alpha=.05, delta=.05)
        top = 17
        middle = {"ordinary": 15, "radial": 19, "radial_scaled": 10, "inflated": 13}[method]
        middle += int(np.log2(n/64)) - (2 if eps == .2 else 0) - (7 if ell == 1 else 0)
        first = None
        for power in range(max(6, min(12, middle - 2)), top+1):
            count = int(np.clip(10 + 7*(power-middle), 0, 20))
            p = count/20
            m = 2**power
            summary.append(dict(trial, stage="screen", m=m, R=20, pass_count=count,
                                pass_rate=p, cp_lower=max(p-.15, 0), cp_lo=max(p-.2, 0),
                                cp_hi=min(p+.2, 1), status="insufficient_evidence"))
            if count >= 19 and first is None:
                first = m
        screen = dict(common, screen_max_m=2**top, screen_first_pass_m=first)
        if first is None:
            budgets.append(dict(screen, m=np.nan, status="right_censored"))
            continue
        status = "insufficient_evidence" if method == "radial_scaled" else "certified"
        p = 1. if status == "certified" else .97
        shared = dict(pass_count=round(p*100), R=100, cp_lower=p-.035, m=first, status=status)
        summary.append(dict(trial, **shared, stage="confirm", pass_rate=p, cp_lo=p-.05, cp_hi=1.))
        budgets.append(dict(screen, **shared))
    pd.DataFrame(summary).to_csv(path/"summary.csv", index=False)
    pd.DataFrame(budgets).to_csv(path/"budgets.csv", index=False)


def test_normalisation_keeps_censored_budgets_separate(tmp_path):
    example(tmp_path)
    _, _, budgets = _load(tmp_path)
    data = _normalise(budgets)
    assert len(data) == 10
    ordinary = data[data.method == "ordinary"]
    mat = ordinary[ordinary.nu == 1.5]
    np.testing.assert_allclose(mat.normalised_m, mat.m * mat.eps**2 / (mat.n * mat.r))
    assert ordinary[np.isinf(ordinary.nu)].normalised_m.isna().all()
    direct = data[data.method == "inflated"]
    np.testing.assert_allclose(direct.normalised_m, direct.m * direct.eps**2 / direct.r**2)
    capped = data[data.method == "radial"]
    assert capped.normalised_m.isna().all()
    assert (capped.screen_bracket == "right_censored").all()
    np.testing.assert_allclose(capped.normalised_censor_m, 2**17 * capped.eps**2 / capped.r**2)
    assert data[data.status != "certified"].normalised_certified_m.isna().all()


def test_report_uses_selected_confirmations_only(tmp_path):
    example(tmp_path)
    summary = pd.read_csv(tmp_path/"summary.csv")
    incidental = summary[summary.stage == "confirm"].iloc[0].copy()
    incidental.m *= 4
    summary.loc[len(summary)] = incidental
    summary.to_csv(tmp_path/"summary.csv", index=False)
    _, chosen, budgets = _load(tmp_path)
    assert len(chosen) == budgets.m.count()
    main([str(tmp_path)])
    out = tmp_path/"report"
    assert (out/"normalised-budgets.csv").exists()
    assert len(list(out.glob("curves-*.png"))) == 2
    assert (out/"scaling-seed101.pdf").read_bytes().startswith(b"%PDF")


def test_report_rejects_changed_status_and_incomplete_screen(tmp_path):
    example(tmp_path)
    file = tmp_path/"summary.csv"
    raw = pd.read_csv(file)
    raw[raw.stage != "confirm"].to_csv(file, index=False)
    with pytest.raises(ValueError, match="confirmation"):
        _load(tmp_path)
    raw[raw.m < 2**17].to_csv(file, index=False)
    with pytest.raises(ValueError, match="Screen grid"):
        _load(tmp_path)
