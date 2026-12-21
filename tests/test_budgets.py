"""Fixed-design budget selection, replay and covariance validation."""

import numpy as np
import pandas as pd
import pytest

from gpsampler import DirectProposal, gaussian_bayes_error
from sweeps import budgets
from sweeps.fast_cov import CosineGrid
from sweeps.fourier import realised_covariance
from sweeps.variance import VarianceDiagnostic


@pytest.mark.parametrize("nu,ell,method", [
    (1.5, 0.1, "radial"), (1.5, 0.1, "radial_scaled"),
    (1.5, 1., "ordinary"), (np.inf, 0.1, "inflated"),
    (np.inf, 1., "ordinary"), (np.inf, 1., "inflated")])
def test_cosine_grid_matches_dense(nu, ell, method):
    x = np.random.default_rng(20).normal(size=(32, 1))
    x[-1] = x[0]
    law = DirectProposal(x, ell, .01, nu, method)
    grid = CosineGrid(x, 16384)
    m = 2048
    omega, lw = law.draw(m, np.random.default_rng(5))
    approx = grid.covariance(omega, np.sqrt(np.exp(lw)/m), .01)
    direct = realised_covariance(x, law, m, np.random.default_rng(5), 37)
    np.testing.assert_allclose(approx, direct, atol=3e-13, rtol=0)
    a = VarianceDiagnostic(x, ell, .01, nu).K + .01*np.eye(len(x))
    assert abs(gaussian_bayes_error(a, approx)['tv'] -
               gaussian_bayes_error(a, direct)['tv']) < 1e-9


def test_exact_lattice_points_and_out_of_band_tail():
    x = np.array([[0.], [1.], [0.25]])
    grid = CosineGrid(x, 512)
    w = grid.step * np.array([[0.], [1.], [-10.5], [grid.limit], [grid.limit+1], [50000.]])
    amp = np.arange(1., len(w)+1) / 10
    target = .01 * np.eye(len(x))
    for f, a in zip(w[:, 0], amp):
        target += a**2 * np.cos((x-x.T)*f)
    np.testing.assert_allclose(grid.covariance(w, amp, .01), target, atol=5e-13)


def test_guard_recomputes_threshold(monkeypatch):
    x = np.array([[0.], [1.]])
    proposal = DirectProposal(x, 1., .01, np.inf, 'ordinary')
    calls = []
    def tv(a, b, tol):
        calls.append(tol)
        return {"tv": .1 + 1e-8, "tv_err": 1e-12}
    monkeypatch.setattr(budgets, 'gaussian_bayes_error', tv)
    row = budgets._trial(x, np.eye(len(x)), proposal, CosineGrid(x, 512), 4, 1)
    assert calls == [1e-9, 1e-10] and row['guard'] == 0
    assert row['tv_err'] == 1e-12


@pytest.mark.parametrize('rates,expected,first,prev', [
    ([0., .9, .94], None, None, None), ([.9, .95, 1.], 16, 8, 4),
    ([0., .5, 1.], 16, 16, 8), ([1., .95, .95], 8, 4, None)])
def test_selection_and_censoring(rates, expected, first, prev):
    m, meta = budgets._choice([{'m': 4*2**i, 'pass_rate': v} for i,v in enumerate(rates)])
    assert m == expected
    assert meta == dict(screen_first_pass_m=first, screen_prev_m=prev, screen_max_m=16)


def test_confirmation_streams_and_resume(tmp_path, monkeypatch):
    args = budgets.parse_args(['--outdir', str(tmp_path), '--screen', '3', '--confirm', '4'])
    (tmp_path/'cases').mkdir()
    monkeypatch.setattr(budgets, '_grid', lambda *a: [32, 64, 128])
    def fake(x, A, law, grid, m, seed):
        return dict(tv=.15 if m == 32 else .05, tv_err=0., error='')
    monkeypatch.setattr(budgets, '_trial', fake)
    case = (64, 1.5, .1, 'ordinary', 101)
    raw, stats, selected = budgets._case(args, case)
    assert len(raw) == 17 and raw.setup_seed.is_unique
    assert [r['m'] for r in selected] == [128, 64]
    assert all(r['R'] == 4 and r['pass_count'] == 4 for r in selected)
    assert all(r['status'] == 'insufficient_evidence' for r in selected)
    args.resume = True
    monkeypatch.setattr(budgets, '_trial', lambda *a: pytest.fail('unexpected resampling'))
    pd.testing.assert_frame_equal(raw, budgets._case(args, case)[0])
    checkpoint = next((tmp_path/'cases').glob('*screen.csv'))
    checkpoint.write_bytes(checkpoint.read_bytes()[:-10])
    with pytest.raises(ValueError, match='Corrupt'):
        budgets._case(args, case)
