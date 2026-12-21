import numpy as np
import pandas as pd
import pytest
from scipy.stats import f

from gpsampler.samplers.direct import DirectProposal
from sweeps.mechanism import (_case, _checkpoint, _estimate, _parse, _shell,
                              _stratified, _strata_se)
from sweeps.variance import VarianceDiagnostic


def _laws(diag):
    methods = ['ordinary', 'inflated'] if np.isinf(diag.nu) else ['ordinary', 'radial', 'radial_scaled']
    return {m: DirectProposal(diag.x, diag.ell, diag.noise_var, diag.nu, m) for m in methods}


@pytest.mark.parametrize('d,nu', [(1, .5), (2, 1.5), (3, 2.5)])
def test_constant_design_shell(d, nu):
    diag = VarianceDiagnostic(np.zeros((5, d)), .4, .05, nu)
    laws = _laws(diag)
    result = _shell(diag, laws, 500, np.random.default_rng(1), 37)
    # Use the corrected rho from the library (always set for 'radial').
    assert laws['radial'].rho is not None
    rho = laws['radial'].rho
    mass = f.sf((rho*.4)**2/d, d, 2*nu) - f.sf((2*rho*.4)**2/d, d, 2*nu)
    assert result['shell_p'] == pytest.approx(mass)
    assert result['shell_q'] == pytest.approx(d/(4*nu+d)*(1-2**(-2*nu)))
    assert result['shell_leverage'] == pytest.approx(mass, abs=1e-12)
    assert result['shell_se'] < 1e-12


@pytest.mark.parametrize('nu', [.5, 1.5, 2.5, np.inf])
def test_stratified_importance_change_and_joint_estimator(nu):
    x = np.array([[.3, .2], [-.8, .2], [1., -.4]])
    diag = VarianceDiagnostic(x, .4, .1, nu)
    laws = _laws(diag)
    omega, ratios, log_mix = _stratified(diag, laws, 16384, np.random.default_rng(10))
    for law, ratio in ratios.items():
        weight = np.exp(ratio-log_mix)
        assert abs(weight.mean()-1) < 5*_strata_se(weight)
    c = np.cos(omega @ (x[1]-x[0])) * np.exp(-log_mix)
    assert abs(c.mean() - diag.K[1, 0]) < 5*_strata_se(c)
    est = {row['method']: row for row in _estimate(
        diag, diag.chol, diag.r, laws, 16384, np.random.default_rng(33), 157)}
    assert est['nystrom']['v_over_r2'] == pytest.approx(est['oracle']['v_over_r2'])
    for method, result in est.items():
        assert result['v_over_r2'] >= .5-diag.h/diag.r**2
        assert abs(result['trace_ratio']-1) < 5*result['trace_se']
        assert abs(result['v_over_r2'] - result['raw_v_over_r2']) < 5*(
            result['mc_se'] + result['raw_mc_se'])


def test_independent_replicates_fixed_sketch_and_checksum(tmp_path):
    args = _parse(['--outdir', str(tmp_path), '--n-freq', '64', '--shell-freq', '32'])
    case = (10, 2, 1.5, .4, 3)
    (tmp_path/'designs').mkdir()
    frame = _checkpoint((args, case))
    assert len(frame) == 10 and frame.integration_seed.nunique() == 2
    assert frame.sketch_seed.nunique() == 1 and frame.shell_seed.nunique() == 2
    assert frame.groupby('replicate').trace_ratio.nunique().eq(1).all()
    args.resume = True
    pd.testing.assert_frame_equal(frame, _checkpoint((args, case)))
    next((tmp_path/'designs').glob('*.csv')).write_bytes(b'bad row')
    with pytest.raises(ValueError, match='Corrupt'):
        _checkpoint((args, case))
