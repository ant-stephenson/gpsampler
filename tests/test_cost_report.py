import numpy as np
import pandas as pd
import pytest

from sweeps.cost_report import paired_costs


def test_ratios_are_matched_and_keep_missing_references():
    base = dict(n=64, nu=1.5, d=1, ell=.1, eps=.1, noise_var=.01,
                status='certified', mode='reuse', peak_alloc_bytes=256, retained_bytes=128)
    data = pd.DataFrame([
        dict(base, method='ordinary', design_seed=1, median_ms=2., m=4096),
        dict(base, method='radial', design_seed=1, median_ms=1., m=512),
        dict(base, method='radial', design_seed=2, median_ms=3., m=512),
        dict(base, method='cholesky', design_seed=2, median_ms=.1, m=np.nan, status='exact')
    ])
    result = paired_costs(data)
    assert list(result.peak_plus_setup_bytes) == [384]*4
    assert result.time_over_ordinary.iloc[1] == .5
    assert result.budget_over_ordinary.iloc[1] == .125
    assert np.isnan(result.time_over_ordinary.iloc[2])
    assert result.time_over_cholesky.iloc[2] == pytest.approx(30.)
    assert result.time_over_markov.isna().all()
    with pytest.raises(ValueError, match="Repeated"):
        paired_costs(pd.concat([data, data]))
