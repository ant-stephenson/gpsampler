import numpy as np
import pandas as pd
import pytest

from sweeps.fourier import parse_args, run
from sweeps.variance_report import main


def test_report_recomputes_from_complete_trials(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    run(parse_args(["variance", "--n", "8", "--ell", "0.1", "--n-freq", "32",
                    "--d", "1", "2", "--replicates", "2", "--design-seeds", "0", "1",
                    "--methods", "ordinary", "radial", "inflated", "nystrom",
                    "--outdir", str(tmp_path)]))
    (tmp_path / "summary.csv").unlink()
    trials = tmp_path / "trials.csv"
    raw = pd.read_csv(trials, float_precision="round_trip")
    args = [str(tmp_path), "--ell", "0.1", "--table-n", "8"]
    main(args)
    path = tmp_path / "report-ell0.1-n8"
    assert (path / "variance.pdf").read_bytes().startswith(b"%PDF")
    assert (path / "variance.png").read_bytes().startswith(b"\x89PNG")
    assert "Nyström" in (path / "variance-table.tex").read_text(encoding="utf-8")
    table = pd.read_csv(path / "variance-table.csv")
    assert len(table) == 12
    row = table.query("d == 2 and method == 'radial'").iloc[0]
    group = raw.query("d == 2 and method == 'radial'")
    means = group.groupby("design_seed").v_over_r2.mean()
    assert row.designs == 2
    assert row.v_over_r2 == pytest.approx(means.mean())
    assert row.v_over_r2_sd == pytest.approx(means.std())
    assert row.mc_se_mean == pytest.approx(np.linalg.norm(group.mc_se) / len(group))
    raw.iloc[:-1].to_csv(trials, index=False)
    with pytest.raises(ValueError, match="Incomplete"):
        main(args)
