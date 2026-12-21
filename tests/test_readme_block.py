import json

import pandas as pd
import pytest

from src.scoring import readme_block as RB


def _w(d, name, rows):
    pd.DataFrame(rows).to_csv(d / name, index=False)


def test_block_reads_every_number_from_the_csvs(tmp_path):
    _w(tmp_path, "scores_accuracy.csv", [
        {"setup": 2, "basis": "case_median", "tier": t, "n_cases": n, "mae": m, "pct_inside_window": 0.5}
        for t, n, m in (("clean", 5, 7.25), ("adverse", 2, 3.5), ("all", 7, 6.1))])
    _w(tmp_path, "scores_consistency.csv", [{"setup": 2, "tier": "all", "pit_lap_std": 1.234, "pct_agree_mode_lap": 0.5}])
    _w(tmp_path, "scores_verifiability_summary.csv", [{"setup": 3, "tier": "all", "n_numbers_checked": 1234, "share_supported": 0.8,
                                                      "share_derived": 0.2, "share_unsupported": 0.0, "mean_coverage": 0.6,
                                                      "checker_chance_rate_strong": 0.111}])
    _w(tmp_path, "scores_faithfulness.csv", [
        {"setup": 3, "tier": "all", "metric": m, "value": v, "n": 10} for m, v in
        (("direction_agreement", 0.9), ("median_sensitivity_ratio", 1.0), ("placebo_stability", 0.8), ("cited_but_ignored_degradation", 0.1),
         ("copies_setup1_original", 0.77))])
    _w(tmp_path, "scores_revision.csv", [{"setup": 2, "tier": "all", "n_revised": 9, "coverage_before": 0.5, "coverage_after": 0.9,
                                         "decision_change_rate": 0.05, "mae_before": 6.0, "mae_after": 5.5}])
    _w(tmp_path, "scoreboard.csv", [{"basis": "case_median", "setup": 2, "tier": t, "mean_delta_s": 3.0, "median_delta_s": 1.0, "n_scorable": 4}
                                   for t in ("clean", "adverse")])
    _w(tmp_path, "backtest_results.csv", [{"cost_usd_list": 0.25}, {"cost_usd_list": 0.5}])
    raw = tmp_path / "raw" / "portkey"
    raw.mkdir(parents=True)
    (raw / "s2__x__A__d1__revised__r0__h.json").write_text(json.dumps({"cost_usd_list": 0.125}))
    b = RB.build_block(tmp_path)
    assert b.startswith(RB.START) and b.endswith(RB.END)
    for want in ("7.25", "3.50", "1.23", "1234", "0.111", "77%", "0.90", "-3.0 / -1.0 (n=4)", "2 calls, $0.75", "1 calls, $0.12"):
        assert want in b, want
    assert "no claims of statistical significance" in b
    assert "not yet done" in b                      # no audit_agreement.csv


def test_missing_files_become_not_available_lines(tmp_path):
    b = RB.build_block(tmp_path)
    assert b.count("_Not available:") >= 6 and "Traceback" not in b


def test_update_readme_replaces_only_the_block(tmp_path):
    r = tmp_path / "README.md"
    r.write_text(f"before\n{RB.START}\nold\n{RB.END}\nafter\n")
    assert RB.update_readme(r, f"{RB.START}\nnew\n{RB.END}")
    assert r.read_text() == f"before\n{RB.START}\nnew\n{RB.END}\nafter\n"
    r.write_text("no markers")
    with pytest.raises(ValueError):
        RB.update_readme(r, "x")
