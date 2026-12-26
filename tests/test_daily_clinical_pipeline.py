"""Automated tests for Tier-3B daily clinical sub-national pipeline and blackout failover."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_daily_clinical_audit_and_failover():
    audit_p = ROOT / "data" / "cache" / "audit_report.json"
    nwp_p = ROOT / "data" / "cache" / "nwp_hindcast_validation.json"
    assert audit_p.exists(), "audit_report.json missing; run scripts/03_run_self_improvement_cycles.py"
    assert nwp_p.exists(), "nwp_hindcast_validation.json missing; run scripts/08_validate_nwp_hindcasts.py"

    audit = json.loads(audit_p.read_text(encoding="utf-8"))
    s = audit["summary"]
    assert s["n_regions"] == 41
    assert s["skill_gain_vs_baseline_pct"] >= 5.0
    assert s["skill_gain_3d_spell_pct"] >= 14.0
    assert len(audit["per_uls"]) == 41

    nwp = json.loads(nwp_p.read_text(encoding="utf-8"))
    fo = nwp["clinical_outage_resilience_2022_2026"]
    assert abs(fo["skill_true_blackout_v10_pct"] - fo["skill_full_v10_pct"]) <= 0.15
    ps = nwp["proper_scoring_and_dca_2022_2026"]
    assert ps["mean_uls_crpss_pct"] > 3.5
    assert ps["reliability_calibration"]["bss_pct"] > 25.0
