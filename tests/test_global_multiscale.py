"""Automated tests for THERMA v1.0.0 4-tier global, North American, Pan-European, and Zero-Shot LOCO validation."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_global_multiscale_all_tiers_verified():
    p = ROOT / "data" / "cache" / "global_multiscale_validation.json"
    assert p.exists(), "global_multiscale_validation.json missing; run scripts/09_validate_global_multiscale.py"
    d = json.loads(p.read_text(encoding="utf-8"))

    assert d["total_global_subnational_units"] >= 1000
    assert d["tier1a_global_weekly"]["n_units"] >= 40
    assert d["tier1a_global_weekly"]["summary"]["mean_crpss_pct"] > 0.0
    assert d["tier1a_global_weekly"]["summary"]["pct_positive_crpss"] >= 60.0

    assert d["tier1b_global_monthly"]["n_units"] >= 45
    assert d["tier1b_global_monthly"]["summary"]["mean_crpss_pct"] > 0.0

    assert d["tier2a_us_states_52"]["n_units"] >= 50
    assert d["tier2a_us_states_52"]["summary"]["mean_crpss_pct"] > 0.0
    assert d["tier2a_us_states_52"]["summary"]["mean_cov95_pct"] >= 75.0

    assert d["tier2b_europe_nuts2"]["n_units"] >= 180
    assert d["tier2b_europe_nuts2"]["summary"]["mean_crpss_pct"] > 0.0
    assert d["tier2b_europe_nuts2"]["summary"]["mean_cov95_pct"] >= 80.0

    assert d["tier2c_europe_nuts3"]["n_units"] >= 650
    assert d["tier2c_europe_nuts3"]["summary"]["mean_crpss_pct"] > 0.0

    assert d["tier4_global_zero_shot_loco"]["n_countries"] >= 35
    assert d["tier4_global_zero_shot_loco"]["mean_loco_rmse_skill_pct"] > 0.0

    assert d["empirical_rr_and_adaptation_law"]["r2_mmt_vs_warm_climate"] >= 0.45
