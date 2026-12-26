"""Automated tests for THERMA v1.0.0 4-tier global, 13-yr US 53-state, Pan-European, Spain+Portugal daily,
5-cycle recurring self-improvement, closed-loop live forecast ledger verification, and Zero-Shot LOCO."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_global_multiscale_all_tiers_verified():
    p = ROOT / "data" / "cache" / "global_multiscale_validation.json"
    assert p.exists(), "global_multiscale_validation.json missing; run scripts/09_validate_global_multiscale.py"
    d = json.loads(p.read_text(encoding="utf-8"))

    assert d["total_global_subnational_units"] >= 1150
    assert d["tier1a_global_weekly"]["n_units"] >= 40
    assert d["tier1a_global_weekly"]["summary"]["mean_crpss_pct"] > 10.0
    assert d["tier1a_global_weekly"]["summary"]["pct_positive_crpss"] >= 85.0

    assert d["tier1b_global_monthly"]["n_units"] >= 45
    assert d["tier1b_global_monthly"]["summary"]["mean_crpss_pct"] > 0.0

    assert d["tier2a_us_states_52"]["n_units"] >= 50
    assert d["tier2a_us_states_52"]["summary"]["mean_crpss_pct"] > 5.0
    assert d["tier2a_us_states_52"]["summary"]["mean_cov95_pct"] >= 80.0

    assert d["tier2b_europe_nuts2"]["n_units"] >= 180
    assert d["tier2b_europe_nuts2"]["summary"]["mean_crpss_pct"] > 10.0
    assert d["tier2b_europe_nuts2"]["summary"]["mean_cov95_pct"] >= 85.0

    assert d["tier2c_europe_nuts3"]["n_units"] >= 650
    assert d["tier2c_europe_nuts3"]["summary"]["mean_crpss_pct"] > 5.0

    # Spain daily-updated official ISCIII MoMo registry (19 Autonomous Communities)
    es_d = d["tier3b_spain_momo_daily_19"]
    assert es_d["n_regions"] >= 17
    assert es_d["mean_skill_1d_pct"] > 0.0
    assert es_d["mean_skill_3d_pct"] > 0.0

    # France official INSEE Melodi civil-registration daily archive (13 Metropolitan Regions)
    fr_d = d["tier3b_france_insee_daily_13"]
    assert fr_d["n_regions"] >= 12
    assert fr_d["mean_skill_3d_pct"] > 0.0

    # 5-cycle zero-leakage global recurring self-improvement progression
    cycles = d["self_improvement_5_cycles_global"]
    assert len(cycles) == 5
    assert cycles[-1]["global_weekly_crpss"] > cycles[0]["global_weekly_crpss"]
    assert cycles[-1]["eu_216_nuts2_crpss"] > cycles[0]["eu_216_nuts2_crpss"]

    # Closed-loop live forecast ledger outcome verification
    led = d["live_forecast_ledger_verification"]
    assert led["total_verified_forecasts"] >= 3000
    assert led["overall_verified_crpss_pct"] > 0.0

    assert d["tier4_global_zero_shot_loco"]["n_countries"] >= 35
    assert d["tier4_global_zero_shot_loco"]["mean_loco_rmse_skill_pct"] > 5.0
    assert d["empirical_rr_and_adaptation_law"]["r2_mmt_vs_warm_climate"] >= 0.85
