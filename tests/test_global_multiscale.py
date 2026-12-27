"""Automated tests for THERMA v1.0.0 4-tier global, 13-yr US 53-state + elderly, Pan-European,
4-nation daily (Spain, Germany, France, Portugal), NASA POWER psychrometrics, real ECMWF IFS hindcasts,
empirical 0 - 21d lag profile, 5-cycle self-improvement, closed-loop live ledger, and Zero-Shot LOCO."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_global_multiscale_all_tiers_verified():
    p = ROOT / "data" / "cache" / "global_multiscale_validation.json"
    assert p.exists(), "global_multiscale_validation.json missing; run scripts/09_validate_global_multiscale.py"
    d = json.loads(p.read_text(encoding="utf-8"))

    assert d["total_global_subnational_units"] >= 1210
    assert d["tier1a_global_weekly"]["n_units"] >= 40
    t1s = d["tier1a_global_weekly"]["summary"]
    assert t1s["mean_crpss_pct"] > 10.0
    assert t1s["pct_positive_crpss"] >= 85.0
    assert len(t1s["mean_crpss_ci95"]) == 2 and t1s["wilcoxon_p_value"] < 0.01

    assert d["tier1b_global_monthly"]["n_units"] >= 45
    assert d["tier1b_global_monthly"]["summary"]["mean_crpss_pct"] > 0.0

    assert d["tier2a_us_states_52"]["n_units"] >= 50
    t2us = d["tier2a_us_states_52"]["summary"]
    assert t2us["mean_crpss_pct"] > 5.0
    assert t2us["mean_cov95_pct"] >= 80.0
    assert len(t2us["mean_crpss_ci95"]) == 2 and t2us["wilcoxon_p_value"] < 0.01

    assert d["tier2b_europe_nuts2"]["n_units"] >= 180
    t2eu = d["tier2b_europe_nuts2"]["summary"]
    assert t2eu["mean_crpss_pct"] > 10.0
    assert t2eu["mean_cov95_pct"] >= 85.0
    assert len(t2eu["mean_crpss_ci95"]) == 2 and t2eu["wilcoxon_p_value"] < 0.01

    assert d["tier2c_europe_nuts3"]["n_units"] >= 650
    assert d["tier2c_europe_nuts3"]["summary"]["mean_crpss_pct"] > 5.0

    # US CDC/NCHS Elderly 65+, 75+, 85+
    assert d["tier2e_us_elderly_65p"]["n_units"] >= 50
    assert d["tier2e_us_elderly_65p"]["summary"]["mean_crpss_pct"] > 10.0
    assert d["tier2e_us_elderly_75p"]["summary"]["mean_crpss_pct"] > 10.0
    assert d["tier2e_us_elderly_85p"]["summary"]["mean_crpss_pct"] > 10.0

    # Spain daily-updated official ISCIII MoMo registry (19 Autonomous Communities)
    es_d = d["tier3b_spain_momo_daily_19"]
    assert es_d["n_regions"] == 19
    assert es_d["mean_skill_1d_pct"] > 0.0
    assert es_d["mean_skill_3d_pct"] > 10.0
    assert es_d["wilcoxon_p_value"] < 0.01

    # Germany official Federal Statistical Office Destatis daily registry (16 Bundeslaender)
    de_d = d["tier3b_germany_destatis_daily_16"]
    assert de_d["n_regions"] == 16
    assert de_d["mean_skill_1d_pct"] > 10.0
    assert de_d["mean_skill_3d_pct"] > 15.0
    assert de_d["wilcoxon_p_value"] < 0.01

    # France official INSEE Melodi civil-registration daily archive (13 Metropolitan Regions)
    fr_d = d["tier3b_france_insee_daily_13"]
    assert fr_d["n_regions"] >= 12
    assert fr_d["mean_skill_3d_pct"] > 10.0
    assert fr_d["wilcoxon_p_value"] < 0.01

    # NASA POWER MERRA-2/GEOS-IT psychrometric validation
    npw = d["nasa_power_psychrometric_validation"]
    assert npw["n_station_days"] >= 200000
    assert npw["twb_r2_fao56_vs_nasa_obs"] >= 0.90

    # 100% empirical multi-country 0 - 21d daily distributed-lag & harvesting profile
    lag_p = d["empirical_daily_lag_profile_4nation"]
    assert lag_p["n_daily_regions"] >= 75
    assert lag_p["cumulative_acute_rr_0_5d_per_5c"] > 1.08
    assert lag_p["cumulative_harvesting_rr_6_21d_per_5c"] < 1.0

    # Real multi-country archived ECMWF IFS 0.25 deg operational hindcasts
    hc = d["tier3a_real_ecmwf_ifs_hindcasts"]
    assert hc["n_hindcast_rows"] >= 20000
    assert hc["by_lead"]["D+7"]["mean_crpss_pct"] > 10.0

    # 5-cycle zero-leakage global recurring self-improvement progression
    cycles = d["self_improvement_5_cycles_global"]
    assert len(cycles) == 5
    assert cycles[-1]["global_weekly_crpss"] > cycles[0]["global_weekly_crpss"]
    assert cycles[-1]["eu_216_nuts2_crpss"] > cycles[0]["eu_216_nuts2_crpss"]

    # Closed-loop live forecast ledger outcome verification
    led = d["live_forecast_ledger_verification"]
    assert led["total_verified_forecasts"] >= 30000
    assert led["overall_verified_crpss_pct"] > 0.0

    assert d["tier4_global_zero_shot_loco"]["n_countries"] >= 35
    assert d["tier4_global_zero_shot_loco"]["mean_loco_rmse_skill_pct"] > 5.0
    assert d["empirical_rr_and_adaptation_law"]["r2_mmt_vs_warm_climate"] >= 0.85
