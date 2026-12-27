"""Automated integration tests for THERMA v1.0.0 pure-biostatistical 2000 - 2026 multi-scale validation:
Global Weekly (46), North America (63 US + Canada), Europe NUTS-2 (216) & NUTS-3 (788), 3-Country Daily (48),
6-step competing benchmark (M1 - M6), temporal-aggregation recovery, dual-continent fixed-BLUP archived NWP
hindcasts (ECMWF IFS + NOAA GFS-MEX), 27-yr NASA POWER psychrometrics (418 hubs), CAMS PM2.5, empirical 0 - 21d
lag profile, mortality-derived MMT, compound Tmax x Twb surface, heatwave streaks, learning curve, reference prior,
and Leave-One-Country-Out spatial meta-prediction."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_global_multiscale_all_tiers_verified():
    p = ROOT / "data" / "cache" / "global_multiscale_validation.json"
    assert p.exists(), "global_multiscale_validation.json missing; run scripts/09_validate_global_multiscale.py"
    d = json.loads(p.read_text(encoding="utf-8"))

    prior_p = ROOT / "data" / "cache" / "therma_v10_reference_prior.json"
    assert prior_p.exists(), "therma_v10_reference_prior.json missing; run scripts/09_validate_global_multiscale.py"
    prior = json.loads(prior_p.read_text(encoding="utf-8"))
    assert len(prior["meta_names"]) == 6
    assert len(prior["Gamma"]) == 7 and len(prior["Psi"]) == 6

    assert d["total_primary_jurisdictions"] >= 1100
    assert d["dataset_scale_summary"]["n_non_overlapping_leaf_jurisdictions"] >= 880
    assert d["dataset_scale_summary"]["total_non_overlapping_unit_periods"] >= 1_000_000
    assert d["dataset_scale_summary"]["total_non_overlapping_recorded_deaths"] >= 150_000_000
    assert d["n_unique_wmo_stations_cached"] >= 1200

    # Tier 1: Global Sovereign Weekly (expanded to 50+ sovereign & tropical jurisdictions)
    t1 = d["tier1_global_weekly"]
    assert t1["n_units"] >= 50
    t1s = t1["summary"]
    assert t1s["mean_crpss_pct"] > 5.0
    assert t1s["mean_cov95_pct"] >= 80.0
    assert len(t1s["mean_crpss_ci95"]) == 2 and t1s["wilcoxon_p_value"] < 0.01

    # Tier 2A: Continental North America (53 US + 10 Canada = 63)
    t2a = d["tier2a_north_america_63"]
    assert t2a["n_units"] >= 60
    t2as = t2a["summary"]
    assert t2as["mean_crpss_pct"] > 1.0
    assert t2as["mean_cov95_pct"] >= 80.0
    assert len(t2as["mean_crpss_ci95"]) == 2 and t2as["wilcoxon_p_value"] < 0.01

    # Tier 2B: Pan-European NUTS-2
    t2b = d["tier2b_europe_nuts2"]
    assert t2b["n_units"] >= 180
    t2bs = t2b["summary"]
    assert t2bs["mean_crpss_pct"] > 5.0
    assert t2bs["mean_cov95_pct"] >= 85.0
    assert len(t2bs["mean_crpss_ci95"]) == 2 and t2bs["wilcoxon_p_value"] < 0.01

    # Tier 2C: Pan-European NUTS-3
    t2c = d["tier2c_europe_nuts3"]
    assert t2c["n_units"] >= 650
    assert t2c["summary"]["mean_crpss_pct"] > 3.0
    assert t2c["summary"]["mean_cov95_pct"] >= 85.0

    # Competing 6-step benchmark: M6 THERMA 6D Reference BLUP beats M1 Static P90 & M2 Just Max Temp
    for key in ("tier1_global_weekly", "tier2a_north_america_63", "tier2b_europe_nuts2"):
        cm = d[key]["competing_models"]
        assert cm["M6_therma_reference_blup"]["mean_crpss_pct"] >= cm["M3_maxtemp_dlnm"]["mean_crpss_pct"] - 0.05
        assert cm["M6_therma_reference_blup"]["mean_crpss_pct"] > cm["M2_just_maxtemp_lag0"]["mean_crpss_pct"]
        assert cm["M6_therma_reference_blup"]["mean_crpss_pct"] > cm["M1_static_p90"]["mean_crpss_pct"]

    # Tier 3: 3-Country Daily Benchmark (Germany 16, Spain 19, France 13)
    t3 = d["tier3_daily_3country_48"]
    de = t3["germany_destatis_16"]
    es = t3["spain_momo_19"]
    fr = t3["france_insee_13"]
    assert de["n_regions"] == 16 and de["mean_crpss_pct"] > 5.0 and de["wilcoxon_p_value"] < 0.01
    assert es["n_regions"] == 19 and es["mean_crpss_pct"] > 5.0 and es["wilcoxon_p_value"] < 0.01
    assert fr["n_regions"] >= 12 and fr["mean_crpss_pct"] > 5.0 and fr["wilcoxon_p_value"] < 0.01
    assert "FR-11" in fr["examples"]

    dcm = t3["daily_competing_models_35"]
    assert dcm["M6_therma_reference_blup"]["mean_crpss_pct"] > dcm["M3_maxtemp_dlnm"]["mean_crpss_pct"]
    assert dcm["M6_therma_reference_blup"]["mean_crpss_pct"] > dcm["M2_just_maxtemp_lag0"]["mean_crpss_pct"]
    assert dcm["M6_therma_reference_blup"]["mean_crpss_pct"] > dcm["M1_static_p90"]["mean_crpss_pct"]

    # Compound surface, heatwave streak curves, and practitioner sample-size learning curve
    surf = t3["compound_tmax_twb_surface"]
    assert len(surf["tx_centers"]) == 6 and len(surf["twb_centers"]) == 6
    stk = t3["heatwave_streak_curves"]
    assert stk["compound_tropical"]["5"]["mean_pct"] > stk["compound_tropical"]["1"]["mean_pct"]
    lc = t3["sample_size_learning_curve"]
    assert len(lc) == 6 and lc[0]["n_summers"] == 0 and lc[0]["blup_crpss_pct"] > 0.0

    # Temporal-aggregation recovery benchmark
    ta = t3["temporal_aggregation_recovery"]
    assert ta["n_regions"] >= 30
    assert ta["recovery_ratio_pct"] >= 65.0
    assert len(ta["parity_points"]) >= 30

    # Empirical 0 - 21d lag profile
    lag = t3["empirical_lag_profile_0_21d"]
    assert lag["n_daily_regions"] >= 30
    assert lag["cumulative_acute_rr_0_5d_per_5c"] > 1.05
    assert lag["cumulative_harvesting_rr_6_21d_per_5c"] < 1.0

    # Dual-continent fixed-BLUP real archived NWP hindcasts (48 EU daily + 63 NA weekly)
    nwp = d["dual_continent_archived_nwp"]
    eu_hc = nwp["europe_ecmwf_ifs_daily"]
    us_hc = nwp["us_noaa_gfsmex_weekly"]
    assert eu_hc["n_rows"] >= 50000
    assert eu_hc["by_lead"]["D+7"]["n_hubs"] >= 40
    assert eu_hc["by_lead"]["D+0"]["mean_crpss_pct"] > eu_hc["by_lead"]["D+7"]["mean_crpss_pct"] > 2.0
    assert us_hc["n_rows"] >= 80000
    assert us_hc["by_lead"]["D+7"]["n_states"] >= 55
    assert us_hc["by_lead"]["D+7"]["mean_crpss_pct"] > 0.5
    assert "se_crpss_pct" in us_hc["by_lead"]["D+7"]

    # Older-adult cohorts including Europe >= 85y & Spain Daily >= 85y
    oa = d["older_adult_cohorts"]
    assert oa["europe_85p"]["mean_crpss_pct"] > 1.5
    assert "spain_daily_85p" in oa and oa["spain_daily_85p"]["mean_crpss_pct"] > 3.0

    # 27-yr NASA POWER psychrometrics (425 hubs, 4.19M station-days) & International CAMS PM2.5 sensitivity
    npw = d["nasa_power_psychrometric_validation"]
    assert npw["n_hubs"] >= 420
    assert npw["n_station_days"] >= 4000000
    assert npw["twb_r2_fao56_vs_nasa_obs"] >= 0.94

    cams = d["cams_pm25_sensitivity_84hubs"]
    assert cams["n_daily_rows"] >= 100000
    assert cams["n_hubs_evaluated"] >= 70
    assert cams["mean_delta_crpss_pp"] > 0.5 and cams["wilcoxon_p_value"] < 0.01
    assert len(cams["per_hub_list"]) >= 70

    # Out-of-sample LOCO spatial meta-prediction & mortality-derived MMT
    loco = t1["loco_spatial_meta"]
    assert loco["n_countries"] >= 40 and loco["mean_loco_crpss_pct"] > 5.0 and loco["wilcoxon_p_value"] < 0.01
    mmt = d["empirical_mmt_and_rr_curves"]
    assert mmt["n_jurisdictions"] >= 250 and mmt["r2_mmt_vs_warm_climate"] >= 0.70
