"""Run complete THERMA v1.0.0 multi-scale two-stage DLNM-BLUP validation (2000 - 2026)."""

import logging

from therma.models.multiscale_validation import run_full_therma_v10_validation

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def main() -> None:
    res = run_full_therma_v10_validation(save_json=True)
    print("\n=== THERMA v1.0.0 MULTI-SCALE BIOSTATISTICAL VALIDATION SUMMARY ===")
    print("Historical Span:", res["historical_span"])
    print("WMO Stations Cached:", res["n_unique_wmo_stations_cached"])
    print("Total Primary Daily + Weekly Jurisdictions:", res["total_primary_jurisdictions"])
    for k in ["tier1_global_weekly", "tier2a_north_america_63", "tier2b_europe_nuts2", "tier2c_europe_nuts3"]:
        s = res[k]["summary"]
        print(
            f"  {k:26s} | n={s['n_units']:4d} | Pos={s['n_positive_crpss']}/{s['n_units']} ({s['pct_positive_crpss']}%) | "
            f"NB2 CRPSS={s['mean_crpss_pct']:+.2f}% {s['mean_crpss_ci95']} (p={s['wilcoxon_p_value']}) | "
            f"Cov95={s['mean_cov95_pct']}% | AUC={s['pooled_roc_auc_10pct']} | BSS={s['pooled_bss']} | I2={s['mvmeta_higgins_I2_pct']}%"
        )
    d3 = res["tier3_daily_3country_48"]
    for dk in ["germany_destatis_16", "spain_momo_19", "france_insee_13"]:
        x = d3[dk]
        print(f"  {dk:26s} | n={x['n_regions']:4d} | Pos={x['n_positive_crpss']}/{x['n_regions']} | 3d Sk={x['mean_skill_3d_pct']:+.2f}% {x['mean_skill_3d_ci95']} | NB2 CRPSS={x['mean_crpss_pct']:+.2f}% {x['mean_crpss_ci95']} (p={x['wilcoxon_p_value']}) | Cov95={x['mean_cov95_pct']}%")
    print("  LOCO Spatial Meta-Prediction:", {k: v for k, v in res["tier1_global_weekly"]["loco_spatial_meta"].items() if k != "per_country"})
    print("  Temporal Aggregation Recovery:", d3["temporal_aggregation_recovery"])
    print("  Empirical 0-21d Lag Profile:", {k: v for k, v in d3["empirical_lag_profile_0_21d"].items() if k != "by_country"})
    print("  Dual-Continent Fixed-BLUP NWP:", res["dual_continent_archived_nwp"])
    print("  Reporting Delay Emulation:", res["reporting_delay_emulation"])
    print("  84-Hub CAMS PM2.5 Sensitivity:", {k: v for k, v in res["cams_pm25_sensitivity_84hubs"].items() if k != "per_hub_deltas"})
    print("  27-Yr NASA POWER Psychrometrics:", res["nasa_power_psychrometric_validation"])
    print("  Mortality-Derived MMT vs Climate:", {k: v for k, v in res["empirical_mmt_and_rr_curves"].items() if k not in ("points", "curves_by_zone")})


if __name__ == "__main__":
    main()
