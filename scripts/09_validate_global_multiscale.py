"""Run complete 4-tier global, continental sub-national, NWP, ensemble, LOCO, and ablation validation for THERMA v1.0.0."""

import logging
import sys

from therma.models.global_multiscale import run_global_multiscale_validation

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)


def main() -> None:
    res = run_global_multiscale_validation(save_json=True)
    print("\n=== THERMA v1.0.0 GLOBAL MULTI-SCALE VALIDATION SUMMARY ===")
    print(f"Unique WMO Stations Loaded: {res['n_unique_wmo_stations_cached']}")
    print(f"Total Global + Continental Sub-National Units: {res['total_global_subnational_units']}")
    for k in ["tier1a_global_weekly", "tier1b_global_monthly", "tier2a_us_states_52", "tier2b_europe_nuts2", "tier2c_europe_nuts3", "tier2d_europe_elderly_65p", "tier2d_europe_elderly_85p"]:
        s = res[k]["summary"]
        print(
            f"  {k:28s} | n={res[k]['n_units']:4d} | Pos CRPSS={s['n_positive_crpss']}/{res[k]['n_units']} ({s['pct_positive_crpss']}%) "
            f"| Mean CRPSS={s['mean_crpss_pct']:+.2f}% | Med CRPSS={s['median_crpss_pct']:+.2f}% "
            f"| RMSE Sk={s['mean_rmse_skill_pct']:+.2f}% | Cov95={s['mean_cov95_pct']:.1f}% | AUC={s['pooled_roc_auc_10pct']}"
        )
    loco = res["tier4_global_zero_shot_loco"]
    print(
        f"  tier4_global_zero_shot_loco  | n={loco['n_countries']:4d} | Pos={loco['n_positive']}/{loco['n_countries']} ({loco['pct_positive']}%) "
        f"| Mean LOCO Sk={loco['mean_loco_rmse_skill_pct']:+.2f}% ({loco['retention_vs_supervised_pct']}% retained) | AUC={loco['mean_loco_auc_10pct']}"
    )
    print("  Global ECMWF IFS NWP Leads:", res["tier3a_global_nwp_and_ensemble"]["by_lead"])
    print("  Global 51m Ensemble Spread:", res["tier3a_global_nwp_and_ensemble"]["ecmwf_51m_ensemble"])
    print("  Global Methodological Ablation:", res["global_methodological_ablation"])
    print("  NASA POWER Psychrometrics:", res.get("nasa_power_psychrometric_validation"))
    print("  US Elderly 65+/75+/85+:", {k: res[k]["summary"]["mean_crpss_pct"] for k in ("tier2e_us_elderly_65p", "tier2e_us_elderly_75p", "tier2e_us_elderly_85p") if k in res and res[k].get("summary")})
    print("  Spain MoMo Daily (19 CCAA):", {k: v for k, v in res["tier3b_spain_momo_daily_19"].items() if k not in ("per_ccaa_19", "examples")})
    print("  Germany Destatis Daily (16 States):", {k: v for k, v in res["tier3b_germany_destatis_daily_16"].items() if k not in ("per_state_16", "examples")})
    print("  France INSEE Daily (13 Regions):", {k: v for k, v in res["tier3b_france_insee_daily_13"].items() if k not in ("per_region_13", "examples")})
    print("  Real Multi-Country ECMWF IFS Hindcasts:", res.get("tier3a_real_ecmwf_ifs_hindcasts"))
    print("  Empirical 0-21d Multi-Country Lag Profile:", {k: v for k, v in res.get("empirical_daily_lag_profile_4nation", {}).items() if k != "by_country"})
    print("  5-Cycle Global Self-Improvement:", res["self_improvement_5_cycles_global"])
    print("  Live Forecast Ledger Verification:", res["live_forecast_ledger_verification"])
    print(f"  Global Thermal Adaptation Law R^2 = {res['empirical_rr_and_adaptation_law']['r2_mmt_vs_warm_climate']} (n={res['empirical_rr_and_adaptation_law']['n_regions_adaptation_law']})")


if __name__ == "__main__":
    main()
