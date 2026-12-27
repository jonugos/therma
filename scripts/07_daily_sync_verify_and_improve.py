"""Production Daily Sync, Automated Future Outcome Verification, and Gated Recurring Self-Improvement CLI for THERMA v1.0.0.

Pulls daily-updated public meteorology/NWP/AQ (WMO + ECMWF IFS 51m ensembles + CAMS) and daily/weekly official
public mortality registries (Spain ISCIII MoMo Daily, France INSEE Melodi Daily, Portugal DGS eVM/SICO Daily,
US CDC/NCHS Weekly, Eurostat Weekly), verifies previously issued forecast ledger entries against newly consolidated
outcomes, and runs gated Champion-Challenger self-improvement.
"""

import argparse
import json
import logging
import sys

from therma.data.air_quality import sync_air_quality
from therma.data.db import get_connection
from therma.data.evm_sico import sync_evm_sico
from therma.data.global_sources import (
    fetch_eurostat_age_weekly,
    fetch_eurostat_nuts2,
    fetch_france_insee_daily,
    fetch_germany_destatis_daily,
    fetch_nasa_power_psychrometrics,
    fetch_openmeteo_ecmwf_ensemble_batch,
    fetch_spain_momo_daily,
    fetch_us_cdc_state_weekly,
)
from therma.data.ipma_live import sync_ipma_live
from therma.data.sns_api import sync_sns_ed_national
from therma.data.weather_nwp import sync_national_weather
from therma.learning.self_improver import run_champion_challenger_cycle
from therma.models.global_multiscale import run_global_multiscale_validation

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)


def run_daily_pipeline(skip_sync: bool = False) -> None:
    if not skip_sync:
        logging.info("[1/3] Syncing daily & weekly official public mortality and operational ECMWF IFS NWP feeds...")
        fetch_spain_momo_daily(force=True)
        fetch_germany_destatis_daily(force=True)
        fetch_france_insee_daily(force=True)
        fetch_us_cdc_state_weekly(force=True)
        fetch_eurostat_nuts2(force=True)
        fetch_eurostat_age_weekly(force=True)
        fetch_nasa_power_psychrometrics(force=True)
        fetch_openmeteo_ecmwf_ensemble_batch(force=True)
        conn = get_connection()
        try:
            sync_ipma_live(conn)
            sync_evm_sico(conn)
            sync_national_weather(conn)
            sync_air_quality(conn)
            sync_sns_ed_national(conn)
        finally:
            conn.close()

    logging.info("[2/3] Running daily clinical ledger outcome verification & gated Champion-Challenger tournament...")
    conn = get_connection()
    try:
        r_daily = run_champion_challenger_cycle(
            conn=conn,
            cycle_label="daily_production_sync_and_verify",
            ridge_lambda=45.0,
            tune_lambda_cv=True,
            recency_half_life_yr=4.5,
            include_dow=True,
            tune_ar_cv=True,
            cv_mode="rolling_4summer",
            enable_eb_pooling=True,
            enable_hybrid_lgbm=True,
            use_ipma_bias=True,
        )
        logging.info("Daily clinical tournament & ledger verification: %s", json.dumps(r_daily))
    finally:
        conn.close()

    logging.info("[3/3] Running global 4-tier validation, 5-cycle self-improvement, and live ledger verification...")
    res = run_global_multiscale_validation(save_json=True)
    logging.info(
        "Completed global cycle: %d units, %d verified ledger forecasts.",
        res["total_global_subnational_units"],
        res["live_forecast_ledger_verification"]["total_verified_forecasts"],
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="THERMA Daily Sync, Outcome Verification & Self-Improvement Pipeline")
    ap.add_argument("--skip-sync", action="store_true", help="Use cached public feeds without new HTTP fetches")
    args = ap.parse_args()
    run_daily_pipeline(skip_sync=args.skip_sync)


if __name__ == "__main__":
    main()
