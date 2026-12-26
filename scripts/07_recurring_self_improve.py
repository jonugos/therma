"""Standalone recurring self-improvement daemon/CLI for THERMA v1.0.0 (sync -> ledger verify -> Champion-Challenger)."""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from therma.data.air_quality import sync_air_quality
from therma.data.db import get_connection
from therma.data.evm_sico import sync_evm_sico
from therma.data.ipma_live import sync_ipma_live
from therma.data.sns_api import sync_sns_ed_national
from therma.data.weather_nwp import sync_national_weather
from therma.learning.self_improver import run_champion_challenger_cycle


def run_once(skip_sync: bool = False) -> dict:
    conn = get_connection()
    try:
        if not skip_sync:
            print("[THERMA Recurring] Syncing DGS eVM/SICO, IPMA, Open-Meteo (ERA5 + 14d), CAMS AQ (PM2.5/O3), and SNS 24/7 ED...")
            sync_ipma_live(conn)
            sync_evm_sico(conn)
            sync_national_weather(conn)
            sync_air_quality(conn)
            sync_sns_ed_national(conn)

        print("[THERMA Recurring] Running nested-CV multi-family Champion-Challenger tournament (v1.0.0)...")
        res = run_champion_challenger_cycle(
            conn=conn,
            cycle_label="cycle_recurring_autonomous",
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
        print("[THERMA Recurring] Result:", json.dumps(res, ensure_ascii=False))
        return res
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="THERMA Autonomous Recurring Self-Improvement Runner")
    parser.add_argument("--once", action="store_true", help="Run a single sync + self-improvement cycle and exit")
    parser.add_argument("--skip-sync", action="store_true", help="Skip live HTTP downloads and re-run tournament only")
    parser.add_argument("--loop-hours", type=float, default=6.0, help="Hours between recurring cycles in daemon mode")
    args = parser.parse_args()

    if args.once:
        run_once(skip_sync=args.skip_sync)
        return

    while True:
        try:
            run_once(skip_sync=args.skip_sync)
        except Exception as exc:
            print(f"[THERMA Recurring] Cycle failed (will retry next interval): {exc}")
        time.sleep(max(0.25, args.loop_hours) * 3600.0)


if __name__ == "__main__":
    main()
