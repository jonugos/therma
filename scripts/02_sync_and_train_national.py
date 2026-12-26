"""Step 2: Synchronize all 6 free open-data sources and run initial THERMA national training."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from therma.data.air_quality import sync_air_quality
from therma.data.db import get_connection, get_db_summary
from therma.data.evm_sico import sync_evm_sico
from therma.data.ipma_live import sync_ipma_live
from therma.data.nwp_hindcast import sync_nwp_hindcasts
from therma.data.sns_api import sync_sns_ed_national
from therma.data.weather_nwp import sync_national_weather
from therma.learning.self_improver import run_champion_challenger_cycle


def main() -> None:
    conn = get_connection()
    try:
        print("[1/7] Syncing DGS eVM/SICO national mortality (41 ULS, 20 Districts, exact >=75y, causes, place)...")
        print("  SICO:", json.dumps(sync_evm_sico(conn), ensure_ascii=False))
        print("[2/7] Syncing IPMA Open Data (physical stations + district warnings)...")
        print("  IPMA:", json.dumps(sync_ipma_live(conn), ensure_ascii=False))
        print("[3/7] Syncing Open-Meteo ERA5 (2012 - present) + 14d Forecast (13 vars + Wet-Bulb/HI)...")
        print("  Weather:", json.dumps(sync_national_weather(conn), ensure_ascii=False))
        print("[4/7] Syncing CAMS/Open-Meteo Air Quality (PM2.5_max wildfire smoke & O3_max)...")
        print("  AQ:", json.dumps(sync_air_quality(conn), ensure_ascii=False))
        print("[5/7] Syncing Portal da Transparencia SNS (24/7 Hospital ED CSH volume & urgent acuity)...")
        print("  SNS ED:", json.dumps(sync_sns_ed_national(conn), ensure_ascii=False))
        print("[6/7] Syncing Archived ECMWF IFS 0.25 deg Summer Previous Runs (2024 - 2026)...")
        print("  NWP Hindcasts:", json.dumps(sync_nwp_hindcasts(conn), ensure_ascii=False))
        print("[7/7] Running Initial Champion-Challenger Training...")
        r_cc = run_champion_challenger_cycle(
            conn=conn,
            cycle_label="cycle_1_baseline_heat_dlnm",
            ridge_lambda=45.0,
            enable_hybrid_lgbm=False,
            use_ipma_bias=False,
        )
        print("  Cycle 1:", json.dumps(r_cc, ensure_ascii=False))
        print("\nDatabase Summary:")
        print(json.dumps(get_db_summary(conn), indent=2, ensure_ascii=False))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
