"""Turnkey CLI to run THERMA v1.0.0 on any custom city, district, state, or country.

Examples:
  # Mode 1: Daily mortality CSV (columns: date,deaths)
  python scripts/10_run_custom_geography.py --mode daily --name "Lisbon" --lat 38.72 --lon -9.14 \\
      --elderly-pct 23.1 --gdp-ppp 42000 --urban-pop 2800000 --mortality-csv lisbon_daily.csv --out forecast.json

  # Mode 2: Weekly mortality CSV (columns: iso_week,deaths) -> DAILY 14-day forecast via Basagana-Ballester
  python scripts/10_run_custom_geography.py --mode weekly --name "Lyon" --lat 45.76 --lon 4.84 \\
      --elderly-pct 20.5 --gdp-ppp 54000 --urban-pop 1400000 --mortality-csv lyon_weekly.csv --out forecast.json

  # Mode 3: Unmonitored geography (ZERO mortality CSV required; 6D mvmeta spatial meta-prediction)
  python scripts/10_run_custom_geography.py --mode unmonitored --name "Nairobi" --lat -1.29 --lon 36.82 \\
      --elderly-pct 3.2 --gdp-ppp 6200 --urban-pop 4900000 --out forecast.json
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from therma.custom_geography import (
    fetch_custom_weather_and_forecast,
    run_custom_geography_forecast,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run THERMA v1.0.0 on a custom geography.")
    ap.add_argument("--mode", required=True, choices=["daily", "weekly", "unmonitored"])
    ap.add_argument("--name", default="Custom Region")
    ap.add_argument("--lat", required=True, type=float)
    ap.add_argument("--lon", required=True, type=float)
    ap.add_argument("--elderly-pct", type=float, default=18.0)
    ap.add_argument("--gdp-ppp", type=float, default=35000.0)
    ap.add_argument("--urban-pop", type=float, default=500000.0)
    ap.add_argument("--mortality-csv", type=str, default=None)
    ap.add_argument("--forecast-days", type=int, default=14)
    ap.add_argument("--out", type=str, default="therma_custom_forecast.json")
    args = ap.parse_args()

    mort_df = pd.read_csv(args.mortality_csv) if args.mortality_csv else None
    hist_df, fcst_df = fetch_custom_weather_and_forecast(
        args.lat, args.lon, forecast_days=args.forecast_days
    )
    res = run_custom_geography_forecast(
        mode=args.mode,
        lat=args.lat,
        lon=args.lon,
        weather_history_df=hist_df,
        weather_forecast_df=fcst_df,
        mortality_df=mort_df,
        elderly_pct=args.elderly_pct,
        gdp_ppp_pc=args.gdp_ppp,
        urban_pop=args.urban_pop,
        region_name=args.name,
    )
    out_p = Path(args.out)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    csv_p = out_p.with_suffix(".csv")
    pd.DataFrame(res["forecast_days"]).to_csv(csv_p, index=False)
    print(f"THERMA v1.0.0 ({args.mode}) forecast for {args.name} saved to {out_p} and {csv_p}")
    print(f"  MMT={res['mmt_c']} C | 6D Mahalanobis D_M={res['mahalanobis_distance_6d']} ({res['domain_status']})")


if __name__ == "__main__":
    main()
