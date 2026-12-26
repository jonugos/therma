"""National synoptic meteorology connector (Open-Meteo ERA5 2012-present + 14d Forecast across 22 anchors).

Computes psychrometric Stull (2011) Wet-Bulb Temperature (Twb), NOAA/Rothfusz Steadman Heat Index (HI),
and Magnus-Tetens Absolute Humidity alongside Apparent Temperature and radiative solar load.
"""

import logging
import math
import sqlite3
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List
from zoneinfo import ZoneInfo

import numpy as np
import requests

from therma.config import SYNOPTIC_ANCHORS
from therma.data.db import set_meta, utc_now_iso

logger = logging.getLogger(__name__)

LISBON_TZ = ZoneInfo("Europe/Lisbon")
ARCHIVE_START = "2012-01-01"
DAILY_VARS = [
    "temperature_2m_min",
    "temperature_2m_max",
    "temperature_2m_mean",
    "apparent_temperature_min",
    "apparent_temperature_mean",
    "apparent_temperature_max",
    "precipitation_sum",
    "wind_speed_10m_max",
    "relative_humidity_2m_min",
    "relative_humidity_2m_mean",
    "relative_humidity_2m_max",
    "shortwave_radiation_sum",
    "surface_pressure_mean",
]


def get_today_lisbon_str() -> str:
    return datetime.now(LISBON_TZ).strftime("%Y-%m-%d")


def compute_stull_wet_bulb_c(temp_c: Any, rh_pct: Any) -> Any:
    """Psychrometric Stull (2011) Wet-Bulb Temperature (C) from dry-bulb T (C) and relative humidity (%)."""
    t = np.asarray(temp_c, dtype=float)
    rh = np.clip(np.asarray(rh_pct, dtype=float), 5.0, 100.0)
    twb = (
        t * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(t + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * np.power(rh, 1.5) * np.arctan(0.023101 * rh)
        - 4.686035
    )
    return float(twb) if np.ndim(temp_c) == 0 else twb


def compute_noaa_heat_index_c(temp_c: Any, rh_pct: Any) -> Any:
    """NOAA / Rothfusz Steadman Heat Index (C) with low-RH (<13%) and high-RH (>85%) adjustments."""
    is_scalar = np.ndim(temp_c) == 0 and np.ndim(rh_pct) == 0
    t_c = np.atleast_1d(np.asarray(temp_c, dtype=float))
    rh = np.clip(np.atleast_1d(np.asarray(rh_pct, dtype=float)), 5.0, 100.0)
    tf = t_c * 9.0 / 5.0 + 32.0
    simple_f = 0.5 * (tf + 61.0 + ((tf - 68.0) * 1.2) + (rh * 0.094))
    hi_f = simple_f.copy()

    hot = (0.5 * (simple_f + tf)) >= 80.0
    if np.any(hot):
        t_h = tf[hot]
        r_h = rh[hot]
        roth = (
            -42.379
            + 2.04901523 * t_h
            + 10.14333127 * r_h
            - 0.22475541 * t_h * r_h
            - 0.00683783 * t_h * t_h
            - 0.05481717 * r_h * r_h
            + 0.00122874 * t_h * t_h * r_h
            + 0.00085282 * t_h * r_h * r_h
            - 0.00000199 * t_h * t_h * r_h * r_h
        )
        dry_adj = np.where(
            (r_h < 13.0) & (t_h >= 80.0) & (t_h <= 112.0),
            -((13.0 - r_h) / 4.0) * np.sqrt(np.clip((17.0 - np.abs(t_h - 95.0)) / 17.0, 0.0, 1.0)),
            0.0,
        )
        hum_adj = np.where(
            (r_h > 85.0) & (t_h >= 80.0) & (t_h <= 87.0),
            ((r_h - 85.0) / 10.0) * ((87.0 - t_h) / 5.0),
            0.0,
        )
        hi_f[hot] = roth + dry_adj + hum_adj

    hi_c = (hi_f - 32.0) * 5.0 / 9.0
    return float(hi_c[0]) if is_scalar else hi_c


def _clean_vals(vals: List[Any], default: float = 0.0) -> List[float]:
    if not vals:
        return []
    if not any(v is None for v in vals):
        return [round(float(v), 2) for v in vals]
    arr = np.array([np.nan if v is None else float(v) for v in vals], dtype=float)
    ok = np.where(~np.isnan(arr))[0]
    if len(ok) > 0:
        arr = np.interp(np.arange(len(arr)), ok, arr[ok])
    else:
        arr = np.full(len(arr), default, dtype=float)
    return [round(float(x), 2) for x in arr]


def _abs_humidity_gm3(tmean_c: float, rh_pct: float) -> float:
    es = 6.112 * math.exp((17.67 * tmean_c) / (tmean_c + 243.5))
    ah = (216.7 * (max(0.0, min(100.0, rh_pct)) / 100.0) * es) / (tmean_c + 273.15)
    return round(float(ah), 2)


def _fetch_batched(base_url: str, names: List[str], extra_params: str, chunk_size: int = 11) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    vstr = ",".join(DAILY_VARS)
    for start in range(0, len(names), chunk_size):
        chunk = names[start : start + chunk_size]
        lats = ",".join(f"{SYNOPTIC_ANCHORS[n][0]:.4f}" for n in chunk)
        lons = ",".join(f"{SYNOPTIC_ANCHORS[n][1]:.4f}" for n in chunk)
        url = f"{base_url}?latitude={lats}&longitude={lons}&daily={vstr}&{extra_params}&timezone=Europe%2FLisbon"
        payload = None
        for attempt in range(5):
            resp = requests.get(url, timeout=75)
            if resp.status_code == 429 or resp.status_code >= 500:
                wait_s = [15, 30, 65, 65, 65][attempt]
                logger.warning("Open-Meteo %d throttle; sleeping %ds (attempt %d/5)...", resp.status_code, wait_s, attempt + 1)
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            payload = resp.json()
            break
        if payload is None:
            resp.raise_for_status()
        if isinstance(payload, dict):
            payload = [payload]
        out.extend(payload)
        if start + chunk_size < len(names):
            time.sleep(2.5)
    return out


def _upsert_payloads(
    conn: sqlite3.Connection, names: List[str], payloads: List[Dict[str, Any]], today_str: str
) -> int:
    rows = []
    for name, loc in zip(names, payloads):
        daily = loc.get("daily", {})
        dates = daily.get("time", [])
        if not dates:
            continue
        elev = float(loc.get("elevation", 0.0))
        cleaned = {v: _clean_vals(daily.get(v, [None] * len(dates))) for v in DAILY_VARS}
        tmax_arr = np.array(cleaned["temperature_2m_max"], dtype=float)
        tmean_arr = np.array(cleaned["temperature_2m_mean"], dtype=float)
        rh_min_arr = np.array(cleaned["relative_humidity_2m_min"], dtype=float)
        rh_mean_arr = np.array(cleaned["relative_humidity_2m_mean"], dtype=float)
        # Daytime peak humid-heat uses afternoon RH (~min RH blended slightly with mean RH)
        rh_peak = np.clip(0.75 * rh_min_arr + 0.25 * rh_mean_arr, 5.0, 100.0)
        twb_max_arr = np.round(compute_stull_wet_bulb_c(tmax_arr, rh_peak), 2)
        twb_mean_arr = np.round(compute_stull_wet_bulb_c(tmean_arr, rh_mean_arr), 2)
        hi_max_arr = np.round(compute_noaa_heat_index_c(tmax_arr, rh_peak), 2)

        for i, dt in enumerate(dates):
            tm = cleaned["temperature_2m_mean"][i]
            rhm = cleaned["relative_humidity_2m_mean"][i]
            ah = _abs_humidity_gm3(tm, rhm)
            rows.append(
                (
                    name,
                    dt,
                    elev,
                    cleaned["temperature_2m_min"][i],
                    cleaned["temperature_2m_max"][i],
                    tm,
                    cleaned["apparent_temperature_min"][i],
                    cleaned["apparent_temperature_mean"][i],
                    cleaned["apparent_temperature_max"][i],
                    cleaned["precipitation_sum"][i],
                    cleaned["wind_speed_10m_max"][i],
                    cleaned["relative_humidity_2m_min"][i],
                    rhm,
                    cleaned["relative_humidity_2m_max"][i],
                    cleaned["shortwave_radiation_sum"][i],
                    cleaned["surface_pressure_mean"][i],
                    ah,
                    float(twb_max_arr[i]),
                    float(twb_mean_arr[i]),
                    float(hi_max_arr[i]),
                    1 if dt > today_str else 0,
                )
            )
    conn.executemany(
        """
        INSERT OR REPLACE INTO synoptic_weather_daily(
            anchor, date, grid_elev_m, tmin_c, tmax_c, tmean_c,
            tapp_min_c, tapp_mean_c, tapp_max_c, precip_mm, wind_max_kmh,
            rh_min_pct, rh_mean_pct, rh_max_pct, solar_mj, pressure_hpa,
            abs_humidity_gm3, twb_max_c, twb_mean_c, hi_max_c, is_forecast
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()
    return len(rows)


def sync_national_weather(conn: sqlite3.Connection, force_full: bool = False) -> Dict[str, Any]:
    """Sync 2012-01-01 .. (Today + 14d) biometeorological grid across all 22 national synoptic anchors."""
    today_str = get_today_lisbon_str()
    today_dt = datetime.strptime(today_str, "%Y-%m-%d")
    arch_end = (today_dt - timedelta(days=7)).strftime("%Y-%m-%d")
    names = list(SYNOPTIC_ANCHORS.keys())

    row = conn.execute(
        "SELECT COUNT(*) AS n, MIN(date) AS dmin FROM synoptic_weather_daily WHERE twb_max_c IS NOT NULL"
    ).fetchone()
    cnt = int(row["n"] or 0) if row else 0
    dmin = str(row["dmin"] or "9999-99-99") if row else "9999-99-99"
    need_full = force_full or cnt < 95000 or dmin > "2012-01-10"

    arch_rows = 0
    if need_full:
        logger.info("Fetching full 13-var Open-Meteo ERA5 archive (%s to %s) for %d anchors...", ARCHIVE_START, arch_end, len(names))
        for s_dt, e_dt in [(ARCHIVE_START, "2019-12-31"), ("2020-01-01", arch_end)]:
            slice_cnt = int(
                conn.execute(
                    "SELECT COUNT(*) AS n FROM synoptic_weather_daily WHERE date >= ? AND date <= ? AND twb_max_c IS NOT NULL",
                    (s_dt, e_dt),
                ).fetchone()["n"]
                or 0
            )
            n_days_slice = (datetime.strptime(e_dt, "%Y-%m-%d") - datetime.strptime(s_dt, "%Y-%m-%d")).days + 1
            if (not force_full) and slice_cnt >= int(0.95 * n_days_slice * len(names)):
                logger.info("Archive slice %s..%s already cached (%d rows); skipping.", s_dt, e_dt, slice_cnt)
                continue
            arch_payloads = _fetch_batched(
                "https://archive-api.open-meteo.com/v1/archive",
                names,
                f"start_date={s_dt}&end_date={e_dt}",
                chunk_size=11,
            )
            arch_rows += _upsert_payloads(conn, names, arch_payloads, today_str)
            time.sleep(8.0)

    fc_payloads = _fetch_batched(
        "https://api.open-meteo.com/v1/forecast",
        names,
        "past_days=14&forecast_days=15",
        chunk_size=22,
    )
    fc_rows = _upsert_payloads(conn, names, fc_payloads, today_str)
    set_meta(conn, "weather_last_sync", utc_now_iso())
    logger.info("Synced national weather (13 vars + Twb/HI): %d archive rows, %d forecast rows.", arch_rows, fc_rows)
    return {"status": "ok", "today_date": today_str, "archive_rows": arch_rows, "forecast_rows": fc_rows}
