"""Archived operational NWP forecast hindcast connector (Open-Meteo Previous Runs API, ECMWF IFS 0.25 deg, D+1..D+7).

Fetches temperature_2m_previous_day1..7 across 2024 - 2026 warm seasons (Apr 10 - Sep 30, including April warm-up),
strictly omitting slow derived apparent_temperature from Previous Runs queries.
"""

import logging
import sqlite3
import time
from typing import Any, Dict, List, Tuple

import pandas as pd
import requests

from therma.config import SYNOPTIC_ANCHORS
from therma.data.db import set_meta, utc_now_iso

logger = logging.getLogger(__name__)

PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
LEADS = [1, 2, 3, 4, 5, 6, 7]

# Three complete operational summers (2024 - 2026) with 21-day April warm-up for lags & 30d acclimatization
SUMMER_HINDCAST_WINDOWS: List[Tuple[str, str]] = [
    ("2024-04-10", "2024-09-30"),
    ("2025-04-10", "2025-09-30"),
    ("2026-04-10", "2026-09-30"),
]


def _fetch_window_chunk(
    names: List[str],
    start_date: str,
    end_date: str,
) -> List[Dict[str, Any]]:
    lats = ",".join(f"{SYNOPTIC_ANCHORS[n][0]:.4f}" for n in names)
    lons = ",".join(f"{SYNOPTIC_ANCHORS[n][1]:.4f}" for n in names)
    hourly_vars = [f"temperature_2m_previous_day{k}" for k in LEADS]
    url = (
        f"{PREVIOUS_RUNS_URL}?latitude={lats}&longitude={lons}"
        f"&models=ecmwf_ifs025&hourly={','.join(hourly_vars)}"
        f"&start_date={start_date}&end_date={end_date}&timezone=Europe%2FLisbon"
    )
    payload = None
    for attempt in range(5):
        try:
            resp = requests.get(url, timeout=90)
            if resp.status_code == 429 and "hourly api request limit" in resp.text.lower():
                raise RuntimeError(f"Open-Meteo hourly rate limit active: {resp.text[:160]}")
            if resp.status_code == 429 or resp.status_code >= 500:
                wait_s = [5, 12, 25, 45, 60][attempt]
                logger.warning("Open-Meteo Previous Runs %d; sleeping %ds (attempt %d/5)...", resp.status_code, wait_s, attempt + 1)
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            payload = resp.json()
            break
        except requests.exceptions.RequestException as exc:
            wait_s = [5, 12, 25, 45, 60][attempt]
            logger.warning("Open-Meteo Previous Runs network error (%s); sleeping %ds (attempt %d/5)...", exc, wait_s, attempt + 1)
            if attempt == 4:
                raise
            time.sleep(wait_s)
    if payload is None:
        raise RuntimeError(f"Failed fetching Open-Meteo Previous Runs for {names} {start_date}..{end_date}")
    if isinstance(payload, dict):
        payload = [payload]
    return payload


def _aggregate_hourly_to_daily(anchor: str, loc: Dict[str, Any]) -> List[Tuple[Any, ...]]:
    hourly = loc.get("hourly", {})
    times = hourly.get("time", [])
    if not times:
        return []
    dates = [str(t)[:10] for t in times]
    rows: List[Tuple[Any, ...]] = []
    for k in LEADS:
        t_vals = hourly.get(f"temperature_2m_previous_day{k}")
        if not t_vals:
            continue
        df = pd.DataFrame({"date": dates, "t": pd.to_numeric(t_vals, errors="coerce")})
        for d_str, g in df.groupby("date", sort=True):
            t_valid = g["t"].dropna()
            if len(t_valid) < 12:
                continue
            rows.append(
                (
                    anchor,
                    d_str,
                    int(k),
                    round(float(t_valid.min()), 2),
                    round(float(t_valid.max()), 2),
                    round(float(t_valid.mean()), 2),
                )
            )
    return rows


def sync_nwp_hindcasts(conn: sqlite3.Connection, force: bool = False) -> Dict[str, Any]:
    """Fetch and cache archived operational ECMWF IFS 0.25 deg summer forecasts (D+1..D+7) across all 22 anchors."""
    existing = int(conn.execute("SELECT COUNT(*) AS n FROM nwp_hindcast_daily").fetchone()["n"] or 0)
    if (not force) and existing >= 70000:
        logger.info("nwp_hindcast_daily already populated (%d rows); skipping remote fetch.", existing)
        return {"status": "cached", "rows": existing}

    names = list(SYNOPTIC_ANCHORS.keys())
    total_rows = 0
    chunk_size = 11
    for start_date, end_date in SUMMER_HINDCAST_WINDOWS:
        n_days_win = (pd.Timestamp(end_date) - pd.Timestamp(start_date)).days + 1
        min_expected = int(0.80 * n_days_win * len(LEADS))
        missing_names = []
        for anc in names:
            cnt = int(
                conn.execute(
                    "SELECT COUNT(*) AS n FROM nwp_hindcast_daily WHERE anchor = ? AND date >= ? AND date <= ?",
                    (anc, start_date, end_date),
                ).fetchone()["n"]
                or 0
            )
            if force or cnt < min_expected:
                missing_names.append(anc)
        if not missing_names:
            logger.info("Summer hindcast window %s..%s already cached for all 22 anchors.", start_date, end_date)
            continue
        for i in range(0, len(missing_names), chunk_size):
            chunk = missing_names[i : i + chunk_size]
            payloads = _fetch_window_chunk(chunk, start_date, end_date)
            batch_rows: List[Tuple[Any, ...]] = []
            for anchor, loc in zip(chunk, payloads):
                batch_rows.extend(_aggregate_hourly_to_daily(anchor, loc))
            if batch_rows:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO nwp_hindcast_daily
                    (anchor, date, lead_days, tmin_c, tmax_c, tmean_c)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    batch_rows,
                )
                conn.commit()
                total_rows += len(batch_rows)
            time.sleep(0.8)
        logger.info("Synced archived ECMWF IFS summer hindcasts for %s to %s (new rows=%d).", start_date, end_date, total_rows)

    set_meta(conn, "nwp_hindcast_last_sync", utc_now_iso())
    final_cnt = int(conn.execute("SELECT COUNT(*) AS n FROM nwp_hindcast_daily").fetchone()["n"] or 0)
    return {"status": "ok", "inserted_rows": total_rows, "rows": final_cnt}
