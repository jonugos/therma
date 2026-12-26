"""SQLite WAL persistence layer for THERMA v1.0.0 (open heat-mortality, biometeo, CAMS smoke/O3, 24/7 ED & NWP hindcasts)."""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from therma.config import DB_PATH


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def assign_summer_season(date_str: str) -> Optional[str]:
    """Assign primary warm surveillance season strictly from May 1 through September 30."""
    if not date_str or len(date_str) < 7:
        return None
    y = int(date_str[:4])
    m = int(date_str[5:7])
    if 5 <= m <= 9:
        return f"{y}"
    return None


def assign_extended_warm_season(date_str: str) -> Optional[str]:
    """Assign extended warm season including April and October shoulder heatwaves (Apr 1 - Oct 31)."""
    if not date_str or len(date_str) < 7:
        return None
    y = int(date_str[:4])
    m = int(date_str[5:7])
    if 4 <= m <= 10:
        return f"{y}"
    return None


def _ensure_columns(conn: sqlite3.Connection, table: str, col_defs: List[Tuple[str, str]]) -> None:
    existing = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    for col, ctype in col_defs:
        if col not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ctype}")


def get_connection(db_path: Path = None) -> sqlite3.Connection:
    path = db_path or DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    init_schema(conn)
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS sico_uls_daily (
            uls TEXT NOT NULL,
            date TEXT NOT NULL,
            deaths REAL NOT NULL,
            PRIMARY KEY (uls, date)
        );

        CREATE TABLE IF NOT EXISTS sico_district_daily (
            district TEXT NOT NULL,
            date TEXT NOT NULL,
            deaths REAL NOT NULL,
            PRIMARY KEY (district, date)
        );

        CREATE TABLE IF NOT EXISTS sico_national_age_daily (
            date TEXT PRIMARY KEY,
            deaths_total REAL,
            deaths_65_74 REAL,
            deaths_75_84 REAL,
            deaths_85p REAL,
            deaths_65p REAL,
            deaths_75p REAL
        );

        CREATE TABLE IF NOT EXISTS sico_national_causes_daily (
            date TEXT PRIMARY KEY,
            deaths_natural REAL,
            deaths_external REAL,
            deaths_investigation REAL,
            natural_share REAL
        );

        CREATE TABLE IF NOT EXISTS sico_national_place_daily (
            date TEXT PRIMARY KEY,
            deaths_hospital REAL,
            deaths_home REAL,
            deaths_other_erpi REAL,
            deaths_home_erpi REAL,
            vulnerable_place_share REAL
        );

        CREATE TABLE IF NOT EXISTS sico_municipality_weekly (
            municipality TEXT NOT NULL,
            year_week TEXT NOT NULL,
            deaths REAL NOT NULL,
            PRIMARY KEY (municipality, year_week)
        );

        CREATE TABLE IF NOT EXISTS ipma_stations_live (
            station_id INTEGER PRIMARY KEY,
            name TEXT,
            lat REAL,
            lon REAL,
            municipality TEXT,
            uls TEXT,
            district TEXT,
            latest_temp_c REAL,
            min_temp_24h_c REAL,
            max_temp_24h_c REAL,
            humidity_pct REAL,
            wind_kmh REAL,
            precip_24h_mm REAL,
            observed_at TEXT
        );

        CREATE TABLE IF NOT EXISTS ipma_warnings_live (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            area_code TEXT,
            district TEXT,
            awareness_type TEXT,
            level TEXT,
            start_time TEXT,
            end_time TEXT,
            text TEXT
        );

        CREATE TABLE IF NOT EXISTS synoptic_weather_daily (
            anchor TEXT NOT NULL,
            date TEXT NOT NULL,
            grid_elev_m REAL,
            tmin_c REAL,
            tmax_c REAL,
            tmean_c REAL,
            tapp_min_c REAL,
            tapp_mean_c REAL,
            tapp_max_c REAL,
            precip_mm REAL,
            wind_max_kmh REAL,
            rh_min_pct REAL,
            rh_mean_pct REAL,
            rh_max_pct REAL,
            solar_mj REAL,
            pressure_hpa REAL,
            abs_humidity_gm3 REAL,
            twb_max_c REAL,
            twb_mean_c REAL,
            hi_max_c REAL,
            is_forecast INTEGER DEFAULT 0,
            PRIMARY KEY (anchor, date)
        );

        CREATE TABLE IF NOT EXISTS nwp_hindcast_daily (
            anchor TEXT NOT NULL,
            date TEXT NOT NULL,
            lead_days INTEGER NOT NULL,
            tmin_c REAL,
            tmax_c REAL,
            tmean_c REAL,
            PRIMARY KEY (anchor, date, lead_days)
        );

        CREATE TABLE IF NOT EXISTS air_quality_daily (
            anchor TEXT NOT NULL,
            date TEXT NOT NULL,
            pm25_mean REAL,
            pm25_max REAL,
            pm10_mean REAL,
            no2_mean REAL,
            o3_max REAL,
            is_forecast INTEGER DEFAULT 0,
            PRIMARY KEY (anchor, date)
        );

        CREATE TABLE IF NOT EXISTS sns_ed_regional_daily (
            region TEXT NOT NULL,
            date TEXT NOT NULL,
            csp_total REAL,
            csp_flu REAL,
            ed_episodes REAL,
            ed_green_blue_pct REAL,
            ed_urgent_pct REAL,
            ed_wait_min REAL,
            ed_resp_pct REAL,
            PRIMARY KEY (region, date)
        );

        CREATE TABLE IF NOT EXISTS forecast_ledger (
            issued_date TEXT NOT NULL,
            target_date TEXT NOT NULL,
            lead_days INTEGER NOT NULL,
            level TEXT NOT NULL,
            region_id TEXT NOT NULL,
            pred_deaths REAL,
            pred_therma REAL,
            baseline_deaths REAL,
            PRIMARY KEY (issued_date, target_date, level, region_id)
        );

        CREATE TABLE IF NOT EXISTS self_improvement_runs (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_at TEXT NOT NULL,
            cycle_label TEXT NOT NULL,
            n_regions INTEGER,
            mean_rmse_baseline REAL,
            mean_rmse_dlnm REAL,
            mean_rmse_champion REAL,
            skill_gain_vs_baseline_pct REAL,
            n_promoted_hybrid INTEGER,
            details_json TEXT
        );

        CREATE TABLE IF NOT EXISTS sync_meta (
            key TEXT PRIMARY KEY,
            value TEXT
        );

        CREATE TABLE IF NOT EXISTS global_weather_daily (
            region_id TEXT NOT NULL,
            tier TEXT NOT NULL,
            date TEXT NOT NULL,
            tmin_c REAL,
            tmax_c REAL,
            tmean_c REAL,
            tapp_max_c REAL,
            rh_mean_pct REAL,
            solar_mj REAL,
            twb_max_c REAL,
            hi_max_c REAL,
            PRIMARY KEY (region_id, date)
        );

        CREATE TABLE IF NOT EXISTS global_aq_daily (
            region_id TEXT NOT NULL,
            date TEXT NOT NULL,
            pm25_max REAL,
            o3_max REAL,
            PRIMARY KEY (region_id, date)
        );

        CREATE TABLE IF NOT EXISTS global_mortality_weekly (
            region_id TEXT NOT NULL,
            tier TEXT NOT NULL,
            country_iso3 TEXT NOT NULL,
            age_group TEXT NOT NULL,
            iso_year INTEGER NOT NULL,
            iso_week INTEGER NOT NULL,
            week_start_date TEXT NOT NULL,
            week_end_date TEXT NOT NULL,
            deaths REAL NOT NULL,
            source TEXT,
            PRIMARY KEY (region_id, age_group, iso_year, iso_week)
        );

        CREATE INDEX IF NOT EXISTS idx_sico_uls_date ON sico_uls_daily(date);
        CREATE INDEX IF NOT EXISTS idx_sico_dist_date ON sico_district_daily(date);
        CREATE INDEX IF NOT EXISTS idx_weather_date ON synoptic_weather_daily(date);
        CREATE INDEX IF NOT EXISTS idx_nwp_hindcast_date ON nwp_hindcast_daily(date, lead_days);
        CREATE INDEX IF NOT EXISTS idx_aq_date ON air_quality_daily(date);
        CREATE INDEX IF NOT EXISTS idx_sns_ed_date ON sns_ed_regional_daily(date);
        CREATE INDEX IF NOT EXISTS idx_global_weather_reg ON global_weather_daily(region_id, date);
        CREATE INDEX IF NOT EXISTS idx_global_aq_reg ON global_aq_daily(region_id, date);
        CREATE INDEX IF NOT EXISTS idx_global_mort_reg ON global_mortality_weekly(region_id, age_group, week_start_date);
        """
    )
    _ensure_columns(conn, "sico_national_age_daily", [("deaths_75p", "REAL")])
    _ensure_columns(conn, "sico_national_place_daily", [("deaths_home_erpi", "REAL")])
    conn.commit()


def set_meta(conn: sqlite3.Connection, key: str, value: Any) -> None:
    s = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    conn.execute("INSERT OR REPLACE INTO sync_meta(key, value) VALUES (?, ?)", (key, s))
    conn.commit()


def get_meta(conn: sqlite3.Connection, key: str, default: Any = None) -> Any:
    row = conn.execute("SELECT value FROM sync_meta WHERE key = ?", (key,)).fetchone()
    if row is None:
        return default
    try:
        return json.loads(row["value"])
    except Exception:
        return row["value"]


def get_db_summary(conn: sqlite3.Connection) -> Dict[str, Any]:
    out = {}
    for name, q in [
        ("sico_uls", "SELECT COUNT(*) AS n, COUNT(DISTINCT uls) AS n_units, MIN(date) AS dmin, MAX(date) AS dmax FROM sico_uls_daily"),
        ("sico_districts", "SELECT COUNT(*) AS n, COUNT(DISTINCT district) AS n_units, MIN(date) AS dmin, MAX(date) AS dmax FROM sico_district_daily"),
        ("sico_age", "SELECT COUNT(*) AS n, MIN(date) AS dmin, MAX(date) AS dmax FROM sico_national_age_daily"),
        ("sico_causes", "SELECT COUNT(*) AS n, MIN(date) AS dmin, MAX(date) AS dmax FROM sico_national_causes_daily"),
        ("sico_places", "SELECT COUNT(*) AS n, MIN(date) AS dmin, MAX(date) AS dmax FROM sico_national_place_daily"),
        ("sico_concelhos_weekly", "SELECT COUNT(*) AS n, COUNT(DISTINCT municipality) AS n_units FROM sico_municipality_weekly"),
        ("ipma_stations", "SELECT COUNT(*) AS n, MAX(observed_at) AS latest FROM ipma_stations_live"),
        ("ipma_warnings", "SELECT COUNT(*) AS n FROM ipma_warnings_live WHERE level IN ('yellow', 'orange', 'red')"),
        ("synoptic_weather", "SELECT COUNT(*) AS n, COUNT(DISTINCT anchor) AS n_units, MIN(date) AS dmin, MAX(date) AS dmax FROM synoptic_weather_daily"),
        ("nwp_hindcast", "SELECT COUNT(*) AS n, COUNT(DISTINCT anchor) AS n_units, MIN(date) AS dmin, MAX(date) AS dmax FROM nwp_hindcast_daily"),
        ("air_quality", "SELECT COUNT(*) AS n, COUNT(DISTINCT anchor) AS n_units, MIN(date) AS dmin, MAX(date) AS dmax FROM air_quality_daily"),
        ("sns_ed", "SELECT COUNT(*) AS n, COUNT(DISTINCT region) AS n_units, MIN(date) AS dmin, MAX(date) AS dmax FROM sns_ed_regional_daily"),
        ("improvement_runs", "SELECT COUNT(*) AS n FROM self_improvement_runs"),
    ]:
        row = conn.execute(q).fetchone()
        out[name] = dict(row) if row else {}
    return out
