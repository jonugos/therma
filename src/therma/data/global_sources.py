"""Zero-key, rate-limit-free open data connectors for THERMA v1.0.0 across Global Sovereign Nations,
North American Sub-National (52 US States/Jurisdictions), Pan-European Sub-National (NUTS-2/NUTS-3
& Age-Stratified 65+/85+), Global Multi-Continent Archived ECMWF IFS NWP Hindcasts, and 51-Member
ECMWF IFS 14-Day Ensembles.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import io
import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import zipfile

import numpy as np
import pandas as pd
import requests
from shapely.geometry import Point, shape
from shapely.strtree import STRtree

from therma.config import DATA_CACHE_DIR, DATA_GEO_DIR

logger = logging.getLogger(__name__)

GLOBAL_CACHE_DIR = DATA_CACHE_DIR / "global"
METEOSTAT_DAILY_DIR = GLOBAL_CACHE_DIR / "meteostat_daily"

WORLD_MORTALITY_URL = "https://raw.githubusercontent.com/akarlinsky/world_mortality/main/world_mortality.csv"
EUROSTAT_BASE = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"
GISCO_CNTR_URL = "https://gisco-services.ec.europa.eu/distribution/v2/countries/geojson/CNTR_RG_60M_2020_4326.geojson"
GISCO_NUTS1_URL = "https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_20M_2021_4326_LEVL_1.geojson"
GISCO_NUTS2_URL = "https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_20M_2021_4326_LEVL_2.geojson"
GISCO_NUTS3_URL = "https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_60M_2021_4326_LEVL_3.geojson"
US_STATES_GEOJSON_URL = "https://raw.githubusercontent.com/PublicaMundi/MappingAPI/master/data/geojson/us-states.json"
METEOSTAT_STATIONS_URL = "https://bulk.meteostat.net/v2/stations/lite.json.gz"
METEOSTAT_DAILY_URL = "https://bulk.meteostat.net/v2/daily/{sid}.csv.gz"
WORLDBANK_BASE = "https://api.worldbank.org/v2/country/all/indicator"
GEONAMES_CITIES15000_URL = "https://download.geonames.org/export/dump/cities15000.zip"
CDC_3YF8_URL = "https://data.cdc.gov/resource/3yf8-kanr.json"
CDC_MUZY_URL = "https://data.cdc.gov/resource/muzy-jte6.json"
CDC_R8KW_URL = "https://data.cdc.gov/resource/r8kw-7aab.json"
CDC_AGE_URL = "https://data.cdc.gov/resource/y5bj-9g5w.json"
SPAIN_MOMO_DAILY_URL = "https://momo.isciii.es/public/momo/data"
DESTATIS_HIST_URL = "https://www.destatis.de/static/DE/dokumente/5126108209005_SB.xlsx"
DESTATIS_CURR_URL = "https://www.destatis.de/DE/Themen/Gesellschaft-Umwelt/Bevoelkerung/Sterbefaelle-Lebenserwartung/Publikationen/Downloads-Sterbefaelle/statistischer-bericht-sterbefaelle-tage-wochen-monate-aktuell-5126109.xlsx?__blob=publicationFile"
NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
OPENMETEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPENMETEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPENMETEO_ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
OPENMETEO_PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"

US_STATE_NAME_TO_CODE: Dict[str, str] = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA",
    "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE", "District of Columbia": "DC",
    "Florida": "FL", "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL",
    "Indiana": "IN", "Iowa": "IA", "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA",
    "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN",
    "Mississippi": "MS", "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV",
    "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY",
    "New York City": "NYC", "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH",
    "Oklahoma": "OK", "Oregon": "OR", "Pennsylvania": "PA", "Puerto Rico": "PR",
    "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD", "Tennessee": "TN",
    "Texas": "TX", "Utah": "UT", "Vermont": "VT", "Virginia": "VA", "Washington": "WA",
    "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY",
}

EUROSTAT_ISO2_TO_GEONAMES: Dict[str, str] = {"EL": "GR", "UK": "GB"}

EUROSTAT_ISO2_TO_ISO3: Dict[str, str] = {
    "AT": "AUT", "BE": "BEL", "BG": "BGR", "CH": "CHE", "CY": "CYP", "CZ": "CZE",
    "DE": "DEU", "DK": "DNK", "EE": "EST", "EL": "GRC", "ES": "ESP", "FI": "FIN",
    "FR": "FRA", "HR": "HRV", "HU": "HUN", "IE": "IRL", "IS": "ISL", "IT": "ITA",
    "LI": "LIE", "LT": "LTU", "LU": "LUX", "LV": "LVA", "MT": "MLT", "NL": "NLD",
    "NO": "NOR", "PL": "POL", "PT": "PRT", "RO": "ROU", "RS": "SRB", "SE": "SWE",
    "SI": "SVN", "SK": "SVK", "UK": "GBR",
}

# 20 Global Sentinel Capitals/Metros across all 6 populated continents & both hemispheres
GLOBAL_SENTINEL_METROS: List[Dict[str, Any]] = [
    {"unit_id": "US-NY", "iso3": "USA", "city": "New York", "continent": "North America", "hemisphere": "Boreal", "lat": 40.71, "lon": -74.01},
    {"unit_id": "US-CA", "iso3": "USA", "city": "Los Angeles", "continent": "North America", "hemisphere": "Boreal", "lat": 34.05, "lon": -118.24},
    {"unit_id": "US-AZ", "iso3": "USA", "city": "Phoenix", "continent": "North America", "hemisphere": "Boreal", "lat": 33.45, "lon": -112.07},
    {"unit_id": "US-TX", "iso3": "USA", "city": "Dallas", "continent": "North America", "hemisphere": "Boreal", "lat": 32.78, "lon": -96.80},
    {"unit_id": "CAN", "iso3": "CAN", "city": "Toronto", "continent": "North America", "hemisphere": "Boreal", "lat": 43.65, "lon": -79.38},
    {"unit_id": "MEX", "iso3": "MEX", "city": "Mexico City", "continent": "North America", "hemisphere": "Boreal", "lat": 19.43, "lon": -99.13},
    {"unit_id": "ESP", "iso3": "ESP", "city": "Madrid", "continent": "Europe", "hemisphere": "Boreal", "lat": 40.42, "lon": -3.70},
    {"unit_id": "FRA", "iso3": "FRA", "city": "Paris", "continent": "Europe", "hemisphere": "Boreal", "lat": 48.86, "lon": 2.35},
    {"unit_id": "ITA", "iso3": "ITA", "city": "Rome", "continent": "Europe", "hemisphere": "Boreal", "lat": 41.90, "lon": 12.50},
    {"unit_id": "DEU", "iso3": "DEU", "city": "Berlin", "continent": "Europe", "hemisphere": "Boreal", "lat": 52.52, "lon": 13.40},
    {"unit_id": "GRC", "iso3": "GRC", "city": "Athens", "continent": "Europe", "hemisphere": "Boreal", "lat": 37.98, "lon": 23.73},
    {"unit_id": "GBR", "iso3": "GBR", "city": "London", "continent": "Europe", "hemisphere": "Boreal", "lat": 51.51, "lon": -0.13},
    {"unit_id": "PRT", "iso3": "PRT", "city": "Lisbon", "continent": "Europe", "hemisphere": "Boreal", "lat": 38.72, "lon": -9.14},
    {"unit_id": "KOR", "iso3": "KOR", "city": "Seoul", "continent": "Asia", "hemisphere": "Boreal", "lat": 37.57, "lon": 126.98},
    {"unit_id": "ISR", "iso3": "ISR", "city": "Tel Aviv", "continent": "Asia", "hemisphere": "Boreal", "lat": 32.09, "lon": 34.78},
    {"unit_id": "CHL", "iso3": "CHL", "city": "Santiago", "continent": "South America", "hemisphere": "Austral", "lat": -33.45, "lon": -70.67},
    {"unit_id": "COL", "iso3": "COL", "city": "Bogota", "continent": "South America", "hemisphere": "Equatorial", "lat": 4.71, "lon": -74.07},
    {"unit_id": "AUS", "iso3": "AUS", "city": "Sydney", "continent": "Oceania", "hemisphere": "Austral", "lat": -33.87, "lon": 151.21},
    {"unit_id": "NZL", "iso3": "NZL", "city": "Auckland", "continent": "Oceania", "hemisphere": "Austral", "lat": -36.85, "lon": 174.76},
    {"unit_id": "ZAF", "iso3": "ZAF", "city": "Johannesburg", "continent": "Africa", "hemisphere": "Austral", "lat": -26.20, "lon": 28.05},
]


def _ensure_dirs() -> None:
    GLOBAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    METEOSTAT_DAILY_DIR.mkdir(parents=True, exist_ok=True)
    DATA_GEO_DIR.mkdir(parents=True, exist_ok=True)


def _haversine_km_vec(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 6371.0
    p1 = math.radians(lat1)
    p2 = np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + math.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def fetch_gisco_boundaries(force: bool = False) -> Dict[str, Dict[str, Any]]:
    """Fetch and cache public-domain GeoJSONs for World Countries, Europe NUTS-1/2/3, and US States."""
    _ensure_dirs()
    targets = {
        "world": (GISCO_CNTR_URL, DATA_GEO_DIR / "world_countries.geojson"),
        "nuts1": (GISCO_NUTS1_URL, DATA_GEO_DIR / "europe_nuts1.geojson"),
        "nuts2": (GISCO_NUTS2_URL, DATA_GEO_DIR / "europe_nuts2.geojson"),
        "nuts3": (GISCO_NUTS3_URL, DATA_GEO_DIR / "europe_nuts3.geojson"),
        "us_states": (US_STATES_GEOJSON_URL, DATA_GEO_DIR / "us_states.geojson"),
    }
    out: Dict[str, Dict[str, Any]] = {}
    for key, (url, path) in targets.items():
        if force or not path.exists():
            logger.info("Fetching boundary GeoJSON %s...", key)
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            path.write_bytes(r.content)
        out[key] = json.loads(path.read_text(encoding="utf-8"))
    return out


def fetch_geonames_cities15000(force: bool = False) -> pd.DataFrame:
    """Fetch and cache GeoNames cities15000.zip (all global urban settlements with population > 15,000, CC-BY 4.0)."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "geonames_cities15000.parquet"
    if force or not path.exists():
        logger.info("Fetching GeoNames cities15000.zip (global populated urban centers)...")
        r = requests.get(GEONAMES_CITIES15000_URL, timeout=45)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            with zf.open("cities15000.txt") as f:
                df = pd.read_csv(
                    f, sep="\t", header=None, usecols=[0, 1, 4, 5, 8, 10, 14, 15, 16],
                    names=["geonameid", "name", "lat", "lon", "country_iso2", "admin1_code", "population", "elev_raw", "dem"],
                    dtype={"country_iso2": str, "admin1_code": str, "name": str}, keep_default_na=False,
                )
        df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
        df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
        df["population"] = pd.to_numeric(df["population"], errors="coerce").fillna(0.0)
        elev_r = pd.to_numeric(df["elev_raw"], errors="coerce")
        dem_r = pd.to_numeric(df["dem"], errors="coerce")
        df["elev_m"] = elev_r.fillna(dem_r).fillna(0.0).clip(lower=-100.0, upper=5500.0)
        df["country_iso2"] = df["country_iso2"].str.strip().str.upper()
        df["admin1_code"] = df["admin1_code"].str.strip().str.upper()
        df = df.dropna(subset=["lat", "lon"])
        df = df[df["population"] > 0].sort_values("population", ascending=False).reset_index(drop=True)
        df = df[["geonameid", "name", "lat", "lon", "country_iso2", "admin1_code", "population", "elev_m"]]
        df.to_parquet(path, index=False)
    return pd.read_parquet(path)


def match_urban_station(
    city_lat: float,
    city_lon: float,
    city_elev_m: float,
    stations_df: pd.DataFrame,
    country_iso2: Optional[str] = None,
    max_km: float = 300.0,
) -> Optional[Tuple[str, float, float]]:
    """Match the best elevation-screened active WMO station to a populated urban center."""
    st_lats = stations_df["lat"].to_numpy(dtype=float)
    st_lons = stations_df["lon"].to_numpy(dtype=float)
    st_elevs = stations_df["elev_m"].to_numpy(dtype=float)
    dists = _haversine_km_vec(city_lat, city_lon, st_lats, st_lons)
    elev_diff = np.abs(st_elevs - float(city_elev_m))
    eff_km = dists + 0.18 * elev_diff

    candidates = np.where((dists <= max_km) & (elev_diff <= 600.0))[0]
    if country_iso2:
        gn_iso2 = EUROSTAT_ISO2_TO_GEONAMES.get(country_iso2.upper(), country_iso2.upper())
        dom_mask = stations_df["country"].to_numpy() == gn_iso2
        dom_low = candidates[dom_mask[candidates]] if len(candidates) else np.array([], dtype=int)
        if len(dom_low):
            best_dom = dom_low[int(np.argmin(eff_km[dom_low]))]
            best_any = candidates[int(np.argmin(eff_km[candidates]))]
            pick = best_any if (dists[best_dom] > 140.0 and dists[best_any] <= 100.0) else best_dom
            row = stations_df.iloc[int(pick)]
            return str(row["id"]), float(dists[pick]), float(row["elev_m"])

    if len(candidates):
        pick = candidates[int(np.argmin(eff_km[candidates]))]
        row = stations_df.iloc[int(pick)]
        return str(row["id"]), float(dists[pick]), float(row["elev_m"])

    pick = int(np.argmin(eff_km))
    if dists[pick] <= 450.0:
        row = stations_df.iloc[pick]
        return str(row["id"]), float(dists[pick]), float(row["elev_m"])
    return None


def _pack_urban_anchors(
    city_rows: pd.DataFrame,
    stations_df: pd.DataFrame,
    country_iso2: Optional[str],
    max_cities: int,
    max_km: float = 280.0,
) -> Tuple[List[Dict[str, Any]], float, float]:
    """Select top K populated cities, match elevation-screened WMO stations, and compute population-weighted coords."""
    if city_rows.empty:
        return [], 0.0, 0.0
    top = city_rows.sort_values("population", ascending=False).head(max_cities)
    anchors: List[Dict[str, Any]] = []
    for _, row in top.iterrows():
        m = match_urban_station(
            float(row["lat"]), float(row["lon"]), float(row["elev_m"]),
            stations_df, country_iso2=country_iso2, max_km=max_km,
        )
        if m is None:
            continue
        sid, d_km, st_elev = m
        anchors.append({
            "city": str(row["name"]),
            "lat": round(float(row["lat"]), 3),
            "lon": round(float(row["lon"]), 3),
            "elev_m": round(float(row["elev_m"]), 1),
            "population": float(row["population"]),
            "station_id": sid,
            "station_dist_km": round(d_km, 1),
            "station_elev_m": round(st_elev, 1),
        })
    if not anchors:
        return [], 0.0, 0.0
    merged: Dict[str, Dict[str, Any]] = {}
    for a in anchors:
        sid = a["station_id"]
        if sid not in merged:
            merged[sid] = dict(a)
        else:
            p0, p1 = merged[sid]["population"], a["population"]
            ptot = p0 + p1
            merged[sid]["lat"] = round((merged[sid]["lat"] * p0 + a["lat"] * p1) / ptot, 3)
            merged[sid]["lon"] = round((merged[sid]["lon"] * p0 + a["lon"] * p1) / ptot, 3)
            merged[sid]["population"] = ptot
            if a["city"] not in merged[sid]["city"]:
                merged[sid]["city"] = f"{merged[sid]['city']}/{a['city']}"
    out = sorted(merged.values(), key=lambda x: x["population"], reverse=True)
    tot_pop = sum(x["population"] for x in out)
    for x in out:
        x["weight"] = round(x["population"] / max(tot_pop, 1.0), 4)
    w_lat = sum(x["lat"] * x["population"] for x in out) / max(tot_pop, 1.0)
    w_lon = sum(x["lon"] * x["population"] for x in out) / max(tot_pop, 1.0)
    return out, round(float(w_lat), 3), round(float(w_lon), 3)


def build_population_weighted_urban_anchors(
    gisco: Dict[str, Dict[str, Any]],
    cities_df: pd.DataFrame,
    stations_df: pd.DataFrame,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Build population-weighted urban exposure anchors (zero geometric polygon centroids) across all tiers."""
    world_meta: Dict[str, Dict[str, Any]] = {}
    iso2_groups = {k: g for k, g in cities_df.groupby("country_iso2")}
    for feat in gisco["world"].get("features", []):
        props = feat.get("properties", {})
        iso3 = str(props.get("ISO3_CODE") or "").strip().upper()
        iso2_raw = str(props.get("CNTR_ID") or "").strip().upper()
        iso2 = EUROSTAT_ISO2_TO_GEONAMES.get(iso2_raw, iso2_raw)
        if not iso3:
            continue
        c_sub = iso2_groups.get(iso2, pd.DataFrame())
        if c_sub.empty:
            continue
        anchors, w_lat, w_lon = _pack_urban_anchors(c_sub, stations_df, iso2, max_cities=6, max_km=320.0)
        if not anchors:
            continue
        world_meta[iso3] = {
            "id": iso3, "iso2": iso2, "name": str(props.get("NAME_ENGL") or iso3),
            "lat": w_lat, "lon": w_lon,
            "weighted_metro_pop": round(float(sum(a["weight"] * a["population"] for a in anchors)), 1),
            "top_cities": [a["city"] for a in anchors[:4]], "anchors": anchors,
        }

    # Include open weekly tropical overseas jurisdictions missing separate world_countries.geojson polygons
    extra_tropical = {
        "GLP": {"name": "Guadeloupe", "iso2": "GP", "continent": "North America", "lat": 16.241, "lon": -61.533, "pop": 400000.0},
        "GUF": {"name": "French Guiana", "iso2": "GF", "continent": "South America", "lat": 4.937, "lon": -52.326, "pop": 295000.0},
        "MTQ": {"name": "Martinique", "iso2": "MQ", "continent": "North America", "lat": 14.616, "lon": -61.059, "pop": 365000.0},
        "MYT": {"name": "Mayotte", "iso2": "YT", "continent": "Africa", "lat": -12.780, "lon": 45.228, "pop": 310000.0},
        "REU": {"name": "Reunion", "iso2": "RE", "continent": "Africa", "lat": -20.882, "lon": 55.450, "pop": 875000.0},
    }
    for iso3_e, em in extra_tropical.items():
        if iso3_e in world_meta:
            continue
        m = match_urban_station(em["lat"], em["lon"], 50.0, stations_df, country_iso2=None, max_km=350.0)
        if m is None:
            continue
        sid, d_km, st_elev = m
        world_meta[iso3_e] = {
            "id": iso3_e, "iso2": em["iso2"], "name": em["name"], "continent": em["continent"],
            "lat": em["lat"], "lon": em["lon"],
            "weighted_metro_pop": em["pop"],
            "top_cities": [em["name"]],
            "anchors": [{"city": em["name"], "lat": em["lat"], "lon": em["lon"], "elev_m": 50.0, "population": em["pop"], "station_id": sid, "station_dist_km": round(d_km, 1), "station_elev_m": round(st_elev, 1), "weight": 1.0}],
        }

    us_meta: Dict[str, Dict[str, Any]] = {}
    us_cities = cities_df[cities_df["country_iso2"] == "US"].copy()
    pr_cities = cities_df[cities_df["country_iso2"] == "PR"].copy()
    for st_name, st_code in US_STATE_NAME_TO_CODE.items():
        if st_code == "PR":
            sub, c_iso2 = pr_cities, "PR"
        elif st_code == "NYC":
            sub = us_cities[(us_cities["admin1_code"] == "NY") & (us_cities["name"].str.contains("New York|Brooklyn|Queens|Manhattan|Bronx", case=False, na=False))]
            if sub.empty:
                sub = us_cities[us_cities["geonameid"] == 5128581]
            c_iso2 = "US"
        elif st_code == "NY":
            sub = us_cities[(us_cities["admin1_code"] == "NY") & (~us_cities["name"].isin(["New York City", "Brooklyn", "Queens", "Manhattan", "The Bronx", "Staten Island", "Bronx"]))]
            c_iso2 = "US"
        else:
            sub, c_iso2 = us_cities[us_cities["admin1_code"] == st_code], "US"
        if sub.empty:
            continue
        anchors, w_lat, w_lon = _pack_urban_anchors(sub, stations_df, c_iso2, max_cities=4, max_km=260.0)
        if not anchors:
            continue
        uid = f"US-{st_code}"
        us_meta[uid] = {
            "id": uid, "state_code": st_code, "name": st_name,
            "lat": w_lat, "lon": w_lon,
            "weighted_metro_pop": round(float(sum(a["weight"] * a["population"] for a in anchors)), 1),
            "top_cities": [a["city"] for a in anchors[:3]], "anchors": anchors,
        }

    eu_iso2s = set(EUROSTAT_ISO2_TO_ISO3.keys()) | set(EUROSTAT_ISO2_TO_GEONAMES.values())
    eu_cities = cities_df[cities_df["country_iso2"].isin(eu_iso2s)].reset_index(drop=True)
    eu_pts = [Point(lon, lat) for lon, lat in zip(eu_cities["lon"], eu_cities["lat"])]
    tree = STRtree(eu_pts)

    def _map_nuts_level(geojson: Dict[str, Any], id_len: int, max_cities: int) -> Dict[str, Dict[str, Any]]:
        out_meta: Dict[str, Dict[str, Any]] = {}
        for feat in geojson.get("features", []):
            props = feat.get("properties", {})
            nid = str(props.get("NUTS_ID") or "").strip().upper()
            if len(nid) != id_len or nid.endswith("ZZ"):
                continue
            cntr_raw = str(props.get("CNTR_CODE") or nid[:2]).strip().upper()
            gn_iso2 = EUROSTAT_ISO2_TO_GEONAMES.get(cntr_raw, cntr_raw)
            geom = shape(feat["geometry"])
            cand_idxs = tree.query(geom)
            inside = [int(i) for i in cand_idxs if geom.contains(eu_pts[int(i)])]
            if inside:
                sub = eu_cities.iloc[inside]
            else:
                rp = geom.representative_point()
                m = match_urban_station(float(rp.y), float(rp.x), 150.0, stations_df, country_iso2=gn_iso2, max_km=220.0)
                if m is None:
                    continue
                sid, d_km, st_elev = m
                out_meta[nid] = {
                    "id": nid, "country_iso2": cntr_raw, "gn_iso2": gn_iso2,
                    "name": str(props.get("NAME_LATN") or props.get("NUTS_NAME") or nid),
                    "lat": round(float(rp.y), 3), "lon": round(float(rp.x), 3),
                    "weighted_metro_pop": 50000.0,
                    "top_cities": [str(props.get("NAME_LATN") or nid)],
                    "anchors": [{"city": str(props.get("NAME_LATN") or nid), "lat": round(float(rp.y), 3), "lon": round(float(rp.x), 3), "elev_m": 150.0, "population": 50000.0, "station_id": sid, "station_dist_km": round(d_km, 1), "station_elev_m": round(st_elev, 1), "weight": 1.0}],
                }
                continue
            anchors, w_lat, w_lon = _pack_urban_anchors(sub, stations_df, gn_iso2, max_cities=max_cities, max_km=240.0)
            if not anchors:
                continue
            out_meta[nid] = {
                "id": nid, "country_iso2": cntr_raw, "gn_iso2": gn_iso2,
                "name": str(props.get("NAME_LATN") or props.get("NUTS_NAME") or nid),
                "lat": w_lat, "lon": w_lon,
                "weighted_metro_pop": round(float(sum(a["weight"] * a["population"] for a in anchors)), 1),
                "top_cities": [a["city"] for a in anchors[:3]], "anchors": anchors,
            }
        return out_meta

    nuts2_meta = _map_nuts_level(gisco["nuts2"], id_len=4, max_cities=3)
    nuts3_meta = _map_nuts_level(gisco["nuts3"], id_len=5, max_cities=2)
    return {"world": world_meta, "us_states": us_meta, "nuts2": nuts2_meta, "nuts3": nuts3_meta}


def fetch_world_mortality(force: bool = False) -> pd.DataFrame:
    """Fetch and cache the open World Mortality Dataset (~128 countries, weekly & monthly)."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "world_mortality.csv"
    if force or not path.exists():
        r = requests.get(WORLD_MORTALITY_URL, timeout=30)
        r.raise_for_status()
        path.write_bytes(r.content)
    df = pd.read_csv(path)
    df["deaths"] = pd.to_numeric(df["deaths"], errors="coerce")
    df = df.dropna(subset=["deaths", "iso3c", "year", "time"]).copy()
    df["year"] = df["year"].astype(int)
    df["time"] = df["time"].astype(int)
    return df


def _decode_eurostat_jsonstat(jd: Dict[str, Any], extra_dim: Optional[str] = None) -> pd.DataFrame:
    dims = jd["id"]
    sizes = jd["size"]
    strides = [1] * len(sizes)
    for i in range(len(sizes) - 2, -1, -1):
        strides[i] = strides[i + 1] * sizes[i + 1]
    geo_dim = dims.index("geo")
    time_dim = dims.index("time")
    geo_inv = {int(v): str(k) for k, v in jd["dimension"]["geo"]["category"]["index"].items()}
    time_inv = {int(v): str(k) for k, v in jd["dimension"]["time"]["category"]["index"].items()}
    ext_dim = dims.index(extra_dim) if (extra_dim and extra_dim in dims) else None
    ext_inv = {int(v): str(k) for k, v in jd["dimension"][extra_dim]["category"]["index"].items()} if ext_dim is not None else None
    vals = jd.get("value", {})
    it = vals.items() if isinstance(vals, dict) else ((i, v) for i, v in enumerate(vals) if v is not None)
    g_stride, g_size = strides[geo_dim], sizes[geo_dim]
    t_stride, t_size = strides[time_dim], sizes[time_dim]
    rows = []
    if ext_dim is not None and ext_inv is not None:
        e_stride, e_size = strides[ext_dim], sizes[ext_dim]
        for k_raw, val in it:
            if val is None:
                continue
            idx = int(k_raw)
            rows.append((geo_inv[(idx // g_stride) % g_size], ext_inv[(idx // e_stride) % e_size], time_inv[(idx // t_stride) % t_size], float(val)))
        return pd.DataFrame(rows, columns=["geo", extra_dim, "time_str", "deaths"])
    for k_raw, val in it:
        if val is None:
            continue
        idx = int(k_raw)
        rows.append((geo_inv[(idx // g_stride) % g_size], time_inv[(idx // t_stride) % t_size], float(val)))
    return pd.DataFrame(rows, columns=["geo", "time_str", "deaths"])


def fetch_eurostat_nuts2(force: bool = False) -> pd.DataFrame:
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "eurostat_nuts2_weekly.parquet"
    if force or not path.exists():
        parts = []
        for s_wk, e_wk in [("2000-W01", "2008-W52"), ("2009-W01", "2016-W52"), ("2017-W01", None)]:
            url = f"{EUROSTAT_BASE}/demo_r_mwk2_ts?sex=T&sinceTimePeriod={s_wk}" + (f"&untilTimePeriod={e_wk}" if e_wk else "")
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            df_c = _decode_eurostat_jsonstat(r.json())
            df_c = df_c[(df_c["geo"].str.len() == 4) & (~df_c["geo"].str.endswith("ZZ"))].copy()
            parts.append(df_c)
        df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["geo", "time_str"]).sort_values(["geo", "time_str"]).reset_index(drop=True)
        df.to_parquet(path, index=False)
    return pd.read_parquet(path)


def fetch_eurostat_nuts3(force: bool = False) -> pd.DataFrame:
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "eurostat_nuts3_weekly.parquet"
    if force or not path.exists():
        parts = []
        for s_wk, e_wk in [
            ("2000-W01", "2004-W53"), ("2005-W01", "2009-W53"),
            ("2010-W01", "2014-W52"), ("2015-W01", "2018-W52"),
            ("2019-W01", "2022-W52"), ("2023-W01", None),
        ]:
            url = f"{EUROSTAT_BASE}/demo_r_mwk3_t?sinceTimePeriod={s_wk}" + (f"&untilTimePeriod={e_wk}" if e_wk else "")
            try:
                r = requests.get(url, timeout=60)
                if r.status_code != 200:
                    url = f"{EUROSTAT_BASE}/demo_r_mwk3_ts?sex=T&sinceTimePeriod={s_wk}" + (f"&untilTimePeriod={e_wk}" if e_wk else "")
                    r = requests.get(url, timeout=60)
                r.raise_for_status()
                df_c = _decode_eurostat_jsonstat(r.json())
                df_c = df_c[(df_c["geo"].str.len() == 5) & (~df_c["geo"].str.endswith("ZZZ"))].copy()
                parts.append(df_c)
            except Exception as exc:
                logger.warning("Eurostat NUTS-3 chunk %s..%s skipped: %s", s_wk, e_wk, exc)
        df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["geo", "time_str"]).sort_values(["geo", "time_str"]).reset_index(drop=True)
        df.to_parquet(path, index=False)
    return pd.read_parquet(path)


def fetch_eurostat_age_weekly(force: bool = False) -> pd.DataFrame:
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "eurostat_age_weekly.parquet"
    if force or not path.exists():
        age_bands = ["TOTAL", "Y65-69", "Y70-74", "Y75-79", "Y80-84", "Y85-89", "Y_GE90"]
        age_q = "&".join(f"age={a}" for a in age_bands)
        parts = []
        for s_wk, e_wk in [
            ("2000-W01", "2004-W53"), ("2005-W01", "2009-W53"),
            ("2010-W01", "2014-W52"), ("2015-W01", "2019-W52"),
            ("2020-W01", "2023-W52"), ("2024-W01", None),
        ]:
            url = f"{EUROSTAT_BASE}/demo_r_mwk_05?sex=T&{age_q}&sinceTimePeriod={s_wk}" + (f"&untilTimePeriod={e_wk}" if e_wk else "")
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            df_c = _decode_eurostat_jsonstat(r.json(), extra_dim="age")
            df_c = df_c[df_c["geo"].str.len() == 2].copy()
            parts.append(df_c)
        raw = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["geo", "age", "time_str"])
        piv = raw.pivot_table(index=["geo", "time_str"], columns="age", values="deaths", aggfunc="sum").reset_index()
        for col in age_bands:
            if col not in piv.columns:
                piv[col] = np.nan
        piv["deaths_total"] = piv["TOTAL"]
        piv["deaths_65p"] = piv[["Y65-69", "Y70-74", "Y75-79", "Y80-84", "Y85-89", "Y_GE90"]].sum(axis=1, min_count=4)
        piv["deaths_75p"] = piv[["Y75-79", "Y80-84", "Y85-89", "Y_GE90"]].sum(axis=1, min_count=3)
        piv["deaths_85p"] = piv[["Y85-89", "Y_GE90"]].sum(axis=1, min_count=2)
        out = piv[["geo", "time_str", "deaths_total", "deaths_65p", "deaths_75p", "deaths_85p"]].sort_values(["geo", "time_str"]).reset_index(drop=True)
        out.to_parquet(path, index=False)
    return pd.read_parquet(path)


def fetch_us_cdc_state_weekly(force: bool = False) -> pd.DataFrame:
    """Fetch and harmonize full 13-year (2014 - 2026) US CDC/NCHS weekly state mortality (53 US jurisdictions)
    combining 3yf8-kanr (2014-2019 Final), muzy-jte6 (2020-2023 Final), and r8kw-7aab (2020-2026 Live Provisional)
    with automated 21-day provisional right-censoring detection."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "us_cdc_state_weekly.parquet"
    if not force and path.exists():
        df_existing = pd.read_parquet(path)
        if df_existing["year"].min() <= 2015:
            return df_existing

    # 1. 2014 - 2019 Official Final NCHS State Weekly Deaths (3yf8-kanr)
    r0 = requests.get(
        CDC_3YF8_URL,
        params={"$select": "jurisdiction_of_occurrence,weekendingdate,allcause", "$limit": 30000},
        timeout=45,
    )
    r0.raise_for_status()
    df0 = pd.DataFrame(r0.json()).rename(columns={"jurisdiction_of_occurrence": "state", "weekendingdate": "end_date", "allcause": "deaths"})
    df0["end_date"] = pd.to_datetime(df0["end_date"], errors="coerce")
    df0["deaths"] = pd.to_numeric(df0["deaths"], errors="coerce")
    df0["pi_deaths"] = 0.0
    df0 = df0[df0["end_date"] < pd.Timestamp("2020-01-01")].copy()

    # 2. 2020 - 2023 Official Final NCHS State Weekly Deaths (muzy-jte6)
    r1 = requests.get(
        CDC_MUZY_URL,
        params={"$select": "jurisdiction_of_occurrence,week_ending_date,all_cause,influenza_and_pneumonia_j09_j18", "$limit": 25000},
        timeout=45,
    )
    r1.raise_for_status()
    df1 = pd.DataFrame(r1.json()).rename(columns={"jurisdiction_of_occurrence": "state", "week_ending_date": "end_date", "all_cause": "deaths", "influenza_and_pneumonia_j09_j18": "pi_deaths"})
    df1["end_date"] = pd.to_datetime(df1["end_date"], errors="coerce")
    df1["deaths"] = pd.to_numeric(df1["deaths"], errors="coerce")
    df1["pi_deaths"] = pd.to_numeric(df1["pi_deaths"], errors="coerce").fillna(0.0)

    # 3. 2020 - Present Continuously Updated Provisional NCHS State Weekly Deaths (r8kw-7aab)
    r2 = requests.get(
        CDC_R8KW_URL,
        params={"$where": "`group`='By Week'", "$select": "state,end_date,total_deaths,pneumonia_deaths,influenza_deaths", "$limit": 35000},
        timeout=45,
    )
    r2.raise_for_status()
    df2 = pd.DataFrame(r2.json())
    df2["end_date"] = pd.to_datetime(df2["end_date"], errors="coerce")
    df2["deaths"] = pd.to_numeric(df2["total_deaths"], errors="coerce")
    df2["pi_deaths"] = pd.to_numeric(df2["pneumonia_deaths"], errors="coerce").fillna(0.0) + pd.to_numeric(df2["influenza_deaths"], errors="coerce").fillna(0.0)
    df2 = df2[["state", "end_date", "deaths", "pi_deaths"]].copy()

    comb = pd.concat([df0[["state", "end_date", "deaths", "pi_deaths"]], df1[["state", "end_date", "deaths", "pi_deaths"]], df2], ignore_index=True)
    comb = comb[comb["state"].isin(US_STATE_NAME_TO_CODE.keys())].dropna(subset=["end_date", "deaths"]).copy()
    comb["state_code"] = comb["state"].map(US_STATE_NAME_TO_CODE)
    comb["unit_id"] = "US-" + comb["state_code"]
    thu = comb["end_date"] - pd.Timedelta(days=2)
    iso = thu.dt.isocalendar()
    comb["year"] = iso["year"].astype(int)
    comb["week"] = iso["week"].astype(int)
    comb["time_key"] = [f"{y:04d}-W{w:02d}" for y, w in zip(comb["year"], comb["week"])]
    comb = comb.sort_values(["unit_id", "end_date"]).drop_duplicates(subset=["unit_id", "time_key"], keep="last").reset_index(drop=True)

    max_dt = comb["end_date"].max()
    prov_flags = np.zeros(len(comb), dtype=bool)
    for _, idx_grp in comb.groupby("unit_id").groups.items():
        sub_d = comb.loc[idx_grp, "deaths"].to_numpy(dtype=float)
        sub_t = comb.loc[idx_grp, "end_date"].to_numpy()
        med4 = pd.Series(sub_d).shift(1).rolling(4, min_periods=2).median().to_numpy(dtype=float)
        for k_i, orig_i in enumerate(idx_grp):
            age_days = (max_dt - pd.Timestamp(sub_t[k_i])).days
            if age_days <= 21 or (age_days <= 45 and np.isfinite(med4[k_i]) and sub_d[k_i] < 0.78 * med4[k_i]):
                prov_flags[orig_i] = True
    comb["is_provisional"] = prov_flags
    comb["deaths_raw"] = comb["deaths"]
    comb.loc[comb["is_provisional"], "deaths"] = np.nan
    comb.to_parquet(path, index=False)
    return comb


SPAIN_CCAA_META: Dict[str, Dict[str, Any]] = {
    "ES-AN": {"momo_codes": {"01", "AN", "ES61"}, "name": "Andalucia", "nuts2": "ES61", "lat": 37.39, "lon": -5.98, "is_island": False},
    "ES-AR": {"momo_codes": {"02", "AR", "ES24"}, "name": "Aragon", "nuts2": "ES24", "lat": 41.65, "lon": -0.89, "is_island": False},
    "ES-AS": {"momo_codes": {"03", "AS", "ES12"}, "name": "Asturias", "nuts2": "ES12", "lat": 43.36, "lon": -5.85, "is_island": False},
    "ES-IB": {"momo_codes": {"04", "IB", "ES53"}, "name": "Illes Balears", "nuts2": "ES53", "lat": 39.57, "lon": 2.65, "is_island": True},
    "ES-CN": {"momo_codes": {"05", "CN", "ES70"}, "name": "Canarias", "nuts2": "ES70", "lat": 28.12, "lon": -15.43, "is_island": True},
    "ES-CB": {"momo_codes": {"06", "CB", "ES13"}, "name": "Cantabria", "nuts2": "ES13", "lat": 43.46, "lon": -3.80, "is_island": False},
    "ES-CL": {"momo_codes": {"07", "CL", "ES41"}, "name": "Castilla y Leon", "nuts2": "ES41", "lat": 41.65, "lon": -4.72, "is_island": False},
    "ES-CM": {"momo_codes": {"08", "CM", "ES42"}, "name": "Castilla-La Mancha", "nuts2": "ES42", "lat": 39.86, "lon": -4.02, "is_island": False},
    "ES-CT": {"momo_codes": {"09", "CT", "ES51"}, "name": "Cataluna", "nuts2": "ES51", "lat": 41.39, "lon": 2.17, "is_island": False},
    "ES-VC": {"momo_codes": {"10", "VC", "ES52"}, "name": "Comunitat Valenciana", "nuts2": "ES52", "lat": 39.47, "lon": -0.38, "is_island": False},
    "ES-EX": {"momo_codes": {"11", "EX", "ES43"}, "name": "Extremadura", "nuts2": "ES43", "lat": 38.88, "lon": -6.97, "is_island": False},
    "ES-GA": {"momo_codes": {"12", "GA", "ES11"}, "name": "Galicia", "nuts2": "ES11", "lat": 42.88, "lon": -8.54, "is_island": False},
    "ES-MD": {"momo_codes": {"13", "MD", "ES30"}, "name": "Comunidad de Madrid", "nuts2": "ES30", "lat": 40.42, "lon": -3.70, "is_island": False},
    "ES-MC": {"momo_codes": {"14", "MC", "ES62"}, "name": "Region de Murcia", "nuts2": "ES62", "lat": 37.99, "lon": -1.13, "is_island": False},
    "ES-NC": {"momo_codes": {"15", "NC", "ES22"}, "name": "Navarra", "nuts2": "ES22", "lat": 42.81, "lon": -1.64, "is_island": False},
    "ES-PV": {"momo_codes": {"16", "PV", "ES21"}, "name": "Pais Vasco", "nuts2": "ES21", "lat": 43.26, "lon": -2.93, "is_island": False},
    "ES-RI": {"momo_codes": {"17", "RI", "ES23"}, "name": "La Rioja", "nuts2": "ES23", "lat": 42.47, "lon": -2.45, "is_island": False},
    "ES-CE": {"momo_codes": {"18", "CE", "ES63"}, "name": "Ceuta", "nuts2": "ES63", "lat": 35.89, "lon": -5.32, "is_island": False},
    "ES-ML": {"momo_codes": {"19", "ML", "ES64"}, "name": "Melilla", "nuts2": "ES64", "lat": 35.29, "lon": -2.94, "is_island": False},
}


def fetch_spain_momo_daily(force: bool = False) -> pd.DataFrame:
    """Stream-filter Spain's official daily-updated ISCIII MoMo mortality feed (Spain National + 19 Autonomous Communities,
    all-age + elderly >= 65y, >= 75y, >= 85y, 2015 - present) via fast 1 MB byte-chunk pre-filtering with automated
    provisional right-censoring detection."""
    import csv as _csv
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "spain_momo_daily.parquet"
    if path.exists() and not force:
        return pd.read_parquet(path)

    code_to_uid: Dict[str, str] = {}
    name_to_uid: Dict[str, str] = {}
    for uid, meta in SPAIN_CCAA_META.items():
        for mc in meta["momo_codes"]:
            code_to_uid[mc.upper()] = uid
        name_to_uid[meta["name"].lower()[:8]] = uid

    filtered_lines: List[str] = []
    header_line: Optional[str] = None
    with requests.get(SPAIN_MOMO_DAILY_URL, stream=True, timeout=(20, 300)) as resp:
        resp.raise_for_status()
        buf = b""
        for chunk in resp.iter_content(chunk_size=1048576):
            if not chunk:
                continue
            buf += chunk
            parts = buf.split(b"\n")
            buf = parts[-1]
            for raw_ln in parts[:-1]:
                ln = raw_ln.rstrip(b"\r")
                if not ln:
                    continue
                if header_line is None:
                    header_line = ln.decode("utf-8", errors="replace")
                    continue
                if b',"all",' in ln and (ln.startswith(b'"ccaa",') or ln.startswith(b'"nacional",')):
                    filtered_lines.append(ln.decode("utf-8", errors="replace"))
        if buf:
            ln = buf.rstrip(b"\r")
            if header_line is not None and b',"all",' in ln and (ln.startswith(b'"ccaa",') or ln.startswith(b'"nacional",')):
                filtered_lines.append(ln.decode("utf-8", errors="replace"))

    if not header_line or not filtered_lines:
        return pd.DataFrame(columns=["unit_id", "date", "deaths_total", "deaths_65p", "deaths_75p", "deaths_85p", "is_provisional"])

    header = [h.strip() for h in next(_csv.reader([header_line]))]
    idx_amb = header.index("ambito")
    idx_cod = header.index("cod_ambito") if "cod_ambito" in header else -1
    idx_ine = header.index("cod_ine_ambito") if "cod_ine_ambito" in header else -1
    idx_nom = header.index("nombre_ambito") if "nombre_ambito" in header else -1
    idx_sex = header.index("cod_sexo")
    idx_age = header.index("cod_gedad")
    idx_dt = header.index("fecha_defuncion")
    idx_obs = header.index("defunciones_observadas")

    rows: List[Tuple[str, str, str, float]] = []
    valid_ages = {"all", "+65", "+75", "+85", "edad_65_mas", "edad_75_mas", "edad_85_mas", "65_74", "75_84"}
    for r in _csv.reader(filtered_lines):
        if len(r) <= idx_obs:
            continue
        amb = r[idx_amb].strip().lower()
        if amb not in ("nacional", "ccaa"):
            continue
        if r[idx_sex].strip().lower() != "all":
            continue
        dt_s = r[idx_dt].strip()
        if dt_s < "2015-01-01":
            continue
        age_c = r[idx_age].strip().lower().replace("-", "_")
        if age_c not in valid_ages:
            continue
        obs_s = r[idx_obs].strip()
        if not obs_s:
            continue
        try:
            obs_v = float(obs_s)
        except ValueError:
            continue

        if amb == "nacional":
            uid = "ES-NAT"
        else:
            c1 = r[idx_ine].strip().upper().zfill(2) if (idx_ine >= 0 and r[idx_ine].strip().isdigit()) else (r[idx_ine].strip().upper() if idx_ine >= 0 else "")
            c2 = r[idx_cod].strip().upper() if idx_cod >= 0 else ""
            uid = code_to_uid.get(c1) or code_to_uid.get(c2) or ""
            if not uid and idx_nom >= 0:
                nm = r[idx_nom].strip().lower()
                for prefix, cand in name_to_uid.items():
                    if prefix in nm:
                        uid = cand
                        break
            if not uid:
                continue
        rows.append((uid, dt_s, age_c, obs_v))

    df = pd.DataFrame(rows, columns=["unit_id", "date", "age_group", "deaths"])
    if df.empty:
        return df
    piv = df.pivot_table(index=["unit_id", "date"], columns="age_group", values="deaths", aggfunc="last").reset_index()
    piv["deaths_total"] = piv.get("all", np.nan)
    if "+65" in piv.columns:
        piv["deaths_65p"] = piv["+65"]
    elif "edad_65_mas" in piv.columns:
        piv["deaths_65p"] = piv["edad_65_mas"]
    elif all(k in piv.columns for k in ("65_74", "75_84", "+85")):
        piv["deaths_65p"] = piv[["65_74", "75_84", "+85"]].sum(axis=1, min_count=2)
    else:
        piv["deaths_65p"] = np.nan

    if "+75" in piv.columns:
        piv["deaths_75p"] = piv["+75"]
    elif "edad_75_mas" in piv.columns:
        piv["deaths_75p"] = piv["edad_75_mas"]
    elif all(k in piv.columns for k in ("75_84", "+85")):
        piv["deaths_75p"] = piv[["75_84", "+85"]].sum(axis=1, min_count=2)
    else:
        piv["deaths_75p"] = np.nan

    piv["deaths_85p"] = piv["+85"] if "+85" in piv.columns else piv.get("edad_85_mas", np.nan)
    out = piv[["unit_id", "date", "deaths_total", "deaths_65p", "deaths_75p", "deaths_85p"]].sort_values(["unit_id", "date"]).reset_index(drop=True)

    # Automated right-censoring detection on trailing provisional civil-registry days
    max_d = pd.to_datetime(out["date"]).max()
    prov = np.zeros(len(out), dtype=bool)
    for _, idx_grp in out.groupby("unit_id").groups.items():
        sub_d = out.loc[idx_grp, "deaths_total"].to_numpy(dtype=float)
        sub_t = pd.to_datetime(out.loc[idx_grp, "date"]).to_numpy()
        med14 = pd.Series(sub_d).shift(1).rolling(14, min_periods=5).median().to_numpy(dtype=float)
        for k_i, orig_i in enumerate(idx_grp):
            age_days = (max_d - pd.Timestamp(sub_t[k_i])).days
            if age_days <= 3 or (age_days <= 14 and np.isfinite(med14[k_i]) and sub_d[k_i] < 0.78 * med14[k_i]):
                prov[orig_i] = True
    out["is_provisional"] = prov
    out["deaths_raw_total"] = out["deaths_total"]
    out.loc[out["is_provisional"], ["deaths_total", "deaths_65p", "deaths_75p", "deaths_85p"]] = np.nan
    out.to_parquet(path, index=False)
    return out


FRANCE_INSEE_DAILY_URL = "https://api.insee.fr/melodi/file/DS_EC_DECES/DS_EC_DECES_CSV_FR"

FRANCE_INSEE_REG_META: Dict[str, Dict[str, Any]] = {
    "FR-11": {"insee": "11", "name": "Ile-de-France", "nuts2": "FR10", "lat": 48.86, "lon": 2.35, "is_island": False},
    "FR-24": {"insee": "24", "name": "Centre-Val de Loire", "nuts2": "FRB0", "lat": 47.39, "lon": 0.69, "is_island": False},
    "FR-27": {"insee": "27", "name": "Bourgogne-Franche-Comte", "nuts2": "FRC1", "lat": 47.32, "lon": 5.04, "is_island": False},
    "FR-28": {"insee": "28", "name": "Normandie", "nuts2": "FRD2", "lat": 49.44, "lon": 1.10, "is_island": False},
    "FR-32": {"insee": "32", "name": "Hauts-de-France", "nuts2": "FRE1", "lat": 50.63, "lon": 3.06, "is_island": False},
    "FR-44": {"insee": "44", "name": "Grand Est", "nuts2": "FRF1", "lat": 48.57, "lon": 7.75, "is_island": False},
    "FR-52": {"insee": "52", "name": "Pays de la Loire", "nuts2": "FRG0", "lat": 47.22, "lon": -1.55, "is_island": False},
    "FR-53": {"insee": "53", "name": "Bretagne", "nuts2": "FRH0", "lat": 48.11, "lon": -1.68, "is_island": False},
    "FR-75": {"insee": "75", "name": "Nouvelle-Aquitaine", "nuts2": "FRI1", "lat": 44.84, "lon": -0.58, "is_island": False},
    "FR-76": {"insee": "76", "name": "Occitanie", "nuts2": "FRJ2", "lat": 43.60, "lon": 1.44, "is_island": False},
    "FR-84": {"insee": "84", "name": "Auvergne-Rhone-Alpes", "nuts2": "FRK2", "lat": 45.76, "lon": 4.84, "is_island": False},
    "FR-93": {"insee": "93", "name": "Provence-Alpes-Cote d'Azur", "nuts2": "FRL0", "lat": 43.30, "lon": 5.37, "is_island": False},
    "FR-94": {"insee": "94", "name": "Corse", "nuts2": "FRM0", "lat": 41.92, "lon": 8.74, "is_island": True},
}


def fetch_france_insee_daily(force: bool = False) -> pd.DataFrame:
    """Fetch France's official INSEE Melodi civil-registration daily mortality archive (France National + 13 Metropolitan Regions,
    All-Age, >= 65y, >= 75y, >= 85y, zero-key public API)."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "france_insee_daily.parquet"
    if path.exists() and not force:
        return pd.read_parquet(path)

    insee_to_uid = {m["insee"]: uid for uid, m in FRANCE_INSEE_REG_META.items()}
    r = requests.get(FRANCE_INSEE_DAILY_URL, timeout=60)
    r.raise_for_status()
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    data_name = [n for n in zf.namelist() if "data" in n.lower()][0]

    rows: List[Tuple[str, str, str, float]] = []
    valid_ages = {"_T", "Y65T74", "Y75T84", "Y_GE85"}
    with zf.open(data_name) as f:
        header = [h.strip('"') for h in f.readline().decode("utf-8", errors="replace").strip().split(";")]
        idx_age = header.index("AGE")
        idx_place = header.index("DTH_PLACE")
        idx_meas = header.index("EC_MEASURE")
        idx_freq = header.index("FREQ")
        idx_geo = header.index("GEO")
        idx_obj = header.index("GEO_OBJECT")
        idx_sex = header.index("SEX")
        idx_tp = header.index("TIME_PERIOD")
        idx_val = header.index("OBS_VALUE")

        for raw in f:
            if b';"D";' not in raw:
                continue
            parts = [p.strip('"') for p in raw.decode("utf-8", errors="replace").strip().split(";")]
            if len(parts) <= idx_val:
                continue
            if parts[idx_freq] != "D" or parts[idx_meas] != "DTH" or parts[idx_sex] != "_T" or parts[idx_place] != "_T":
                continue
            age_c = parts[idx_age]
            if age_c not in valid_ages:
                continue
            g_obj = parts[idx_obj]
            if g_obj == "FRANCE":
                uid = "FR-NAT"
            elif g_obj == "REG" and parts[idx_geo] in insee_to_uid:
                uid = insee_to_uid[parts[idx_geo]]
            else:
                continue
            try:
                val = float(parts[idx_val])
            except ValueError:
                continue
            rows.append((uid, parts[idx_tp], age_c, val))

    df = pd.DataFrame(rows, columns=["unit_id", "date", "age_group", "deaths"])
    if df.empty:
        return df
    piv = df.pivot_table(index=["unit_id", "date"], columns="age_group", values="deaths", aggfunc="last").reset_index()
    piv["deaths_total"] = piv.get("_T", np.nan)
    piv["deaths_85p"] = piv.get("Y_GE85", np.nan)
    piv["deaths_75p"] = piv[["Y75T84", "Y_GE85"]].sum(axis=1, min_count=2) if all(k in piv.columns for k in ("Y75T84", "Y_GE85")) else np.nan
    piv["deaths_65p"] = piv[["Y65T74", "Y75T84", "Y_GE85"]].sum(axis=1, min_count=2) if all(k in piv.columns for k in ("Y65T74", "Y75T84", "Y_GE85")) else np.nan
    out = piv[["unit_id", "date", "deaths_total", "deaths_65p", "deaths_75p", "deaths_85p"]].sort_values(["unit_id", "date"]).reset_index(drop=True)
    out["is_provisional"] = False
    out.to_parquet(path, index=False)
    return out


GERMANY_BUNDESLAND_META: Dict[str, Dict[str, Any]] = {
    "DE-BW": {"destatis": "Baden-Württemberg", "name": "Baden-Wuerttemberg", "nuts1": "DE1", "lat": 48.78, "lon": 9.18, "is_island": False},
    "DE-BY": {"destatis": "Bayern", "name": "Bayern", "nuts1": "DE2", "lat": 48.14, "lon": 11.58, "is_island": False},
    "DE-BE": {"destatis": "Berlin", "name": "Berlin", "nuts1": "DE3", "lat": 52.52, "lon": 13.40, "is_island": False},
    "DE-BB": {"destatis": "Brandenburg", "name": "Brandenburg", "nuts1": "DE4", "lat": 52.40, "lon": 13.06, "is_island": False},
    "DE-HB": {"destatis": "Bremen", "name": "Bremen", "nuts1": "DE5", "lat": 53.08, "lon": 8.80, "is_island": False},
    "DE-HH": {"destatis": "Hamburg", "name": "Hamburg", "nuts1": "DE6", "lat": 53.55, "lon": 9.99, "is_island": False},
    "DE-HE": {"destatis": "Hessen", "name": "Hessen", "nuts1": "DE7", "lat": 50.11, "lon": 8.68, "is_island": False},
    "DE-MV": {"destatis": "Mecklenburg-Vorpommern", "name": "Mecklenburg-Vorpommern", "nuts1": "DE8", "lat": 54.09, "lon": 12.14, "is_island": False},
    "DE-NI": {"destatis": "Niedersachsen", "name": "Niedersachsen", "nuts1": "DE9", "lat": 52.37, "lon": 9.73, "is_island": False},
    "DE-NW": {"destatis": "Nordrhein-Westfalen", "name": "Nordrhein-Westfalen", "nuts1": "DEA", "lat": 50.94, "lon": 6.96, "is_island": False},
    "DE-RP": {"destatis": "Rheinland-Pfalz", "name": "Rheinland-Pfalz", "nuts1": "DEB", "lat": 50.00, "lon": 8.27, "is_island": False},
    "DE-SL": {"destatis": "Saarland", "name": "Saarland", "nuts1": "DEC", "lat": 49.24, "lon": 6.99, "is_island": False},
    "DE-SN": {"destatis": "Sachsen", "name": "Sachsen", "nuts1": "DED", "lat": 51.05, "lon": 13.74, "is_island": False},
    "DE-ST": {"destatis": "Sachsen-Anhalt", "name": "Sachsen-Anhalt", "nuts1": "DEE", "lat": 52.13, "lon": 11.63, "is_island": False},
    "DE-SH": {"destatis": "Schleswig-Holstein", "name": "Schleswig-Holstein", "nuts1": "DEF", "lat": 54.32, "lon": 10.12, "is_island": False},
    "DE-TH": {"destatis": "Thüringen", "name": "Thueringen", "nuts1": "DEG", "lat": 50.98, "lon": 11.03, "is_island": False},
}


def fetch_germany_destatis_daily(force: bool = False) -> pd.DataFrame:
    """Fetch Germany's official Federal Statistical Office (Destatis) continuous daily mortality archive
    across all 16 Federal States (Bundeslaender) + Germany National (2014 - 2026) with right-censoring detection."""
    import re as _re
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "germany_destatis_daily.parquet"
    if path.exists() and not force:
        return pd.read_parquet(path)

    name_to_uid = {m["destatis"].lower(): uid for uid, m in GERMANY_BUNDESLAND_META.items()}
    name_to_uid["deutschland"] = "DE-NAT"
    dt_pat = _re.compile(r"^(\d{2})\.(\d{2})\.$")

    def _parse_sheet(xl: pd.ExcelFile, sheet: str, min_yr: int = 2014) -> List[Tuple[str, str, float]]:
        df_s = xl.parse(sheet)
        yr_col = "Jahre" if "Jahre" in df_s.columns else "Jahr"
        out_rows: List[Tuple[str, str, float]] = []
        for _, r in df_s.iterrows():
            geb = str(r.get("Gebiet") or "").strip().lower()
            uid = name_to_uid.get(geb)
            if not uid:
                continue
            yr_v = pd.to_numeric(r.get(yr_col), errors="coerce")
            if pd.isna(yr_v) or int(yr_v) < min_yr:
                continue
            sd = str(r.get("Sterbedatum") or "").strip()
            m_dt = dt_pat.match(sd)
            if not m_dt:
                continue
            dd, mm = m_dt.group(1), m_dt.group(2)
            val = pd.to_numeric(r.get("Sterbefaelle"), errors="coerce")
            if pd.isna(val) or float(val) < 0:
                continue
            d_str = f"{int(yr_v):04d}-{mm}-{dd}"
            try:
                pd.Timestamp(d_str)
            except Exception:
                continue
            out_rows.append((uid, d_str, float(val)))
        return out_rows

    all_rows: List[Tuple[str, str, float]] = []
    r_hist = requests.get(DESTATIS_HIST_URL, timeout=60)
    r_hist.raise_for_status()
    xl_h = pd.ExcelFile(io.BytesIO(r_hist.content))
    all_rows.extend(_parse_sheet(xl_h, "csv-12613-08", min_yr=2000))
    all_rows.extend(_parse_sheet(xl_h, "csv-12613-01", min_yr=2000))

    r_curr = requests.get(DESTATIS_CURR_URL, timeout=45)
    r_curr.raise_for_status()
    xl_c = pd.ExcelFile(io.BytesIO(r_curr.content))
    all_rows.extend(_parse_sheet(xl_c, "csv-12613-07", min_yr=2021))
    all_rows.extend(_parse_sheet(xl_c, "csv-12613-b01", min_yr=2021))

    df = pd.DataFrame(all_rows, columns=["unit_id", "date", "deaths_total"])
    if df.empty:
        return df
    df = df.sort_values(["unit_id", "date"]).drop_duplicates(subset=["unit_id", "date"], keep="last").reset_index(drop=True)

    max_d = pd.to_datetime(df["date"]).max()
    prov = np.zeros(len(df), dtype=bool)
    for _, idx_grp in df.groupby("unit_id").groups.items():
        sub_d = df.loc[idx_grp, "deaths_total"].to_numpy(dtype=float)
        sub_t = pd.to_datetime(df.loc[idx_grp, "date"]).to_numpy()
        med14 = pd.Series(sub_d).shift(1).rolling(14, min_periods=5).median().to_numpy(dtype=float)
        for k_i, orig_i in enumerate(idx_grp):
            age_days = (max_d - pd.Timestamp(sub_t[k_i])).days
            if age_days <= 4 or (age_days <= 21 and np.isfinite(med14[k_i]) and sub_d[k_i] < 0.78 * med14[k_i]):
                prov[orig_i] = True
    df["is_provisional"] = prov
    df["deaths_raw_total"] = df["deaths_total"]
    df.loc[df["is_provisional"], "deaths_total"] = np.nan
    df.to_parquet(path, index=False)
    return df


def fetch_us_cdc_elderly_weekly(force: bool = False) -> pd.DataFrame:
    """Fetch official US CDC/NCHS weekly age-stratified mortality (53 US jurisdictions: >= 65y, >= 75y, >= 85y)."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "us_cdc_elderly_weekly.parquet"
    if path.exists() and not force:
        return pd.read_parquet(path)

    rows: List[Dict[str, Any]] = []
    offset = 0
    where_q = "type='Predicted (weighted)' AND age_group in ('65-74 years','75-84 years','85 years and older')"
    while True:
        r = requests.get(
            CDC_AGE_URL,
            params={"$select": "jurisdiction,week_ending_date,age_group,number_of_deaths", "$where": where_q, "$limit": 50000, "$offset": offset},
            timeout=35,
        )
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows.extend(batch)
        if len(batch) < 50000:
            break
        offset += 50000

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df[df["jurisdiction"].isin(US_STATE_NAME_TO_CODE.keys())].copy()
    df["unit_id"] = "US-" + df["jurisdiction"].map(US_STATE_NAME_TO_CODE)
    df["end_date"] = pd.to_datetime(df["week_ending_date"], errors="coerce")
    df["deaths"] = pd.to_numeric(df["number_of_deaths"], errors="coerce")
    df = df.dropna(subset=["end_date", "deaths"])
    thu = df["end_date"] - pd.Timedelta(days=2)
    iso = thu.dt.isocalendar()
    df["time_key"] = [f"{int(y):04d}-W{int(w):02d}" for y, w in zip(iso["year"], iso["week"])]
    piv = df.pivot_table(index=["unit_id", "time_key"], columns="age_group", values="deaths", aggfunc="last").reset_index()
    piv["deaths_85p"] = piv.get("85 years and older", np.nan)
    piv["deaths_75p"] = piv[["75-84 years", "85 years and older"]].sum(axis=1, min_count=2)
    piv["deaths_65p"] = piv[["65-74 years", "75-84 years", "85 years and older"]].sum(axis=1, min_count=3)
    out = piv[["unit_id", "time_key", "deaths_65p", "deaths_75p", "deaths_85p"]].sort_values(["unit_id", "time_key"]).reset_index(drop=True)
    out.to_parquet(path, index=False)
    return out


_OPENMETEO_STITCH_CACHE: Optional[Dict[str, pd.DataFrame]] = None


def sync_openmeteo_2026_station_stitch(stations_df: pd.DataFrame, station_ids: List[str], force: bool = False) -> Dict[str, pd.DataFrame]:
    """Fetch and cache 2026 daily weather (plus observed RH & solar radiation) for active WMO stations via Open-Meteo ERA5/IFS
    so all global, US, European, and 4-nation daily stations extend seamlessly through Dec 2026."""
    global _OPENMETEO_STITCH_CACHE
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "openmeteo_2026_station_stitch.parquet"
    if path.exists() and not force:
        if _OPENMETEO_STITCH_CACHE is None:
            df_st = pd.read_parquet(path)
            _OPENMETEO_STITCH_CACHE = {str(sid): grp.drop(columns=["station_id"]).reset_index(drop=True) for sid, grp in df_st.groupby("station_id")}
        return _OPENMETEO_STITCH_CACHE

    sub_st = stations_df[stations_df["id"].isin(set(station_ids))].drop_duplicates("id").reset_index(drop=True)
    rows: List[pd.DataFrame] = []
    batch_sz = 25
    for i in range(0, len(sub_st), batch_sz):
        chunk = sub_st.iloc[i : i + batch_sz]
        lats = ",".join(f"{float(v):.3f}" for v in chunk["lat"])
        lons = ",".join(f"{float(v):.3f}" for v in chunk["lon"])
        js = None
        for attempt in range(3):
            try:
                r = requests.get(
                    OPENMETEO_ARCHIVE_URL,
                    params={
                        "latitude": lats, "longitude": lons,
                        "start_date": "2026-01-01", "end_date": "2026-12-20",
                        "daily": "temperature_2m_mean,temperature_2m_max,temperature_2m_min,relative_humidity_2m_mean,wind_speed_10m_max,shortwave_radiation_sum",
                        "timezone": "UTC",
                    },
                    timeout=35,
                )
                if r.status_code == 429:
                    if attempt < 2:
                        logger.warning("Open-Meteo archive minutely 429 at batch %d; waiting 62s...", i // batch_sz)
                        time.sleep(62)
                        continue
                    logger.warning("Open-Meteo archive 429 persisted; saving %d stitched station frames so far.", len(rows))
                    break
                r.raise_for_status()
                js = r.json()
                break
            except requests.exceptions.RequestException:
                time.sleep(4)
        if js is None:
            if len(rows) > 0:
                break
            continue
        items = js if isinstance(js, list) else [js]
        for (_, srow), loc in zip(chunk.iterrows(), items):
            dl = loc.get("daily") or {}
            tms = dl.get("time") or []
            if not tms:
                continue
            rows.append(pd.DataFrame({
                "station_id": str(srow["id"]),
                "date": tms,
                "tavg": pd.to_numeric(pd.Series(dl.get("temperature_2m_mean")), errors="coerce"),
                "tmax": pd.to_numeric(pd.Series(dl.get("temperature_2m_max")), errors="coerce"),
                "tmin": pd.to_numeric(pd.Series(dl.get("temperature_2m_min")), errors="coerce"),
                "rh_mean": pd.to_numeric(pd.Series(dl.get("relative_humidity_2m_mean")), errors="coerce"),
                "wspd": pd.to_numeric(pd.Series(dl.get("wind_speed_10m_max")), errors="coerce").fillna(10.0),
                "solar_mj": pd.to_numeric(pd.Series(dl.get("shortwave_radiation_sum")), errors="coerce"),
                "prcp": 0.0,
            }))
        time.sleep(2.2)

    if rows:
        full_df = pd.concat(rows, ignore_index=True).dropna(subset=["tavg"]).reset_index(drop=True)
        full_df.to_parquet(path, index=False)
        _OPENMETEO_STITCH_CACHE = {str(sid): grp.drop(columns=["station_id"]).reset_index(drop=True) for sid, grp in full_df.groupby("station_id")}
    else:
        _OPENMETEO_STITCH_CACHE = {}
    return _OPENMETEO_STITCH_CACHE


def fetch_nasa_power_psychrometrics(force: bool = False) -> pd.DataFrame:
    """Fetch official NASA POWER (MERRA-2/GEOS-IT) daily observed T2M, T2M_MAX, T2M_MIN, RH2M, T2MDEW, WS10M,
    and ALLSKY_SFC_SW_DWN (2015 - Dec 2026) across Spain (19), Germany (16), France (13) daily hubs + 20 global sentinels."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "nasa_power_daily_psychrometrics.parquet"
    if path.exists() and not force:
        return pd.read_parquet(path)

    targets: List[Tuple[str, float, float]] = []
    for uid, m in SPAIN_CCAA_META.items():
        targets.append((uid, m["lat"], m["lon"]))
    for uid, m in GERMANY_BUNDESLAND_META.items():
        targets.append((uid, m["lat"], m["lon"]))
    for uid, m in FRANCE_INSEE_REG_META.items():
        targets.append((uid, m["lat"], m["lon"]))
    seen = {t[0] for t in targets}
    for m in GLOBAL_SENTINEL_METROS:
        if m["unit_id"] not in seen:
            targets.append((m["unit_id"], m["lat"], m["lon"]))
            seen.add(m["unit_id"])

    def _one_nasa(item: Tuple[str, float, float]) -> Optional[pd.DataFrame]:
        uid, lat, lon = item
        for attempt in range(2):
            try:
                r = requests.get(
                    NASA_POWER_URL,
                    params={
                        "parameters": "T2M,T2M_MAX,T2M_MIN,RH2M,T2MDEW,WS10M,ALLSKY_SFC_SW_DWN",
                        "community": "SB", "longitude": round(lon, 3), "latitude": round(lat, 3),
                        "start": "20000101", "end": "20261220", "format": "JSON",
                    },
                    timeout=35,
                )
                if r.status_code != 200:
                    time.sleep(2)
                    continue
                prm = (r.json().get("properties") or {}).get("parameter") or {}
                t2m = prm.get("T2M") or {}
                if not t2m:
                    return None
                dates_raw = sorted(t2m.keys())
                df_u = pd.DataFrame({
                    "unit_id": uid,
                    "date": [f"{d[:4]}-{d[4:6]}-{d[6:8]}" for d in dates_raw],
                    "tavg": [float(t2m.get(d, -999.0)) for d in dates_raw],
                    "tmax": [float((prm.get("T2M_MAX") or {}).get(d, -999.0)) for d in dates_raw],
                    "tmin": [float((prm.get("T2M_MIN") or {}).get(d, -999.0)) for d in dates_raw],
                    "rh2m": [float((prm.get("RH2M") or {}).get(d, -999.0)) for d in dates_raw],
                    "t2mdew": [float((prm.get("T2MDEW") or {}).get(d, -999.0)) for d in dates_raw],
                    "wspd": [float((prm.get("WS10M") or {}).get(d, -999.0)) * 3.6 for d in dates_raw],
                    "solar_mj": [float((prm.get("ALLSKY_SFC_SW_DWN") or {}).get(d, -999.0)) for d in dates_raw],
                })
                for c in ("tavg", "tmax", "tmin", "rh2m", "t2mdew", "wspd", "solar_mj"):
                    df_u.loc[df_u[c] < -900.0, c] = np.nan
                return df_u.dropna(subset=["tavg", "tmax", "tmin"])
            except Exception:
                time.sleep(2)
        return None

    frames: List[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_one_nasa, targets):
            if res is not None and not res.empty:
                frames.append(res)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True).sort_values(["unit_id", "date"]).reset_index(drop=True)
    out.to_parquet(path, index=False)
    return out


def expand_nasa_power_primary_hubs(
    target_hubs: Dict[str, Tuple[float, float]],
    max_workers: int = 12,
    start_ymd: str = "20000101",
    end_ymd: str = "20261220",
) -> pd.DataFrame:
    """Incrementally fetch 2000 - 2026 observed daily NASA POWER (MERRA-2/GEOS-IT) psychrometrics,
    wind speed, and shortwave solar radiation ONLY for primary centroids not yet cached."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "nasa_power_daily_psychrometrics.parquet"
    existing = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    have_ids = set(existing["unit_id"].unique()) if not existing.empty else set()
    missing = [(uid, float(lat), float(lon)) for uid, (lat, lon) in sorted(target_hubs.items()) if uid not in have_ids]
    if not missing:
        return existing
    logger.info("Fetching %d new NASA POWER hubs (%s - %s) with %d workers...", len(missing), start_ymd, end_ymd, max_workers)

    def _one_hub(item: Tuple[str, float, float]) -> Optional[pd.DataFrame]:
        uid, lat, lon = item
        for attempt in range(3):
            try:
                r = requests.get(
                    NASA_POWER_URL,
                    params={
                        "parameters": "T2M,T2M_MAX,T2M_MIN,RH2M,T2MDEW,WS10M,ALLSKY_SFC_SW_DWN",
                        "community": "SB", "longitude": round(lon, 3), "latitude": round(lat, 3),
                        "start": start_ymd, "end": end_ymd, "format": "JSON",
                    },
                    timeout=30,
                )
                if r.status_code != 200:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                prm = (r.json().get("properties") or {}).get("parameter") or {}
                t2m = prm.get("T2M") or {}
                if not t2m:
                    return None
                dates_raw = sorted(t2m.keys())
                df_u = pd.DataFrame({
                    "unit_id": uid,
                    "date": [f"{d[:4]}-{d[4:6]}-{d[6:8]}" for d in dates_raw],
                    "tavg": [float(t2m.get(d, -999.0)) for d in dates_raw],
                    "tmax": [float((prm.get("T2M_MAX") or {}).get(d, -999.0)) for d in dates_raw],
                    "tmin": [float((prm.get("T2M_MIN") or {}).get(d, -999.0)) for d in dates_raw],
                    "rh2m": [float((prm.get("RH2M") or {}).get(d, -999.0)) for d in dates_raw],
                    "t2mdew": [float((prm.get("T2MDEW") or {}).get(d, -999.0)) for d in dates_raw],
                    "wspd": [float((prm.get("WS10M") or {}).get(d, -999.0)) * 3.6 for d in dates_raw],
                    "solar_mj": [float((prm.get("ALLSKY_SFC_SW_DWN") or {}).get(d, -999.0)) for d in dates_raw],
                })
                for c in ("tavg", "tmax", "tmin", "rh2m", "t2mdew", "wspd", "solar_mj"):
                    df_u.loc[df_u[c] < -900.0, c] = np.nan
                return df_u.dropna(subset=["tavg", "tmax", "tmin"])
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        return None

    new_frames: List[pd.DataFrame] = []
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for res in ex.map(_one_hub, missing):
            done += 1
            if res is not None and not res.empty:
                new_frames.append(res)
            if done % 50 == 0 or done == len(missing):
                logger.info("NASA POWER expansion progress: %d / %d (%d succeeded)", done, len(missing), len(new_frames))
    if not new_frames:
        return existing
    parts = [existing] if not existing.empty else []
    parts.extend(new_frames)
    out = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["unit_id", "date"], keep="last").sort_values(["unit_id", "date"]).reset_index(drop=True)
    tmp_p = path.with_suffix(".tmp.parquet")
    out.to_parquet(tmp_p, index=False)
    tmp_p.replace(path)
    logger.info("Expanded NASA POWER cache: %d hubs, %d station-days", out["unit_id"].nunique(), len(out))
    return out


def fetch_worldbank_socioeconomics(force: bool = False) -> Dict[str, Dict[str, float]]:
    """Fetch open zero-key World Bank national structural vulnerability indicators:
    elderly_pct (SP.POP.65UP.TO.ZS), population (SP.POP.TOTL),
    gdp_ppp_pc (NY.GDP.PCAP.PP.KD: AC/cooling & healthcare proxy), urban_pct (SP.URB.TOTL.IN.ZS)."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "worldbank_socioeconomics.json"
    if force or not path.exists():
        soc: Dict[str, Dict[str, float]] = {}
        base_demo = fetch_worldbank_demography(force=False)
        for iso3, vals in base_demo.items():
            soc[iso3] = dict(vals)
        for ind, key in [
            ("NY.GDP.PCAP.PP.KD", "gdp_ppp_pc"),
            ("SP.URB.TOTL.IN.ZS", "urban_pct"),
            ("SP.POP.65UP.TO.ZS", "elderly_pct"),
            ("SP.POP.TOTL", "population"),
        ]:
            for yr in ("2023", "2022", "2021"):
                try:
                    r = requests.get(f"{WORLDBANK_BASE}/{ind}?date={yr}&format=json&per_page=400", timeout=25)
                    if r.status_code != 200:
                        continue
                    payload = r.json()
                    if not isinstance(payload, list) or len(payload) < 2:
                        continue
                    for row in payload[1]:
                        iso3 = str(row.get("countryiso3code") or "").strip().upper()
                        val = row.get("value")
                        if iso3 and val is not None:
                            soc.setdefault(iso3, {})
                            if key not in soc[iso3]:
                                soc[iso3][key] = round(float(val), 2)
                except Exception:
                    continue
        path.write_text(json.dumps(soc, indent=2), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def fetch_worldbank_demography(force: bool = False) -> Dict[str, Dict[str, float]]:
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "worldbank_demography.json"
    if force or not path.exists():
        demo: Dict[str, Dict[str, float]] = {}
        for ind, key in [("SP.POP.65UP.TO.ZS", "elderly_pct"), ("SP.POP.TOTL", "population")]:
            for yr in ("2023", "2022"):
                r = requests.get(f"{WORLDBANK_BASE}/{ind}?date={yr}&format=json&per_page=400", timeout=20)
                if r.status_code != 200:
                    continue
                payload = r.json()
                if not isinstance(payload, list) or len(payload) < 2:
                    continue
                for row in payload[1]:
                    iso3 = str(row.get("countryiso3code") or "").strip().upper()
                    val = row.get("value")
                    if iso3 and val is not None:
                        demo.setdefault(iso3, {})
                        if key not in demo[iso3]:
                            demo[iso3][key] = round(float(val), 2)
        path.write_text(json.dumps(demo, indent=2), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def fetch_meteostat_station_catalog(force: bool = False) -> pd.DataFrame:
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "meteostat_stations_active.parquet"
    if force or not path.exists():
        r = requests.get(METEOSTAT_STATIONS_URL, timeout=30)
        r.raise_for_status()
        raw = json.loads(gzip.decompress(r.content))
        rows = []
        for st in raw:
            inv = (st.get("inventory") or {}).get("daily") or {}
            d_start, d_end = str(inv.get("start") or ""), str(inv.get("end") or "")
            loc = st.get("location") or {}
            lat, lon = loc.get("latitude"), loc.get("longitude")
            if lat is None or lon is None or not d_start or not d_end:
                continue
            if d_start <= "2016-06-01" and d_end >= "2024-01-01":
                rows.append({"id": str(st["id"]), "country": str(st.get("country") or "").upper(), "lat": float(lat), "lon": float(lon), "elev_m": float(loc.get("elevation") or 0.0), "d_start": d_start, "d_end": d_end})
        pd.DataFrame(rows).to_parquet(path, index=False)
    return pd.read_parquet(path)


def _download_one_station(sid: str) -> Tuple[str, bool]:
    out_p = METEOSTAT_DAILY_DIR / f"{sid}.csv.gz"
    if out_p.exists() and out_p.stat().st_size > 80:
        return sid, True
    try:
        r = requests.get(METEOSTAT_DAILY_URL.format(sid=sid), timeout=20)
        if r.status_code == 200 and len(r.content) > 60:
            out_p.write_bytes(r.content)
            return sid, True
    except Exception:
        pass
    return sid, False


def sync_meteostat_daily_batch(station_ids: List[str], max_workers: int = 16) -> Dict[str, bool]:
    _ensure_dirs()
    unique_ids = sorted(set(station_ids))
    status: Dict[str, bool] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_download_one_station, sid): sid for sid in unique_ids}
        for fut in as_completed(futs):
            sid, ok = fut.result()
            status[sid] = ok
    return status


def load_station_daily_weather(
    sid: str,
    start_date: str = "2000-01-01",
    end_date: str = "2027-01-15",
    recent_stitch: Optional[Dict[str, Any]] = None,
) -> Optional[pd.DataFrame]:
    """Parse cached Meteostat daily station CSV.GZ and optionally stitch live Open-Meteo recent + forecast."""
    p = METEOSTAT_DAILY_DIR / f"{sid}.csv.gz"
    if not p.exists():
        return None
    try:
        cols = ["date", "tavg", "tmin", "tmax", "prcp", "snow", "wdir", "wspd", "wpgt", "pres", "tsun"]
        df = pd.read_csv(p, compression="gzip", header=None, names=cols, usecols=["date", "tavg", "tmin", "tmax", "prcp", "wspd"])
        df = df[(df["date"] >= start_date) & (df["date"] <= end_date)].copy()
        if len(df) < 1200:
            return None
        for c in ("tavg", "tmin", "tmax", "prcp", "wspd"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["tavg"] = df["tavg"].fillna(0.5 * (df["tmin"] + df["tmax"]))
        df["tmin"] = df["tmin"].fillna(df["tavg"] - 4.0)
        df["tmax"] = df["tmax"].fillna(df["tavg"] + 4.0)
        df["prcp"] = df["prcp"].fillna(0.0).clip(lower=0.0)
        df["wspd"] = df["wspd"].fillna(10.0).clip(lower=0.0)
        df = df.dropna(subset=["tavg"]).sort_values("date").drop_duplicates("date")
        if recent_stitch is None and _OPENMETEO_STITCH_CACHE and sid in _OPENMETEO_STITCH_CACHE:
            rec_df = _OPENMETEO_STITCH_CACHE[sid]
            max_m = str(df["date"].max())
            rec_sub = rec_df[(rec_df["date"] > max_m) & rec_df["tavg"].notna()][["date", "tavg", "tmin", "tmax", "prcp", "wspd"]].copy()
            if not rec_sub.empty:
                df = pd.concat([df, rec_sub], ignore_index=True).sort_values("date").drop_duplicates("date")
        elif recent_stitch and recent_stitch.get("time"):
            max_m = str(df["date"].max())
            rec_df = pd.DataFrame({
                "date": recent_stitch["time"],
                "tavg": pd.to_numeric(pd.Series(recent_stitch.get("temperature_2m_mean")), errors="coerce"),
                "tmin": pd.to_numeric(pd.Series(recent_stitch.get("temperature_2m_min")), errors="coerce"),
                "tmax": pd.to_numeric(pd.Series(recent_stitch.get("temperature_2m_max")), errors="coerce"),
                "prcp": pd.to_numeric(pd.Series(recent_stitch.get("precipitation_sum")), errors="coerce").fillna(0.0).clip(lower=0.0),
                "wspd": pd.to_numeric(pd.Series(recent_stitch.get("wind_speed_10m_max")), errors="coerce").fillna(10.0).clip(lower=0.0),
            })
            rec_df = rec_df[(rec_df["date"] > max_m) & rec_df["tavg"].notna()].copy()
            if not rec_df.empty:
                df = pd.concat([df, rec_df], ignore_index=True).sort_values("date").drop_duplicates("date")
        if len(df) < 1200:
            return None
        return df.reset_index(drop=True)
    except Exception:
        return None


def fetch_global_nwp_hindcasts(force: bool = False) -> pd.DataFrame:
    """Fetch and cache archived ECMWF IFS 0.25 deg NWP runs (D+1..D+7) across 20 global sentinel metros on 6 continents."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "global_ecmwf_hindcasts.parquet"
    if path.exists() and not force:
        df = pd.read_parquet(path)
        if len(df) >= 20000:
            return df

    leads = [1, 3, 5, 7]
    hourly_vars = ",".join(f"temperature_2m_previous_day{k}" for k in leads)
    extra_daily_hubs = [
        {"unit_id": "ES-CT", "iso3": "ESP", "city": "Barcelona", "continent": "Europe", "hemisphere": "Boreal", "lat": 41.39, "lon": 2.17},
        {"unit_id": "ES-AN", "iso3": "ESP", "city": "Seville", "continent": "Europe", "hemisphere": "Boreal", "lat": 37.39, "lon": -5.98},
        {"unit_id": "DE-BY", "iso3": "DEU", "city": "Munich", "continent": "Europe", "hemisphere": "Boreal", "lat": 48.14, "lon": 11.58},
        {"unit_id": "DE-NW", "iso3": "DEU", "city": "Cologne", "continent": "Europe", "hemisphere": "Boreal", "lat": 50.94, "lon": 6.96},
        {"unit_id": "FR-84", "iso3": "FRA", "city": "Lyon", "continent": "Europe", "hemisphere": "Boreal", "lat": 45.76, "lon": 4.84},
        {"unit_id": "FR-75", "iso3": "FRA", "city": "Bordeaux", "continent": "Europe", "hemisphere": "Boreal", "lat": 44.84, "lon": -0.58},
    ]
    all_targets = list(GLOBAL_SENTINEL_METROS) + extra_daily_hubs
    boreal_metros = [m for m in all_targets if m["hemisphere"] == "Boreal"]
    austral_metros = [m for m in all_targets if m["hemisphere"] != "Boreal"]

    jobs: List[Tuple[List[Dict[str, Any]], str, str]] = []
    for win_s, win_e in [("2024-04-15", "2024-09-30"), ("2025-04-15", "2025-09-30"), ("2026-04-15", "2026-09-30")]:
        for i in range(0, len(boreal_metros), 8):
            jobs.append((boreal_metros[i : i + 8], win_s, win_e))
    for win_s, win_e in [("2024-10-15", "2025-03-31"), ("2025-10-15", "2026-03-31")]:
        jobs.append((austral_metros, win_s, win_e))

    rows: List[Tuple[Any, ...]] = []
    for chunk, start_d, end_d in jobs:
        lats = ",".join(f"{m['lat']:.3f}" for m in chunk)
        lons = ",".join(f"{m['lon']:.3f}" for m in chunk)
        url = (
            f"{OPENMETEO_PREVIOUS_RUNS_URL}?latitude={lats}&longitude={lons}"
            f"&models=ecmwf_ifs025&hourly={hourly_vars}"
            f"&start_date={start_d}&end_date={end_d}&timezone=UTC"
        )
        payload = None
        for attempt in range(3):
            try:
                r = requests.get(url, timeout=35)
                if r.status_code == 429:
                    if attempt < 2:
                        logger.warning("Open-Meteo Previous Runs minutely 429; waiting 62s...")
                        time.sleep(62)
                        continue
                    logger.warning("Open-Meteo Previous Runs 429 persisted; saving %d hindcast rows fetched.", len(rows))
                    break
                r.raise_for_status()
                payload = r.json()
                break
            except requests.exceptions.RequestException:
                time.sleep(4)
        if payload is None:
            continue
        items = payload if isinstance(payload, list) else [payload]
        for m, loc in zip(chunk, items):
            hr = loc.get("hourly") or {}
            times = hr.get("time") or []
            if not times:
                continue
            dates = [str(t)[:10] for t in times]
            for k in leads:
                vals = hr.get(f"temperature_2m_previous_day{k}")
                if not vals:
                    continue
                tmp = pd.DataFrame({"date": dates, "t": pd.to_numeric(vals, errors="coerce")})
                for d_str, g in tmp.groupby("date", sort=True):
                    tv = g["t"].dropna()
                    if len(tv) < 12:
                        continue
                    rows.append((m["unit_id"], m["iso3"], m["city"], m["continent"], m["hemisphere"], d_str, int(k), round(float(tv.min()), 2), round(float(tv.max()), 2), round(float(tv.mean()), 2)))
        time.sleep(2.5)

    out_df = pd.DataFrame(rows, columns=["unit_id", "iso3", "city", "continent", "hemisphere", "date", "lead_days", "tmin_c", "tmax_c", "tmean_c"])
    if not out_df.empty:
        out_df = out_df.drop_duplicates(subset=["unit_id", "date", "lead_days"]).sort_values(["unit_id", "date", "lead_days"]).reset_index(drop=True)
        out_df.to_parquet(path, index=False)
    return out_df


def fetch_openmeteo_ecmwf_ensemble_batch(
    metros: Optional[List[Dict[str, Any]]] = None,
    past_days: int = 14,
    forecast_days: int = 14,
    force: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Fetch and cache 51-member ECMWF IFS 0.25 deg ensemble (past 14d + live 14d) for compound heat variance propagation."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "ecmwf_51m_heat_ensemble.json"
    if path.exists() and not force:
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            if len(cached) >= 15:
                return cached
        except Exception:
            pass
    targets = metros or GLOBAL_SENTINEL_METROS
    cached: Dict[str, Dict[str, Any]] = {}
    for i in range(0, len(targets), 4):
        chunk = targets[i : i + 4]
        lats = ",".join(f"{m['lat']:.3f}" for m in chunk)
        lons = ",".join(f"{m['lon']:.3f}" for m in chunk)
        js = None
        for attempt in range(3):
            r = requests.get(
                OPENMETEO_ENSEMBLE_URL,
                params={
                    "latitude": lats, "longitude": lons,
                    "daily": "temperature_2m_max,temperature_2m_min",
                    "models": "ecmwf_ifs025", "past_days": 7, "forecast_days": forecast_days, "timezone": "UTC",
                },
                timeout=35,
            )
            if r.status_code == 429:
                logger.warning("Open-Meteo Ensemble minutely 429; waiting 62s (attempt %d/3)...", attempt + 1)
                time.sleep(62)
                continue
            if r.status_code == 200:
                js = r.json()
                break
            time.sleep(5)
        if js is None:
            continue
        items = js if isinstance(js, list) else [js]
        for m, item in zip(chunk, items):
            daily = item.get("daily") or {}
            if daily.get("time"):
                m_tmax = [daily[k] for k in sorted(daily.keys()) if k == "temperature_2m_max" or k.startswith("temperature_2m_max_member")]
                m_tmin = [daily[k] for k in sorted(daily.keys()) if k == "temperature_2m_min" or k.startswith("temperature_2m_min_member")]
                cached[m["unit_id"]] = {
                    "unit_id": m["unit_id"], "city": m["city"], "continent": m["continent"],
                    "time": daily["time"], "n_members": len(m_tmax),
                    "tmax_members": m_tmax, "tmin_members": m_tmin,
                }
        time.sleep(6.0)
    if cached:
        path.write_text(json.dumps(cached), encoding="utf-8")
    return cached


CA_PROVINCE_META: Dict[str, Dict[str, Any]] = {
    "CA-AB": {"geo_name": "Alberta", "name": "Alberta", "admin1": "01", "lat": 51.05, "lon": -114.07, "elderly_pct": 14.8},
    "CA-BC": {"geo_name": "British Columbia", "name": "British Columbia", "admin1": "02", "lat": 49.28, "lon": -123.12, "elderly_pct": 20.3},
    "CA-MB": {"geo_name": "Manitoba", "name": "Manitoba", "admin1": "03", "lat": 49.90, "lon": -97.14, "elderly_pct": 17.0},
    "CA-NB": {"geo_name": "New Brunswick", "name": "New Brunswick", "admin1": "04", "lat": 45.96, "lon": -66.64, "elderly_pct": 22.8},
    "CA-NL": {"geo_name": "Newfoundland and Labrador", "name": "Newfoundland and Labrador", "admin1": "05", "lat": 47.56, "lon": -52.71, "elderly_pct": 23.6},
    "CA-NS": {"geo_name": "Nova Scotia", "name": "Nova Scotia", "admin1": "07", "lat": 44.65, "lon": -63.57, "elderly_pct": 22.2},
    "CA-ON": {"geo_name": "Ontario", "name": "Ontario", "admin1": "08", "lat": 43.65, "lon": -79.38, "elderly_pct": 18.5},
    "CA-PE": {"geo_name": "Prince Edward Island", "name": "Prince Edward Island", "admin1": "09", "lat": 46.24, "lon": -63.13, "elderly_pct": 21.2},
    "CA-QC": {"geo_name": "Quebec", "name": "Quebec", "admin1": "10", "lat": 45.50, "lon": -73.57, "elderly_pct": 20.6},
    "CA-SK": {"geo_name": "Saskatchewan", "name": "Saskatchewan", "admin1": "11", "lat": 50.45, "lon": -104.62, "elderly_pct": 17.5},
}


def build_canada_province_anchors(cities_df: pd.DataFrame, stations_df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """Build GeoNames population-weighted urban meteorological anchors for all 10 Canadian provinces."""
    ca_cities = cities_df[cities_df["country_iso2"] == "CA"].copy()
    out: Dict[str, Dict[str, Any]] = {}
    for uid, meta in CA_PROVINCE_META.items():
        sub = ca_cities[ca_cities["admin1_code"] == meta["admin1"]]
        anchors, w_lat, w_lon = _pack_urban_anchors(sub, stations_df, "CA", max_cities=4, max_km=280.0) if not sub.empty else ([], meta["lat"], meta["lon"])
        if not anchors:
            m = match_urban_station(meta["lat"], meta["lon"], 150.0, stations_df, country_iso2="CA", max_km=280.0)
            if m is None:
                continue
            sid, d_km, st_elev = m
            anchors = [{"city": meta["name"], "lat": meta["lat"], "lon": meta["lon"], "elev_m": 150.0, "population": 250000.0, "station_id": sid, "station_dist_km": round(d_km, 1), "station_elev_m": round(st_elev, 1), "weight": 1.0}]
        out[uid] = {
            "id": uid, "name": meta["name"], "lat": w_lat, "lon": w_lon,
            "weighted_metro_pop": round(float(sum(a["weight"] * a["population"] for a in anchors)), 1),
            "elderly_pct": meta["elderly_pct"], "top_cities": [a["city"] for a in anchors[:3]], "anchors": anchors,
        }
    return out


def fetch_canada_statcan_weekly() -> pd.DataFrame:
    """Load cached Statistics Canada Table 13-10-0768-01 weekly provincial mortality (10 provinces, All-Age, >= 65y, >= 85y)."""
    path = GLOBAL_CACHE_DIR / "statcan_weekly.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


US_STATE_ELDERLY_PCT_2020: Dict[str, float] = {
    "US-AL": 17.6, "US-AK": 13.0, "US-AZ": 18.5, "US-AR": 17.6, "US-CA": 15.2,
    "US-CO": 15.1, "US-CT": 18.0, "US-DE": 20.0, "US-DC": 12.6, "US-FL": 21.3,
    "US-GA": 14.7, "US-HI": 19.6, "US-ID": 16.6, "US-IL": 16.6, "US-IN": 16.4,
    "US-IA": 17.9, "US-KS": 16.6, "US-KY": 17.2, "US-LA": 16.3, "US-ME": 21.8,
    "US-MD": 16.3, "US-MA": 17.4, "US-MI": 18.1, "US-MN": 16.8, "US-MS": 16.8,
    "US-MO": 17.6, "US-MT": 19.7, "US-NE": 16.5, "US-NV": 16.5, "US-NH": 19.3,
    "US-NJ": 16.9, "US-NM": 18.5, "US-NY": 17.5, "US-NYC": 15.5, "US-NC": 17.0,
    "US-ND": 16.1, "US-OH": 17.8, "US-OK": 16.4, "US-OR": 18.6, "US-PA": 19.1,
    "US-PR": 22.7, "US-RI": 18.1, "US-SC": 18.7, "US-SD": 17.6, "US-TN": 17.0,
    "US-TX": 13.1, "US-UT": 11.7, "US-VT": 20.6, "US-VA": 16.3, "US-WA": 16.2,
    "US-WV": 20.9, "US-WI": 17.9, "US-WY": 17.6,
}


def load_subnational_elderly_demography() -> Tuple[Dict[str, float], Dict[str, float]]:
    """Load true sub-national population shares aged >= 65 years for European NUTS-2/3 (Eurostat demo_r_pjangrp3)
    and US states/territories (pre-2022 US Census / ACS 2020 state shares)."""
    eu_p = GLOBAL_CACHE_DIR / "eurostat_subnational_demography.json"
    us_p = GLOBAL_CACHE_DIR / "us_state_elderly_index.json"
    eu_map = json.loads(eu_p.read_text(encoding="utf-8")) if eu_p.exists() else {}
    us_map = json.loads(us_p.read_text(encoding="utf-8")) if us_p.exists() else {}
    if not us_map:
        us_map = dict(US_STATE_ELDERLY_PCT_2020)
        for k, v in list(US_STATE_ELDERLY_PCT_2020.items()):
            us_map[k.replace("US-", "")] = v
        _ensure_dirs()
        us_p.write_text(json.dumps(us_map, indent=2), encoding="utf-8")
    return eu_map, us_map


def fetch_noaa_gfsmex_hindcasts() -> pd.DataFrame:
    """Load archived operational NOAA NCEP GFS-MEX 00 UTC hindcasts (15 US airport WMO hubs, D+1..D+7, 2023 - 2026)."""
    path = GLOBAL_CACHE_DIR / "noaa_gfsmex_archived_nwp.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def fetch_noaa_gfs025_na63_hindcasts() -> pd.DataFrame:
    """Load archived operational NOAA NCEP GFS 0.25 deg Previous Runs across all 63 North American jurisdictions (2024 - 2026)."""
    path = GLOBAL_CACHE_DIR / "noaa_gfs025_na63_hindcasts.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def _fetch_openmeteo_prev_runs_batch(
    targets: List[Tuple[str, float, float]],
    model_name: str,
    windows: List[Tuple[str, str]],
    batch_size: int = 8,
    sleep_s: float = 3.0,
) -> pd.DataFrame:
    """Fetch archived Previous Runs (D+1, D+3, D+5, D+7) from historical-forecast-api.open-meteo.com."""
    leads = [1, 3, 5, 7]
    hourly_vars = ",".join(f"temperature_2m_previous_day{k}" for k in leads)
    rows: List[Tuple[Any, ...]] = []
    for win_s, win_e in windows:
        for i in range(0, len(targets), batch_size):
            chunk = targets[i : i + batch_size]
            lats = ",".join(f"{lat:.3f}" for _, lat, _ in chunk)
            lons = ",".join(f"{lon:.3f}" for _, _, lon in chunk)
            url = (
                f"{OPENMETEO_PREVIOUS_RUNS_URL}?latitude={lats}&longitude={lons}"
                f"&models={model_name}&hourly={hourly_vars}"
                f"&start_date={win_s}&end_date={win_e}&timezone=UTC"
            )
            payload = None
            for attempt in range(3):
                try:
                    r = requests.get(url, timeout=40)
                    if r.status_code == 429:
                        if attempt < 2:
                            logger.warning("%s Previous Runs 429; waiting 62s...", model_name)
                            time.sleep(62)
                            continue
                        break
                    r.raise_for_status()
                    payload = r.json()
                    break
                except requests.exceptions.RequestException:
                    time.sleep(4)
            if payload is None:
                continue
            items = payload if isinstance(payload, list) else [payload]
            for (uid, _, _), loc in zip(chunk, items):
                hr = loc.get("hourly") or {}
                times = hr.get("time") or []
                if not times:
                    continue
                dates = [str(t)[:10] for t in times]
                for k in leads:
                    vals = hr.get(f"temperature_2m_previous_day{k}")
                    if not vals:
                        continue
                    tmp = pd.DataFrame({"date": dates, "t": pd.to_numeric(vals, errors="coerce")})
                    for d_str, g in tmp.groupby("date", sort=True):
                        tv = g["t"].dropna()
                        if len(tv) < 12:
                            continue
                        rows.append((uid, d_str, int(k), round(float(tv.min()), 2), round(float(tv.max()), 2), round(float(tv.mean()), 2)))
            time.sleep(sleep_s)
    if not rows:
        return pd.DataFrame(columns=["unit_id", "date", "lead_days", "tmin_c", "tmax_c", "tmean_c"])
    return pd.DataFrame(rows, columns=["unit_id", "date", "lead_days", "tmin_c", "tmax_c", "tmean_c"]).drop_duplicates(["unit_id", "date", "lead_days"]).reset_index(drop=True)


def expand_dual_continent_nwp_hindcasts(na_centroids: Dict[str, Tuple[float, float]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Incrementally expand archived NWP hindcasts (2024 - 2026 summers) to all 48 European daily regions (ECMWF IFS 0.25 deg)
    and all 63 North American jurisdictions (NOAA NCEP GFS 0.25 deg)."""
    _ensure_dirs()
    windows = [("2024-04-15", "2024-09-30"), ("2025-04-15", "2025-09-30"), ("2026-04-15", "2026-09-30")]

    # 1. Europe Daily 48 (ECMWF IFS 0.25 deg)
    eu_p = GLOBAL_CACHE_DIR / "global_ecmwf_hindcasts.parquet"
    eu_ex = pd.read_parquet(eu_p) if eu_p.exists() else pd.DataFrame()
    eu_have = {uid for uid, grp in eu_ex.groupby("unit_id") if len(grp) >= 1500} if not eu_ex.empty else set()
    eu_all: List[Tuple[str, float, float, str, str]] = []
    for uid, m in sorted(GERMANY_BUNDESLAND_META.items()):
        eu_all.append((uid, float(m["lat"]), float(m["lon"]), "DEU", m["name"]))
    for uid, m in sorted(SPAIN_CCAA_META.items()):
        eu_all.append((uid, float(m["lat"]), float(m["lon"]), "ESP", m["name"]))
    for uid, m in sorted(FRANCE_INSEE_REG_META.items()):
        eu_all.append((uid, float(m["lat"]), float(m["lon"]), "FRA", m["name"]))
    eu_miss = [(u, la, lo) for (u, la, lo, _, _) in eu_all if u not in eu_have]
    eu_meta_map = {u: (iso3, nm) for (u, _, _, iso3, nm) in eu_all}
    if eu_miss:
        logger.info("Fetching ECMWF IFS 0.25 deg archived hindcasts for %d / 48 European daily regions...", len(eu_miss))
        df_new = _fetch_openmeteo_prev_runs_batch(eu_miss, "ecmwf_ifs025", windows, batch_size=7, sleep_s=2.8)
        if not df_new.empty:
            df_new["iso3"] = df_new["unit_id"].map(lambda u: eu_meta_map.get(u, ("EUR", u))[0])
            df_new["city"] = df_new["unit_id"].map(lambda u: eu_meta_map.get(u, ("EUR", u))[1])
            df_new["continent"] = "Europe"
            df_new["hemisphere"] = "Boreal"
            cols = ["unit_id", "iso3", "city", "continent", "hemisphere", "date", "lead_days", "tmin_c", "tmax_c", "tmean_c"]
            eu_comb = pd.concat([eu_ex, df_new[cols]], ignore_index=True) if not eu_ex.empty else df_new[cols]
            eu_comb = eu_comb.drop_duplicates(["unit_id", "date", "lead_days"], keep="last").sort_values(["unit_id", "date", "lead_days"]).reset_index(drop=True)
            tmp_e = eu_p.with_suffix(".tmp.parquet")
            eu_comb.to_parquet(tmp_e, index=False)
            tmp_e.replace(eu_p)
            eu_ex = eu_comb

    # 2. North America Weekly 63 (NOAA NCEP GFS 0.25 deg)
    na_p = GLOBAL_CACHE_DIR / "noaa_gfs025_na63_hindcasts.parquet"
    na_ex = pd.read_parquet(na_p) if na_p.exists() else pd.DataFrame()
    na_have = {uid for uid, grp in na_ex.groupby("unit_id") if len(grp) >= 1500} if not na_ex.empty else set()
    na_miss = [(uid, float(la), float(lo)) for uid, (la, lo) in sorted(na_centroids.items()) if uid not in na_have]
    if na_miss:
        logger.info("Fetching NOAA GFS 0.25 deg archived hindcasts for %d / %d North American jurisdictions...", len(na_miss), len(na_centroids))
        df_na = _fetch_openmeteo_prev_runs_batch(na_miss, "gfs_seamless", windows, batch_size=8, sleep_s=2.8)
        if not df_na.empty:
            na_comb = pd.concat([na_ex, df_na], ignore_index=True) if not na_ex.empty else df_na
            na_comb = na_comb.drop_duplicates(["unit_id", "date", "lead_days"], keep="last").sort_values(["unit_id", "date", "lead_days"]).reset_index(drop=True)
            tmp_n = na_p.with_suffix(".tmp.parquet")
            na_comb.to_parquet(tmp_n, index=False)
            tmp_n.replace(na_p)
            na_ex = na_comb

    return eu_ex, na_ex


def fetch_cams_pm25_international() -> pd.DataFrame:
    """Load archived Copernicus CAMS daily PM2.5 observations across 84 international urban hubs (2022 - 2026)."""
    path = GLOBAL_CACHE_DIR / "openmeteo_cams_pm25.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()
