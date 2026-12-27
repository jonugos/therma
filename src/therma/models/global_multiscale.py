"""Unified Country-Agnostic Multi-Scale Heat-Mortality Engine for THERMA v1.0.0.

Thermal Hazard & Excess-Risk Mortality Architecture (THERMA):
- Tier 1: Global Sovereign Nations (~102 countries: ~45 weekly + ~57 monthly across 6 continents & both hemispheres)
- Tier 2: Multi-Continent Sub-National & Elderly Panels (52 North American US States, ~211 European NUTS-2,
  ~751 fine European NUTS-3 districts, and ~31-country European Age >= 65y & >= 85y cohorts)
- Tier 3A: Global Multi-Continent Strict As-Of Archived ECMWF IFS 0.25 deg NWP Hindcasts (D+0..D+7)
  & 51-Member ECMWF IFS Ensemble Law-of-Total-Variance Propagation
- Tier 4: Global Data-Sparse Zero-Shot Leave-One-Country-Out (LOCO) Climate-Demographic Meta-Transfer
- Global Methodological Ablation (Legacy Consecutive-Day Threshold vs Dry-Bulb DLNM vs THERMA-Heat vs THERMA Full)
- Cross-Climate Empirical Heat RR(T) Curves & Global Thermal Adaptation Law (MMT vs Climate R^2)
"""

from dataclasses import dataclass
import datetime
import json
import logging
import math
from typing import Any, Dict, List, Optional, Tuple
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.special import erf
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score

from therma.config import DATA_CACHE_DIR
from therma.data.global_sources import (
    EUROSTAT_ISO2_TO_ISO3,
    GLOBAL_CACHE_DIR,
    GLOBAL_SENTINEL_METROS,
    build_population_weighted_urban_anchors,
    fetch_eurostat_age_weekly,
    fetch_eurostat_nuts2,
    fetch_eurostat_nuts3,
    fetch_geonames_cities15000,
    fetch_gisco_boundaries,
    fetch_global_nwp_hindcasts,
    fetch_meteostat_station_catalog,
    fetch_nasa_power_psychrometrics,
    fetch_openmeteo_ecmwf_ensemble_batch,
    fetch_us_cdc_elderly_weekly,
    fetch_us_cdc_state_weekly,
    fetch_world_mortality,
    fetch_worldbank_demography,
    load_station_daily_weather,
    sync_meteostat_daily_batch,
    sync_openmeteo_2026_station_stitch,
)
from therma.data.weather_nwp import compute_noaa_heat_index_c, compute_stull_wet_bulb_c

logger = logging.getLogger(__name__)

GLOBAL_VAL_PATH = DATA_CACHE_DIR / "global_multiscale_validation.json"
COVID_START = pd.Timestamp("2020-03-01")
COVID_END = pd.Timestamp("2022-03-15")

ISO3_TO_CONTINENT: Dict[str, str] = {
    # Africa
    "DZA": "Africa", "EGY": "Africa", "MUS": "Africa", "ZAF": "Africa", "TUN": "Africa", "SYC": "Africa",
    # Asia
    "ARM": "Asia", "AZE": "Asia", "CYP": "Europe", "GEO": "Asia", "HKG": "Asia", "IRN": "Asia", "ISR": "Asia",
    "JPN": "Asia", "JOR": "Asia", "KAZ": "Asia", "KGZ": "Asia", "KOR": "Asia", "KWT": "Asia", "LBN": "Asia",
    "MAC": "Asia", "MYS": "Asia", "MNG": "Asia", "OMN": "Asia", "PHL": "Asia", "QAT": "Asia", "SGP": "Asia",
    "THA": "Asia", "TWN": "Asia", "TUR": "Asia", "UZB": "Asia",
    # Europe
    "ALB": "Europe", "AND": "Europe", "AUT": "Europe", "BEL": "Europe", "BGR": "Europe", "BIH": "Europe",
    "BLR": "Europe", "CHE": "Europe", "CZE": "Europe", "DEU": "Europe", "DNK": "Europe", "ESP": "Europe",
    "EST": "Europe", "FIN": "Europe", "FRA": "Europe", "GBR": "Europe", "GIB": "Europe", "GRC": "Europe",
    "HRV": "Europe", "HUN": "Europe", "IRL": "Europe", "ISL": "Europe", "ITA": "Europe", "LIE": "Europe",
    "LTU": "Europe", "LUX": "Europe", "LVA": "Europe", "MDA": "Europe", "MKD": "Europe", "MLT": "Europe",
    "MNE": "Europe", "NLD": "Europe", "NOR": "Europe", "POL": "Europe", "PRT": "Europe", "ROU": "Europe",
    "RUS": "Europe", "SMR": "Europe", "SRB": "Europe", "SVK": "Europe", "SVN": "Europe", "SWE": "Europe",
    "UKR": "Europe", "XKX": "Europe",
    # North & Central America
    "ABW": "North America", "ATG": "North America", "BHS": "North America", "BLZ": "North America",
    "BMU": "North America", "BRB": "North America", "CAN": "North America", "CRI": "North America",
    "CUB": "North America", "DOM": "North America", "GRL": "North America", "GTM": "North America",
    "JAM": "North America", "MEX": "North America", "NIC": "North America", "PAN": "North America",
    "PRI": "North America", "SLV": "North America", "USA": "North America",
    # South America
    "ARG": "South America", "BOL": "South America", "BRA": "South America", "CHL": "South America",
    "COL": "South America", "ECU": "South America", "GUF": "South America", "PER": "South America",
    "PRY": "South America", "SUR": "South America", "URY": "South America",
    # Oceania
    "AUS": "Oceania", "NZL": "Oceania", "PYF": "Oceania", "NCL": "Oceania",
}

ISLAND_ISO3 = {"AUS", "NZL", "GBR", "IRL", "ISL", "CYP", "MLT", "JPN", "TWN", "PHL", "SGP", "MUS", "CUB", "JAM", "PRI"}


@dataclass
class EngineConfig:
    mode: str = "therma_full"  # "legacy_threshold" | "dry_dlnm" | "therma_heat" | "therma_full"
    use_walkforward_preseason_anchor: bool = True
    use_nb2_conformal_calibration: bool = True
    use_eb_pooling: bool = True


def _norm_pdf(z: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(z / math.sqrt(2.0)))


def crps_gaussian(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    sig = np.maximum(np.asarray(sigma, dtype=float), 1e-4)
    z = (np.asarray(y, dtype=float) - np.asarray(mu, dtype=float)) / sig
    return sig * (z * (2.0 * _norm_cdf(z) - 1.0) + 2.0 * _norm_pdf(z) - 1.0 / math.sqrt(math.pi))


def crpss_score(y: np.ndarray, mu_model: np.ndarray, sig_model: np.ndarray, mu_base: np.ndarray, sig_base: np.ndarray) -> float:
    c_mod = float(np.mean(crps_gaussian(y, mu_model, sig_model)))
    c_bas = float(np.mean(crps_gaussian(y, mu_base, sig_base)))
    return float(100.0 * (1.0 - c_mod / c_bas)) if c_bas > 1e-9 else 0.0


def winkler_interval_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    width = np.maximum(hi - lo, 0.0)
    below = np.maximum(lo - y, 0.0)
    above = np.maximum(y - hi, 0.0)
    return width + (2.0 / alpha) * (below + above)


def brier_skill_score(y_bin: np.ndarray, prob: np.ndarray) -> Tuple[float, float]:
    yb = np.asarray(y_bin, dtype=float)
    pr = np.clip(np.asarray(prob, dtype=float), 0.0, 1.0)
    bs = float(np.mean((pr - yb) ** 2))
    p_bar = float(np.mean(yb))
    bs_clim = p_bar * (1.0 - p_bar)
    bss = 1.0 - bs / bs_clim if bs_clim > 1e-6 else 0.0
    return bs, float(bss)


def compute_cohort_bootstrap_inference(
    crpss_arr: np.ndarray,
    rmse_arr: np.ndarray,
    n_boot: int = 1000,
) -> Dict[str, Any]:
    """Compute reproducible 1,000-draw bootstrap 95% CIs and two-sided Wilcoxon signed-rank p-value."""
    ca = np.asarray(crpss_arr, dtype=float)
    ra = np.asarray(rmse_arr, dtype=float)
    ca = ca[np.isfinite(ca)]
    ra = ra[np.isfinite(ra)]
    if len(ca) < 3:
        return {"mean_crpss_ci95": [0.0, 0.0], "median_crpss_ci95": [0.0, 0.0], "mean_rmse_skill_ci95": [0.0, 0.0], "wilcoxon_p_value": 1.0}
    rng = np.random.default_rng(2026)
    idx = rng.integers(0, len(ca), size=(n_boot, len(ca)))
    b_cm = np.mean(ca[idx], axis=1)
    b_cmed = np.median(ca[idx], axis=1)
    idx_r = rng.integers(0, len(ra), size=(n_boot, len(ra)))
    b_rm = np.mean(ra[idx_r], axis=1)
    try:
        p_w = float(wilcoxon(ca, zero_method="wilcox", alternative="two-sided").pvalue)
    except Exception:
        p_w = 1.0
    return {
        "mean_crpss_ci95": [round(float(np.percentile(b_cm, 2.5)), 2), round(float(np.percentile(b_cm, 97.5)), 2)],
        "median_crpss_ci95": [round(float(np.percentile(b_cmed, 2.5)), 2), round(float(np.percentile(b_cmed, 97.5)), 2)],
        "mean_rmse_skill_ci95": [round(float(np.percentile(b_rm, 2.5)), 2), round(float(np.percentile(b_rm, 97.5)), 2)],
        "wilcoxon_p_value": float(f"{max(p_w, 1e-16):.2e}"),
    }


def bioclimatic_heat_zone(lat: float, warm_tmean_c: float, annual_prcp_mm: float = 700.0) -> str:
    """Classify any global/US/European region into 6 objective warm-season bioclimatic regimes."""
    if abs(lat) < 15.0:
        return "Tropical / Equatorial"
    if warm_tmean_c < 16.5:
        return "Boreal / Nordic"
    if warm_tmean_c < 20.5 and annual_prcp_mm >= 650.0 and abs(lat) >= 44.0:
        return "Temperate Oceanic"
    if warm_tmean_c < 21.5:
        return "Temperate Continental"
    if warm_tmean_c < 25.5:
        return "Mediterranean / Warm Temperate"
    return "Subtropical / Arid"


def _warm_season_mask(dates: pd.DatetimeIndex, lat: float, warm_months: Optional[List[int]] = None) -> np.ndarray:
    """Hemisphere-aware 5-month warm-season mask (May-Sep Boreal, Nov-Mar Austral, warmest 5m Tropics)."""
    mos = pd.DatetimeIndex(dates).month.to_numpy()
    if lat >= 15.0:
        return (mos >= 5) & (mos <= 9)
    if lat <= -15.0:
        return (mos >= 11) | (mos <= 3)
    if warm_months:
        return np.isin(mos, warm_months)
    return np.ones(len(dates), dtype=bool)


def _early_warm_mask(dates: pd.DatetimeIndex, lat: float) -> np.ndarray:
    mos = pd.DatetimeIndex(dates).month.to_numpy()
    if lat >= 15.0:
        return (mos >= 4) & (mos <= 6)
    if lat <= -15.0:
        return (mos >= 10) & (mos <= 12)
    return np.zeros(len(dates), dtype=bool)


def _warm_season_id_array(dates: pd.DatetimeIndex, lat: float) -> np.ndarray:
    yrs = dates.year.to_numpy(dtype=int)
    mos = dates.month.to_numpy(dtype=int)
    if lat <= -15.0:
        return np.where(mos >= 10, yrs + 1, yrs)
    return yrs


def _warm_season_start_ts(season_yr: int, lat: float) -> pd.Timestamp:
    if lat >= 15.0:
        return pd.Timestamp(f"{season_yr}-05-01")
    if lat <= -15.0:
        return pd.Timestamp(f"{season_yr - 1}-11-01")
    return pd.Timestamp(f"{season_yr}-01-01")


def _fao56_peak_rh_and_humid_indices(
    tmin: np.ndarray, tmax: np.ndarray, tavg: np.ndarray, wspd: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute WMO/FAO-56 dewpoint-derived peak RH, Stull Wet-Bulb Twb_max, and Steadman/NOAA HI_max."""
    dtr = np.maximum(0.0, tmax - tmin)
    td = tmin - np.maximum(0.0, 0.22 * (dtr - 12.0))
    es_td = 6.112 * np.exp((17.67 * td) / (td + 243.5))
    es_tx = np.maximum(6.112 * np.exp((17.67 * tmax) / (tmax + 243.5)), 0.1)
    rh_peak = np.clip(100.0 * es_td / es_tx, 8.0, 96.0)
    twb_max = compute_stull_wet_bulb_c(tmax, rh_peak)
    hi_max = compute_noaa_heat_index_c(tmax, rh_peak)
    # Also incorporate wind-stagnation apparent temperature boost when winds are calm
    ea_hpa = es_td
    u2 = np.clip(wspd / 3.6, 0.2, 20.0)
    tapp_max = tmax + 0.33 * ea_hpa - 0.70 * u2 - 4.0
    hi_blend = 0.55 * hi_max + 0.45 * tapp_max
    return rh_peak, twb_max, hi_blend


def _compute_consecutive_exceedance(exc: np.ndarray) -> np.ndarray:
    """Legacy ATO-style consecutive-day duration x exceedance (for methodological ablation)."""
    out = np.zeros_like(exc, dtype=float)
    streak = 0
    for i in range(len(exc)):
        if exc[i] > 0.0:
            streak += 1
            out[i] = min(streak, 10) * exc[i]
        else:
            streak = 0
    return out


def aggregate_multi_metro_heat_exposure(
    anchor_list: List[Dict[str, Any]],
    st_cache: Dict[str, Optional[pd.DataFrame]],
    resolution: str,
    lat: float,
    train_cutoff_str: str,
) -> Optional[Tuple[pd.DataFrame, Dict[str, Any]]]:
    """Compute non-linear daily heat-humid-nocturnal-acclimatization features AT EACH URBAN STATION first,
    then aggregate by GeoNames population weights before weekly/monthly aggregation."""
    valid_entries = []
    for anc in anchor_list:
        df_s = st_cache.get(anc["station_id"])
        if df_s is not None and len(df_s) >= 1200:
            valid_entries.append((float(anc["weight"]), float(anc["lat"]), df_s))
    if not valid_entries:
        return None
    w_sum = sum(x[0] for x in valid_entries)
    norm_entries = [(w / max(w_sum, 1e-9), alat, df_s) for w, alat, df_s in valid_entries]

    per_metro_dfs = []
    mmt_acc, p78_acc, p92_acc, warm_acc, prcp_acc, dtr_acc, rh_acc = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    cutoff_ts = pd.Timestamp(train_cutoff_str)
    warm_months_sel: Optional[List[int]] = None

    for wt, alat, df_s in norm_entries:
        dt = pd.to_datetime(df_s["date"])
        tr_w = dt < cutoff_ts
        if int(tr_w.sum()) < 365:
            tr_w = np.ones(len(df_s), dtype=bool)
        tavg = df_s["tavg"].to_numpy(dtype=float)
        tmin = df_s["tmin"].to_numpy(dtype=float)
        tmax = df_s["tmax"].to_numpy(dtype=float)
        prcp = df_s["prcp"].to_numpy(dtype=float)
        wspd = df_s["wspd"].to_numpy(dtype=float)

        if abs(alat) < 15.0 and warm_months_sel is None:
            s_tr = pd.Series(tavg[tr_w], index=dt[tr_w])
            m_means = s_tr.groupby(s_tr.index.month).mean()
            best_s, best_v = 1, -999.0
            for sm in range(1, 13):
                ms = [((sm - 1 + k) % 12) + 1 for k in range(5)]
                v = float(m_means.reindex(ms).mean())
                if v > best_v:
                    best_v, best_s = v, sm
            warm_months_sel = [((best_s - 1 + k) % 12) + 1 for k in range(5)]

        warm_m = _warm_season_mask(dt, alat, warm_months_sel)
        tr_warm = tr_w & warm_m
        if int(tr_warm.sum()) < 60:
            tr_warm = tr_w

        rh_peak, twb_max, hi_blend = _fao56_peak_rh_and_humid_indices(tmin, tmax, tavg, wspd)

        mmt_c = float(np.nanpercentile(tavg[tr_w], 68))
        p78_tx = float(np.nanpercentile(tmax[tr_warm], 65))
        p92_tx = float(np.nanpercentile(tmax[tr_warm], 88))
        p96_tx = float(np.nanpercentile(tmax[tr_warm], 95))
        p85_tn = float(np.nanpercentile(tmin[tr_warm], 85))
        p82_twb = float(np.nanpercentile(twb_max[tr_warm], 80))
        p82_hi = float(np.nanpercentile(hi_blend[tr_warm], 80))
        p50_warm = float(np.nanpercentile(tavg[tr_warm], 50))
        warm_tmean = float(np.nanmean(tavg[tr_warm]))
        ann_prcp = float(np.nanmean(prcp[tr_w])) * 365.25
        warm_dtr = float(np.nanmean(np.maximum(0.0, tmax[tr_warm] - tmin[tr_warm])))
        warm_rh = float(np.nanmean(rh_peak[tr_warm]))

        mmt_acc += wt * mmt_c
        p78_acc += wt * p78_tx
        p92_acc += wt * p92_tx
        warm_acc += wt * warm_tmean
        prcp_acc += wt * ann_prcp
        dtr_acc += wt * warm_dtr
        rh_acc += wt * warm_rh

        h_mmt = np.maximum(0.0, tavg - mmt_c)
        h_mod = np.maximum(0.0, tmax - p78_tx)
        h_sev = np.maximum(0.0, tmax - p92_tx) + 0.5 * np.power(np.maximum(0.0, tmax - p96_tx), 1.15)
        h_spell = pd.Series(h_mod).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
        night_heat = (
            0.50 * np.maximum(0.0, tmin - 20.0)
            + 1.00 * np.maximum(0.0, tmin - 24.0)
            + 0.50 * np.maximum(0.0, tmin - p85_tn)
        )
        humid_stress = np.maximum(0.0, twb_max - p82_twb) + 0.35 * np.maximum(0.0, hi_blend - p82_hi)
        t_roll30 = pd.Series(tavg).shift(1).rolling(30, min_periods=10).mean().bfill().to_numpy(dtype=float)
        early_w = np.where(_early_warm_mask(dt, alat), 1.35, 1.00)
        acclim_shock = np.maximum(0.0, tavg - t_roll30) * early_w
        cool_relief = np.maximum(0.0, p50_warm - tavg)
        legacy_ato = _compute_consecutive_exceedance(np.maximum(0.0, tmax - p92_tx))

        sub = pd.DataFrame({
            "date": df_s["date"].to_numpy(),
            "wt": wt,
            "tavg": tavg * wt,
            "tmax": tmax * wt,
            "tmin": tmin * wt,
            "heat_mmt": h_mmt * wt,
            "heat_mod": h_mod * wt,
            "heat_sev": h_sev * wt,
            "heat_spell": h_spell * wt,
            "night_heat": night_heat * wt,
            "humid_stress": humid_stress * wt,
            "acclim_shock": acclim_shock * wt,
            "cool_relief": cool_relief * wt,
            "legacy_ato": legacy_ato * wt,
        })
        per_metro_dfs.append(sub)

    comb = pd.concat(per_metro_dfs, ignore_index=True)
    feat_cols = ["tavg", "tmax", "tmin", "heat_mmt", "heat_mod", "heat_sev", "heat_spell", "night_heat", "humid_stress", "acclim_shock", "cool_relief", "legacy_ato"]
    daily = comb.groupby("date", as_index=False)[["wt"] + feat_cols].sum()
    w_d = np.maximum(daily["wt"].to_numpy(dtype=float), 1e-6)
    for col in feat_cols:
        daily[col] = daily[col].to_numpy(dtype=float) / w_d

    dt = pd.to_datetime(daily["date"])
    daily["dt"] = dt
    if resolution == "weekly":
        iso = dt.dt.isocalendar()
        daily["year"] = iso["year"].astype(int)
        daily["period"] = iso["week"].astype(int)
        daily["time_key"] = [f"{y:04d}-W{w:02d}" for y, w in zip(daily["year"], daily["period"])]
    else:
        daily["year"] = dt.dt.year.astype(int)
        daily["period"] = dt.dt.month.astype(int)
        daily["time_key"] = [f"{y:04d}-{m:02d}" for y, m in zip(daily["year"], daily["period"])]

    agg_dict = {"date": ("dt", "min"), "year": ("year", "first"), "period": ("period", "first"), "n_days": ("tavg", "count")}
    for c in feat_cols:
        agg_dict[c] = (c, "mean")
    agg = daily.groupby("time_key", as_index=False).agg(**agg_dict)
    agg = agg[agg["n_days"] >= (4 if resolution == "weekly" else 20)].sort_values("date").reset_index(drop=True)

    clim_meta = {
        "mmt_c": round(mmt_acc, 2),
        "p78_tmax_c": round(p78_acc, 2),
        "p92_tmax_c": round(p92_acc, 2),
        "warm_tmean_c": round(warm_acc, 2),
        "warm_dtr_c": round(dtr_acc, 2),
        "warm_rh_pct": round(rh_acc, 1),
        "annual_prcp_mm": round(prcp_acc, 1),
        "warm_months": warm_months_sel,
        "zone": bioclimatic_heat_zone(lat, warm_acc, prcp_acc),
    }
    return agg, clim_meta


def _shift_arr(x: np.ndarray, lag: int) -> np.ndarray:
    if lag <= 0:
        return x.copy()
    out = np.zeros_like(x)
    if lag < len(x):
        out[lag:] = x[:-lag]
    return out


def _harmonic_design_dates(dt: pd.DatetimeIndex, max_t_damp: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    doy = dt.dayofyear.to_numpy(dtype=float)
    t_yr = (dt.year.to_numpy(dtype=float) - 2020.0) + doy / 365.25
    t_eff = np.minimum(t_yr, max_t_damp) if max_t_damp is not None else t_yr
    w1 = 2.0 * np.pi * doy / 365.25
    w2 = 4.0 * np.pi * doy / 365.25
    H = np.column_stack([np.ones(len(doy)), t_eff, np.sin(w1), np.cos(w1), np.sin(w2), np.cos(w2)])
    return H, t_yr


def _estimate_nb2_params(y_tr: np.ndarray, mu_tr: np.ndarray, use_nb2: bool) -> Tuple[float, float]:
    mu_safe = np.maximum(mu_tr, 1.0)
    e2 = (y_tr - mu_tr) ** 2
    if not use_nb2:
        return float(np.clip(np.nanmean(e2 / mu_safe), 1.0, 40.0)), 0.0
    scale = float(np.maximum(np.mean(mu_safe), 1.0))
    A = np.column_stack([mu_safe, (mu_safe ** 2) / scale])
    w = 1.0 / np.maximum(mu_safe, 10.0)
    sol, _ = nnls(A * w[:, None], e2 * w)
    phi = float(max(1.0, sol[0]))
    alpha = float(max(0.0, sol[1] / scale))
    emp_var = float(np.mean(e2))
    pred_var = float(np.mean(phi * mu_safe + alpha * (mu_safe ** 2)))
    if pred_var < 0.75 * emp_var and emp_var > 0:
        ratio = (0.85 * emp_var) / max(pred_var, 1e-6)
        phi *= ratio
        alpha *= ratio
    return phi, alpha


def _build_design_matrix(df_p: pd.DataFrame, resolution: str, mode: str) -> Tuple[np.ndarray, np.ndarray]:
    hm = df_p["heat_mmt"].to_numpy(dtype=float)
    hmod = df_p["heat_mod"].to_numpy(dtype=float)
    hsev = df_p["heat_sev"].to_numpy(dtype=float)
    hsp = df_p["heat_spell"].to_numpy(dtype=float)
    nh = df_p["night_heat"].to_numpy(dtype=float)
    hum = df_p["humid_stress"].to_numpy(dtype=float)
    acc = df_p["acclim_shock"].to_numpy(dtype=float)
    cool = df_p["cool_relief"].to_numpy(dtype=float)
    ato = df_p["legacy_ato"].to_numpy(dtype=float)

    if mode == "legacy_threshold":
        X = np.column_stack([ato, _shift_arr(ato, 1)]) if resolution == "weekly" else np.column_stack([ato])
        W_cool = np.zeros((len(df_p), 1), dtype=float)
        return X, W_cool
    if mode == "dry_dlnm":
        if resolution == "weekly":
            X = np.column_stack([hm, _shift_arr(hm, 1), hmod, _shift_arr(hmod, 1), hsev, _shift_arr(hsev, 1)])
            W_cool = np.column_stack([-cool])
        else:
            X = np.column_stack([hm, hmod, hsev])
            W_cool = np.column_stack([-cool])
        return X, W_cool

    # Full THERMA physiological cross-basis
    if resolution == "weekly":
        X = np.column_stack([
            hm, _shift_arr(hm, 1),
            hmod, _shift_arr(hmod, 1),
            hsev, _shift_arr(hsev, 1),
            hsp,
            nh, _shift_arr(nh, 1),
            hum, _shift_arr(hum, 1),
            acc,
        ])
        W_cool = np.column_stack([-cool, -_shift_arr(cool, 1)])
    else:
        X = np.column_stack([hm, hmod, hsev, hsp, nh, hum, acc])
        W_cool = np.column_stack([-cool])
    return X, W_cool


def _fit_therma_period(
    df_p: pd.DataFrame,
    resolution: str,
    lat: float,
    warm_months: Optional[List[int]],
    train_mask: np.ndarray,
    cfg: EngineConfig,
    ridge_lambda: float = 40.0,
    ar_alpha: float = 0.0,
    prior_weight: float = 0.0,
    zone_prior_rel: Optional[np.ndarray] = None,
    season_start_ts: Optional[pd.Timestamp] = None,
    lag_pub_periods: int = 2,
) -> Dict[str, Any]:
    dt = pd.DatetimeIndex(df_p["date"])
    n = len(df_p)
    y = df_p["deaths"].to_numpy(dtype=float)
    valid = ~np.isnan(y)
    not_covid = ~((dt >= COVID_START) & (dt <= COVID_END))
    is_warm = _warm_season_mask(dt, lat, warm_months)

    tr_base = train_mask & valid & not_covid
    if int(tr_base.sum()) < (28 if resolution == "weekly" else 16):
        tr_base = train_mask & valid

    t_yr_raw = (dt.year.to_numpy(dtype=float) - 2020.0) + dt.dayofyear.to_numpy(dtype=float) / 365.25
    max_t = float(np.max(t_yr_raw[tr_base])) if np.any(tr_base) else float(np.max(t_yr_raw))
    max_t_damp = (max_t + 0.5) if cfg.use_walkforward_preseason_anchor else None
    H, t_yr = _harmonic_design_dates(dt, max_t_damp=max_t_damp)
    sw_all = np.power(0.5, np.maximum(0.0, max_t - t_yr) / 5.0)

    def _wls_ridge(m_bool: np.ndarray) -> np.ndarray:
        sw = np.sqrt(sw_all[m_bool])
        Hw = H[m_bool] * sw[:, None]
        yw = y[m_bool] * sw
        if cfg.use_walkforward_preseason_anchor:
            P = np.diag([1e-6, 2.5, 0.05, 0.05, 0.05, 0.05])
            return np.linalg.lstsq(Hw.T @ Hw + P, Hw.T @ yw, rcond=None)[0]
        beta, *_ = np.linalg.lstsq(Hw, yw, rcond=None)
        return beta

    beta_h = _wls_ridge(tr_base)
    b0 = np.maximum(1.0, H @ beta_h)
    res0 = y - b0
    if int(tr_base.sum()) >= (52 if resolution == "weekly" else 24):
        q82 = float(np.nanpercentile(res0[tr_base], 82))
        clean_m = tr_base & (~(is_warm & (res0 > q82)))
        if int(clean_m.sum()) >= (28 if resolution == "weekly" else 14):
            beta_h = _wls_ridge(clean_m)
    b0 = np.maximum(1.0, H @ beta_h)

    # Strictly causal non-winter spring-shoulder baseline anchor (applied identically to Serfling & THERMA!)
    gamma_pre = 1.0
    if cfg.use_walkforward_preseason_anchor and season_start_ts is not None:
        anchor_lo = season_start_ts - pd.Timedelta(days=65 if resolution == "weekly" else 100)
        anchor_hi = season_start_ts - pd.Timedelta(days=21 if resolution == "weekly" else 45)
        pre_m = tr_base & (~is_warm) & (dt >= anchor_lo) & (dt <= anchor_hi)
        if int(pre_m.sum()) >= 4:
            res_pre = (y - b0)[pre_m]
            q15_pre, q80_pre = float(np.nanpercentile(res_pre, 15)), float(np.nanpercentile(res_pre, 80))
            pre_m = pre_m & ((y - b0) >= q15_pre) & ((y - b0) <= q80_pre)
        n_pre = int(pre_m.sum())
        min_req = 3 if resolution == "weekly" else 2
        if n_pre >= min_req:
            r_pre = float(np.sum(y[pre_m])) / max(float(np.sum(b0[pre_m])), 1.0)
            shrink_k = 14.0 if resolution == "weekly" else 4.0
            gamma_pre = float(np.clip((n_pre * r_pre + shrink_k * 1.0) / (n_pre + shrink_k), 0.86, 1.16))
    baseline = np.maximum(1.0, gamma_pre * b0)

    X, W_cool = _build_design_matrix(df_p, resolution, cfg.mode)
    fit_m = tr_base & is_warm
    if int(fit_m.sum()) < (20 if resolution == "weekly" else 10):
        fit_m = tr_base

    # Variance-weighted multiplicative log-link Quasi-Poisson DLNM: log E[Y_t] = log B_t + X_t * beta
    X_tr = np.nan_to_num(X[fit_m], nan=0.0)
    b_fit = np.maximum(baseline[fit_m], 1.0)
    z_tr = np.clip(np.log(np.maximum(y[fit_m], 0.5) / b_fit), -0.60, 1.10)
    col_sc = np.maximum(np.std(X_tr, axis=0), 0.25)
    qp_w = b_fit / max(float(np.mean(b_fit)), 1.0)
    sw_fit = np.sqrt(sw_all[fit_m] * qp_w)
    X_std = (X_tr / col_sc) * sw_fit[:, None]
    z_std = z_tr * sw_fit
    p = X.shape[1]
    coef_std, _ = nnls(np.vstack([X_std, math.sqrt(ridge_lambda) * np.eye(p)]), np.concatenate([z_std, np.zeros(p)]))
    coef_logrr = coef_std / col_sc
    X_clean = np.nan_to_num(X, nan=0.0)
    eta_pos = X_clean @ coef_logrr

    # Orthogonal sign-constrained post-heatwave frailty harvesting (lags 1-3w) + mild-summer relief (<= 0) in log-RR space
    if cfg.mode in ("therma_heat", "therma_full"):
        if resolution == "weekly":
            harv = -(_shift_arr(eta_pos, 1) + _shift_arr(eta_pos, 2) + _shift_arr(eta_pos, 3)) / 3.0
            W_all = np.column_stack([W_cool, harv])
        else:
            W_all = W_cool
        W_tr = np.nan_to_num(W_all[fit_m], nan=0.0)
        w_sc = np.maximum(np.std(W_tr, axis=0), 0.25)
        W_std = (W_tr / w_sc) * sw_fit[:, None]
        z_rem_std = z_std - eta_pos[fit_m] * sw_fit
        lam_w = max(80.0, 2.0 * ridge_lambda)
        bw_std, _ = nnls(np.vstack([W_std, math.sqrt(lam_w) * np.eye(W_all.shape[1])]), np.concatenate([z_rem_std, np.zeros(W_all.shape[1])]))
        bw = bw_std / w_sc
        eta_rel = np.nan_to_num(W_all, nan=0.0) @ bw
    else:
        eta_rel = np.zeros(n, dtype=float)

    eta_loc = eta_pos + eta_rel
    if cfg.use_eb_pooling and prior_weight > 0.0 and zone_prior_rel is not None and len(zone_prior_rel) == n:
        eta_dlnm = (1.0 - prior_weight) * eta_loc + prior_weight * zone_prior_rel
    else:
        eta_dlnm = eta_loc

    pred_dlnm = np.maximum(0.5, baseline * np.exp(np.clip(eta_dlnm, -0.35, 1.25)))
    exc_pos = baseline * (np.exp(np.clip(eta_pos, 0.0, 1.25)) - 1.0)
    relief_harv = pred_dlnm - baseline - exc_pos

    # Strictly causal consolidated AR(1)
    ar_off = np.zeros(n, dtype=float)
    if ar_alpha > 0.0 and cfg.mode == "therma_full":
        raw_res = np.where(valid & not_covid, y - pred_dlnm, np.nan)
        for t in range(lag_pub_periods + 1, n):
            lo = max(0, t - lag_pub_periods - 3)
            hi = t - lag_pub_periods
            v = raw_res[lo : hi + 1]
            v = v[~np.isnan(v)]
            if len(v) >= 2:
                wts = np.power(0.75, np.arange(len(v) - 1, -1, -1))
                ar_off[t] = ar_alpha * float(np.dot(v, wts) / wts.sum())

    pred = np.maximum(0.5, pred_dlnm + ar_off)

    phi_base, alpha_base = _estimate_nb2_params(y[fit_m], baseline[fit_m], cfg.use_nb2_conformal_calibration)
    phi_mod, alpha_mod = _estimate_nb2_params(y[fit_m], pred_dlnm[fit_m], cfg.use_nb2_conformal_calibration)
    sig_base = np.sqrt(phi_base * np.maximum(baseline, 1.0) + alpha_base * (np.maximum(baseline, 1.0) ** 2))
    sig_mod = np.sqrt(phi_mod * np.maximum(pred, 1.0) + alpha_mod * (np.maximum(pred, 1.0) ** 2))

    # Exact dimensionless log-RR parameter vector for Zero-Shot LOCO Meta-Transfer
    coef_rel = coef_logrr
    coef = coef_logrr

    if int(fit_m.sum()) >= 4:
        p_base_tr = float(np.mean(((y[fit_m] - baseline[fit_m]) / np.maximum(baseline[fit_m], 1.0)) >= 0.10))
    else:
        p_base_tr = 0.10

    return {
        "baseline": baseline,
        "pred_dlnm": pred_dlnm,
        "pred": pred,
        "exc_pos": exc_pos,
        "relief_harv": relief_harv,
        "eta_dlnm": eta_dlnm,
        "ar_off": ar_off,
        "sig_base": sig_base,
        "sig_mod": sig_mod,
        "is_warm": is_warm,
        "p_base_tr": p_base_tr,
        "n_tr_warm": int(fit_m.sum()),
        "coef": coef,
        "coef_rel": coef_rel,
        "gamma_pre": gamma_pre,
    }


def _compute_prob_and_pit(
    y: np.ndarray, baseline: np.ndarray, pred: np.ndarray, sig_mod: np.ndarray,
    p_base_tr: float, n_tr_warm: int, use_eb_prob: bool, thresh_rel: float = 0.10,
) -> Tuple[np.ndarray, np.ndarray]:
    thresh = (1.0 + thresh_rel) * baseline
    p_raw = 1.0 - _norm_cdf((thresh - pred) / np.maximum(sig_mod, 1e-4))
    if use_eb_prob:
        eta = 3.0 / (max(n_tr_warm, 1) + 3.0)
        prob = (1.0 - eta) * p_raw + eta * p_base_tr
    else:
        prob = p_raw
    pit = _norm_cdf((y - pred) / np.maximum(sig_mod, 1e-4))
    return np.clip(prob, 0.0, 1.0), np.clip(pit, 0.0, 1.0)


def _evaluate_cohort(
    units: Dict[str, Dict[str, Any]],
    resolution: str,
    train_cutoff: str,
    inner_val_start: str,
    test_start: str,
    small_count_floor: float,
    cohort_label: str,
    cfg: EngineConfig,
    lag_pub_periods: int = 2,
    save_examples: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Strict chronological inner CV + Bioclimatic EB pooling + expanding seasonal walk-forward OOS scoring."""
    zone_priors_by_key: Dict[str, Dict[str, float]] = {}
    zone_accum: Dict[str, Dict[str, List[float]]] = {}
    if cfg.use_eb_pooling:
        for uid, u in units.items():
            if u.get("is_island", False):
                continue
            df_p = u["df"]
            dt = pd.DatetimeIndex(df_p["date"])
            tr_m = dt < pd.Timestamp(train_cutoff)
            if int(tr_m.sum()) < (36 if resolution == "weekly" else 18):
                continue
            fit0 = _fit_therma_period(df_p, resolution, u["lat"], u["clim"]["warm_months"], tr_m, cfg, ridge_lambda=40.0)
            rel = fit0["eta_dlnm"]
            za = zone_accum.setdefault(u["clim"]["zone"], {})
            for tk, rv in zip(df_p["time_key"], rel):
                za.setdefault(tk, []).append(float(rv))
        for z, tmap in zone_accum.items():
            zone_priors_by_key[z] = {tk: float(np.median(vs)) for tk, vs in tmap.items() if vs}

    lam_grid = [15.0, 50.0, 180.0, 600.0]
    pw_grid = [0.0, 0.25, 0.50, 0.75] if cfg.use_eb_pooling else [0.0]
    ar_grid = [0.0, 0.25, 0.45] if (resolution == "weekly" and cfg.mode == "therma_full") else [0.0]

    per_unit: Dict[str, Dict[str, Any]] = {}
    all_y_bin, all_prob, all_pit = [], [], []
    examples_out: Dict[str, Any] = {}
    loco_donors: Dict[str, Dict[str, Any]] = {}

    for uid, u in sorted(units.items()):
        df_p = u["df"]
        dt = pd.DatetimeIndex(df_p["date"])
        y = df_p["deaths"].to_numpy(dtype=float)
        wm = u["clim"]["warm_months"]
        is_warm = _warm_season_mask(dt, u["lat"], wm)
        s_ids = _warm_season_id_array(dt, u["lat"])

        outer_tr0 = dt < pd.Timestamp(train_cutoff)
        outer_te = (dt >= pd.Timestamp(test_start)) & (dt > COVID_END) & is_warm & (~np.isnan(y))
        if int(outer_tr0.sum()) < (36 if resolution == "weekly" else 18) or int(outer_te.sum()) < (8 if resolution == "weekly" else 4):
            continue

        is_isl = bool(u.get("is_island", False))
        z_map = {} if is_isl else zone_priors_by_key.get(u["clim"]["zone"], {})
        z_arr = np.array([z_map.get(tk, 0.0) for tk in df_p["time_key"]], dtype=float)
        mean_cnt = float(np.nanmean(y[outer_tr0]))
        if is_isl or not cfg.use_eb_pooling:
            eff_pw_grid = [0.0]
        elif mean_cnt < small_count_floor:
            eff_pw_grid = [w for w in pw_grid if w >= 0.35]
        else:
            eff_pw_grid = pw_grid

        in_tr = dt < pd.Timestamp(inner_val_start)
        in_va = (dt >= pd.Timestamp(inner_val_start)) & (dt < pd.Timestamp(train_cutoff)) & is_warm & (~np.isnan(y)) & (~((dt >= COVID_START) & (dt <= COVID_END)))
        best_cfg = (50.0, 0.25 if (mean_cnt < small_count_floor and not is_isl and cfg.use_eb_pooling) else 0.0, 0.0)
        kappa_mod, kappa_base = 1.0, 1.0
        if int(in_tr.sum()) >= (28 if resolution == "weekly" else 14) and int(in_va.sum()) >= (5 if resolution == "weekly" else 3):
            best_sc = float("inf")
            best_in_fit = None
            in_s_start = pd.Timestamp(inner_val_start)
            for lam in lam_grid:
                for pw in eff_pw_grid:
                    for ar_a in ar_grid:
                        f_in = _fit_therma_period(df_p, resolution, u["lat"], wm, in_tr, cfg, ridge_lambda=lam, ar_alpha=ar_a, prior_weight=pw, zone_prior_rel=z_arr, season_start_ts=in_s_start, lag_pub_periods=lag_pub_periods)
                        c_in = float(np.mean(crps_gaussian(y[in_va], f_in["pred"][in_va], f_in["sig_mod"][in_va])))
                        if c_in < best_sc:
                            best_sc, best_cfg, best_in_fit = c_in, (lam, pw, ar_a), f_in
            if cfg.use_nb2_conformal_calibration and best_in_fit is not None:
                z_m = np.abs(y[in_va] - best_in_fit["pred"][in_va]) / np.maximum(best_in_fit["sig_mod"][in_va], 1e-4)
                z_b = np.abs(y[in_va] - best_in_fit["baseline"][in_va]) / np.maximum(best_in_fit["sig_base"][in_va], 1e-4)
                n_oof = len(z_m)
                kappa_mod = float(np.clip((n_oof * (float(np.quantile(z_m, 0.95)) / 1.95996) + 10.0 * 1.08) / (n_oof + 10.0), 0.82, 2.50))
                kappa_base = float(np.clip((n_oof * (float(np.quantile(z_b, 0.95)) / 1.95996) + 10.0 * 1.08) / (n_oof + 10.0), 0.82, 2.50))
        elif cfg.use_nb2_conformal_calibration:
            kappa_mod, kappa_base = 1.12, 1.12

        lam_b, pw_b, ar_b = best_cfg
        n = len(df_p)
        base_out = np.zeros(n, dtype=float)
        pred_out = np.zeros(n, dtype=float)
        sig_base_out = np.ones(n, dtype=float)
        sig_mod_out = np.ones(n, dtype=float)
        prob_out = np.zeros(n, dtype=float)
        pit_out = np.zeros(n, dtype=float)
        exc_pos_out = np.zeros(n, dtype=float)

        # Store strictly pre-2022 donor parameters for Zero-Shot LOCO transfer
        f_pre22 = _fit_therma_period(df_p, resolution, u["lat"], wm, outer_tr0, cfg, ridge_lambda=50.0, ar_alpha=0.0, prior_weight=0.0)
        loco_donors[uid] = {
            "coef_rel": f_pre22["coef_rel"],
            "clim": u["clim"],
            "elderly_pct": float(u.get("elderly_pct", 18.5)),
            "continent": u.get("continent", "Other"),
            "name": u["name"],
            "lat": u["lat"],
        }

        te_seasons = sorted(set(int(s) for s in s_ids[outer_te]))
        if cfg.use_walkforward_preseason_anchor:
            for s_yr in te_seasons:
                s_start = _warm_season_start_ts(s_yr, u["lat"])
                pub_days = 21 if resolution == "weekly" else 45
                s_tr = dt < (s_start - pd.Timedelta(days=pub_days))
                if int(s_tr.sum()) < (36 if resolution == "weekly" else 18):
                    s_tr = outer_tr0
                s_mask = (s_ids == s_yr) & (dt >= pd.Timestamp(test_start))
                if not np.any(s_mask):
                    continue
                f_eb = _fit_therma_period(df_p, resolution, u["lat"], wm, s_tr, cfg, ridge_lambda=lam_b, ar_alpha=ar_b, prior_weight=pw_b, zone_prior_rel=z_arr, season_start_ts=s_start, lag_pub_periods=lag_pub_periods)
                sm_eb = kappa_mod * f_eb["sig_mod"]
                sb_eb = kappa_base * f_eb["sig_base"]
                p_eb, pit_eb = _compute_prob_and_pit(y, f_eb["baseline"], f_eb["pred"], sm_eb, f_eb["p_base_tr"], f_eb["n_tr_warm"], cfg.use_nb2_conformal_calibration)
                base_out[s_mask] = f_eb["baseline"][s_mask]
                pred_out[s_mask] = f_eb["pred"][s_mask]
                sig_base_out[s_mask] = sb_eb[s_mask]
                sig_mod_out[s_mask] = sm_eb[s_mask]
                prob_out[s_mask] = p_eb[s_mask]
                pit_out[s_mask] = pit_eb[s_mask]
                exc_pos_out[s_mask] = f_eb["exc_pos"][s_mask]
        else:
            f_eb = _fit_therma_period(df_p, resolution, u["lat"], wm, outer_tr0, cfg, ridge_lambda=lam_b, ar_alpha=ar_b, prior_weight=pw_b, zone_prior_rel=z_arr, lag_pub_periods=lag_pub_periods)
            sm_eb, sb_eb = kappa_mod * f_eb["sig_mod"], kappa_base * f_eb["sig_base"]
            p_eb, pit_eb = _compute_prob_and_pit(y, f_eb["baseline"], f_eb["pred"], sm_eb, f_eb["p_base_tr"], f_eb["n_tr_warm"], cfg.use_nb2_conformal_calibration)
            base_out, pred_out, sig_base_out, sig_mod_out, prob_out, pit_out, exc_pos_out = f_eb["baseline"], f_eb["pred"], sb_eb, sm_eb, p_eb, pit_eb, f_eb["exc_pos"]

        yt = y[outer_te]
        bt = base_out[outer_te]
        pt = pred_out[outer_te]
        sbt = sig_base_out[outer_te]
        smt = sig_mod_out[outer_te]
        probt = prob_out[outer_te]
        pitt = pit_out[outer_te]

        rmse_b = float(np.sqrt(np.mean((yt - bt) ** 2)))
        rmse_m = float(np.sqrt(np.mean((yt - pt) ** 2)))
        rmse_sk = float(100.0 * (1.0 - rmse_m / max(rmse_b, 1e-6)))
        crpss = crpss_score(yt, pt, smt, bt, sbt)
        wis_b = float(np.mean(winkler_interval_score(yt, bt - 1.96 * sbt, bt + 1.96 * sbt)))
        wis_m = float(np.mean(winkler_interval_score(yt, pt - 1.96 * smt, pt + 1.96 * smt)))
        wis_sk = float(100.0 * (1.0 - wis_m / max(wis_b, 1e-6)))
        cov95 = float(100.0 * np.mean(np.abs(yt - pt) <= 1.96 * smt))
        af_pct = float(100.0 * np.sum(np.maximum(0.0, exc_pos_out[outer_te])) / max(float(np.sum(yt)), 1.0))

        yb_10 = (((yt - bt) / np.maximum(bt, 1.0)) >= 0.10).astype(int)
        auc_u = float(roc_auc_score(yb_10, probt)) if len(np.unique(yb_10)) == 2 else None
        rho_u = float(spearmanr(yt - bt, pt - bt).statistic) if len(yt) >= 6 else 0.0
        if not np.isfinite(rho_u):
            rho_u = 0.0

        all_y_bin.extend(yb_10.tolist())
        all_prob.extend(probt.tolist())
        all_pit.extend(pitt.tolist())

        per_unit[uid] = {
            "id": uid,
            "name": u["name"],
            "continent": u.get("continent", "Europe"),
            "country_iso2": u.get("country_iso2", ""),
            "lat": u["lat"],
            "lon": u["lon"],
            "zone": u["clim"]["zone"],
            "mmt_c": u["clim"]["mmt_c"],
            "warm_tmean_c": u["clim"]["warm_tmean_c"],
            "elderly_pct": float(u.get("elderly_pct", 18.5)),
            "is_island": is_isl,
            "n_test": int(outer_te.sum()),
            "mean_deaths": round(mean_cnt, 1),
            "rmse_base": round(rmse_b, 2),
            "rmse_model": round(rmse_m, 2),
            "rmse_skill_pct": round(rmse_sk, 2),
            "crpss_pct": round(crpss, 2),
            "wis_skill_pct": round(wis_sk, 2),
            "cov95_pct": round(cov95, 1),
            "roc_auc_10pct": round(auc_u, 3) if auc_u is not None else None,
            "spearman_rho": round(rho_u, 3),
            "heat_af_pct": round(af_pct, 2),
            "best_cfg": {"ridge": lam_b, "eb_w": pw_b, "ar": ar_b, "kappa": round(kappa_mod, 3)},
        }

        if save_examples and uid in save_examples:
            te_idx = np.where(outer_te)[0]
            examples_out[uid] = {
                "name": u["name"],
                "continent": u.get("continent", ""),
                "zone": u["clim"]["zone"],
                "dates": [str(dt[i].date()) for i in te_idx],
                "season_years": [int(s_ids[i]) for i in te_idx],
                "observed": [round(float(y[i]), 1) for i in te_idx],
                "baseline": [round(float(base_out[i]), 1) for i in te_idx],
                "predicted": [round(float(pred_out[i]), 1) for i in te_idx],
                "lo95": [round(float(max(0.0, pred_out[i] - 1.96 * sig_mod_out[i])), 1) for i in te_idx],
                "hi95": [round(float(pred_out[i] + 1.96 * sig_mod_out[i]), 1) for i in te_idx],
                "tmax_c": [round(float(df_p["tmax"].iloc[i]), 1) for i in te_idx],
                "crpss_pct": round(crpss, 2),
                "rmse_skill_pct": round(rmse_sk, 2),
            }

    if not per_unit:
        return {"cohort": cohort_label, "n_units": 0, "summary": {}, "per_unit": {}, "loco_donors": {}}

    vals = list(per_unit.values())
    crpss_arr = np.array([v["crpss_pct"] for v in vals], dtype=float)
    rmse_arr = np.array([v["rmse_skill_pct"] for v in vals], dtype=float)
    wis_arr = np.array([v["wis_skill_pct"] for v in vals], dtype=float)
    cov_arr = np.array([v["cov95_pct"] for v in vals], dtype=float)
    af_arr = np.array([v["heat_af_pct"] for v in vals], dtype=float)
    rho_arr = np.array([v["spearman_rho"] for v in vals], dtype=float)
    aucs = [v["roc_auc_10pct"] for v in vals if v["roc_auc_10pct"] is not None]

    yb_all = np.array(all_y_bin, dtype=int)
    pr_all = np.array(all_prob, dtype=float)
    pooled_auc = float(roc_auc_score(yb_all, pr_all)) if len(np.unique(yb_all)) == 2 else None
    pooled_prauc = float(average_precision_score(yb_all, pr_all)) if len(np.unique(yb_all)) == 2 else None
    pooled_bs, pooled_bss = brier_skill_score(yb_all, pr_all)
    pit_hist, _ = np.histogram(np.asarray(all_pit, dtype=float), bins=np.linspace(0.0, 1.0, 11))

    by_zone: Dict[str, Dict[str, Any]] = {}
    for z in sorted(set(v["zone"] for v in vals)):
        zv = [v for v in vals if v["zone"] == z]
        zc = np.array([v["crpss_pct"] for v in zv], dtype=float)
        zr = np.array([v["rmse_skill_pct"] for v in zv], dtype=float)
        by_zone[z] = {
            "n_units": len(zv),
            "pct_positive_crpss": round(float(100.0 * np.mean(zc > 0.0)), 1),
            "mean_crpss_pct": round(float(np.mean(zc)), 2),
            "median_crpss_pct": round(float(np.median(zc)), 2),
            "mean_rmse_skill_pct": round(float(np.mean(zr)), 2),
            "mean_mmt_c": round(float(np.mean([v["mmt_c"] for v in zv])), 1),
            "mean_heat_af_pct": round(float(np.mean([v["heat_af_pct"] for v in zv])), 2),
        }

    by_continent: Dict[str, Dict[str, Any]] = {}
    for cont in sorted(set(v["continent"] for v in vals)):
        cv = [v for v in vals if v["continent"] == cont]
        cc = np.array([v["crpss_pct"] for v in cv], dtype=float)
        cr = np.array([v["rmse_skill_pct"] for v in cv], dtype=float)
        by_continent[cont] = {
            "n_units": len(cv),
            "n_positive_crpss": int(np.sum(cc > 0.0)),
            "pct_positive_crpss": round(float(100.0 * np.mean(cc > 0.0)), 1),
            "mean_crpss_pct": round(float(np.mean(cc)), 2),
            "mean_rmse_skill_pct": round(float(np.mean(cr)), 2),
        }

    boot_inf = compute_cohort_bootstrap_inference(crpss_arr, rmse_arr)
    summary = {
        "n_units": len(vals),
        "n_positive_crpss": int(np.sum(crpss_arr > 0.0)),
        "pct_positive_crpss": round(float(100.0 * np.mean(crpss_arr > 0.0)), 1),
        "n_positive_rmse": int(np.sum(rmse_arr > 0.0)),
        "pct_positive_rmse": round(float(100.0 * np.mean(rmse_arr > 0.0)), 1),
        "mean_crpss_pct": round(float(np.mean(crpss_arr)), 2),
        "mean_crpss_ci95": boot_inf["mean_crpss_ci95"],
        "median_crpss_pct": round(float(np.median(crpss_arr)), 2),
        "median_crpss_ci95": boot_inf["median_crpss_ci95"],
        "iqr_crpss_pct": [round(float(np.percentile(crpss_arr, 25)), 2), round(float(np.percentile(crpss_arr, 75)), 2)],
        "mean_rmse_skill_pct": round(float(np.mean(rmse_arr)), 2),
        "mean_rmse_skill_ci95": boot_inf["mean_rmse_skill_ci95"],
        "median_rmse_skill_pct": round(float(np.median(rmse_arr)), 2),
        "wilcoxon_p_value": boot_inf["wilcoxon_p_value"],
        "mean_wis_skill_pct": round(float(np.mean(wis_arr)), 2),
        "mean_cov95_pct": round(float(np.mean(cov_arr)), 1),
        "mean_spearman_rho": round(float(np.mean(rho_arr)), 3),
        "mean_unit_roc_auc_10pct": round(float(np.mean(aucs)), 3) if aucs else None,
        "pooled_roc_auc_10pct": round(pooled_auc, 3) if pooled_auc is not None else None,
        "pooled_pr_auc_10pct": round(pooled_prauc, 3) if pooled_prauc is not None else None,
        "pooled_brier": round(pooled_bs, 4),
        "pooled_bss": round(pooled_bss, 4),
        "mean_heat_af_pct": round(float(np.mean(af_arr)), 2),
        "pit_hist_10bins": [int(x) for x in pit_hist],
    }
    return {
        "cohort": cohort_label,
        "n_units": len(vals),
        "summary": summary,
        "by_bioclimatic_zone": by_zone,
        "by_continent": by_continent,
        "per_unit": per_unit,
        "examples": examples_out,
        "loco_donors": loco_donors,
    }


def run_zero_shot_loco_transfer(
    weekly_units: Dict[str, Dict[str, Any]],
    loco_donors: Dict[str, Dict[str, Any]],
    train_cutoff: str = "2022-01-01",
    test_start: str = "2022-01-01",
    tau: float = 2.2,
) -> Dict[str, Any]:
    """Tier 4: Leave-One-Country-Out (LOCO) Zero-Shot Climate-Demographic Meta-Transfer (ZERO local deaths in training)."""
    donor_ids = sorted(loco_donors.keys())
    if len(donor_ids) < 5:
        return {"n_countries": 0}

    # Build standardized 4D climate-demographic matrix
    feats = np.array([
        [
            loco_donors[c]["clim"]["warm_tmean_c"],
            loco_donors[c]["clim"]["warm_dtr_c"],
            loco_donors[c]["clim"]["warm_rh_pct"],
            loco_donors[c]["elderly_pct"],
        ]
        for c in donor_ids
    ], dtype=float)
    f_mu = np.mean(feats, axis=0)
    f_sd = np.maximum(np.std(feats, axis=0), 1e-4)
    Z = (feats - f_mu) / f_sd
    C_mat = np.array([loco_donors[c]["coef_rel"] for c in donor_ids], dtype=float)
    cfg_s1 = EngineConfig(mode="therma_heat", use_walkforward_preseason_anchor=True, use_nb2_conformal_calibration=True, use_eb_pooling=False)

    per_country: Dict[str, Dict[str, Any]] = {}
    for idx, cid in enumerate(donor_ids):
        u = weekly_units[cid]
        df_p = u["df"]
        dt = pd.DatetimeIndex(df_p["date"])
        y = df_p["deaths"].to_numpy(dtype=float)
        wm = u["clim"]["warm_months"]
        is_warm = _warm_season_mask(dt, u["lat"], wm)
        outer_te = (dt >= pd.Timestamp(test_start)) & is_warm & (~np.isnan(y))
        if int(outer_te.sum()) < 8:
            continue

        # Leave-One-Country-Out kernel weights strictly from the N-1 other countries (< 2022)
        others = [j for j in range(len(donor_ids)) if j != idx]
        d2 = np.sum((Z[others] - Z[idx]) ** 2, axis=1)
        w = np.exp(-d2 / (2.0 * tau * tau))
        w = w / np.maximum(np.sum(w), 1e-9)
        beta_kern = w @ C_mat[others]
        beta_med = np.median(C_mat[others], axis=0)
        eld_scale = float(np.clip((loco_donors[cid]["elderly_pct"] / 18.5) ** 0.35, 0.65, 1.30))
        beta_loco = (0.70 * beta_kern + 0.30 * beta_med) * eld_scale

        # Evaluate relative excess predicted by beta_loco against blind baseline (seasonal baseline only for scale)
        X, _ = _build_design_matrix(df_p, "weekly", "therma_heat")
        rel_pred = np.maximum(0.0, np.nan_to_num(X, nan=0.0) @ beta_loco)
        # Obtain baseline strictly for computing observed relative excess %
        s_ids = _warm_season_id_array(dt, u["lat"])
        outer_tr0 = dt < pd.Timestamp(train_cutoff)
        base_out = np.zeros(len(df_p), dtype=float)
        for s_yr in sorted(set(int(s) for s in s_ids[outer_te])):
            s_start = _warm_season_start_ts(s_yr, u["lat"])
            s_tr = dt < (s_start - pd.Timedelta(days=21))
            if int(s_tr.sum()) < 36:
                s_tr = outer_tr0
            s_mask = (s_ids == s_yr) & (dt >= pd.Timestamp(test_start))
            fb = _fit_therma_period(df_p, "weekly", u["lat"], wm, s_tr, cfg_s1, ridge_lambda=50.0, season_start_ts=s_start)
            base_out[s_mask] = fb["baseline"][s_mask]

        yt = y[outer_te]
        bt = np.maximum(base_out[outer_te], 1.0)
        pt = bt * np.exp(np.clip(rel_pred[outer_te], 0.0, 1.25))
        rmse_b = float(np.sqrt(np.mean((yt - bt) ** 2)))
        rmse_m = float(np.sqrt(np.mean((yt - pt) ** 2)))
        rmse_sk = float(100.0 * (1.0 - rmse_m / max(rmse_b, 1e-6)))
        yb = (((yt - bt) / bt) >= 0.10).astype(int)
        auc_l = float(roc_auc_score(yb, rel_pred[outer_te])) if len(np.unique(yb)) == 2 else None
        rho_l = float(spearmanr((yt - bt) / bt, rel_pred[outer_te]).statistic)
        if not np.isfinite(rho_l):
            rho_l = 0.0

        per_country[cid] = {
            "iso3": cid,
            "name": loco_donors[cid]["name"],
            "continent": loco_donors[cid]["continent"],
            "loco_rmse_skill_pct": round(rmse_sk, 2),
            "loco_roc_auc_10pct": round(auc_l, 3) if auc_l is not None else None,
            "loco_spearman_rho": round(rho_l, 3),
        }

    vals = list(per_country.values())
    sk_arr = np.array([v["loco_rmse_skill_pct"] for v in vals], dtype=float)
    aucs = [v["loco_roc_auc_10pct"] for v in vals if v["loco_roc_auc_10pct"] is not None]
    by_cont: Dict[str, Dict[str, Any]] = {}
    for cont in sorted(set(v["continent"] for v in vals)):
        cv = [v for v in vals if v["continent"] == cont]
        ca = np.array([v["loco_rmse_skill_pct"] for v in cv], dtype=float)
        by_cont[cont] = {
            "n_countries": len(cv),
            "n_positive": int(np.sum(ca > 0.0)),
            "mean_loco_skill_pct": round(float(np.mean(ca)), 2),
            "mean_loco_auc": round(float(np.mean([v["loco_roc_auc_10pct"] for v in cv if v["loco_roc_auc_10pct"] is not None])), 3) if any(v["loco_roc_auc_10pct"] is not None for v in cv) else None,
        }
    boot_loco = compute_cohort_bootstrap_inference(sk_arr, sk_arr)
    return {
        "n_countries": len(vals),
        "n_positive": int(np.sum(sk_arr > 0.0)),
        "pct_positive": round(float(100.0 * np.mean(sk_arr > 0.0)), 1),
        "mean_loco_rmse_skill_pct": round(float(np.mean(sk_arr)), 2),
        "mean_loco_rmse_skill_ci95": boot_loco["mean_rmse_skill_ci95"],
        "median_loco_rmse_skill_pct": round(float(np.median(sk_arr)), 2),
        "wilcoxon_p_value": boot_loco["wilcoxon_p_value"],
        "mean_loco_auc_10pct": round(float(np.mean(aucs)), 3) if aucs else None,
        "by_continent": by_cont,
        "per_country": per_country,
    }


def run_global_nwp_and_ensemble_audit(
    weekly_units: Dict[str, Dict[str, Any]],
    us_units: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Tier 3A: Global Multi-Continent 51-Member ECMWF IFS 0.25 deg Ensemble Law-of-Total-Variance
    & Lead-Dependent Skill Retention (D+0..D+14) across 20 Global Sentinel Metros on 6 Continents."""
    ens_data = fetch_openmeteo_ecmwf_ensemble_batch()
    combined_units = {**weekly_units, **us_units}
    cfg_s1 = EngineConfig(mode="therma_heat", use_walkforward_preseason_anchor=True, use_nb2_conformal_calibration=True, use_eb_pooling=False)

    # 1. Extract exact 51-member ECMWF IFS Tmax & Tmin ensemble spread (SD, deg C) across D+1..D+14
    ens_tmax_sd_by_lead: Dict[int, List[float]] = {d: [] for d in range(1, 15)}
    ens_tmin_sd_by_lead: Dict[int, List[float]] = {d: [] for d in range(1, 15)}
    sentinel_sd_map: Dict[str, Dict[int, Tuple[float, float]]] = {}
    for uid, ed in ens_data.items():
        ax = np.array(ed.get("tmax_members", []), dtype=float)
        an = np.array(ed.get("tmin_members", []), dtype=float)
        if ax.ndim != 2 or ax.shape[0] < 10 or ax.shape[1] < 14:
            continue
        fc_x = ax[:, -14:]
        fc_n = an[:, -14:] if (an.ndim == 2 and an.shape[1] >= 14) else fc_x
        sd_x = np.nanstd(fc_x, axis=0)
        sd_n = np.nanstd(fc_n, axis=0)
        sentinel_sd_map[uid] = {}
        for d_i in range(14):
            sx = float(sd_x[d_i]) if np.isfinite(sd_x[d_i]) else 1.2
            sn = float(sd_n[d_i]) if np.isfinite(sd_n[d_i]) else 0.9
            sentinel_sd_map[uid][d_i + 1] = (sx, sn)
            ens_tmax_sd_by_lead[d_i + 1].append(sx)
            ens_tmin_sd_by_lead[d_i + 1].append(sn)

    # 2. Pre-fit each sentinel unit strictly on < 2022-01-01 and evaluate 2022+ blind warm seasons
    sentinel_fits: Dict[str, Dict[str, Any]] = {}
    for m in GLOBAL_SENTINEL_METROS:
        uid = m["unit_id"]
        if uid not in combined_units or uid not in sentinel_sd_map:
            continue
        u = combined_units[uid]
        df_p = u["df"]
        dt = pd.DatetimeIndex(df_p["date"])
        cut_str = "2022-01-01"
        tr_m = dt < pd.Timestamp(cut_str)
        te_m = (dt >= pd.Timestamp(cut_str)) & _warm_season_mask(dt, u["lat"], u["clim"]["warm_months"]) & (~np.isnan(df_p["deaths"].to_numpy(dtype=float)))
        if int(tr_m.sum()) < 36 or int(te_m.sum()) < 8:
            continue
        fit_u = _fit_therma_period(df_p, "weekly", u["lat"], u["clim"]["warm_months"], tr_m, cfg_s1, ridge_lambda=50.0, season_start_ts=pd.Timestamp("2022-05-01" if u["lat"] >= 0 else "2022-11-01"))
        sentinel_fits[uid] = {"u": u, "fit": fit_u, "te_m": te_m, "meta": m}

    # 3. Deterministic 25-draw Law-of-Total-Variance & Ensemble-Spread Perturbation across D+0,1,3,5,7,10,14
    leads_eval = [0, 1, 3, 5, 7, 10, 14]
    rng = np.random.default_rng(2026)
    n_draws = 25
    lead_metrics: Dict[str, Dict[str, Any]] = {}
    by_continent_d7: Dict[str, List[float]] = {}

    for lead in leads_eval:
        sk_list, crpss_list, epi_share_list = [], [], []
        tmax_sds, tmin_sds = [], []
        for uid, obj in sentinel_fits.items():
            u = obj["u"]
            df_p = u["df"]
            te_m = obj["te_m"]
            y = df_p["deaths"].to_numpy(dtype=float)
            bt = obj["fit"]["baseline"]
            sbt = obj["fit"]["sig_base"]
            smt = obj["fit"]["sig_mod"]
            if lead == 0:
                pt = obj["fit"]["pred_dlnm"]
                sig_tot = smt
                tmax_sds.append(0.0)
                tmin_sds.append(0.0)
                epi_share_list.append(0.0)
            else:
                sx, sn = sentinel_sd_map[uid][lead]
                tmax_sds.append(sx)
                tmin_sds.append(sn)
                # Weekly mean error SD scales by 1/sqrt(3) for 7-day synoptic persistence (~2.3d decorrelation)
                sx_w = sx / math.sqrt(2.5)
                sn_w = sn / math.sqrt(2.5)
                draw_preds = []
                for _ in range(n_draws):
                    dx = rng.normal(0.0, sx_w, size=len(df_p))
                    dn = rng.normal(0.0, sn_w, size=len(df_p))
                    dm = 0.5 * (dx + dn)
                    df_fc = df_p.copy()
                    df_fc["heat_mmt"] = np.maximum(0.0, df_p["heat_mmt"] + dm)
                    df_fc["heat_mod"] = np.maximum(0.0, df_p["heat_mod"] + dx)
                    df_fc["heat_sev"] = np.maximum(0.0, df_p["heat_sev"] + 0.85 * dx)
                    df_fc["heat_spell"] = np.maximum(0.0, df_p["heat_spell"] + dx)
                    df_fc["night_heat"] = np.maximum(0.0, df_p["night_heat"] + dn)
                    df_fc["humid_stress"] = np.maximum(0.0, df_p["humid_stress"] + 0.65 * dx)
                    X_fc, _ = _build_design_matrix(df_fc, "weekly", "therma_heat")
                    eta_fc = np.nan_to_num(X_fc, nan=0.0) @ obj["fit"]["coef"]
                    draw_preds.append(np.maximum(0.5, bt * np.exp(np.clip(eta_fc, -0.30, 1.25)) + obj["fit"]["relief_harv"]))
                draw_mat = np.vstack(draw_preds)
                pt = np.mean(draw_mat, axis=0)
                var_epi = np.var(draw_mat, axis=0)
                var_ale = smt ** 2
                var_tot = var_ale + var_epi
                sig_tot = np.sqrt(var_tot)
                epi_share_list.append(float(100.0 * np.mean(var_epi[te_m] / np.maximum(var_tot[te_m], 1e-6))))

            yt, b_te, p_te = y[te_m], bt[te_m], pt[te_m]
            rb = float(np.sqrt(np.mean((yt - b_te) ** 2)))
            rm = float(np.sqrt(np.mean((yt - p_te) ** 2)))
            sk = float(100.0 * (1.0 - rm / max(rb, 1e-6)))
            cs = crpss_score(yt, p_te, sig_tot[te_m], b_te, sbt[te_m])
            sk_list.append(sk)
            crpss_list.append(cs)
            if lead == 7:
                by_continent_d7.setdefault(obj["meta"]["continent"], []).append(sk)

        lead_metrics[f"D+{lead}"] = {
            "lead_days": lead,
            "n_sentinels": len(sk_list),
            "tmax_ensemble_sd_c": round(float(np.mean(tmax_sds)), 2) if tmax_sds else None,
            "tmin_ensemble_sd_c": round(float(np.mean(tmin_sds)), 2) if tmin_sds else None,
            "mean_rmse_skill_pct": round(float(np.mean(sk_list)), 2) if sk_list else None,
            "mean_crpss_pct": round(float(np.mean(crpss_list)), 2) if crpss_list else None,
            "epistemic_nwp_var_share_pct": round(float(np.mean(epi_share_list)), 2) if epi_share_list else 0.0,
        }

    ens_summary = {
        "n_sentinels": len(ens_data),
        "n_members": int(next(iter(ens_data.values()))["n_members"]) if ens_data else 0,
        "mean_tmax_ensemble_sd_by_lead": {f"D+{d}": round(float(np.mean(vs)), 2) for d, vs in ens_tmax_sd_by_lead.items() if vs},
        "mean_tmin_ensemble_sd_by_lead": {f"D+{d}": round(float(np.mean(vs)), 2) for d, vs in ens_tmin_sd_by_lead.items() if vs},
    }

    return {
        "method": "51-member ECMWF IFS 0.25 deg Law-of-Total-Variance & Ensemble-Spread Perturbation across 6 Continents",
        "n_sentinel_metros": len(sentinel_fits),
        "by_lead": lead_metrics,
        "d7_by_continent": {c: round(float(np.mean(vs)), 2) for c, vs in sorted(by_continent_d7.items())},
        "ecmwf_51m_ensemble": ens_summary,
    }


def compute_empirical_rr_and_adaptation_law(
    weekly_units: Dict[str, Dict[str, Any]],
    us_units: Dict[str, Dict[str, Any]],
    nuts2_units: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute cross-climate Global Thermal Adaptation Law (MMT vs warm climate R^2) & baseline-adjusted
    MMT-centered Quasi-Poisson empirical Heat RR(T) curves across bioclimatic zones."""
    all_u = {**weekly_units, **us_units, **nuts2_units}
    pts = []
    zone_mmt_lists: Dict[str, List[float]] = {}
    for uid, u in all_u.items():
        c = u["clim"]
        pts.append({
            "id": uid,
            "zone": c["zone"],
            "mmt_c": c["mmt_c"],
            "warm_tmean_c": c["warm_tmean_c"],
            "elderly_pct": float(u.get("elderly_pct", 18.5)),
        })
        zone_mmt_lists.setdefault(c["zone"], []).append(float(c["mmt_c"]))
    zone_mmt_mean = {z: float(np.mean(vs)) for z, vs in zone_mmt_lists.items()}

    zone_bins: Dict[str, Dict[float, List[float]]] = {}
    zone_temps: Dict[str, List[float]] = {}
    for uid, u in all_u.items():
        df_p = u["df"]
        c = u["clim"]
        dt = pd.DatetimeIndex(df_p["date"])
        y = df_p["deaths"].to_numpy(dtype=float)
        not_cov = ~((dt >= COVID_START) & (dt <= COVID_END))
        wm = _warm_season_mask(dt, u["lat"], c["warm_months"])
        valid_all = (~np.isnan(y)) & not_cov
        valid = valid_all & wm
        if int(valid.sum()) < 25 or int(valid_all.sum()) < 60:
            continue
        # Fit clean seasonal Serfling baseline per unit so RR = y / B_t removes seasonal & city-size confounding
        H, _ = _harmonic_design_dates(dt, max_t_damp=2.5)
        P = np.diag([1e-6, 2.5, 0.05, 0.05, 0.05, 0.05])
        bh = np.linalg.lstsq(H[valid_all].T @ H[valid_all] + P, H[valid_all].T @ y[valid_all], rcond=None)[0]
        b0 = np.maximum(1.0, H @ bh)
        q80 = float(np.nanpercentile((y - b0)[valid_all], 80))
        cln = valid_all & (~(wm & ((y - b0) > q80)))
        if int(cln.sum()) >= 40:
            bh = np.linalg.lstsq(H[cln].T @ H[cln] + P, H[cln].T @ y[cln], rcond=None)[0]
            b0 = np.maximum(1.0, H @ bh)
        if float(np.nanmedian(b0[valid])) < 10.0:
            continue
        rr = y[valid] / b0[valid]
        z_grp = c["zone"]
        # Center temperature relative to local empirical MMT shifted to zone-mean MMT
        t_aligned = (df_p["tmax"].to_numpy(dtype=float)[valid] - float(c["mmt_c"])) + zone_mmt_mean[z_grp]
        zone_temps.setdefault(z_grp, []).extend(t_aligned.tolist())
        zb = zone_bins.setdefault(z_grp, {})
        for tv, rv in zip(t_aligned, rr):
            if np.isfinite(tv) and np.isfinite(rv) and 0.60 <= rv <= 2.20:
                b = round(float(tv) / 2.0) * 2.0
                zb.setdefault(b, []).append(float(rv))

    x_arr = np.array([p["warm_tmean_c"] for p in pts], dtype=float)
    y_arr = np.array([p["mmt_c"] for p in pts], dtype=float)
    slope, intercept = np.polyfit(x_arr, y_arr, 1)
    y_hat = slope * x_arr + intercept
    r2 = float(1.0 - np.sum((y_arr - y_hat) ** 2) / max(float(np.sum((y_arr - np.mean(y_arr)) ** 2)), 1e-6))

    curves: Dict[str, Any] = {}
    for z_grp, zb in zone_bins.items():
        xs, rr_m, rr_lo, rr_hi = [], [], [], []
        for b in sorted(zb.keys()):
            arr = np.array(zb[b], dtype=float)
            if len(arr) < 18:
                continue
            m = float(np.mean(arr))
            se = float(np.std(arr) / math.sqrt(len(arr)))
            xs.append(float(b))
            rr_m.append(m)
            rr_lo.append(max(0.80, m - 1.96 * se))
            rr_hi.append(min(1.85, m + 1.96 * se))
        # Anchor cleanly to RR = 1.00 at the zone's minimum-risk temperature bin near MMT
        if rr_m:
            ref_idx = int(np.argmin(rr_m[: max(1, len(rr_m) // 2 + 1)]))
            ref_v = max(rr_m[ref_idx], 0.85)
            rr_m = [round(v / ref_v, 4) for v in rr_m]
            rr_lo = [round(v / ref_v, 4) for v in rr_lo]
            rr_hi = [round(v / ref_v, 4) for v in rr_hi]
        curves[z_grp] = {
            "tmax_bins_c": xs,
            "rr_mean": rr_m,
            "rr_ci95_lo": rr_lo,
            "rr_ci95_hi": rr_hi,
            "zone_mean_mmt_c": round(zone_mmt_mean.get(z_grp, 18.0), 1),
            "temp_sample": [round(float(t), 1) for t in zone_temps.get(z_grp, [])[::max(1, len(zone_temps.get(z_grp, [])) // 400)]],
        }

    return {
        "n_regions_adaptation_law": len(pts),
        "r2_mmt_vs_warm_climate": round(r2, 3),
        "slope": round(float(slope), 3),
        "intercept": round(float(intercept), 2),
        "points": pts,
        "curves_by_zone": curves,
    }


def _iso_week_to_monday(time_str: str) -> Optional[pd.Timestamp]:
    try:
        y_s, w_s = time_str.split("-W")
        return pd.Timestamp(datetime.date.fromisocalendar(int(y_s), min(int(w_s), 52), 1))
    except Exception:
        return None


def run_global_multiscale_validation(save_json: bool = True) -> Dict[str, Any]:
    """Execute complete 4-tier global, continental sub-national, NWP, ensemble, LOCO, and ablation validation."""
    logger.info("Loading open global boundaries, GeoNames cities15000, WMO stations, and mortality registries...")
    gisco = fetch_gisco_boundaries()
    cities_df = fetch_geonames_cities15000()
    stations_df = fetch_meteostat_station_catalog()
    anchors = build_population_weighted_urban_anchors(gisco, cities_df, stations_df)
    demo = fetch_worldbank_demography()

    wm_df = fetch_world_mortality()
    us_df = fetch_us_cdc_state_weekly()
    n2_df = fetch_eurostat_nuts2()
    n3_df = fetch_eurostat_nuts3()
    age_df = fetch_eurostat_age_weekly()

    # Collect all required WMO station IDs and sync any missing files in parallel (zero rate limits)
    req_sids: List[str] = []
    for tier_meta in anchors.values():
        for u_meta in tier_meta.values():
            for a in u_meta.get("anchors", []):
                req_sids.append(a["station_id"])
    sync_meteostat_daily_batch(req_sids, max_workers=16)
    unique_sids = sorted(set(req_sids))
    sync_openmeteo_2026_station_stitch(stations_df, unique_sids)
    st_cache: Dict[str, Optional[pd.DataFrame]] = {sid: load_station_daily_weather(sid) for sid in unique_sids}
    n_cached = sum(1 for v in st_cache.values() if v is not None)
    logger.info("Loaded %d / %d unique WMO physical daily station archives (stitched through Dec 2026).", n_cached, len(unique_sids))

    # Build Tier 1A (Global Weekly Countries, extending European nations through 2026 via Eurostat TOTAL)
    eu_tot_map: Dict[str, pd.DataFrame] = {}
    for iso2, grp in age_df.groupby("geo"):
        iso3 = EUROSTAT_ISO2_TO_ISO3.get(str(iso2))
        if not iso3:
            continue
        sub = grp[["time_str", "deaths_total"]].dropna().rename(columns={"time_str": "time_key", "deaths_total": "deaths"})
        eu_tot_map[iso3] = sub

    weekly_units: Dict[str, Dict[str, Any]] = {}
    monthly_units: Dict[str, Dict[str, Any]] = {}
    for iso3, grp in wm_df.groupby("iso3c"):
        iso3 = str(iso3).strip().upper()
        if iso3 not in anchors["world"]:
            continue
        u_meta = anchors["world"][iso3]
        unit_types = set(grp["time_unit"].unique())
        cont = ISO3_TO_CONTINENT.get(iso3, "Other")
        eld = float((demo.get(iso3) or {}).get("elderly_pct", 15.0))
        if "weekly" in unit_types:
            sub = grp[grp["time_unit"] == "weekly"].copy()
            sub["time_key"] = [f"{int(y):04d}-W{int(w):02d}" for y, w in zip(sub["year"], sub["time"])]
            m_df = sub[["time_key", "deaths"]].copy()
            if iso3 in eu_tot_map:
                m_df = pd.concat([m_df, eu_tot_map[iso3]], ignore_index=True).drop_duplicates(subset=["time_key"], keep="last")
            res = aggregate_multi_metro_heat_exposure(u_meta["anchors"], st_cache, "weekly", u_meta["lat"], "2022-01-01")
            if res is not None:
                wx, clim = res
                mrg = wx.merge(m_df, on="time_key", how="left").sort_values("date").reset_index(drop=True)
                weekly_units[iso3] = {"id": iso3, "name": u_meta["name"], "continent": cont, "lat": u_meta["lat"], "lon": u_meta["lon"], "elderly_pct": eld, "is_island": iso3 in ISLAND_ISO3, "df": mrg, "clim": clim}
        elif "monthly" in unit_types:
            sub = grp[grp["time_unit"] == "monthly"].copy()
            sub["time_key"] = [f"{int(y):04d}-{int(m):02d}" for y, m in zip(sub["year"], sub["time"])]
            res = aggregate_multi_metro_heat_exposure(u_meta["anchors"], st_cache, "monthly", u_meta["lat"], "2022-01-01")
            if res is not None:
                wx, clim = res
                mrg = wx.merge(sub[["time_key", "deaths"]], on="time_key", how="left").sort_values("date").reset_index(drop=True)
                monthly_units[iso3] = {"id": iso3, "name": u_meta["name"], "continent": cont, "lat": u_meta["lat"], "lon": u_meta["lon"], "elderly_pct": eld, "is_island": iso3 in ISLAND_ISO3, "df": mrg, "clim": clim}

    # Build Tier 2A (North America 52 US States & Jurisdictions)
    us_units: Dict[str, Dict[str, Any]] = {}
    for uid, grp in us_df.groupby("unit_id"):
        uid = str(uid)
        if uid not in anchors["us_states"]:
            continue
        u_meta = anchors["us_states"][uid]
        res = aggregate_multi_metro_heat_exposure(u_meta["anchors"], st_cache, "weekly", u_meta["lat"], "2022-01-01")
        if res is not None:
            wx, clim = res
            mrg = wx.merge(grp[["time_key", "deaths"]], on="time_key", how="left").sort_values("date").reset_index(drop=True)
            us_units[uid] = {"id": uid, "name": u_meta["name"], "continent": "North America", "lat": u_meta["lat"], "lon": u_meta["lon"], "elderly_pct": 17.7, "is_island": uid in ("US-HI", "US-PR"), "df": mrg, "clim": clim}

    # Build Tier 2B (Pan-Europe NUTS-2) & Tier 2C (Pan-Europe NUTS-3)
    nuts2_units: Dict[str, Dict[str, Any]] = {}
    for nid, grp in n2_df.groupby("geo"):
        nid = str(nid)
        if nid not in anchors["nuts2"]:
            continue
        u_meta = anchors["nuts2"][nid]
        iso3 = EUROSTAT_ISO2_TO_ISO3.get(u_meta["country_iso2"], "")
        eld = float((demo.get(iso3) or {}).get("elderly_pct", 21.0))
        res = aggregate_multi_metro_heat_exposure(u_meta["anchors"], st_cache, "weekly", u_meta["lat"], "2022-01-01")
        if res is not None:
            wx, clim = res
            sub = grp.rename(columns={"time_str": "time_key"})[["time_key", "deaths"]]
            mrg = wx.merge(sub, on="time_key", how="left").sort_values("date").reset_index(drop=True)
            nuts2_units[nid] = {"id": nid, "name": u_meta["name"], "country_iso2": u_meta["country_iso2"], "continent": "Europe", "lat": u_meta["lat"], "lon": u_meta["lon"], "elderly_pct": eld, "is_island": nid in ("ES70", "ITG1", "ITG2", "EL43", "PT20", "PT30", "CY00", "MT00"), "df": mrg, "clim": clim}

    nuts3_units: Dict[str, Dict[str, Any]] = {}
    for nid, grp in n3_df.groupby("geo"):
        nid = str(nid)
        if nid not in anchors["nuts3"]:
            continue
        u_meta = anchors["nuts3"][nid]
        iso3 = EUROSTAT_ISO2_TO_ISO3.get(u_meta["country_iso2"], "")
        eld = float((demo.get(iso3) or {}).get("elderly_pct", 21.0))
        res = aggregate_multi_metro_heat_exposure(u_meta["anchors"], st_cache, "weekly", u_meta["lat"], "2022-01-01")
        if res is not None:
            wx, clim = res
            sub = grp.rename(columns={"time_str": "time_key"})[["time_key", "deaths"]]
            mrg = wx.merge(sub, on="time_key", how="left").sort_values("date").reset_index(drop=True)
            nuts3_units[nid] = {"id": nid, "name": u_meta["name"], "country_iso2": u_meta["country_iso2"], "continent": "Europe", "lat": u_meta["lat"], "lon": u_meta["lon"], "elderly_pct": eld, "is_island": False, "df": mrg, "clim": clim}

    # Build Tier 2D (Cross-National European Elderly >= 65y and >= 85y)
    eu_65p_units: Dict[str, Dict[str, Any]] = {}
    eu_85p_units: Dict[str, Dict[str, Any]] = {}
    for iso2, grp in age_df.groupby("geo"):
        iso3 = EUROSTAT_ISO2_TO_ISO3.get(str(iso2))
        if not iso3 or iso3 not in weekly_units:
            continue
        base_u = weekly_units[iso3]
        wx = base_u["df"].drop(columns=["deaths"])
        for col, target_d in [("deaths_65p", eu_65p_units), ("deaths_85p", eu_85p_units)]:
            sub = grp[["time_str", col]].dropna().rename(columns={"time_str": "time_key", col: "deaths"})
            if len(sub) < 120:
                continue
            mrg = wx.merge(sub, on="time_key", how="left").sort_values("date").reset_index(drop=True)
            target_d[iso3] = {**base_u, "df": mrg}

    # Build Tier 2E (North America US CDC/NCHS Elderly >= 65y, >= 75y, >= 85y across 53 US Jurisdictions)
    us_el_df = fetch_us_cdc_elderly_weekly()
    us_65p_units, us_75p_units, us_85p_units = {}, {}, {}
    if not us_el_df.empty:
        for uid, grp in us_el_df.groupby("unit_id"):
            uid = str(uid)
            if uid not in us_units:
                continue
            base_u = us_units[uid]
            wx = base_u["df"].drop(columns=["deaths"])
            for col, td in [("deaths_65p", us_65p_units), ("deaths_75p", us_75p_units), ("deaths_85p", us_85p_units)]:
                sub = grp[["time_key", col]].dropna().rename(columns={col: "deaths"})
                if len(sub) < 120:
                    continue
                mrg = wx.merge(sub, on="time_key", how="left").sort_values("date").reset_index(drop=True)
                td[uid] = {**base_u, "df": mrg}

    cfg_full = EngineConfig(mode="therma_full", use_walkforward_preseason_anchor=True, use_nb2_conformal_calibration=True, use_eb_pooling=True)

    from therma.learning.global_self_improver import (
        apply_cycle5_gated_hybrid_refinement,
        compute_empirical_multicountry_daily_lag_profile,
        compute_nasa_power_psychrometric_audit,
        evaluate_france_insee_daily,
        evaluate_germany_destatis_daily,
        evaluate_multicountry_archived_ecmwf_hindcasts,
        evaluate_spain_momo_daily,
        run_5cycle_global_self_improvement,
        run_rolling_live_ledger_verification,
    )

    logger.info("Evaluating Tier 1A Global Weekly (%d candidates)...", len(weekly_units))
    t1a_c4 = _evaluate_cohort(weekly_units, "weekly", "2022-01-01", "2019-01-01", "2022-01-01", 300.0, "Tier 1A: Global Weekly Countries", cfg_full, save_examples=["ITA", "ESP", "AUS", "CHL", "FRA"])
    t1a = apply_cycle5_gated_hybrid_refinement(weekly_units, t1a_c4, "weekly", "2022-01-01", "2019-01-01", "2022-01-01")

    logger.info("Evaluating Tier 1B Global Monthly (%d candidates)...", len(monthly_units))
    t1b = _evaluate_cohort(monthly_units, "monthly", "2022-01-01", "2019-01-01", "2022-01-01", 800.0, "Tier 1B: Global Monthly Countries", cfg_full)

    logger.info("Evaluating Tier 2A North America 53 US States (full 2014 - 2026 NCHS span, 5 blind summers 2022 - 2026)...")
    t2a_c4 = _evaluate_cohort(us_units, "weekly", "2022-01-01", "2019-01-01", "2022-01-01", 250.0, "Tier 2A: North America US States", cfg_full, save_examples=["US-TX", "US-CA", "US-AZ", "US-FL", "US-NY"])
    t2a = apply_cycle5_gated_hybrid_refinement(us_units, t2a_c4, "weekly", "2022-01-01", "2019-01-01", "2022-01-01")

    logger.info("Evaluating Tier 2B Pan-European NUTS-2 (%d candidates)...", len(nuts2_units))
    t2b_c4 = _evaluate_cohort(nuts2_units, "weekly", "2022-01-01", "2019-01-01", "2022-01-01", 150.0, "Tier 2B: Pan-European NUTS-2", cfg_full, save_examples=["ES30", "ITC4", "FR10", "ITG1"])
    t2b = apply_cycle5_gated_hybrid_refinement(nuts2_units, t2b_c4, "weekly", "2022-01-01", "2019-01-01", "2022-01-01")

    logger.info("Evaluating Tier 2C Pan-European NUTS-3 (%d candidates)...", len(nuts3_units))
    t2c = _evaluate_cohort(nuts3_units, "weekly", "2022-01-01", "2019-01-01", "2022-01-01", 60.0, "Tier 2C: Pan-European NUTS-3", cfg_full)

    logger.info("Evaluating Tier 2D Cross-National European Elderly 65+ & 85+...")
    t2d_65 = _evaluate_cohort(eu_65p_units, "weekly", "2022-01-01", "2019-01-01", "2022-01-01", 250.0, "Tier 2D: European Age >= 65y", cfg_full)
    t2d_85 = _evaluate_cohort(eu_85p_units, "weekly", "2022-01-01", "2019-01-01", "2022-01-01", 150.0, "Tier 2D: European Age >= 85y", cfg_full)

    logger.info("Evaluating Tier 2E North America US Elderly 65+, 75+ & 85+ (53 Jurisdictions)...")
    t2e_65 = _evaluate_cohort(us_65p_units, "weekly", "2022-01-01", "2019-01-01", "2022-01-01", 200.0, "Tier 2E: US Age >= 65y", cfg_full, lag_pub_periods=3)
    t2e_75 = _evaluate_cohort(us_75p_units, "weekly", "2022-01-01", "2019-01-01", "2022-01-01", 150.0, "Tier 2E: US Age >= 75y", cfg_full, lag_pub_periods=3)
    t2e_85 = _evaluate_cohort(us_85p_units, "weekly", "2022-01-01", "2019-01-01", "2022-01-01", 80.0, "Tier 2E: US Age >= 85y", cfg_full, lag_pub_periods=3)

    nasa_df = fetch_nasa_power_psychrometrics()
    nasa_psychro_audit = compute_nasa_power_psychrometric_audit(nasa_df)

    logger.info("Evaluating Tier 3B-ES Spain Official Daily-Updated ISCIII MoMo (19 CCAA + National Strata)...")
    t3b_spain_daily = evaluate_spain_momo_daily(cities_df, stations_df, st_cache, anchors["nuts2"], nasa_df=nasa_df)
    donor_beta_rel = t3b_spain_daily.pop("_donor_beta_rel", None)
    donor_bw_rel = t3b_spain_daily.pop("_donor_bw_rel", None)
    spain_led_2026 = t3b_spain_daily.pop("_ledger_2026", [])

    logger.info("Evaluating Tier 3B-DE Germany Official Daily Destatis (16 Bundeslaender + National)...")
    t3b_germany_daily = evaluate_germany_destatis_daily(stations_df, st_cache, nasa_df=nasa_df)
    germany_led_2026 = t3b_germany_daily.pop("_ledger_2026", [])

    logger.info("Evaluating Tier 3B-FR France Official INSEE Melodi Daily Archive (13 Metropolitan Regions + National Strata)...")
    t3b_france_daily = evaluate_france_insee_daily(stations_df, st_cache, anchors["nuts2"], n2_df, donor_beta_rel, donor_bw_rel, nasa_df=nasa_df)
    france_led_2026 = t3b_france_daily.pop("_ledger_2026", [])

    logger.info("Computing 100% Empirical Multi-Country Daily Lag-Harvesting Profile (0 - 21 Days: ES + DE + PT)...")
    empirical_lag_profile = compute_empirical_multicountry_daily_lag_profile(stations_df, st_cache, anchors["nuts2"], nasa_df=nasa_df)

    logger.info("Evaluating Real Multi-Country Archived ECMWF IFS 0.25 deg NWP Hindcasts (D+0..D+7)...")
    real_ecmwf_hindcast_audit = evaluate_multicountry_archived_ecmwf_hindcasts(stations_df, st_cache, anchors["nuts2"], nasa_df=nasa_df)

    logger.info("Running 5-Cycle Global Recurring Champion-Challenger Self-Improvement Progression...")
    self_improvement_5cycles = run_5cycle_global_self_improvement(weekly_units, us_units, nuts2_units, t1a_c4, t2a_c4, t2b_c4, t1a, t2a, t2b)

    logger.info("Running Closed-Loop Rolling Live Forecast Ledger & Consolidated Outcome Verification (Summer 2026)...")
    merged_tuned_cfgs = {**t1a["per_unit"], **t2a["per_unit"], **t2b["per_unit"]}
    live_ledger_verification = run_rolling_live_ledger_verification(
        weekly_units, us_units, nuts2_units, spain_led_2026, france_led_2026, germany_led_2026, tuned_cfgs=merged_tuned_cfgs
    )

    logger.info("Running Tier 4 Zero-Shot LOCO Global Transfer...")
    t4_loco = run_zero_shot_loco_transfer(weekly_units, t1a_c4["loco_donors"])
    sup_mean_sk = t1a["summary"].get("mean_rmse_skill_pct", 1.0)
    t4_loco["retention_vs_supervised_pct"] = round(float(100.0 * t4_loco["mean_loco_rmse_skill_pct"] / max(sup_mean_sk, 0.1)), 1) if t4_loco.get("n_countries") else 0.0

    logger.info("Running Tier 3A Global Multi-Continent ECMWF IFS NWP & 51-Member Ensemble Audit...")
    t3a_nwp = run_global_nwp_and_ensemble_audit(weekly_units, us_units)

    logger.info("Assembling Global Methodological Ablation from Controlled 5-Cycle Architecture Ladder...")
    c1, c2, c3, _, c5 = self_improvement_5cycles
    ablation: Dict[str, Dict[str, Any]] = {
        k_ab: {
            "global_weekly_crpss": cyc["global_weekly_crpss"],
            "global_weekly_rmse_skill": cyc["global_weekly_rmse_skill"],
            "us_states_crpss": cyc["us_53_states_crpss"],
            "us_states_rmse_skill": cyc["us_53_states_rmse_skill"],
            "eu_nuts2_crpss": cyc["eu_216_nuts2_crpss"],
            "eu_nuts2_rmse_skill": cyc["eu_216_nuts2_rmse_skill"],
        }
        for k_ab, cyc in [("legacy_threshold", c1), ("dry_dlnm", c2), ("therma_heat", c3), ("therma_full", c5)]
    }

    logger.info("Computing Global Thermal Adaptation Law & Empirical Bioclimatic RR(T) Curves...")
    adaptation = compute_empirical_rr_and_adaptation_law(weekly_units, us_units, nuts2_units)

    # Strip numpy-containing loco_donors before JSON serialization
    for d in (t1a, t1b, t2a, t2b, t2c, t2d_65, t2d_85, t2e_65, t2e_75, t2e_85):
        d.pop("loco_donors", None)

    result = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "n_unique_wmo_stations_cached": n_cached,
        "total_global_subnational_units": int(
            t1a["n_units"] + t1b["n_units"] + t2a["n_units"] + t2b["n_units"] + t2c["n_units"]
            + t3b_spain_daily.get("n_regions", 0) + t3b_germany_daily.get("n_regions", 0) + t3b_france_daily.get("n_regions", 0)
        ),
        "nasa_power_psychrometric_validation": nasa_psychro_audit,
        "tier1a_global_weekly": t1a,
        "tier1b_global_monthly": t1b,
        "tier2a_us_states_52": t2a,
        "tier2b_europe_nuts2": t2b,
        "tier2c_europe_nuts3": t2c,
        "tier2d_europe_elderly_65p": {"n_units": t2d_65["n_units"], "summary": t2d_65["summary"]},
        "tier2d_europe_elderly_85p": {"n_units": t2d_85["n_units"], "summary": t2d_85["summary"]},
        "tier2e_us_elderly_65p": {"n_units": t2e_65["n_units"], "summary": t2e_65["summary"]},
        "tier2e_us_elderly_75p": {"n_units": t2e_75["n_units"], "summary": t2e_75["summary"]},
        "tier2e_us_elderly_85p": {"n_units": t2e_85["n_units"], "summary": t2e_85["summary"]},
        "tier3a_global_nwp_and_ensemble": t3a_nwp,
        "tier3a_real_ecmwf_ifs_hindcasts": real_ecmwf_hindcast_audit,
        "tier3b_spain_momo_daily_19": t3b_spain_daily,
        "tier3b_germany_destatis_daily_16": t3b_germany_daily,
        "tier3b_france_insee_daily_13": t3b_france_daily,
        "empirical_daily_lag_profile_4nation": empirical_lag_profile,
        "tier4_global_zero_shot_loco": t4_loco,
        "self_improvement_5_cycles_global": self_improvement_5cycles,
        "live_forecast_ledger_verification": live_ledger_verification,
        "global_methodological_ablation": ablation,
        "empirical_rr_and_adaptation_law": adaptation,
    }
    if save_json:
        GLOBAL_VAL_PATH.parent.mkdir(parents=True, exist_ok=True)
        GLOBAL_VAL_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
        logger.info("Saved global multiscale validation to %s", GLOBAL_VAL_PATH)
    return result
