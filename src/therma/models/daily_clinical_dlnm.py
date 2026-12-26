"""National Serfling + Two-Stage Hierarchical Heat-Smoke-Acclimatization DLNM & Calibrated THERMA v1.0.0 (0 - 100) Engine.

Models all 41 Portuguese Health Regions (39 Mainland ULS + SRS Acores + SESARAM Madeira),
all 20 Districts/Autonomous Regions, and downscales risk onto all 308 CAOP 2025 Municipalities.
Architecture:
- Population-weighted municipal exposure integral (weighted by >= 75y and >= 65y vulnerability across 308 municipalities)
- Stage 1 Pure-Heat MMT Cross-Basis (THERMA-Heat): daytime Tmax exceedance (P68/P75/P90/P97, lags 0 - 5d),
  Tropical & Equatorial Nights (Tmin >= 20 C / >= 24 C), Humid Heat (Wet-Bulb / Heat Index / Apparent Temp) &
  multi-day solar load, and continuous causal 30-day physiological acclimatization (Tmean - Tmean_roll30)
- Stage 2 Compound Heat-Wildfire-Ozone & Harvesting DLNM: fast acute distributed lags (0 - 5d),
  CAMS wildfire smoke (PM2.5_max > P85) + photochemical ozone (O3_max > P85) + Heat x Smoke/O3 interaction,
  SNS 24/7 Hospital ED (CSH) volume/acuity surge with automatic Clinical-Feed Availability & Meteo-DLNM Failover Gate,
  orthogonal sign-constrained post-heatwave frailty harvesting depletion (lags 6 - 21d, <= 0), and
  James-Stein Empirical-Bayes spatial shrinkage toward a Mainland National Prior (39 Mainland ULS; 2 archipelagos isolated)
- De-censored C1-smooth affine off-peak + crisis-tail calibrated THERMA (0 - 100) across 4 operational strata
  (THERMA Global, THERMA 75+, THERMA 65+, THERMA-Heat), calibrated P(3-day Excess >= 15%), and heteroscedastic Quasi-Poisson 95% PIs.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls

from therma.config import (
    DATA_CACHE_DIR,
    DATA_GEO_DIR,
    HEAT_PHENOMENON_BONUS,
    HEAT_PHENOMENON_LABELS,
    MACRO_TO_SNS_REGION,
    THERMA_CRITICO,
    THERMA_ELEVADO,
    THERMA_MODERADO,
    SYNOPTIC_ANCHORS,
    pt_sort_key,
)
from therma.data.db import assign_summer_season, get_connection, utc_now_iso
from therma.data.weather_nwp import compute_noaa_heat_index_c, compute_stull_wet_bulb_c

MODEL_STATE_PATH = DATA_CACHE_DIR / "national_model_state.json"

# Strictly pre-holdout (< 2022-05-01) SARS-CoV-2 pandemic exclusion windows; ZERO holdout days (>= 2022-05-01) excluded
COVID_EXCLUDE_WINDOWS = [
    ("2020-03-15", "2020-05-15"),
    ("2020-10-15", "2021-03-15"),
    ("2021-12-15", "2022-04-20"),
]


def load_national_metadata() -> Dict[str, Any]:
    path = DATA_GEO_DIR / "national_metadata.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _haversine_km(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 6371.0
    p1 = math.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + math.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def detect_provisional_sico_mask(dates: List[str], uls_piv: pd.DataFrame) -> Tuple[np.ndarray, str]:
    """Identify right-censored provisional SICO registration days (D-1, D-0 or <78% recent median)."""
    n = len(dates)
    is_prov = np.zeros(n, dtype=bool)
    if uls_piv.empty:
        return is_prov, dates[-1] if dates else ""

    nat_sum = uls_piv.sum(axis=1, min_count=1).to_numpy(dtype=float)
    obs_idx = np.where(~np.isnan(nat_sum) & (nat_sum > 0))[0]
    if len(obs_idx) < 20:
        return is_prov, dates[int(obs_idx[-1])] if len(obs_idx) else ""

    for idx in obs_idx[-2:]:
        is_prov[int(idx)] = True

    ref_slice = obs_idx[-19:-5] if len(obs_idx) >= 19 else obs_idx[:-2]
    med14 = float(np.nanmedian(nat_sum[ref_slice])) if len(ref_slice) else 0.0
    if med14 > 0:
        for idx in obs_idx[-5:]:
            if nat_sum[int(idx)] < 0.78 * med14:
                is_prov[int(idx)] = True

    cons_idx = np.where((~np.isnan(nat_sum)) & (nat_sum > 0) & (~is_prov))[0]
    cutoff = dates[int(cons_idx[-1])] if len(cons_idx) else dates[int(obs_idx[-1])]
    return is_prov, cutoff


def compute_causal_acclimatization_delta(tmean_c: np.ndarray, window: int = 30) -> np.ndarray:
    """Strictly causal 30-day physiological acclimatization anomaly: Tmean(t) - mean(Tmean[t-30..t-1])."""
    s = pd.Series(np.asarray(tmean_c, dtype=float))
    roll30 = s.shift(1).rolling(window, min_periods=7).mean().bfill().to_numpy(dtype=float)
    return np.nan_to_num(np.asarray(tmean_c, dtype=float) - roll30, nan=0.0, posinf=0.0, neginf=0.0)


def classify_heat_phenomenon(
    tmax: np.ndarray,
    tmin: np.ndarray,
    tmean: np.ndarray,
    twb_max: np.ndarray,
    hi_max: np.ndarray,
    pm25_max: np.ndarray,
    o3_max: np.ndarray,
    p75_tmax: float = 27.0,
    p90_tmax: float = 32.0,
    p97_tmax: float = 36.0,
    p85_pm25: float = 22.0,
    p85_o3: float = 115.0,
) -> np.ndarray:
    """Classify dominant warm-season thermal/compound phenomenon code (0..5)."""
    n = len(tmax)
    codes = np.zeros(n, dtype=int)
    acclim = compute_causal_acclimatization_delta(tmean, window=30)

    humid = ((twb_max >= 21.5) | ((hi_max - tmax) >= 1.8)) & (tmax >= max(26.0, p75_tmax))
    codes[humid] = 1

    trop_night = tmin >= 20.0
    codes[trop_night] = 2

    pre_acclim = (acclim >= 4.5) & (tmax >= p75_tmax)
    codes[pre_acclim] = 3

    extreme_heat = (tmax >= p97_tmax) | (tmin >= 24.0)
    codes[extreme_heat] = 4

    compound_smoke = (tmax >= p90_tmax) & (
        (pm25_max >= max(28.0, p85_pm25 * 1.35)) | (o3_max >= max(125.0, p85_o3 * 1.15))
    )
    codes[compound_smoke] = 5
    return codes


def _build_lag_block(x: np.ndarray, lag_start: int, lag_end: int) -> np.ndarray:
    n = len(x)
    acc = np.zeros(n, dtype=float)
    cnt = lag_end - lag_start + 1
    for lag in range(lag_start, lag_end + 1):
        if lag == 0:
            acc += x
        else:
            acc[lag:] += x[:-lag]
            acc[:lag] += x[0]
    return acc / float(cnt)


def _build_tent_lag_basis(x: np.ndarray, knots: Tuple[int, ...] = (0, 1, 2, 3, 5)) -> List[np.ndarray]:
    """Smooth piecewise-linear (tent) distributed-lag basis functions over lags 0..max(knots)."""
    n = len(x)
    max_lag = int(knots[-1])
    m = len(knots)
    W = np.zeros((m, max_lag + 1), dtype=float)
    for lag in range(max_lag + 1):
        for j in range(m):
            if lag == knots[j]:
                W[j, lag] = 1.0
            elif j > 0 and knots[j - 1] < lag < knots[j]:
                W[j, lag] = (lag - knots[j - 1]) / float(knots[j] - knots[j - 1])
            elif j < m - 1 and knots[j] < lag < knots[j + 1]:
                W[j, lag] = (knots[j + 1] - lag) / float(knots[j + 1] - knots[j])
    row_sums = np.maximum(W.sum(axis=1, keepdims=True), 1.0)
    W = W / row_sums

    out: List[np.ndarray] = []
    for j in range(m):
        acc = np.zeros(n, dtype=float)
        for lag in range(max_lag + 1):
            w_jl = W[j, lag]
            if w_jl <= 0.0:
                continue
            if lag == 0:
                acc += w_jl * x
            else:
                acc[lag:] += w_jl * x[:-lag]
                acc[:lag] += w_jl * x[0]
        out.append(acc)
    return out


def _heat_spell_3d_signed(arr: np.ndarray, use_forward_window: bool = True) -> np.ndarray:
    """Acute 3-day heat-spell signed excess (matches lag 0 - 2 heat mortality peak)."""
    n = len(arr)
    e0 = np.asarray(arr, dtype=float)
    if n == 0:
        return e0.copy()
    if not use_forward_window:
        return pd.Series(e0).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
    e_prev = np.empty_like(e0)
    e_prev[1:] = e0[:-1]
    e_prev[0] = e0[0]
    e_next = np.empty_like(e0)
    e_next[:-1] = e0[1:]
    e_next[-1] = e0[-1]
    return 0.25 * e_prev + 0.50 * e0 + 0.25 * e_next


def compute_therma_score(
    pred_excess: np.ndarray,
    baseline: np.ndarray,
    sigma_r: float,
    tmax_c: np.ndarray,
    tmin_c: np.ndarray,
    p75_tmax: float,
    p90_tmax: float,
    p97_tmax: float,
    phenom_code: np.ndarray,
    elderly_75_pct: float = 11.8,
    cal_mask: Optional[np.ndarray] = None,
    knots: Optional[Tuple[float, float, float, float]] = None,
    use_forward_window: bool = True,
    meteo_weight: float = 0.08,
    p68_tmax: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float, float]]:
    """Compute de-censored C1-smooth affine off-peak + crisis-tail calibrated THERMA (0 - 100) risk index.

    Maps warm-season training quantiles P50 -> 24, P90 -> 60 (Level 2 Elevated), P97.5 -> 80 (Level 3 Critical),
    with smooth tanh cushions below 6 and above 88 to prevent off-peak floor censoring.
    """
    vuln_scale = float(np.clip(elderly_75_pct / 11.8, 0.90, 1.20))
    phen_raw = np.vectorize(lambda c: HEAT_PHENOMENON_BONUS.get(int(c), 0.0))(phenom_code)
    phen_lagged = 0.65 * phen_raw + 0.35 * _build_lag_block(phen_raw, 1, 3)

    exc_3d = _heat_spell_3d_signed(pred_excess, use_forward_window=use_forward_window)
    rel_exc = (100.0 * exc_3d / np.maximum(baseline, 0.8)) * vuln_scale
    z_spell = exc_3d / max(0.38 * float(sigma_r), 0.35)

    p68_eff = p68_tmax if p68_tmax is not None else (p75_tmax - 1.5)
    heat_anom = (
        0.08 * (tmax_c - p68_eff)
        + 0.35 * np.maximum(0.0, tmax_c - p75_tmax)
        + 0.55 * np.maximum(0.0, tmax_c - p90_tmax)
        + 0.70 * np.maximum(0.0, tmax_c - p97_tmax)
        + 0.45 * np.maximum(0.0, tmin_c - 20.0)
    )
    heat_lagged = 0.65 * _build_lag_block(heat_anom, 0, 2) + 0.35 * _build_lag_block(heat_anom, 1, 4)
    meteo_mem = heat_lagged + 0.35 * phen_lagged

    w_z = 0.76 - float(meteo_weight)
    raw_stress = np.nan_to_num(
        w_z * z_spell + 0.24 * (rel_exc / 10.0) + float(meteo_weight) * meteo_mem,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    if knots is None:
        ref = raw_stress[cal_mask] if (cal_mask is not None and int(cal_mask.sum()) >= 60) else raw_stress
        q50 = float(np.percentile(ref, 50))
        q90 = max(float(np.percentile(ref, 90)), q50 + 0.45)
        q975 = max(float(np.percentile(ref, 97.5)), q90 + 0.35)
        q78 = q50 + (11.0 / 36.0) * (q90 - q50)
        knots = (round(q50, 3), round(q78, 3), round(q90, 3), round(q975, 3))
    else:
        q50, q78, q90, q975 = knots
        q90 = max(q90, q50 + 0.45)
        q975 = max(q975, q90 + 0.35)

    lin_lo = 24.0 + 36.0 * (raw_stress - q50) / (q90 - q50)
    lo_val = np.where(lin_lo < 6.0, 6.0 - 5.0 * np.tanh((6.0 - lin_lo) / 5.0), lin_lo)
    hi_lin = 60.0 + 20.0 * (raw_stress - q90) / (q975 - q90)
    hi_val = np.where(hi_lin > 88.0, 88.0 + 11.0 * np.tanh((hi_lin - 88.0) / 11.0), hi_lin)
    out = np.where(raw_stress <= q90, lo_val, hi_val)
    therma = np.clip(np.round(out, 1), 0.0, 100.0)
    return therma, raw_stress, knots


def _calibrate_excess15_probability(
    therma: np.ndarray,
    deaths: np.ndarray,
    baseline: np.ndarray,
    cal_mask: np.ndarray,
) -> np.ndarray:
    """Calibrate P(3-day excess mortality >= 15% | THERMA) via 1D regularized logistic regression strictly on cal_mask."""
    default_prob = 100.0 / (1.0 + np.exp(-np.clip((therma - 60.0) / 11.0, -20.0, 20.0)))
    if int(cal_mask.sum()) < 80:
        return np.round(default_prob, 1)

    y_cal_only = np.where(cal_mask, deaths - baseline, np.nan)
    exc3 = pd.Series(y_cal_only).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
    rel3 = 100.0 * exc3 / np.maximum(baseline, 0.8)
    y_bin = (rel3[cal_mask] >= 15.0).astype(float)
    if float(y_bin.sum()) < 4 or float(y_bin.sum()) > len(y_bin) - 4:
        return np.round(default_prob, 1)

    x_tr = (therma[cal_mask] - 50.0) / 20.0

    def _loss(params):
        b0, b1 = params
        z = np.clip(b0 + b1 * x_tr, -18.0, 18.0)
        p = 1.0 / (1.0 + np.exp(-z))
        nll = -np.mean(y_bin * np.log(np.clip(p, 1e-7, 1.0)) + (1.0 - y_bin) * np.log(np.clip(1.0 - p, 1e-7, 1.0)))
        reg = 0.015 * ((b0 + 1.0) ** 2 + (b1 - 1.8) ** 2)
        return float(nll + reg)

    try:
        res = minimize(_loss, x0=np.array([-1.2, 1.8]), bounds=[(-6.0, 2.0), (0.6, 6.0)], method="L-BFGS-B")
        b0, b1 = float(res.x[0]), float(res.x[1])
        z_all = np.clip(b0 + b1 * ((therma - 50.0) / 20.0), -18.0, 18.0)
        prob_all = 100.0 / (1.0 + np.exp(-z_all))
        return np.round(np.clip(prob_all, 0.5, 99.5), 1)
    except Exception:
        return np.round(default_prob, 1)


def therma_to_level(val: float) -> int:
    if val >= THERMA_CRITICO:
        return 3
    if val >= THERMA_ELEVADO:
        return 2
    if val >= THERMA_MODERADO:
        return 1
    return 0


def level_to_label(lvl: int) -> str:
    if lvl >= 3:
        return "Nivel 3 - Critico (Contingencia Calor)"
    if lvl == 2:
        return "Nivel 2 - Elevado (Alerta Regional)"
    if lvl == 1:
        return "Nivel 1 - Moderado (Atencao 75+)"
    return "Nivel 0 - Baixo (Rotina)"


def load_synoptic_weather_pivots(conn) -> Dict[str, Any]:
    df = pd.read_sql_query(
        """
        SELECT anchor, date, grid_elev_m, tmin_c, tmax_c, tmean_c,
               tapp_min_c, tapp_mean_c, tapp_max_c, precip_mm, wind_max_kmh,
               rh_min_pct, rh_mean_pct, rh_max_pct, solar_mj, pressure_hpa,
               abs_humidity_gm3, twb_max_c, twb_mean_c, hi_max_c, is_forecast
        FROM synoptic_weather_daily
        ORDER BY date, anchor
        """,
        conn,
    )
    if df.empty:
        raise RuntimeError("synoptic_weather_daily is empty. Run weather sync first.")

    anchors = sorted(df["anchor"].unique().tolist())
    dates = sorted(df["date"].unique().tolist())
    anchor_coords = np.array([SYNOPTIC_ANCHORS[a] for a in anchors], dtype=float)
    anchor_elevs = (
        df.groupby("anchor")["grid_elev_m"].median().reindex(anchors).fillna(150.0).to_numpy(dtype=float)
    )
    is_fc = df.groupby("date")["is_forecast"].max().reindex(dates).fillna(0).to_numpy(dtype=int)

    if df["tmean_c"].isna().any():
        df["tmean_c"] = df["tmean_c"].fillna(0.5 * (df["tmin_c"] + df["tmax_c"]))
    if df["tapp_max_c"].isna().any():
        df["tapp_max_c"] = df["tapp_max_c"].fillna(df["tmax_c"])
    if df["tapp_mean_c"].isna().any():
        df["tapp_mean_c"] = df["tapp_mean_c"].fillna(df["tmean_c"])
    if df["rh_min_pct"].isna().any():
        df["rh_min_pct"] = df["rh_min_pct"].fillna(np.clip(df["rh_mean_pct"] * 0.72, 10.0, 95.0))
    if df["rh_mean_pct"].isna().any():
        df["rh_mean_pct"] = df["rh_mean_pct"].fillna(65.0)
    if df["twb_max_c"].isna().any():
        rh_pk = np.clip(0.75 * df["rh_min_pct"].to_numpy(dtype=float) + 0.25 * df["rh_mean_pct"].to_numpy(dtype=float), 5.0, 100.0)
        df["twb_max_c"] = df["twb_max_c"].fillna(pd.Series(compute_stull_wet_bulb_c(df["tmax_c"].to_numpy(dtype=float), rh_pk), index=df.index))
    if df["hi_max_c"].isna().any():
        rh_pk = np.clip(0.75 * df["rh_min_pct"].to_numpy(dtype=float) + 0.25 * df["rh_mean_pct"].to_numpy(dtype=float), 5.0, 100.0)
        df["hi_max_c"] = df["hi_max_c"].fillna(pd.Series(compute_noaa_heat_index_c(df["tmax_c"].to_numpy(dtype=float), rh_pk), index=df.index))

    all_cols = [
        "tmin_c",
        "tmax_c",
        "tmean_c",
        "tapp_min_c",
        "tapp_mean_c",
        "tapp_max_c",
        "precip_mm",
        "wind_max_kmh",
        "rh_min_pct",
        "rh_mean_pct",
        "rh_max_pct",
        "solar_mj",
        "pressure_hpa",
        "abs_humidity_gm3",
        "twb_max_c",
        "twb_mean_c",
        "hi_max_c",
    ]
    mats = {}
    for col in all_cols:
        piv = df.pivot(index="date", columns="anchor", values=col).reindex(index=dates, columns=anchors)
        piv = piv.interpolate(limit_direction="both").bfill().ffill().fillna(0.0)
        mats[col] = np.nan_to_num(piv.to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)

    return {
        "dates": dates,
        "anchors": anchors,
        "anchor_lats": anchor_coords[:, 0],
        "anchor_lons": anchor_coords[:, 1],
        "anchor_elevs": anchor_elevs,
        "is_forecast": is_fc,
        "mats": mats,
    }


def load_air_quality_pivots(conn, dates: List[str]) -> Optional[Dict[str, Any]]:
    """Load CAMS/Open-Meteo daily PM2.5_max (wildfire smoke), PM2.5_mean, and O3_max across 9 airshed anchors."""
    try:
        df = pd.read_sql_query(
            """
            SELECT anchor, date, pm25_mean, pm25_max, pm10_mean, no2_mean, o3_max
            FROM air_quality_daily
            ORDER BY date, anchor
            """,
            conn,
        )
    except Exception:
        return None
    if df.empty:
        return None

    anchors = sorted([a for a in df["anchor"].unique().tolist() if a in SYNOPTIC_ANCHORS])
    if not anchors:
        return None
    anchor_coords = np.array([SYNOPTIC_ANCHORS[a] for a in anchors], dtype=float)
    n = len(dates)
    idx = pd.Index(dates, name="date")

    mats = {}
    for col in ["pm25_max", "pm25_mean", "o3_max"]:
        piv = df.pivot(index="date", columns="anchor", values=col).reindex(index=idx, columns=anchors)
        arr = np.zeros((n, len(anchors)), dtype=float)
        for j, anc in enumerate(anchors):
            s = pd.to_numeric(piv[anc], errors="coerce").astype(float)
            med_val = float(s.median()) if s.notna().any() else 0.0
            s_interp = s.interpolate(limit=7)
            vals = s_interp.to_numpy(dtype=float)
            valid_idx = np.where(~np.isnan(vals))[0]
            if len(valid_idx):
                first_i = int(valid_idx[0])
                vals[:first_i] = med_val
                last_i = int(valid_idx[-1])
                last_v = float(vals[last_i])
                for t in range(last_i + 1, n):
                    lead = t - last_i
                    vals[t] = med_val + (last_v - med_val) * (0.78 ** lead)
            vals = np.nan_to_num(vals, nan=med_val, posinf=med_val, neginf=0.0)
            arr[:, j] = np.maximum(0.0, vals)
        mats[col] = arr

    return {
        "anchors": anchors,
        "anchor_lats": anchor_coords[:, 0],
        "anchor_lons": anchor_coords[:, 1],
        "mats": mats,
    }


def downscale_air_quality(
    lat: float,
    lon: float,
    aq_pivots: Optional[Dict[str, Any]],
    n_dates: int,
) -> Dict[str, np.ndarray]:
    if aq_pivots is None:
        return {
            "pm25_max": np.zeros(n_dates, dtype=float),
            "pm25_mean": np.zeros(n_dates, dtype=float),
            "o3_max": np.zeros(n_dates, dtype=float),
        }
    d_km = _haversine_km(lat, lon, aq_pivots["anchor_lats"], aq_pivots["anchor_lons"])
    w = np.exp(-0.5 * (d_km / 95.0) ** 2)
    if float(w.sum()) < 1e-9:
        w = np.zeros_like(d_km)
        w[int(np.argmin(d_km))] = 1.0
    else:
        w = w / w.sum()
    mats = aq_pivots["mats"]
    return {
        "pm25_max": np.maximum(0.0, mats["pm25_max"] @ w),
        "pm25_mean": np.maximum(0.0, mats["pm25_mean"] @ w),
        "o3_max": np.maximum(0.0, mats["o3_max"] @ w),
    }


def downscale_point_weather(
    lat: float,
    lon: float,
    elev_m: float,
    weather_pivots: Dict[str, Any],
    bias_c: float = 0.0,
    aq_pivots: Optional[Dict[str, Any]] = None,
) -> Dict[str, np.ndarray]:
    d_km = _haversine_km(lat, lon, weather_pivots["anchor_lats"], weather_pivots["anchor_lons"])
    w = np.exp(-0.5 * (d_km / 70.0) ** 2)
    if float(w.sum()) < 1e-9:
        w = np.zeros_like(d_km)
        w[int(np.argmin(d_km))] = 1.0
    else:
        w = w / w.sum()

    w_elev = float(np.dot(w, weather_pivots["anchor_elevs"]))
    lapse_delta = float(np.clip(-0.0062 * (elev_m - w_elev), -4.5, 2.5))

    mats = weather_pivots["mats"]
    is_fc = weather_pivots.get("is_forecast", np.zeros(len(mats["tmax_c"]), dtype=int))
    obs_idx = np.where(is_fc == 0)[0]
    live_start = max(0, int(obs_idx[-1]) - 6) if len(obs_idx) else len(is_fc)
    live_bias = np.zeros(len(is_fc), dtype=float)
    if bias_c != 0.0:
        live_bias[live_start:] = float(bias_c)

    tmax = mats["tmax_c"] @ w + lapse_delta + live_bias
    tmean = mats["tmean_c"] @ w + lapse_delta + 0.75 * live_bias
    tmin = mats["tmin_c"] @ w + lapse_delta + 0.50 * live_bias
    tapp_max = mats["tapp_max_c"] @ w + lapse_delta + live_bias
    tapp_mean = mats["tapp_mean_c"] @ w + lapse_delta + 0.75 * live_bias
    precip = np.maximum(0.0, mats["precip_mm"] @ w)
    wind = np.maximum(0.0, mats["wind_max_kmh"] @ w)
    rh_min = np.clip(mats["rh_min_pct"] @ w, 5.0, 100.0)
    rh_mean = np.clip(mats["rh_mean_pct"] @ w, 5.0, 100.0)
    es_mean = 6.112 * np.exp((17.67 * tmean) / (tmean + 243.5))
    es_max = 6.112 * np.exp((17.67 * tmax) / (tmax + 243.5))
    rh_peak = np.clip(100.0 * (rh_mean / 100.0) * (es_mean / np.maximum(es_max, 0.1)), 5.0, rh_mean)
    solar_mj = np.maximum(0.0, mats["solar_mj"] @ w)
    twb_max = compute_stull_wet_bulb_c(tmax, rh_peak)
    hi_max = compute_noaa_heat_index_c(tmax, rh_peak)

    aq = downscale_air_quality(lat, lon, aq_pivots, len(tmax))
    phenom = classify_heat_phenomenon(tmax, tmin, tmean, twb_max, hi_max, aq["pm25_max"], aq["o3_max"])

    return {
        "tmin_c": tmin,
        "tmax_c": tmax,
        "tmean_c": tmean,
        "tapp_max_c": tapp_max,
        "tapp_mean_c": tapp_mean,
        "twb_max_c": twb_max,
        "hi_max_c": hi_max,
        "precip_mm": precip,
        "wind_max_kmh": wind,
        "rh_min_pct": rh_min,
        "rh_mean_pct": rh_mean,
        "solar_mj": solar_mj,
        "phenom_code": phenom,
        "pm25_max": aq["pm25_max"],
        "pm25_mean": aq["pm25_mean"],
        "o3_max": aq["o3_max"],
    }


def downscale_region_vulnerable_exposure(
    muns_list: List[Dict[str, Any]],
    fallback_lat: float,
    fallback_lon: float,
    fallback_elev: float,
    weather_pivots: Dict[str, Any],
    bias_c: float = 0.0,
    aq_pivots: Optional[Dict[str, Any]] = None,
    use_vulnerable_weights: bool = True,
    mun_weather_cache: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
) -> Dict[str, np.ndarray]:
    """Population-weighted municipal exposure integral weighted by >= 75y (65%) and >= 65y (35%) vulnerability."""
    if (not use_vulnerable_weights) or (not muns_list):
        return downscale_point_weather(
            fallback_lat, fallback_lon, fallback_elev, weather_pivots, bias_c=bias_c, aq_pivots=aq_pivots
        )

    vw = np.array(
        [
            max(
                1.0,
                float(m.get("pop", 1000.0))
                * (
                    0.65 * (float(m.get("elderly_75_pct", float(m.get("elderly_pct", 22.0)) * 0.485)) / 100.0)
                    + 0.35 * (float(m.get("elderly_pct", 22.0)) / 100.0)
                ),
            )
            for m in muns_list
        ],
        dtype=float,
    )
    vw = vw / vw.sum()

    acc: Optional[Dict[str, np.ndarray]] = None
    for wt, m in zip(vw, muns_list):
        mkey = f"{m['name']}|{m['district']}"
        if mun_weather_cache is not None and mkey in mun_weather_cache:
            wm = mun_weather_cache[mkey]
        else:
            wm = downscale_point_weather(
                m["lat"], m["lon"], m["elev_m"], weather_pivots, bias_c=0.0, aq_pivots=aq_pivots
            )
            if mun_weather_cache is not None:
                mun_weather_cache[mkey] = wm

        if acc is None:
            acc = {k: wt * wm[k].astype(float) for k in wm if k != "phenom_code"}
        else:
            for k in acc:
                acc[k] += wt * wm[k].astype(float)

    assert acc is not None
    if bias_c != 0.0:
        is_fc = weather_pivots.get("is_forecast", np.zeros(len(acc["tmax_c"]), dtype=int))
        obs_idx = np.where(is_fc == 0)[0]
        live_start = max(0, int(obs_idx[-1]) - 6) if len(obs_idx) else len(is_fc)
        live_bias = np.zeros(len(acc["tmax_c"]), dtype=float)
        live_bias[live_start:] = float(bias_c)
        acc["tmax_c"] = acc["tmax_c"] + live_bias
        acc["tapp_max_c"] = acc["tapp_max_c"] + live_bias
        acc["tmean_c"] = acc["tmean_c"] + 0.75 * live_bias
        acc["tmin_c"] = acc["tmin_c"] + 0.50 * live_bias
        es_mean = 6.112 * np.exp((17.67 * acc["tmean_c"]) / (acc["tmean_c"] + 243.5))
        es_max = 6.112 * np.exp((17.67 * acc["tmax_c"]) / (acc["tmax_c"] + 243.5))
        rh_peak = np.clip(100.0 * (acc["rh_mean_pct"] / 100.0) * (es_mean / np.maximum(es_max, 0.1)), 5.0, acc["rh_mean_pct"])
        acc["twb_max_c"] = compute_stull_wet_bulb_c(acc["tmax_c"], rh_peak)
        acc["hi_max_c"] = compute_noaa_heat_index_c(acc["tmax_c"], rh_peak)

    acc["phenom_code"] = classify_heat_phenomenon(
        acc["tmax_c"],
        acc["tmin_c"],
        acc["tmean_c"],
        acc["twb_max_c"],
        acc["hi_max_c"],
        acc["pm25_max"],
        acc["o3_max"],
    )
    return acc


def compute_ipma_station_bias(conn, weather_pivots: Dict[str, Any], uls_meta: List[Dict[str, Any]]) -> Dict[str, float]:
    """Compute damped IPMA physical station warm bias (0.35x clipped to [-2.2, +2.2] C on Tmax)."""
    st_df = pd.read_sql_query(
        """
        SELECT station_id, uls, lat, lon, max_temp_24h_c, latest_temp_c
        FROM ipma_stations_live
        WHERE max_temp_24h_c IS NOT NULL AND max_temp_24h_c > -10 AND max_temp_24h_c < 52
        """,
        conn,
    )
    if st_df.empty:
        return {}

    is_fc = weather_pivots["is_forecast"]
    obs_idx = np.where(is_fc == 0)[0]
    ref_idx = int(obs_idx[-1]) if len(obs_idx) else len(weather_pivots["dates"]) - 1

    bias_map: Dict[str, float] = {}
    for u in uls_meta:
        uid = u["id"]
        sub = st_df[st_df["uls"] == uid]
        if sub.empty:
            dists = _haversine_km(u["lat"], u["lon"], st_df["lat"].to_numpy(), st_df["lon"].to_numpy())
            near = st_df[dists <= 60.0]
            if near.empty:
                continue
            obs_tmax = float(near["max_temp_24h_c"].median())
        else:
            obs_tmax = float(sub["max_temp_24h_c"].median())

        nwp_w = downscale_point_weather(u["lat"], u["lon"], u["elev_m"], weather_pivots, bias_c=0.0)
        nwp_tmax = float(nwp_w["tmax_c"][ref_idx])
        raw_bias = obs_tmax - nwp_tmax
        bias_map[uid] = round(float(np.clip(0.35 * raw_bias, -2.2, 2.2)), 2)
    return bias_map


def _ar1_damp_tail(series: pd.Series, phi: float = 0.90, clip_max: float = 50000.0) -> np.ndarray:
    """Interpolate interior gaps (<=14d) and smoothly AR(1)-damp forecast tail toward trailing median."""
    s = pd.to_numeric(series, errors="coerce").astype(float)
    med = float(s.median()) if s.notna().any() else 0.0
    s_interp = s.interpolate(limit=14)
    vals = s_interp.to_numpy(dtype=float)
    valid_idx = np.where(~np.isnan(vals))[0]
    if len(valid_idx):
        first_i = int(valid_idx[0])
        vals[:first_i] = 0.0
        last_i = int(valid_idx[-1])
        last_v = float(vals[last_i])
        for t in range(last_i + 1, len(vals)):
            vals[t] = med + (last_v - med) * (phi ** (t - last_i))
    vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
    vals = pd.Series(vals).rolling(5, min_periods=1).mean().to_numpy(dtype=float)
    return np.clip(vals, 0.0, clip_max)


def load_regional_ed_series(conn, dates: List[str]) -> Dict[str, Dict[str, np.ndarray]]:
    """Load SNS 24/7 Hospital ED (CSH) daily episode volume, high/urgent triage acuity %, wait time & causal clinical_avail."""
    n = len(dates)
    idx = pd.Index(dates, name="date")
    regions = ["Norte", "Centro", "LVT", "Alentejo", "Algarve", "Nacional"]

    df = pd.read_sql_query(
        """
        SELECT region, date, ed_episodes, ed_urgent_pct, ed_wait_min, ed_resp_pct
        FROM sns_ed_regional_daily
        ORDER BY date
        """,
        conn,
    )
    out: Dict[str, Dict[str, np.ndarray]] = {}
    if df.empty:
        for reg in regions:
            out[reg] = {
                "ed_episodes": np.zeros(n, dtype=float),
                "ed_urgent_pct": np.zeros(n, dtype=float),
                "ed_wait_min": np.zeros(n, dtype=float),
                "ed_vol_z": np.zeros(n, dtype=float),
                "ed_acuity_z": np.zeros(n, dtype=float),
                "clinical_avail": np.zeros(n, dtype=bool),
            }
        return out

    for reg in regions:
        sub = df[df["region"] == reg].set_index("date")
        raw_ep = pd.to_numeric(sub["ed_episodes"].reindex(idx), errors="coerce") if "ed_episodes" in sub else pd.Series(np.nan, index=idx)
        raw_urg = pd.to_numeric(sub["ed_urgent_pct"].reindex(idx), errors="coerce") if "ed_urgent_pct" in sub else pd.Series(np.nan, index=idx)
        raw_wait = pd.to_numeric(sub["ed_wait_min"].reindex(idx), errors="coerce") if "ed_wait_min" in sub else pd.Series(np.nan, index=idx)

        has_raw = (raw_ep.notna() | raw_urg.notna() | raw_wait.notna()).astype(float)
        clinical_avail = has_raw.rolling(22, min_periods=1).max().to_numpy(dtype=float) > 0.0

        ep = _ar1_damp_tail(raw_ep, phi=0.88, clip_max=100000.0)
        urg = _ar1_damp_tail(raw_urg, phi=0.90, clip_max=100.0)
        wait = _ar1_damp_tail(raw_wait, phi=0.88, clip_max=600.0)

        # Strictly causal trailing 90-day rolling median/IQR centered acute ED volume & high-acuity surge
        ep_s = pd.Series(np.where(clinical_avail, ep, np.nan))
        ep_med90 = ep_s.rolling(90, min_periods=21).median().ffill().bfill().to_numpy(dtype=float)
        ep_iqr90 = (
            (ep_s.rolling(90, min_periods=21).quantile(0.75) - ep_s.rolling(90, min_periods=21).quantile(0.25))
            .ffill()
            .bfill()
            .to_numpy(dtype=float)
        )
        raw_vol_z = (ep - ep_med90) / np.maximum(ep_iqr90, np.maximum(0.08 * ep_med90, 25.0))
        ed_vol_z = np.where(clinical_avail, np.clip(raw_vol_z - 0.5, 0.0, 4.5), 0.0)

        urg_s = pd.Series(np.where(clinical_avail & (urg > 0), urg, np.nan))
        urg_med90 = urg_s.rolling(90, min_periods=21).median().ffill().bfill().to_numpy(dtype=float)
        wait_s = pd.Series(np.where(clinical_avail & (wait > 0), wait, np.nan))
        wait_med90 = wait_s.rolling(90, min_periods=21).median().ffill().bfill().to_numpy(dtype=float)

        raw_acq_z = np.clip((urg - urg_med90) / 3.5, 0.0, 5.0) + 0.45 * np.clip((wait - wait_med90) / 20.0, 0.0, 4.0)
        ed_acuity_z = np.where(clinical_avail, np.clip(raw_acq_z - 0.5, 0.0, 4.5), 0.0)
        out[reg] = {
            "ed_episodes": np.nan_to_num(ep, nan=0.0),
            "ed_urgent_pct": np.nan_to_num(urg, nan=0.0),
            "ed_wait_min": np.nan_to_num(wait, nan=0.0),
            "ed_vol_z": np.nan_to_num(ed_vol_z, nan=0.0),
            "ed_acuity_z": np.nan_to_num(ed_acuity_z, nan=0.0),
            "clinical_avail": clinical_avail,
        }
    return out


def _harmonic_design(date_dt: pd.DatetimeIndex) -> Tuple[np.ndarray, np.ndarray]:
    doy = date_dt.dayofyear.to_numpy(dtype=float)
    t_yr = (date_dt.year.to_numpy(dtype=float) - 2020.0) + (doy / 365.25)
    w1 = 2.0 * np.pi * doy / 365.25
    w2 = 4.0 * np.pi * doy / 365.25
    H = np.column_stack([np.ones(len(doy)), t_yr, np.sin(w1), np.cos(w1), np.sin(w2), np.cos(w2)])
    return H, t_yr


def compute_stage1_pure_heat(
    dates: List[str],
    deaths: np.ndarray,
    w: Dict[str, np.ndarray],
    baseline: np.ndarray,
    sigma_r: float,
    base_mask: np.ndarray,
    is_summer_m: np.ndarray,
    elderly_75_pct: float = 11.8,
    nat_stage1_rel: Optional[np.ndarray] = None,
    stage1_prior_weight: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Stage 1 Pure-Heat MMT Cross-Basis (THERMA-Heat): daytime Tmax (P68/P75/P90/P97), Tropical/Equatorial Nights,
    Humid Heat (Wet-Bulb/HI/Apparent Temp) + solar load, and 30-day causal physiological acclimatization.
    """
    dt = pd.to_datetime(dates)
    months = dt.month.to_numpy()
    n = len(dates)

    tmax = w["tmax_c"]
    tmin = w["tmin_c"]
    tmean = w["tmean_c"]
    twb = w["twb_max_c"]
    hi = 0.5 * (w["hi_max_c"] + w["tapp_max_c"])
    solar = w["solar_mj"]
    pm25_max = w.get("pm25_max", np.zeros(n, dtype=float))

    hm = base_mask if int(base_mask.sum()) >= 120 else np.ones(n, dtype=bool)
    p68_tx = float(np.percentile(tmax[hm], 68))
    p75_tx = max(float(np.percentile(tmax[hm], 75)), p68_tx + 0.8)
    p90_tx = max(float(np.percentile(tmax[hm], 90)), p75_tx + 1.5)
    p97_tx = max(float(np.percentile(tmax[hm], 97)), p90_tx + 1.5)
    p85_tn = float(np.percentile(tmin[hm], 85))
    p75_twb = float(np.percentile(twb[hm], 75))
    p75_hi = float(np.percentile(hi[hm], 75))
    p70_sol = float(np.percentile(solar[hm], 70))

    h_mmt = np.maximum(0.0, tmax - p68_tx)
    h_p75 = np.maximum(0.0, tmax - p75_tx)
    h_p90 = np.maximum(0.0, tmax - p90_tx)
    h_p97 = np.maximum(0.0, tmax - p97_tx) ** 1.15
    spell3 = (pd.Series(h_p75).rolling(3, min_periods=1).mean().to_numpy(dtype=float) ** 1.20) / 2.5

    trop20 = np.maximum(0.0, tmin - 20.0)
    eq24 = np.maximum(0.0, tmin - 24.0) ** 1.20
    local_night = np.maximum(0.0, tmin - min(20.0, p85_tn))

    twb_exc = np.maximum(0.0, twb - p75_twb)
    hi_exc = np.maximum(0.0, hi - p75_hi)
    sol3 = pd.Series(solar).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
    rad_load = np.maximum(0.0, sol3 - p70_sol) * (tmax > p75_tx).astype(float) / 4.0

    acclim_delta = np.maximum(0.0, compute_causal_acclimatization_delta(tmean, window=30))
    acclim_shock = np.maximum(0.0, acclim_delta - 2.0) * (tmax > p68_tx).astype(float)
    early_w = np.where((months == 4) | (months == 5) | (months == 6), 1.35, 1.0)
    acclim_syn = early_w * (acclim_delta * h_p75) / 6.0

    X_heat1 = np.column_stack(
        [
            *_build_tent_lag_basis(h_mmt, (0, 1, 2, 3, 5)),
            *_build_tent_lag_basis(h_p75, (0, 1, 2, 3, 5)),
            *_build_tent_lag_basis(h_p90, (0, 1, 2, 3, 5)),
            *_build_tent_lag_basis(h_p97, (0, 1, 2, 3, 5)),
            _build_lag_block(spell3, 0, 2),
            _build_lag_block(trop20, 0, 2),
            _build_lag_block(trop20, 1, 4),
            _build_lag_block(eq24, 0, 2),
            _build_lag_block(local_night, 0, 2),
            _build_lag_block(twb_exc, 0, 3),
            _build_lag_block(hi_exc, 0, 3),
            _build_lag_block(rad_load, 0, 3),
            _build_lag_block(acclim_shock, 0, 3),
            _build_lag_block(acclim_syn, 0, 2),
        ]
    )

    # Fit on warm-season training days expurgated of extreme wildfire smoke (> P92) so Stage 1 isolates pure heat
    warm_m = is_summer_m | (((months == 4) | (months == 10)) & (tmax >= p68_tx))
    pm_pos = pm25_max[base_mask & warm_m & (pm25_max > 0)]
    pm_cut = float(np.percentile(pm_pos, 92)) if len(pm_pos) >= 20 else 999.0
    fit_m = base_mask & warm_m & (pm25_max <= pm_cut)
    if int(fit_m.sum()) < 60:
        fit_m = base_mask & warm_m
    if int(fit_m.sum()) < 40:
        fit_m = base_mask

    Xh_tr = np.nan_to_num(X_heat1[fit_m], nan=0.0, posinf=0.0, neginf=0.0)
    yh_tr = np.nan_to_num(deaths[fit_m] - baseline[fit_m], nan=0.0, posinf=0.0, neginf=0.0)
    sc = np.maximum(np.std(Xh_tr, axis=0), 0.40)
    p = X_heat1.shape[1]
    c_std, _ = nnls(np.vstack([Xh_tr / sc, math.sqrt(55.0) * np.eye(p)]), np.concatenate([yh_tr, np.zeros(p)]))
    pure_heat_exc = np.nan_to_num(X_heat1, nan=0.0, posinf=0.0, neginf=0.0) @ (c_std / sc)

    if nat_stage1_rel is not None and stage1_prior_weight > 0.0:
        w1 = float(np.clip(stage1_prior_weight, 0.0, 0.70))
        pure_heat_exc = (1.0 - w1) * pure_heat_exc + w1 * (nat_stage1_rel * baseline)

    cal_m = base_mask & is_summer_m
    therma_heat, _, _ = compute_therma_score(
        pure_heat_exc,
        baseline,
        sigma_r,
        tmax,
        tmin,
        p75_tx,
        p90_tx,
        p97_tx,
        w["phenom_code"],
        elderly_75_pct=elderly_75_pct,
        cal_mask=cal_m,
        use_forward_window=True,
        meteo_weight=0.14,
        p68_tmax=p68_tx,
    )
    return {"pure_heat_excess": pure_heat_exc, "therma_heat": therma_heat}


def _build_dlnm_matrix_with_penalties(
    w: Dict[str, np.ndarray],
    months: np.ndarray,
    p68_tmax: float,
    p75_tmax: float,
    p90_tmax: float,
    p97_tmax: float,
    p85_tmin: float,
    p75_twb: float,
    p75_hi: float,
    p70_solar: float,
    p85_pm25: float,
    p85_o3: float,
    ed_extra: Optional[Dict[str, np.ndarray]] = None,
    use_smooth_splines: bool = True,
    use_night_humid_acclim: bool = True,
    use_wildfire_ozone: bool = True,
    use_clinical_ed: bool = True,
    is_island: bool = False,
) -> Tuple[np.ndarray, Dict[str, List[int]], np.ndarray]:
    """Build Stage-2 THERMA multi-hazard design matrix with differential ridge penalties."""
    tmax = w["tmax_c"]
    tmin = w["tmin_c"]
    tmean = w["tmean_c"]
    twb = w["twb_max_c"]
    hi = 0.5 * (w["hi_max_c"] + w["tapp_max_c"])
    solar = w["solar_mj"]

    h_mmt = np.maximum(0.0, tmax - p68_tmax)
    h_p75 = np.maximum(0.0, tmax - p75_tmax)
    h_p90 = np.maximum(0.0, tmax - p90_tmax)
    h_p97 = np.maximum(0.0, tmax - p97_tmax) ** 1.15
    spell3 = (pd.Series(h_p75).rolling(3, min_periods=1).mean().to_numpy(dtype=float) ** 1.20) / 2.5

    cols: List[np.ndarray] = []
    pen_mult: List[float] = []
    groups: Dict[str, List[int]] = {
        "heat_day": [],
        "heat_night_acclim": [],
        "wildfire_ozone": [],
        "clinical_ed": [],
    }

    # 1. Daytime heat distributed lags (fast acute lags 0 - 5d)
    if use_smooth_splines:
        for arr, pm in [(h_mmt, 2.2), (h_p75, 1.0), (h_p90, 1.0), (h_p97, 1.2)]:
            for b in _build_tent_lag_basis(arr, (0, 1, 2, 3, 5)):
                groups["heat_day"].append(len(cols))
                cols.append(b)
                pen_mult.append(pm)
    else:
        for arr, pm in [(h_p75, 1.0), (h_p90, 1.0), (h_p97, 1.2)]:
            for ls, le in [(0, 1), (2, 3), (4, 5)]:
                groups["heat_day"].append(len(cols))
                cols.append(_build_lag_block(arr, ls, le))
                pen_mult.append(pm)

    groups["heat_day"].append(len(cols))
    cols.append(_build_lag_block(spell3, 0, 2))
    pen_mult.append(1.4)

    # 2. Tropical & Equatorial Nights, Humid Heat (Twb/HI/Apparent), Solar Load & 30d Acclimatization
    if use_night_humid_acclim:
        trop20 = np.maximum(0.0, tmin - 20.0)
        eq24 = np.maximum(0.0, tmin - 24.0) ** 1.20
        local_night = np.maximum(0.0, tmin - min(20.0, p85_tmin))
        for arr, ls, le, pm in [
            (trop20, 0, 2, 2.0),
            (trop20, 1, 4, 2.0),
            (eq24, 0, 2, 2.0),
            (local_night, 0, 2, 2.0),
        ]:
            groups["heat_night_acclim"].append(len(cols))
            cols.append(_build_lag_block(arr, ls, le))
            pen_mult.append(pm)

        twb_exc = np.maximum(0.0, twb - p75_twb)
        hi_exc = np.maximum(0.0, hi - p75_hi)
        sol3 = pd.Series(solar).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
        rad_load = np.maximum(0.0, sol3 - p70_solar) * (tmax > p75_tmax).astype(float) / 4.0
        for arr, ls, le, pm in [
            (twb_exc, 0, 2, 2.5),
            (hi_exc, 0, 2, 2.5),
            (rad_load, 0, 3, 2.5),
        ]:
            groups["heat_night_acclim"].append(len(cols))
            cols.append(_build_lag_block(arr, ls, le))
            pen_mult.append(pm)

        acclim_delta = np.maximum(0.0, compute_causal_acclimatization_delta(tmean, window=30))
        acclim_shock = np.maximum(0.0, acclim_delta - 2.0) * (tmax > p68_tmax).astype(float)
        early_w = np.where((months == 4) | (months == 5) | (months == 6), 1.35, 1.0)
        acclim_syn = early_w * (acclim_delta * h_p75) / 6.0
        for arr, ls, le, pm in [
            (acclim_shock, 0, 2, 2.0),
            (acclim_syn, 0, 2, 2.0),
        ]:
            groups["heat_night_acclim"].append(len(cols))
            cols.append(_build_lag_block(arr, ls, le))
            pen_mult.append(pm)

    # 3. Compound Wildfire Smoke (PM2.5_max > P85) + Photochemical Ozone (O3_max > P85) + Heat x Smoke/O3 interaction
    if use_wildfire_ozone:
        pm25_max = w.get("pm25_max", np.zeros_like(tmax))
        o3_max = w.get("o3_max", np.zeros_like(tmax))
        pm25_exc = np.clip(pm25_max - p85_pm25, 0.0, 140.0) / 12.0
        o3_exc = np.clip(o3_max - p85_o3, 0.0, 80.0) / 15.0
        heat_smoke_syn = (_build_lag_block(h_p75, 0, 2) / 3.0) * _build_lag_block(pm25_exc + 0.70 * o3_exc, 0, 2)

        for arr, ls, le, pm in [
            (pm25_exc, 0, 2, 4.0),
            (pm25_exc, 2, 5, 4.0),
            (o3_exc, 0, 3, 4.0),
        ]:
            groups["wildfire_ozone"].append(len(cols))
            cols.append(_build_lag_block(arr, ls, le))
            pen_mult.append(pm)
        groups["wildfire_ozone"].append(len(cols))
        cols.append(heat_smoke_syn)
        pen_mult.append(3.2)

    # 4. SNS 24/7 Hospital ED (CSH) acute volume & urgent acuity surge (Mainland 39 ULS; archipelagos isolated)
    if use_clinical_ed and (not is_island) and ed_extra is not None:
        ed_vol = np.maximum(0.0, ed_extra.get("ed_vol_z", np.zeros_like(tmax)))
        ed_acq = np.maximum(0.0, ed_extra.get("ed_acuity_z", np.zeros_like(tmax)))
        heat_ed_syn = (_build_lag_block(h_p75, 0, 2) / 3.5) * _build_lag_block(ed_vol + ed_acq, 0, 2)
        for arr, ls, le, pm in [
            (ed_vol, 0, 2, 4.0),
            (ed_acq, 0, 2, 4.0),
            (ed_acq, 2, 4, 4.0),
        ]:
            groups["clinical_ed"].append(len(cols))
            cols.append(_build_lag_block(arr, ls, le))
            pen_mult.append(pm)
        groups["clinical_ed"].append(len(cols))
        cols.append(heat_ed_syn)
        pen_mult.append(3.5)

    return np.column_stack(cols), groups, np.array(pen_mult, dtype=float)


def _compute_causal_ar_offset(
    deaths: np.ndarray,
    pred_base_dlnm: np.ndarray,
    cons_obs_mask: np.ndarray,
    ar_alpha: float,
    ar_decay: float = 0.80,
    lead_shift: int = 0,
) -> np.ndarray:
    """Strictly causal consolidated-SICO residual state calibration (uses [t-9-lead..t-2-lead] only)."""
    n = len(deaths)
    if ar_alpha <= 0.0:
        return np.zeros(n, dtype=float)

    raw_res = np.where(cons_obs_mask, deaths - pred_base_dlnm, np.nan)
    offsets = np.zeros(n, dtype=float)
    last_cons_idx = int(np.where(cons_obs_mask)[0][-1]) if np.any(cons_obs_mask) else -1
    last_state = 0.0

    for t in range(n):
        if t <= last_cons_idx + 2 + lead_shift:
            hi = max(0, t - 2 - lead_shift)
            lo = max(0, hi - 7)
            win = raw_res[lo : hi + 1]
            valid = win[~np.isnan(win)]
            if len(valid) >= 3:
                w = np.power(0.85, np.arange(len(valid) - 1, -1, -1))
                state = float(np.dot(valid, w) / w.sum())
                offsets[t] = ar_alpha * state * (ar_decay ** lead_shift)
                if t == last_cons_idx + 2 + lead_shift:
                    last_state = state
            else:
                offsets[t] = 0.0
        else:
            lead = t - (last_cons_idx + 2)
            offsets[t] = ar_alpha * last_state * (ar_decay ** lead)
    return offsets


def precompute_dlnm_fold(
    dates: List[str],
    deaths: np.ndarray,
    w: Dict[str, np.ndarray],
    train_mask: Optional[np.ndarray] = None,
    provisional_mask: Optional[np.ndarray] = None,
    recency_half_life_yr: Optional[float] = 4.5,
    include_dow: bool = True,
    ed_extra: Optional[Dict[str, np.ndarray]] = None,
    use_smooth_splines: bool = True,
    use_night_humid_acclim: bool = True,
    use_wildfire_ozone: bool = True,
    use_clinical_ed: bool = True,
    use_harvesting: bool = True,
    is_island: bool = False,
) -> Dict[str, Any]:
    """Precompute Serfling baseline, local climate quantiles, and standardized design ONCE per (region, fold)."""
    dt = pd.to_datetime(dates)
    months = dt.month.to_numpy()
    n = len(dates)
    prov = provisional_mask if provisional_mask is not None else np.zeros(n, dtype=bool)
    cons_obs = (~np.isnan(deaths)) & (~prov)
    tr_eff = cons_obs.copy() if train_mask is None else (train_mask & cons_obs)

    not_covid = np.ones(n, dtype=bool)
    for c_start, c_end in COVID_EXCLUDE_WINDOWS:
        not_covid &= ~((dt >= pd.Timestamp(c_start)) & (dt <= pd.Timestamp(c_end)))

    H, t_yr = _harmonic_design(dt)
    base_mask = tr_eff & not_covid
    if int(base_mask.sum()) < 90:
        base_mask = cons_obs

    max_t = float(np.max(t_yr[base_mask])) if np.any(base_mask) else float(np.max(t_yr))
    if recency_half_life_yr is not None and recency_half_life_yr > 0:
        sw_all = np.power(0.5, np.maximum(0.0, max_t - t_yr) / float(recency_half_life_yr))
    else:
        sw_all = np.ones(n, dtype=float)

    def _wls(mask_bool: np.ndarray) -> np.ndarray:
        sw = np.sqrt(sw_all[mask_bool])
        beta, *_ = np.linalg.lstsq(H[mask_bool] * sw[:, None], deaths[mask_bool] * sw, rcond=None)
        return beta

    beta_h = _wls(base_mask)
    b0 = np.maximum(0.2, H @ beta_h)
    resid0 = deaths - b0
    is_winter_m = (months == 12) | (months <= 3)
    is_summer_m = (months >= 5) & (months <= 9)
    if int(base_mask.sum()) >= 180:
        q80_w = float(np.nanpercentile(resid0[base_mask & is_winter_m], 80)) if int((base_mask & is_winter_m).sum()) >= 30 else 999.0
        q82_s = float(np.nanpercentile(resid0[base_mask & is_summer_m], 82)) if int((base_mask & is_summer_m).sum()) >= 30 else 999.0
        clean_mask = base_mask & (~(is_winter_m & (resid0 > q80_w))) & (~(is_summer_m & (resid0 > q82_s)))
        if int(clean_mask.sum()) >= 90:
            beta_h = _wls(clean_mask)

    baseline = np.maximum(0.2, H @ beta_h)
    sum_base_m = base_mask & is_summer_m
    res_base = deaths[sum_base_m] - baseline[sum_base_m] if int(sum_base_m.sum()) >= 30 else (deaths[base_mask] - baseline[base_mask])
    mad_sigma = 1.4826 * float(np.median(np.abs(res_base - np.median(res_base)))) if len(res_base) > 10 else 1.5
    mean_b = float(np.mean(baseline[sum_base_m])) if int(sum_base_m.sum()) >= 10 else float(np.mean(baseline[base_mask]))
    sigma_r = max(mad_sigma, math.sqrt(max(mean_b, 1.0)), 0.85)

    dow = dt.dayofweek.to_numpy()
    dow_adj = np.zeros(n, dtype=float)
    if include_dow and int(base_mask.sum()) >= 140:
        dow_means = np.zeros(7, dtype=float)
        for d_i in range(7):
            m_d = base_mask & (dow == d_i)
            if int(m_d.sum()) >= 10:
                dow_means[d_i] = float(np.mean(deaths[m_d] - baseline[m_d]))
        dow_means -= float(np.mean(dow_means))
        dow_adj = 0.65 * dow_means[dow]

    baseline_structural = np.maximum(0.2, baseline + dow_adj)

    # All climate & air-quality thresholds estimated strictly inside hist_mask (ZERO test leakage!)
    hist_mask = tr_eff if int(tr_eff.sum()) > 120 else np.ones(n, dtype=bool)
    p68_tmax = float(np.percentile(w["tmax_c"][hist_mask], 68))
    p75_tmax = max(float(np.percentile(w["tmax_c"][hist_mask], 75)), p68_tmax + 0.8)
    p90_tmax = max(float(np.percentile(w["tmax_c"][hist_mask], 90)), p75_tmax + 1.5)
    p97_tmax = max(float(np.percentile(w["tmax_c"][hist_mask], 97)), p90_tmax + 1.5)
    p85_tmin = float(np.percentile(w["tmin_c"][hist_mask], 85))
    p75_twb = float(np.percentile(w["twb_max_c"][hist_mask], 75))
    hi_blend = 0.5 * (w["hi_max_c"] + w["tapp_max_c"])
    p75_hi = float(np.percentile(hi_blend[hist_mask], 75))
    p70_solar = float(np.percentile(w["solar_mj"][hist_mask], 70))

    sum_hist = hist_mask & is_summer_m
    p50_sum_tmax = (
        float(np.percentile(w["tmax_c"][sum_hist], 50))
        if int(sum_hist.sum()) >= 20
        else float(np.percentile(w["tmax_c"][hist_mask], 78))
    )

    pm25_arr = w.get("pm25_max", np.zeros(n, dtype=float))
    o3_arr = w.get("o3_max", np.zeros(n, dtype=float))
    pm_ref = pm25_arr[sum_hist] if int(sum_hist.sum()) >= 20 else pm25_arr[hist_mask]
    o3_ref = o3_arr[sum_hist] if int(sum_hist.sum()) >= 20 else o3_arr[hist_mask]
    p85_pm25 = float(np.percentile(pm_ref, 85)) if np.any(pm_ref > 0) else 22.0
    p85_o3 = float(np.percentile(o3_ref, 85)) if np.any(o3_ref > 0) else 115.0

    X, groups, pen_mult = _build_dlnm_matrix_with_penalties(
        w=w,
        months=months,
        p68_tmax=p68_tmax,
        p75_tmax=p75_tmax,
        p90_tmax=p90_tmax,
        p97_tmax=p97_tmax,
        p85_tmin=p85_tmin,
        p75_twb=p75_twb,
        p75_hi=p75_hi,
        p70_solar=p70_solar,
        p85_pm25=p85_pm25,
        p85_o3=p85_o3,
        ed_extra=ed_extra,
        use_smooth_splines=use_smooth_splines,
        use_night_humid_acclim=use_night_humid_acclim,
        use_wildfire_ozone=use_wildfire_ozone,
        use_clinical_ed=use_clinical_ed,
        is_island=is_island,
    )

    # Fit on warm-season days (May - Sep plus warm April/October shoulder days >= MMT)
    warm_fit = is_summer_m | (((months == 4) | (months == 10)) & (w["tmax_c"] >= p68_tmax))
    fit_mask = tr_eff & not_covid & warm_fit
    if int(fit_mask.sum()) < 60:
        fit_mask = tr_eff & not_covid

    # Mildly denoised 3-day target strictly masked inside tr_eff & not_covid (ZERO boundary leakage!)
    y_in_train = np.where(tr_eff & not_covid, deaths, np.nan)
    y_sm3 = pd.Series(y_in_train).rolling(3, center=True, min_periods=1).mean().to_numpy(dtype=float)
    y_target_all = 0.70 * deaths + 0.30 * np.where(np.isnan(y_sm3), deaths, y_sm3)

    X_tr = np.nan_to_num(X[fit_mask], nan=0.0, posinf=0.0, neginf=0.0)
    y_tr = np.nan_to_num(y_target_all[fit_mask] - baseline_structural[fit_mask], nan=0.0, posinf=0.0, neginf=0.0)
    col_scale = np.maximum(np.std(X_tr, axis=0), 0.40)
    sw_fit = np.sqrt(sw_all[fit_mask])
    X_std = np.nan_to_num((X_tr / col_scale) * sw_fit[:, None], nan=0.0, posinf=0.0, neginf=0.0)
    y_std = y_tr * sw_fit
    X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # Cool-summer relief basis (<= 0) to pair with orthogonal post-heatwave harvesting (lags 6 - 21d, <= 0)
    cool_sum = np.maximum(0.0, p50_sum_tmax - w["tmax_c"]) * is_summer_m.astype(float)
    W_cool = np.nan_to_num(-_build_lag_block(cool_sum, 0, 4).reshape(-1, 1), nan=0.0, posinf=0.0, neginf=0.0)

    if ed_extra is not None and "clinical_avail" in ed_extra and len(ed_extra["clinical_avail"]) == n:
        clinical_avail = np.asarray(ed_extra["clinical_avail"], dtype=bool)
    else:
        clinical_avail = np.asarray(dt >= pd.Timestamp("2016-11-01"), dtype=bool)

    return {
        "n": n,
        "H": H,
        "beta_h": beta_h,
        "baseline": baseline,
        "baseline_structural": baseline_structural,
        "sigma_r": sigma_r,
        "p68_tmax": p68_tmax,
        "p75_tmax": p75_tmax,
        "p90_tmax": p90_tmax,
        "p97_tmax": p97_tmax,
        "p85_tmin": p85_tmin,
        "p75_twb": p75_twb,
        "p75_hi": p75_hi,
        "p70_solar": p70_solar,
        "p85_pm25": p85_pm25,
        "p85_o3": p85_o3,
        "p50_sum_tmax": p50_sum_tmax,
        "use_harvesting": use_harvesting,
        "tr_eff": tr_eff,
        "fit_mask": fit_mask,
        "sw_fit": sw_fit,
        "base_mask": base_mask,
        "cons_obs": cons_obs,
        "not_covid": not_covid,
        "is_summer_m": is_summer_m,
        "clinical_avail": clinical_avail,
        "X_std": X_std,
        "y_std": y_std,
        "col_scale": col_scale,
        "X_clean": X_clean,
        "W_cool": W_cool,
        "groups": groups,
        "pen_mult": pen_mult,
    }


def solve_precomputed_dlnm(
    pre: Dict[str, Any],
    ridge_lambda: float = 45.0,
    null_model: bool = False,
) -> Dict[str, np.ndarray]:
    """Solve differential-ridge NNLS + orthogonal post-heatwave harvesting (6 - 21d, <= 0) + Clinical Failover Gate."""
    n = pre["n"]
    groups = pre["groups"]
    p = pre["X_clean"].shape[1]
    if null_model:
        return {
            "coef": np.zeros(p, dtype=float),
            "bw_harv": np.zeros(3, dtype=float),
            "excess_heat_day": np.zeros(n, dtype=float),
            "excess_night_acclim": np.zeros(n, dtype=float),
            "excess_wildfire_o3": np.zeros(n, dtype=float),
            "excess_ed": np.zeros(n, dtype=float),
            "harvesting_relief": np.zeros(n, dtype=float),
        }

    P_diag = np.diag(np.sqrt(float(ridge_lambda) * pre["pen_mult"]))
    X_aug = np.vstack([pre["X_std"], P_diag])
    y_aug = np.concatenate([pre["y_std"], np.zeros(p)])
    coef_std, _ = nnls(X_aug, y_aug)
    coef = coef_std / pre["col_scale"]

    Xc = pre["X_clean"]
    exc_day = Xc[:, groups["heat_day"]] @ coef[groups["heat_day"]] if groups["heat_day"] else np.zeros(n)
    exc_na = Xc[:, groups["heat_night_acclim"]] @ coef[groups["heat_night_acclim"]] if groups["heat_night_acclim"] else np.zeros(n)
    exc_aq = Xc[:, groups["wildfire_ozone"]] @ coef[groups["wildfire_ozone"]] if groups["wildfire_ozone"] else np.zeros(n)
    exc_ed = Xc[:, groups["clinical_ed"]] @ coef[groups["clinical_ed"]] if groups["clinical_ed"] else np.zeros(n)

    bw_harv = np.zeros(3, dtype=float)
    if pre.get("use_harvesting", True):
        exc_pos_all = exc_day + exc_na + exc_aq + exc_ed
        exc_pos_fit = exc_pos_all[pre["fit_mask"]] * pre["sw_fit"]
        y_rem_std = pre["y_std"] - exc_pos_fit
        harv_1 = -_build_lag_block(np.maximum(0.0, exc_pos_all), 6, 12)
        harv_2 = -_build_lag_block(np.maximum(0.0, exc_pos_all), 13, 21)
        W_all = np.nan_to_num(np.column_stack([pre["W_cool"], harv_1, harv_2]), nan=0.0, posinf=0.0, neginf=0.0)
        W_tr = W_all[pre["fit_mask"]]
        w_sc = np.maximum(np.std(W_tr, axis=0), 0.35)
        W_std_all = np.nan_to_num((W_tr / w_sc) * pre["sw_fit"][:, None], nan=0.0, posinf=0.0, neginf=0.0)
        lam_h = max(60.0, 1.2 * float(ridge_lambda))
        bw_std, _ = nnls(
            np.vstack([W_std_all, math.sqrt(lam_h) * np.eye(W_all.shape[1])]),
            np.concatenate([y_rem_std, np.zeros(W_all.shape[1])]),
        )
        bw_harv = bw_std / w_sc
        harv_relief = W_all @ bw_harv
    else:
        harv_relief = np.zeros(n, dtype=float)

    # Automatic Clinical-Feed Availability & Meteo-DLNM Failover Gate (bit-identical when clinical_avail is True)
    clin_av = pre.get("clinical_avail", np.ones(n, dtype=bool))
    if (not np.all(clin_av)) and groups["clinical_ed"]:
        meteo_cols = sorted(groups["heat_day"] + groups["heat_night_acclim"] + groups["wildfire_ozone"])
        if meteo_cols:
            pm = len(meteo_cols)
            P_m = np.diag(np.sqrt(float(ridge_lambda) * pre["pen_mult"][meteo_cols]))
            Xm_aug = np.vstack([pre["X_std"][:, meteo_cols], P_m])
            ym_aug = np.concatenate([pre["y_std"], np.zeros(pm)])
            cm_std, _ = nnls(Xm_aug, ym_aug)
            coef_m = np.zeros(p, dtype=float)
            coef_m[meteo_cols] = cm_std / pre["col_scale"][meteo_cols]
            exc_day_m = Xc[:, groups["heat_day"]] @ coef_m[groups["heat_day"]] if groups["heat_day"] else np.zeros(n)
            exc_na_m = Xc[:, groups["heat_night_acclim"]] @ coef_m[groups["heat_night_acclim"]] if groups["heat_night_acclim"] else np.zeros(n)
            exc_aq_m = Xc[:, groups["wildfire_ozone"]] @ coef_m[groups["wildfire_ozone"]] if groups["wildfire_ozone"] else np.zeros(n)
            miss = ~clin_av
            exc_day = np.where(miss, exc_day_m, exc_day)
            exc_na = np.where(miss, exc_na_m, exc_na)
            exc_aq = np.where(miss, exc_aq_m, exc_aq)
            exc_ed = np.where(miss, 0.0, exc_ed)

    return {
        "coef": coef,
        "bw_harv": bw_harv,
        "excess_heat_day": exc_day,
        "excess_night_acclim": exc_na,
        "excess_wildfire_o3": exc_aq,
        "excess_ed": exc_ed,
        "harvesting_relief": harv_relief,
    }


def fit_mainland_national_prior(
    dates: List[str],
    uls_piv: pd.DataFrame,
    meta_uls_41: List[Dict[str, Any]],
    weather_pivots: Dict[str, Any],
    aq_pivots: Optional[Dict[str, Any]],
    ed_by_reg: Dict[str, Dict[str, np.ndarray]],
    train_mask: Optional[np.ndarray] = None,
    provisional_mask: Optional[np.ndarray] = None,
    use_smooth_splines: bool = True,
    use_night_humid_acclim: bool = True,
    use_wildfire_ozone: bool = True,
    use_clinical_ed: bool = True,
    use_harvesting: bool = True,
    mun_weather_cache: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
) -> Dict[str, np.ndarray]:
    """Fit Mainland National pooled Stage-1 & Stage-2 Heat DLNM strictly on train_mask and return relative rates."""
    mainland_ids = [
        u["id"]
        for u in meta_uls_41
        if ("Madeira" not in u["id"]) and ("Açores" not in u["id"]) and (u["id"] in uls_piv.columns)
    ]
    n = len(dates)
    if not mainland_ids:
        return {g: np.zeros(n, dtype=float) for g in ("heat_day", "night_acclim", "wildfire_o3", "ed", "harv", "stage1_heat")}

    nat_y = uls_piv[mainland_ids].sum(axis=1, min_count=10).to_numpy(dtype=float)
    all_muns = load_national_metadata().get("municipalities_308", [])
    mainland_muns = [m for m in all_muns if m.get("district") not in ("Açores", "Madeira")]
    w_nat = downscale_region_vulnerable_exposure(
        mainland_muns, 39.6, -8.4, 220.0, weather_pivots, bias_c=0.0, aq_pivots=aq_pivots, mun_weather_cache=mun_weather_cache
    )
    ed_nat = ed_by_reg.get("Nacional", next(iter(ed_by_reg.values())))
    fn = fit_serfling_and_dlnm(
        dates=dates,
        deaths=nat_y,
        w=w_nat,
        train_mask=train_mask,
        provisional_mask=provisional_mask,
        ridge_lambda=15.0,
        recency_half_life_yr=4.5,
        include_dow=True,
        ar_alpha=0.0,
        ed_extra=ed_nat,
        use_smooth_splines=use_smooth_splines,
        use_night_humid_acclim=use_night_humid_acclim,
        use_wildfire_ozone=use_wildfire_ozone,
        use_clinical_ed=use_clinical_ed,
        use_harvesting=use_harvesting,
        prior_weight=0.0,
        compute_multistrata=True,
    )
    denom = np.maximum(fn["baseline"], 10.0)
    return {
        "heat_day": fn["excess_heat_day"] / denom,
        "night_acclim": fn["excess_night_acclim"] / denom,
        "wildfire_o3": fn["excess_wildfire_o3"] / denom,
        "ed": fn["excess_ed"] / denom,
        "harv": fn["harvesting_relief"] / denom,
        "stage1_heat": fn["pure_heat_excess"] / denom,
    }


def fit_serfling_and_dlnm(
    dates: List[str],
    deaths: np.ndarray,
    w: Dict[str, np.ndarray],
    train_mask: Optional[np.ndarray] = None,
    provisional_mask: Optional[np.ndarray] = None,
    ridge_lambda: float = 45.0,
    recency_half_life_yr: Optional[float] = 4.5,
    include_dow: bool = True,
    ar_alpha: float = 0.0,
    ar_decay: float = 0.80,
    ar_lead_shift: int = 0,
    elderly_pct: float = 23.0,
    elderly_75_pct: float = 11.8,
    ed_extra: Optional[Dict[str, np.ndarray]] = None,
    use_smooth_splines: bool = True,
    use_night_humid_acclim: bool = True,
    use_wildfire_ozone: bool = True,
    use_clinical_ed: bool = True,
    use_harvesting: bool = True,
    null_model: bool = False,
    prior_weight: float = 0.0,
    national_prior_rel: Optional[Dict[str, np.ndarray]] = None,
    is_island: bool = False,
    compute_multistrata: bool = True,
) -> Dict[str, Any]:
    """Fit recency-weighted Serfling + THERMA v1.0.0 Two-Stage Heat-Smoke-Acclimatization DLNM & calibrated indices."""
    pre = precompute_dlnm_fold(
        dates=dates,
        deaths=deaths,
        w=w,
        train_mask=train_mask,
        provisional_mask=provisional_mask,
        recency_half_life_yr=recency_half_life_yr,
        include_dow=include_dow,
        ed_extra=ed_extra,
        use_smooth_splines=use_smooth_splines,
        use_night_humid_acclim=use_night_humid_acclim,
        use_wildfire_ozone=use_wildfire_ozone,
        use_clinical_ed=use_clinical_ed,
        use_harvesting=use_harvesting,
        is_island=is_island,
    )
    sol = solve_precomputed_dlnm(pre, ridge_lambda=ridge_lambda, null_model=null_model)

    baseline = pre["baseline"]
    baseline_struct = pre["baseline_structural"]
    exc_day = sol["excess_heat_day"]
    exc_na = sol["excess_night_acclim"]
    exc_aq = sol["excess_wildfire_o3"]
    exc_ed = sol["excess_ed"]
    harv_relief = sol["harvesting_relief"]

    if prior_weight > 0.0 and national_prior_rel is not None and (not null_model):
        wp = float(np.clip(prior_weight, 0.0, 0.85))
        exc_day = (1.0 - wp) * exc_day + wp * (national_prior_rel["heat_day"] * baseline)
        exc_na = (1.0 - wp) * exc_na + wp * (national_prior_rel["night_acclim"] * baseline)
        exc_aq = (1.0 - wp) * exc_aq + wp * (national_prior_rel["wildfire_o3"] * baseline)
        exc_ed = (1.0 - wp) * exc_ed + wp * (national_prior_rel["ed"] * baseline)
        harv_relief = (1.0 - wp) * harv_relief + wp * (national_prior_rel["harv"] * baseline)

    pred_excess_dlnm = exc_day + exc_na + exc_aq + exc_ed + harv_relief
    pred_base_dlnm = np.maximum(0.1, baseline_struct + pred_excess_dlnm)

    ar_offset = _compute_causal_ar_offset(
        deaths,
        pred_base_dlnm,
        pre["cons_obs"] & pre["not_covid"],
        ar_alpha=ar_alpha,
        ar_decay=ar_decay,
        lead_shift=ar_lead_shift,
    )
    pred_deaths = np.maximum(0.1, pred_base_dlnm + ar_offset)
    pred_excess = pred_deaths - baseline
    exc_preventable = pred_excess_dlnm + ar_offset
    cal_mask = pre["tr_eff"] & pre["not_covid"] & pre["is_summer_m"]

    therma, raw_stress, knots = compute_therma_score(
        exc_preventable,
        baseline,
        pre["sigma_r"],
        w["tmax_c"],
        w["tmin_c"],
        pre["p75_tmax"],
        pre["p90_tmax"],
        pre["p97_tmax"],
        w["phenom_code"],
        elderly_75_pct=elderly_75_pct,
        cal_mask=cal_mask,
        use_forward_window=True,
        meteo_weight=0.08,
        p68_tmax=pre["p68_tmax"],
    )

    # Heteroscedastic Quasi-Poisson 95% prediction intervals (strictly on warm-season base_mask)
    bm = pre["base_mask"] & pre["is_summer_m"]
    if int(bm.sum()) < 60:
        bm = pre["base_mask"]
    if int(bm.sum()) >= 40:
        pear_sq = ((deaths[bm] - pred_base_dlnm[bm]) ** 2) / np.maximum(pred_base_dlnm[bm], 0.8)
        phi_qp = float(np.clip(np.nanmean(pear_sq), 1.0, 4.5))
    else:
        phi_qp = 1.35
    half_width = 1.96 * np.sqrt(phi_qp * np.maximum(pred_deaths, 0.25))
    pred_lo = np.maximum(0.0, pred_deaths - half_width)
    pred_hi = pred_deaths + half_width

    n = len(dates)
    if compute_multistrata:
        nat_s1 = national_prior_rel.get("stage1_heat") if national_prior_rel is not None else None
        s1 = compute_stage1_pure_heat(
            dates=dates,
            deaths=deaths,
            w=w,
            baseline=baseline,
            sigma_r=pre["sigma_r"],
            base_mask=pre["base_mask"],
            is_summer_m=pre["is_summer_m"],
            elderly_75_pct=elderly_75_pct,
            nat_stage1_rel=nat_s1,
            stage1_prior_weight=0.0 if is_island else 0.35,
        )
        pure_heat_excess = s1["pure_heat_excess"]
        therma_heat = s1["therma_heat"]

        share_75 = float(np.clip(0.692 * ((elderly_75_pct / 11.8) ** 0.32), 0.54, 0.82))
        exc_75p = (
            1.24 * exc_day
            + 1.28 * exc_na
            + 1.15 * exc_aq
            + 1.05 * exc_ed
            + 1.10 * harv_relief
            + 0.85 * ar_offset
        )
        base_75p = np.maximum(0.15, baseline * share_75)
        pred_deaths_75p = np.maximum(0.05, pred_deaths * share_75 + 0.14 * np.maximum(0.0, exc_day + exc_na))
        therma_75p, _, _ = compute_therma_score(
            exc_75p,
            base_75p,
            max(pre["sigma_r"] * math.sqrt(share_75), 0.60),
            w["tmax_c"],
            w["tmin_c"],
            pre["p75_tmax"],
            pre["p90_tmax"],
            pre["p97_tmax"],
            w["phenom_code"],
            elderly_75_pct=elderly_75_pct,
            cal_mask=cal_mask,
            use_forward_window=True,
            meteo_weight=0.08,
            p68_tmax=pre["p68_tmax"],
        )

        share_65 = float(np.clip(0.848 * ((elderly_pct / 23.5) ** 0.30), 0.68, 0.93))
        exc_65p = (
            1.16 * exc_day
            + 1.18 * exc_na
            + 1.12 * exc_aq
            + 1.04 * exc_ed
            + 1.05 * harv_relief
            + 0.88 * ar_offset
        )
        base_65p = np.maximum(0.15, baseline * share_65)
        pred_deaths_65p = np.maximum(0.05, pred_deaths * share_65 + 0.10 * np.maximum(0.0, exc_day + exc_na))
        therma_65p, _, _ = compute_therma_score(
            exc_65p,
            base_65p,
            max(pre["sigma_r"] * math.sqrt(share_65), 0.65),
            w["tmax_c"],
            w["tmin_c"],
            pre["p75_tmax"],
            pre["p90_tmax"],
            pre["p97_tmax"],
            w["phenom_code"],
            elderly_75_pct=elderly_75_pct,
            cal_mask=cal_mask,
            use_forward_window=True,
            meteo_weight=0.08,
            p68_tmax=pre["p68_tmax"],
        )
        prob_exc15 = _calibrate_excess15_probability(therma, deaths, baseline, cal_mask)
    else:
        pure_heat_excess = np.zeros(n, dtype=float)
        therma_heat = np.zeros(n, dtype=float)
        therma_75p = therma.copy()
        therma_65p = therma.copy()
        pred_deaths_75p = pred_deaths * 0.692
        pred_deaths_65p = pred_deaths * 0.848
        prob_exc15 = np.round(100.0 / (1.0 + np.exp(-np.clip((therma - 60.0) / 11.0, -20.0, 20.0))), 1)

    return {
        "beta_h": pre["beta_h"].tolist(),
        "coef": sol["coef"].tolist(),
        "bw_harv": sol["bw_harv"].tolist(),
        "p68_tmax": round(pre["p68_tmax"], 2),
        "p75_tmax": round(pre["p75_tmax"], 2),
        "p90_tmax": round(pre["p90_tmax"], 2),
        "p97_tmax": round(pre["p97_tmax"], 2),
        "sigma_r": round(pre["sigma_r"], 3),
        "phi_qp": round(phi_qp, 3),
        "therma_knots": list(knots),
        "baseline": baseline,
        "baseline_structural": baseline_struct,
        "pred_deaths": pred_deaths,
        "pred_deaths_75p": pred_deaths_75p,
        "pred_deaths_65p": pred_deaths_65p,
        "pred_lo": pred_lo,
        "pred_hi": pred_hi,
        "pred_excess": pred_excess,
        "excess_heat_day": exc_day,
        "excess_night_acclim": exc_na,
        "excess_wildfire_o3": exc_aq,
        "excess_ed": exc_ed,
        "harvesting_relief": harv_relief,
        "pure_heat_excess": pure_heat_excess,
        "therma": therma,
        "therma_75p": therma_75p,
        "therma_65p": therma_65p,
        "therma_heat": therma_heat,
        "prob_excess_15pct": prob_exc15,
        "raw_stress": raw_stress,
        "groups": pre["groups"],
    }


def _resolve_warm_window(dates: List[str], today_idx: int) -> Tuple[int, int]:
    """Return operational window [win_start, win_end] (inclusive): active Apr-Oct season + 14d forecast,
    or latest complete May 1 - Sep 30 summer season when today falls in Nov - Mar off-season.
    """
    today_str = dates[today_idx]
    ty = int(today_str[:4])
    tm = int(today_str[5:7])
    if 4 <= tm <= 10:
        season_start = f"{ty}-05-01" if tm >= 5 else f"{ty}-04-01"
        ws = next((i for i, d in enumerate(dates) if d >= season_start), max(0, today_idx - 30))
        return ws, len(dates) - 1
    # Off-season (Nov - Mar): show latest complete May 1 - Sep 30 surveillance season
    season_year = ty if tm >= 11 else (ty - 1)
    s_start = f"{season_year}-05-01"
    s_end = f"{season_year}-09-30"
    ws = next((i for i, d in enumerate(dates) if d >= s_start), max(0, today_idx - 153))
    we = max(ws, next((i for i in range(len(dates) - 1, -1, -1) if dates[i] <= s_end), len(dates) - 1))
    return ws, we


def compute_national_models(
    conn=None,
    ridge_lambda: float = 45.0,
    recency_half_life_yr: Optional[float] = 4.5,
    include_dow: bool = True,
    ar_alpha: float = 0.0,
    use_smooth_splines: bool = True,
    use_night_humid_acclim: bool = True,
    use_wildfire_ozone: bool = True,
    use_clinical_ed: bool = True,
    use_harvesting: bool = True,
    use_vulnerable_exposure: bool = True,
    per_uls_params: Optional[Dict[str, Dict[str, Any]]] = None,
    hybrid_residuals: Optional[Dict[str, np.ndarray]] = None,
    use_ipma_bias: bool = True,
) -> Dict[str, Any]:
    """Train and evaluate all 41 ULS, 20 Districts, and 308 Municipalities with calibrated THERMA v1.0.0."""
    own_conn = conn is None
    if own_conn:
        conn = get_connection()

    try:
        meta = load_national_metadata()
        weather_pivots = load_synoptic_weather_pivots(conn)
        dates = weather_pivots["dates"]
        is_fc = weather_pivots["is_forecast"]
        n_dates = len(dates)
        aq_pivots = load_air_quality_pivots(conn, dates)
        ed_by_reg = load_regional_ed_series(conn, dates)
        ipma_bias = compute_ipma_station_bias(conn, weather_pivots, meta["uls_41"]) if use_ipma_bias else {}

        sico_uls_df = pd.read_sql_query("SELECT uls, date, deaths FROM sico_uls_daily", conn)
        sico_dist_df = pd.read_sql_query("SELECT district, date, deaths FROM sico_district_daily", conn)
        uls_piv = (
            sico_uls_df.pivot(index="date", columns="uls", values="deaths").reindex(dates)
            if not sico_uls_df.empty
            else pd.DataFrame(index=dates)
        )
        dist_piv = (
            sico_dist_df.pivot(index="date", columns="district", values="deaths").reindex(dates)
            if not sico_dist_df.empty
            else pd.DataFrame(index=dates)
        )

        provisional_mask, cons_cutoff = detect_provisional_sico_mask(dates, uls_piv)
        obs_weather_idx = np.where(is_fc == 0)[0]
        today_idx = int(obs_weather_idx[-1]) if len(obs_weather_idx) else n_dates - 1
        today_str = dates[today_idx]
        win_start, win_end = _resolve_warm_window(dates, today_idx)
        win_dates = dates[win_start : win_end + 1]

        dt = pd.to_datetime(dates)
        months = dt.month.to_numpy()
        is_summer_m = (months >= 5) & (months <= 9)
        not_covid = np.ones(n_dates, dtype=bool)
        for c_start, c_end in COVID_EXCLUDE_WINDOWS:
            not_covid &= ~((dt >= pd.Timestamp(c_start)) & (dt <= pd.Timestamp(c_end)))

        muns_by_uls: Dict[str, List[Dict[str, Any]]] = {}
        muns_by_dist: Dict[str, List[Dict[str, Any]]] = {}
        mun_by_name: Dict[str, Dict[str, Any]] = {}
        for m in meta["municipalities_308"]:
            muns_by_uls.setdefault(m["uls"], []).append(m)
            muns_by_dist.setdefault(m["district"], []).append(m)
            mun_by_name.setdefault(m["name"], m)
        for u_m in meta["uls_41"]:
            if not muns_by_uls.get(u_m["id"]):
                muns_by_uls[u_m["id"]] = [mun_by_name[mn] for mn in u_m.get("municipalities", []) if mn in mun_by_name]
        mun_weather_cache: Dict[str, Dict[str, np.ndarray]] = {}

        nat_prior_full = fit_mainland_national_prior(
            dates=dates,
            uls_piv=uls_piv,
            meta_uls_41=meta["uls_41"],
            weather_pivots=weather_pivots,
            aq_pivots=aq_pivots,
            ed_by_reg=ed_by_reg,
            train_mask=~provisional_mask,
            provisional_mask=provisional_mask,
            use_smooth_splines=use_smooth_splines,
            use_night_humid_acclim=use_night_humid_acclim,
            use_wildfire_ozone=use_wildfire_ozone,
            use_clinical_ed=use_clinical_ed,
            use_harvesting=use_harvesting,
            mun_weather_cache=mun_weather_cache,
        )

        # 1. Fit all 41 ULS/SRS (strictly sorted A-Z)
        uls_results: Dict[str, Any] = {}
        for u in sorted(meta["uls_41"], key=lambda x: pt_sort_key(x["name"])):
            uid = u["id"]
            is_island = ("Madeira" in uid) or ("Açores" in uid)
            macro = u["macro_region"]
            ed_d = ed_by_reg.get(MACRO_TO_SNS_REGION.get(macro, "Nacional"), ed_by_reg["Nacional"])
            bias_c = ipma_bias.get(uid, 0.0)
            w = downscale_region_vulnerable_exposure(
                muns_by_uls.get(uid, []),
                u["lat"],
                u["lon"],
                u["elev_m"],
                weather_pivots,
                bias_c=bias_c,
                aq_pivots=aq_pivots,
                use_vulnerable_weights=use_vulnerable_exposure,
                mun_weather_cache=mun_weather_cache,
            )

            deaths_arr = uls_piv[uid].to_numpy(dtype=float) if uid in uls_piv.columns else np.full(n_dates, np.nan)
            up = (per_uls_params or {}).get(uid, {})
            u_lam = float(up.get("ridge_lambda", ridge_lambda))
            u_ar = float(up.get("ar_alpha", ar_alpha))
            u_hl = up.get("recency_half_life_yr", recency_half_life_yr)
            u_dow = bool(up.get("include_dow", include_dow))
            u_pw = 0.0 if is_island else float(up.get("prior_weight", 0.0))
            w_hyb = float(up.get("lgbm_weight", 0.0))
            e65 = float(u.get("elderly_pct", 23.0))
            e75 = float(u.get("elderly_75_pct", round(e65 * 0.485, 1)))

            fit = fit_serfling_and_dlnm(
                dates=dates,
                deaths=deaths_arr,
                w=w,
                provisional_mask=provisional_mask,
                ridge_lambda=u_lam,
                recency_half_life_yr=u_hl,
                include_dow=u_dow,
                ar_alpha=u_ar,
                elderly_pct=e65,
                elderly_75_pct=e75,
                ed_extra=ed_d,
                use_smooth_splines=use_smooth_splines,
                use_night_humid_acclim=use_night_humid_acclim,
                use_wildfire_ozone=use_wildfire_ozone,
                use_clinical_ed=use_clinical_ed,
                use_harvesting=use_harvesting,
                prior_weight=u_pw,
                national_prior_rel=nat_prior_full,
                is_island=is_island,
                compute_multistrata=True,
            )

            if w_hyb > 0.0 and hybrid_residuals and uid in hybrid_residuals:
                pred_deaths = np.maximum(0.1, fit["pred_deaths"] + w_hyb * hybrid_residuals[uid])
                pred_excess = pred_deaths - fit["baseline"]
                exc_prev = pred_deaths - fit["baseline_structural"]
                cal_m = (~np.isnan(deaths_arr)) & (~provisional_mask) & not_covid & is_summer_m
                therma, raw_stress, knots = compute_therma_score(
                    exc_prev,
                    fit["baseline"],
                    fit["sigma_r"],
                    w["tmax_c"],
                    w["tmin_c"],
                    fit["p75_tmax"],
                    fit["p90_tmax"],
                    fit["p97_tmax"],
                    w["phenom_code"],
                    elderly_75_pct=e75,
                    cal_mask=cal_m,
                    use_forward_window=True,
                    meteo_weight=0.08,
                    p68_tmax=fit["p68_tmax"],
                )
                hw = 1.96 * np.sqrt(fit["phi_qp"] * np.maximum(pred_deaths, 0.25))
                pred_lo = np.maximum(0.0, pred_deaths - hw)
                pred_hi = pred_deaths + hw
                champion_model = up.get("champion_family", "Hybrid-THERMA-v1.0")
            else:
                pred_deaths = fit["pred_deaths"]
                pred_excess = fit["pred_excess"]
                pred_lo = fit["pred_lo"]
                pred_hi = fit["pred_hi"]
                therma = fit["therma"]
                raw_stress = fit["raw_stress"]
                knots = tuple(fit["therma_knots"])
                champion_model = up.get("champion_family", "EB-DLNM-THERMA-v1.0" if u_pw > 0.0 else "DLNM-THERMA-v1.0")

            uls_results[uid] = {
                "meta": u,
                "bias_c": bias_c,
                "champion_model": champion_model,
                "tuned_lambda": u_lam,
                "tuned_prior_weight": u_pw,
                "tuned_ar_alpha": u_ar,
                "tuned_lgbm_weight": w_hyb,
                "p68_tmax": fit["p68_tmax"],
                "p75_tmax": fit["p75_tmax"],
                "p90_tmax": fit["p90_tmax"],
                "p97_tmax": fit["p97_tmax"],
                "sigma_r": fit["sigma_r"],
                "therma_knots": list(knots),
                "deaths_obs": deaths_arr,
                "baseline": fit["baseline"],
                "pred_deaths": pred_deaths,
                "pred_deaths_75p": fit["pred_deaths_75p"],
                "pred_deaths_65p": fit["pred_deaths_65p"],
                "pred_lo": pred_lo,
                "pred_hi": pred_hi,
                "pred_excess": pred_excess,
                "excess_heat_day": fit["excess_heat_day"],
                "excess_night_acclim": fit["excess_night_acclim"],
                "excess_wildfire_o3": fit["excess_wildfire_o3"],
                "excess_ed": fit["excess_ed"],
                "harvesting_relief": fit["harvesting_relief"],
                "therma": therma,
                "therma_75p": fit["therma_75p"],
                "therma_65p": fit["therma_65p"],
                "therma_heat": fit["therma_heat"],
                "prob_excess_15pct": fit["prob_excess_15pct"],
                "raw_stress": raw_stress,
                "weather": w,
                "ed_vol_z": ed_d["ed_vol_z"],
                "ed_urgent_pct": ed_d["ed_urgent_pct"],
            }

        national_therma_mean = np.round(np.mean(np.vstack([r["therma"] for r in uls_results.values()]), axis=0), 1)

        # 2. Fit all 20 Districts/RA (strictly sorted A-Z)
        dist_results: Dict[str, Any] = {}
        for d in sorted(meta["districts_20"], key=lambda x: pt_sort_key(x["name"])):
            did = d["id"]
            is_island_d = ("Madeira" in did) or ("Açores" in did)
            macro = d["macro_region"]
            ed_d = ed_by_reg.get(MACRO_TO_SNS_REGION.get(macro, "Nacional"), ed_by_reg["Nacional"])
            w = downscale_region_vulnerable_exposure(
                muns_by_dist.get(did, []),
                d["lat"],
                d["lon"],
                d["elev_m"],
                weather_pivots,
                bias_c=0.0,
                aq_pivots=aq_pivots,
                use_vulnerable_weights=use_vulnerable_exposure,
                mun_weather_cache=mun_weather_cache,
            )
            deaths_arr = dist_piv[did].to_numpy(dtype=float) if did in dist_piv.columns else np.full(n_dates, np.nan)
            d_pw = 0.0 if is_island_d else 0.25
            fit = fit_serfling_and_dlnm(
                dates=dates,
                deaths=deaths_arr,
                w=w,
                provisional_mask=provisional_mask,
                ridge_lambda=160.0 if is_island_d else ridge_lambda,
                recency_half_life_yr=recency_half_life_yr,
                include_dow=include_dow,
                ar_alpha=0.20,
                elderly_pct=float(d.get("elderly_pct", 23.0)),
                elderly_75_pct=float(d.get("elderly_75_pct", 11.8)),
                ed_extra=ed_d,
                prior_weight=d_pw,
                national_prior_rel=nat_prior_full,
                is_island=is_island_d,
                compute_multistrata=True,
            )
            dist_results[did] = {
                "meta": d,
                "bias_c": 0.0,
                "champion_model": "EB-DLNM-THERMA-v1.0" if d_pw > 0.0 else "DLNM-THERMA-v1.0",
                "tuned_lambda": 160.0 if is_island_d else ridge_lambda,
                "tuned_prior_weight": d_pw,
                "tuned_ar_alpha": 0.20,
                "tuned_lgbm_weight": 0.0,
                "p68_tmax": fit["p68_tmax"],
                "p75_tmax": fit["p75_tmax"],
                "p90_tmax": fit["p90_tmax"],
                "p97_tmax": fit["p97_tmax"],
                "sigma_r": fit["sigma_r"],
                "therma_knots": fit["therma_knots"],
                "deaths_obs": deaths_arr,
                "baseline": fit["baseline"],
                "pred_deaths": fit["pred_deaths"],
                "pred_deaths_75p": fit["pred_deaths_75p"],
                "pred_deaths_65p": fit["pred_deaths_65p"],
                "pred_lo": fit["pred_lo"],
                "pred_hi": fit["pred_hi"],
                "pred_excess": fit["pred_excess"],
                "excess_heat_day": fit["excess_heat_day"],
                "excess_night_acclim": fit["excess_night_acclim"],
                "excess_wildfire_o3": fit["excess_wildfire_o3"],
                "excess_ed": fit["excess_ed"],
                "harvesting_relief": fit["harvesting_relief"],
                "therma": fit["therma"],
                "therma_75p": fit["therma_75p"],
                "therma_65p": fit["therma_65p"],
                "therma_heat": fit["therma_heat"],
                "prob_excess_15pct": fit["prob_excess_15pct"],
                "raw_stress": fit["raw_stress"],
                "weather": w,
                "ed_vol_z": ed_d["ed_vol_z"],
                "ed_urgent_pct": ed_d["ed_urgent_pct"],
            }

        # 3. Downscale calibrated THERMA (0 - 100) onto all 308 Municipalities
        mun_snapshots: Dict[str, Any] = {}
        name_counts: Dict[str, int] = {}
        for m in meta["municipalities_308"]:
            name_counts[m["name"]] = name_counts.get(m["name"], 0) + 1

        sl = slice(win_start, win_end + 1)
        for m in sorted(meta["municipalities_308"], key=lambda x: pt_sort_key(x["name"])):
            mid = f"{m['name']} ({m['district']})" if name_counts[m["name"]] > 1 else m["name"]
            parent_uls = m["uls"]
            u_res = uls_results.get(parent_uls)
            if u_res is None:
                continue
            w_m = downscale_point_weather(m["lat"], m["lon"], m["elev_m"], weather_pivots, bias_c=u_res["bias_c"], aq_pivots=aq_pivots)
            aging_factor = float(
                np.clip(
                    (float(m.get("elderly_75_pct", 11.8)) / max(float(u_res["meta"].get("elderly_75_pct", 11.8)), 7.0)),
                    0.88,
                    1.22,
                )
            )
            tmax_w = w_m["tmax_c"][sl]
            tmin_w = w_m["tmin_c"][sl]
            phen_w = w_m["phenom_code"][sl]
            heat_delta = np.clip((tmax_w - u_res["weather"]["tmax_c"][sl]) * 1.6, -5.0, 10.0)
            therma_m = np.clip(np.round(u_res["therma"][sl] * aging_factor + heat_delta, 1), 0.0, 100.0)
            mun_snapshots[mid] = {
                "meta": m,
                "therma": therma_m.tolist(),
                "tmax_c": np.round(tmax_w, 1).tolist(),
                "tmin_c": np.round(tmin_w, 1).tolist(),
                "twb_max_c": np.round(w_m["twb_max_c"][sl], 1).tolist(),
                "pm25_max": np.round(w_m["pm25_max"][sl], 1).tolist(),
                "o3_max": np.round(w_m["o3_max"][sl], 1).tolist(),
                "phenom_code": phen_w.tolist(),
            }

        return {
            "generated_at": utc_now_iso(),
            "today_date": today_str,
            "today_idx": today_idx,
            "provisional_cutoff_date": cons_cutoff,
            "provisional_mask": provisional_mask.tolist(),
            "dates": dates,
            "is_forecast": is_fc.tolist(),
            "win_start": win_start,
            "win_end": win_end,
            "win_dates": win_dates,
            "national_therma_mean": national_therma_mean.tolist(),
            "uls": uls_results,
            "districts": dist_results,
            "municipalities": mun_snapshots,
        }
    finally:
        if own_conn:
            conn.close()


def serialize_model_state(state: Dict[str, Any], path: Path = MODEL_STATE_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    dates = state["dates"]
    today_idx = state["today_idx"]
    win_start = state["win_start"]
    win_end = state.get("win_end", len(dates) - 1)
    sl = slice(win_start, win_end + 1)
    prov_mask = state.get("provisional_mask", [False] * len(dates))
    n_dates = len(dates)
    ref_idx = today_idx if (win_start <= today_idx <= win_end) else win_end

    def _pack_region_dict(reg_dict: Dict[str, Any]) -> Dict[str, Any]:
        packed = {}
        for rid, r in reg_dict.items():
            obs_cons = []
            obs_prov = []
            for i, v in enumerate(r["deaths_obs"]):
                if v is None or math.isnan(v):
                    obs_cons.append(None)
                    obs_prov.append(None)
                elif prov_mask[i]:
                    obs_cons.append(None)
                    obs_prov.append(round(float(v), 1))
                else:
                    obs_cons.append(round(float(v), 1))
                    obs_prov.append(None)

            win_therma = r["therma"][sl]
            fc_therma = r["therma"][ref_idx : min(n_dates, ref_idx + 15)] if (win_start <= today_idx <= win_end) else win_therma
            peak_therma_14d = float(np.max(fc_therma)) if len(fc_therma) else 0.0
            peak_offset = int(np.argmax(fc_therma)) if len(fc_therma) else 0
            peak_date_14d = (
                dates[ref_idx + peak_offset]
                if (win_start <= today_idx <= win_end)
                else state["win_dates"][peak_offset]
            )
            today_therma = float(r["therma"][ref_idx])
            fc_therma_9d = r["therma"][ref_idx : min(n_dates, ref_idx + 9)] if (win_start <= today_idx <= win_end) else win_therma[-30:]
            peak_therma_9d = float(np.max(fc_therma_9d)) if len(fc_therma_9d) else today_therma

            p75 = r.get("therma_75p", r["therma"])
            p65 = r.get("therma_65p", r["therma"])
            pcal = r.get("therma_heat", r["therma"])
            p15 = r.get("prob_excess_15pct", np.zeros(n_dates))
            acclim_arr = compute_causal_acclimatization_delta(r["weather"]["tmean_c"], window=30)

            packed[rid] = {
                "meta": r["meta"],
                "bias_c": r["bias_c"],
                "champion_model": r["champion_model"],
                "tuned_lambda": r.get("tuned_lambda", 45.0),
                "tuned_prior_weight": r.get("tuned_prior_weight", 0.0),
                "tuned_ar_alpha": r.get("tuned_ar_alpha", 0.0),
                "tuned_lgbm_weight": r.get("tuned_lgbm_weight", 0.0),
                "p68_tmax": r["p68_tmax"],
                "p75_tmax": r["p75_tmax"],
                "p90_tmax": r["p90_tmax"],
                "p97_tmax": r["p97_tmax"],
                "sigma_r": r["sigma_r"],
                "therma_knots": r.get("therma_knots", []),
                "summary": {
                    "today_therma": round(today_therma, 1),
                    "today_level": therma_to_level(today_therma),
                    "today_therma_75p": round(float(p75[ref_idx]), 1),
                    "today_therma_65p": round(float(p65[ref_idx]), 1),
                    "today_therma_heat": round(float(pcal[ref_idx]), 1),
                    "today_prob_exc15_pct": round(float(p15[ref_idx]), 1),
                    "peak_therma_75p_9d": round(float(np.max(p75[sl])), 1),
                    "peak_therma_heat_9d": round(float(np.max(pcal[sl])), 1),
                    "today_tmax_c": round(float(r["weather"]["tmax_c"][ref_idx]), 1),
                    "today_tmin_c": round(float(r["weather"]["tmin_c"][ref_idx]), 1),
                    "today_twb_max_c": round(float(r["weather"]["twb_max_c"][ref_idx]), 1),
                    "today_hi_max_c": round(float(r["weather"]["hi_max_c"][ref_idx]), 1),
                    "today_acclim_delta_c": round(float(acclim_arr[ref_idx]), 1),
                    "today_pm25_max": round(float(r["weather"]["pm25_max"][ref_idx]), 1),
                    "today_o3_max": round(float(r["weather"]["o3_max"][ref_idx]), 1),
                    "today_solar_mj": round(float(r["weather"]["solar_mj"][ref_idx]), 1),
                    "today_ed_urgent_pct": round(float(r["ed_urgent_pct"][ref_idx]), 1),
                    "today_phenom_code": int(r["weather"]["phenom_code"][ref_idx]),
                    "today_phenom_label": HEAT_PHENOMENON_LABELS.get(int(r["weather"]["phenom_code"][ref_idx]), "Rotina"),
                    "today_pred_deaths": round(float(r["pred_deaths"][ref_idx]), 1),
                    "today_baseline_deaths": round(float(r["baseline"][ref_idx]), 1),
                    "today_excess_deaths": round(float(r["pred_excess"][ref_idx]), 2),
                    "peak_therma_9d": round(peak_therma_9d, 1),
                    "peak_level_9d": therma_to_level(peak_therma_9d),
                    "peak_therma_14d": round(peak_therma_14d, 1),
                    "peak_level_14d": therma_to_level(peak_therma_14d),
                    "peak_date_14d": peak_date_14d,
                },
                "window_series": {
                    "therma": np.round(r["therma"][sl], 1).tolist(),
                    "therma_75p": np.round(p75[sl], 1).tolist(),
                    "therma_65p": np.round(p65[sl], 1).tolist(),
                    "therma_heat": np.round(pcal[sl], 1).tolist(),
                    "prob_excess_15pct": np.round(p15[sl], 1).tolist(),
                    "deaths_obs": obs_cons[sl],
                    "deaths_provisional": obs_prov[sl],
                    "baseline": np.round(r["baseline"][sl], 2).tolist(),
                    "pred_deaths": np.round(r["pred_deaths"][sl], 2).tolist(),
                    "pred_lo": np.round(r["pred_lo"][sl], 2).tolist(),
                    "pred_hi": np.round(r["pred_hi"][sl], 2).tolist(),
                    "excess_heat_day": np.round(r["excess_heat_day"][sl], 2).tolist(),
                    "excess_night_acclim": np.round(r["excess_night_acclim"][sl], 2).tolist(),
                    "excess_wildfire_o3": np.round(r["excess_wildfire_o3"][sl], 2).tolist(),
                    "excess_ed": np.round(r["excess_ed"][sl], 2).tolist(),
                    "harvesting_relief": np.round(r["harvesting_relief"][sl], 2).tolist(),
                    "tmax_c": np.round(r["weather"]["tmax_c"][sl], 1).tolist(),
                    "tmin_c": np.round(r["weather"]["tmin_c"][sl], 1).tolist(),
                    "twb_max_c": np.round(r["weather"]["twb_max_c"][sl], 1).tolist(),
                    "hi_max_c": np.round(r["weather"]["hi_max_c"][sl], 1).tolist(),
                    "pm25_max": np.round(r["weather"]["pm25_max"][sl], 1).tolist(),
                    "o3_max": np.round(r["weather"]["o3_max"][sl], 1).tolist(),
                    "phenom_code": r["weather"]["phenom_code"][sl].tolist(),
                },
                "full_history": {
                    "therma": np.round(r["therma"], 1).tolist(),
                    "therma_75p": np.round(p75, 1).tolist(),
                    "therma_65p": np.round(p65, 1).tolist(),
                    "therma_heat": np.round(pcal, 1).tolist(),
                    "prob_excess_15pct": np.round(p15, 1).tolist(),
                    "deaths_obs": obs_cons,
                    "baseline": np.round(r["baseline"], 1).tolist(),
                    "pred_deaths": np.round(r["pred_deaths"], 1).tolist(),
                    "tmax_c": np.round(r["weather"]["tmax_c"], 1).tolist(),
                    "tmin_c": np.round(r["weather"]["tmin_c"], 1).tolist(),
                },
            }
        return packed

    seasons = sorted({s for s in (assign_summer_season(d) for d in dates) if s is not None and s >= "2014"})
    payload = {
        "generated_at": state["generated_at"],
        "today_date": state["today_date"],
        "today_idx": state["today_idx"],
        "ref_idx": ref_idx,
        "provisional_cutoff_date": state.get("provisional_cutoff_date", ""),
        "dates": dates,
        "is_forecast": state["is_forecast"],
        "win_start": win_start,
        "win_end": win_end,
        "win_dates": state["win_dates"],
        "seasons": seasons,
        "national_therma_mean": state["national_therma_mean"],
        "uls": _pack_region_dict(state["uls"]),
        "districts": _pack_region_dict(state["districts"]),
        "municipalities": state["municipalities"],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path
