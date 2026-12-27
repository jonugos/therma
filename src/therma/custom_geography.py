"""Turnkey practitioner API for deploying THERMA v1.0.0 on ANY custom geography worldwide.

Supports three operational modes using the lightweight tracked global reference prior
(data/cache/therma_v10_reference_prior.json) plus open zero-key NASA POWER daily history
and Open-Meteo 14-day NWP forecasts:
  1. mode='daily'       : Local daily mortality CSV (date,deaths) -> NB2 IRLS shrunk via mvmeta BLUP
  2. mode='weekly'      : Local weekly mortality CSV (iso_week,deaths) -> Basagana-Ballester daily-summed
                          IRLS shrunk via mvmeta BLUP -> DAILY-resolved 14-day probabilistic forecast
  3. mode='unmonitored' : Zero mortality records; coordinates + demographic/economic/urban metadata ->
                          6D mvmeta spatial meta-prediction with Mahalanobis distance domain check (D_M <= 3.5)
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from therma.config import DATA_CACHE_DIR
from therma.models.discrete_nb2_scoring import (
    estimate_nb2_dispersion_phi,
    nb2_prediction_intervals,
    nb2_surge_probability_eb,
)
from therma.models.dlnm_blup import (
    build_daily_biophysical_cross_basis,
    estimate_empirical_mmt_cohort,
    fit_daily_irls_nb2,
    fit_weekly_basagana_ballester_irls,
    predict_out_of_sample_meta,
)
from therma.models.global_multiscale import compute_stull_wet_bulb_c

DEFAULT_PRIOR_PATH = DATA_CACHE_DIR / "therma_v10_reference_prior.json"
NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
OPENMETEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


def load_reference_prior(prior_path: Optional[Path] = None) -> Dict[str, Any]:
    p = Path(prior_path) if prior_path else DEFAULT_PRIOR_PATH
    if not p.exists():
        raise FileNotFoundError(
            f"Reference prior not found at {p}. Run scripts/09_validate_global_multiscale.py first."
        )
    return json.loads(p.read_text(encoding="utf-8"))


def fetch_custom_weather_and_forecast(
    lat: float,
    lon: float,
    start_ymd: str = "20000101",
    end_ymd: str = "20261220",
    forecast_days: int = 14,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch zero-key historical daily meteorology (NASA POWER) and live 14-day NWP forecast (Open-Meteo)."""
    r_np = requests.get(
        NASA_POWER_URL,
        params={
            "parameters": "T2M,T2M_MAX,T2M_MIN,RH2M,T2MDEW,WS10M,ALLSKY_SFC_SW_DWN",
            "community": "SB",
            "longitude": round(float(lon), 3),
            "latitude": round(float(lat), 3),
            "start": start_ymd,
            "end": end_ymd,
            "format": "JSON",
        },
        timeout=35,
    )
    r_np.raise_for_status()
    prm = (r_np.json().get("properties") or {}).get("parameter") or {}
    t2m = prm.get("T2M") or {}
    dates_raw = sorted(t2m.keys())
    hist = pd.DataFrame({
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
        hist.loc[hist[c] < -900.0, c] = np.nan
    hist = hist.dropna(subset=["tavg", "tmax", "tmin"]).sort_values("date").reset_index(drop=True)

    fcst = pd.DataFrame()
    try:
        r_fc = requests.get(
            OPENMETEO_FORECAST_URL,
            params={
                "latitude": round(float(lat), 3),
                "longitude": round(float(lon), 3),
                "daily": "temperature_2m_mean,temperature_2m_max,temperature_2m_min,dew_point_2m_mean,wind_speed_10m_max,shortwave_radiation_sum",
                "past_days": 30,
                "forecast_days": int(forecast_days),
                "timezone": "UTC",
            },
            timeout=25,
        )
        if r_fc.status_code == 200:
            jd = (r_fc.json().get("daily") or {})
            if jd.get("time"):
                fcst = pd.DataFrame({
                    "date": jd["time"],
                    "tavg": pd.to_numeric(pd.Series(jd.get("temperature_2m_mean")), errors="coerce"),
                    "tmax": pd.to_numeric(pd.Series(jd.get("temperature_2m_max")), errors="coerce"),
                    "tmin": pd.to_numeric(pd.Series(jd.get("temperature_2m_min")), errors="coerce"),
                    "t2mdew": pd.to_numeric(pd.Series(jd.get("dew_point_2m_mean")), errors="coerce"),
                    "wspd": pd.to_numeric(pd.Series(jd.get("wind_speed_10m_max")), errors="coerce").fillna(10.0),
                    "solar_mj": pd.to_numeric(pd.Series(jd.get("shortwave_radiation_sum")), errors="coerce").fillna(20.0),
                })
                fcst["rh2m"] = np.clip(
                    100.0 * np.exp((17.67 * fcst["t2mdew"].fillna(fcst["tmin"])) / (fcst["t2mdew"].fillna(fcst["tmin"]) + 243.5))
                    / np.maximum(np.exp((17.67 * fcst["tmax"]) / (fcst["tmax"] + 243.5)), 1e-4),
                    5.0, 100.0,
                )
    except Exception:
        fcst = pd.DataFrame()
    return hist, fcst


def _enrich_twb(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    tx = out["tmax"].to_numpy(dtype=float)
    tn = out["tmin"].to_numpy(dtype=float)
    td = out["t2mdew"].to_numpy(dtype=float) if "t2mdew" in out.columns else (tn - 2.0)
    td = np.where(np.isfinite(td), td, tn - 2.0)
    ea = 6.112 * np.exp((17.67 * td) / np.maximum(td + 243.5, 50.0))
    es_tx = np.maximum(6.112 * np.exp((17.67 * tx) / (tx + 243.5)), 0.1)
    rh_tx = np.clip(100.0 * ea / es_tx, 5.0, 100.0)
    out["t2mdew"] = td
    out["rh_peak"] = rh_tx
    out["twb_max"] = compute_stull_wet_bulb_c(tx, rh_tx)
    if "solar_mj" not in out.columns:
        out["solar_mj"] = 20.0
    out["solar_mj"] = pd.to_numeric(out["solar_mj"], errors="coerce").fillna(20.0)
    if "wspd" not in out.columns:
        out["wspd"] = 10.0
    out["wspd"] = pd.to_numeric(out["wspd"], errors="coerce").fillna(10.0)
    return out


def _warm_mask(dt: pd.DatetimeIndex, lat: float) -> np.ndarray:
    m = dt.month.to_numpy()
    if lat >= 15.0:
        return (m >= 5) & (m <= 9)
    if lat <= -15.0:
        return (m >= 11) | (m <= 3)
    return np.ones(len(dt), dtype=bool)


def _early_mask(dt: pd.DatetimeIndex, lat: float) -> np.ndarray:
    m = dt.month.to_numpy()
    if lat >= 15.0:
        return (m >= 4) & (m <= 6)
    if lat <= -15.0:
        return (m >= 10) & (m <= 12)
    return np.zeros(len(dt), dtype=bool)


def _harmonic_baseline(dt: pd.DatetimeIndex, y: np.ndarray, is_daily: bool) -> np.ndarray:
    t_yr = (dt.year.to_numpy(dtype=float) - 2020.0) + dt.dayofyear.to_numpy(dtype=float) / 365.25
    w = 2.0 * math.pi * t_yr
    cols = [np.ones(len(dt)), t_yr, np.sin(w), np.cos(w), np.sin(2.0 * w), np.cos(2.0 * w)]
    if is_daily:
        for d in range(1, 7):
            cols.append((dt.dayofweek.to_numpy() == d).astype(float))
    H = np.column_stack(cols)
    ok = np.isfinite(y) & (y >= 0.0)
    P = np.diag([1e-6, 1.5] + [0.05] * (H.shape[1] - 2))
    beta = np.linalg.lstsq(H[ok].T @ H[ok] + P, H[ok].T @ y[ok], rcond=None)[0]
    return np.maximum(0.5, H @ beta)


def _alert_level(rr: float, surge_prob: float) -> str:
    if rr >= 1.25 or surge_prob >= 0.65:
        return "Level 3 - Critical"
    if rr >= 1.12 or surge_prob >= 0.40:
        return "Level 2 - Elevated"
    if rr >= 1.05 or surge_prob >= 0.20:
        return "Level 1 - Moderate"
    return "Level 0 - Low"


def run_custom_geography_forecast(
    mode: str,
    lat: float,
    lon: float,
    weather_history_df: pd.DataFrame,
    weather_forecast_df: Optional[pd.DataFrame] = None,
    mortality_df: Optional[pd.DataFrame] = None,
    elderly_pct: float = 18.0,
    gdp_ppp_pc: float = 35000.0,
    urban_pop: float = 500000.0,
    prior_path: Optional[Path] = None,
    region_name: str = "Custom Region",
) -> Dict[str, Any]:
    """Run THERMA v1.0.0 in daily, weekly (Basagana-Ballester -> daily), or unmonitored mode."""
    mode = mode.strip().lower()
    if mode not in ("daily", "weekly", "unmonitored"):
        raise ValueError(f"Unsupported mode '{mode}'. Choose 'daily', 'weekly', or 'unmonitored'.")

    prior = load_reference_prior(prior_path)
    hist = _enrich_twb(weather_history_df.sort_values("date").drop_duplicates("date").reset_index(drop=True))
    if weather_forecast_df is not None and not weather_forecast_df.empty:
        fcst_e = _enrich_twb(weather_forecast_df.sort_values("date").drop_duplicates("date").reset_index(drop=True))
        max_h = str(hist["date"].max())
        fc_tail = fcst_e[fcst_e["date"] > max_h].copy()
        n_fc_days = len(fc_tail)
        wx_all = pd.concat([hist, fc_tail], ignore_index=True).sort_values("date").drop_duplicates("date").reset_index(drop=True)
    else:
        n_fc_days = min(14, len(hist))
        wx_all = hist.copy()

    dt_all = pd.DatetimeIndex(pd.to_datetime(wx_all["date"]))
    warm_h = _warm_mask(dt_all, lat) & (dt_all <= pd.Timestamp(str(hist["date"].max())))
    if int(warm_h.sum()) < 30:
        warm_h = dt_all <= pd.Timestamp(str(hist["date"].max()))

    warm_tmean = float(np.nanmean(wx_all.loc[warm_h, "tavg"]))
    warm_dtr = float(np.nanmean(np.maximum(0.0, wx_all.loc[warm_h, "tmax"] - wx_all.loc[warm_h, "tmin"])))
    warm_rh = float(np.nanmean(wx_all.loc[warm_h, "rh_peak"]))

    # Construct standardized 6D structural meta-predictor vector matching reference prior
    raw_z = np.array([
        warm_tmean,
        warm_dtr,
        warm_rh,
        float(elderly_pct),
        math.log10(max(float(gdp_ppp_pc), 500.0)),
        math.log10(max(float(urban_pop), 1000.0)),
    ], dtype=float)
    z_mu = np.asarray(prior["meta_mean"], dtype=float)
    z_sd = np.maximum(np.asarray(prior["meta_sd"], dtype=float), 1e-4)
    z_std = (raw_z - z_mu) / z_sd
    m_star = np.concatenate([[1.0], z_std])

    mv_fit = {
        "Gamma": np.asarray(prior["Gamma"], dtype=float),
        "Psi": np.asarray(prior["Psi"], dtype=float),
        "cov_gamma": np.asarray(prior["cov_gamma"], dtype=float),
    }
    cov_z_inv = np.asarray(prior["cov_z_inv"], dtype=float)
    d_m = float(np.sqrt(max(0.0, float(z_std @ cov_z_inv @ z_std))))
    theta_prior, V_prior, _ = predict_out_of_sample_meta(
        mv_fit, m_star, np.vstack([np.ones((2, 1)), np.zeros((2, 1))]) if False else np.zeros((2, len(m_star)))
    )
    theta_prior = np.maximum(0.0, theta_prior)
    domain_status = "IN_DOMAIN" if d_m <= 3.5 else "EXTRAPOLATION_CAUTION"

    mmt_est = float(prior["mmt_ols_intercept"] + prior["mmt_ols_slope"] * warm_tmean)
    phi_eff = float(prior.get("default_phi_nb2", 45.0))
    theta_use = theta_prior.copy()
    Sigma_use = V_prior.copy()
    base_all = np.full(len(wx_all), 100.0, dtype=float)

    if mode in ("daily", "weekly"):
        if mortality_df is None or mortality_df.empty:
            raise ValueError(f"mode='{mode}' requires mortality_df.")
        mdf = mortality_df.copy()
        if mode == "daily":
            mdf["date"] = pd.to_datetime(mdf["date"]).dt.strftime("%Y-%m-%d")
            mdf["deaths"] = pd.to_numeric(mdf["deaths"], errors="coerce")
            mrg = wx_all.merge(mdf[["date", "deaths"]].drop_duplicates("date"), on="date", how="left")
            y_d = mrg["deaths"].to_numpy(dtype=float)
            ok_d = np.isfinite(y_d)
            if int(ok_d.sum()) >= 60:
                base_all = _harmonic_baseline(dt_all, y_d, is_daily=True)
                mmt_map = estimate_empirical_mmt_cohort(
                    {
                        "CUSTOM": {
                            "resolution": "daily",
                            "lat": float(lat),
                            "tavg_daily": wx_all["tavg"].to_numpy(float),
                            "dates_daily": dt_all,
                            "y_period": y_d,
                            "b_period": base_all,
                            "dates_period": dt_all,
                            "warm_tmean_c": warm_tmean,
                            "elderly_pct": float(elderly_pct),
                        }
                    },
                    train_cutoff="2100-01-01",
                )
                if "CUSTOM" in mmt_map:
                    mmt_est = float(mmt_map["CUSTOM"]["mmt_c"])
                X_d, _ = build_daily_biophysical_cross_basis(
                    wx_all["tavg"].to_numpy(float), wx_all["tmax"].to_numpy(float),
                    wx_all["tmin"].to_numpy(float), wx_all["twb_max"].to_numpy(float),
                    mmt_est, warm_h, _early_mask(dt_all, lat),
                    t2mdew=wx_all["t2mdew"].to_numpy(float),
                    solar_mj=wx_all["solar_mj"].to_numpy(float),
                    wspd_kmh=wx_all["wspd"].to_numpy(float),
                )
                fit_m = ok_d & _warm_mask(dt_all, lat)
                if int(fit_m.sum()) < 40:
                    fit_m = ok_d
                w_sc = max(float(np.mean(base_all[fit_m] / (1.0 + base_all[fit_m] / 60.0))), 1.0)
                th_loc, V_loc, phi_loc = fit_daily_irls_nb2(
                    X_d[fit_m], y_d[fit_m], base_all[fit_m],
                    ridge_lambda=w_sc * np.array([1.0, 1.8, 2.0, 2.4, 2.6, 3.2]),
                    nonneg_mask=np.ones(6, dtype=bool), n_iter=7,
                )
                # Equation (6) Empirical-Bayes BLUP shrinkage toward 6D global reference prior
                Psi = mv_fit["Psi"]
                W_shr = Psi @ np.linalg.pinv(V_loc + Psi + 1e-6 * np.eye(6))
                theta_use = np.maximum(0.0, theta_prior + W_shr @ (th_loc - theta_prior))
                Sigma_use = Psi - W_shr @ Psi
                phi_eff = max(float(phi_loc), 1.5)
        else:
            # Weekly mode -> Basagana-Ballester daily-summed IRLS -> DAILY forecast!
            if "iso_week" in mdf.columns:
                tk_col = "iso_week"
            else:
                dt_m = pd.to_datetime(mdf["date"])
                iso_m = dt_m.dt.isocalendar()
                mdf["iso_week"] = [f"{int(yr):04d}-W{int(wk):02d}" for yr, wk in zip(iso_m["year"], iso_m["week"])]
                tk_col = "iso_week"
            mdf["deaths"] = pd.to_numeric(mdf["deaths"], errors="coerce")
            w_map = dict(zip(mdf[tk_col].astype(str), mdf["deaths"].to_numpy(dtype=float)))
            iso_a = dt_all.isocalendar()
            tk_all = np.array([f"{int(yr):04d}-W{int(wk):02d}" for yr, wk in zip(iso_a["year"], iso_a["week"])])
            tmp = pd.DataFrame({"tk": tk_all, "idx": np.arange(len(dt_all)), "dt": dt_all})
            wk_idxs, wk_vals, wk_ys, wk_dts = [], [], [], []
            for tk, grp in tmp.groupby("tk", sort=True):
                if tk not in w_map or not np.isfinite(w_map[tk]) or len(grp) < 4:
                    continue
                ii = grp["idx"].to_numpy(dtype=int)[:7]
                ri = np.zeros(7, dtype=int); rv = np.zeros(7, dtype=float)
                ri[: len(ii)] = ii; rv[: len(ii)] = 1.0
                wk_idxs.append(ri); wk_vals.append(rv)
                wk_ys.append(float(w_map[tk])); wk_dts.append(grp["dt"].iloc[0])
            if len(wk_ys) >= 24:
                wk_idx_m = np.vstack(wk_idxs); wk_val_m = np.vstack(wk_vals)
                wk_y_a = np.asarray(wk_ys, dtype=float); wk_dt_i = pd.DatetimeIndex(wk_dts)
                b_wk = _harmonic_baseline(wk_dt_i, wk_y_a, is_daily=False)
                # Map weekly baseline smoothly to daily scale (divide by 7)
                base_all = np.full(len(wx_all), float(np.median(b_wk) / 7.0), dtype=float)
                X_d, _ = build_daily_biophysical_cross_basis(
                    wx_all["tavg"].to_numpy(float), wx_all["tmax"].to_numpy(float),
                    wx_all["tmin"].to_numpy(float), wx_all["twb_max"].to_numpy(float),
                    mmt_est, warm_h, _early_mask(dt_all, lat),
                    t2mdew=wx_all["t2mdew"].to_numpy(float),
                    solar_mj=wx_all["solar_mj"].to_numpy(float),
                    wspd_kmh=wx_all["wspd"].to_numpy(float),
                )
                b_2d = (b_wk / np.maximum(np.sum(wk_val_m, axis=1), 1.0))[:, None] * wk_val_m
                w_sc = max(float(np.mean(b_wk / (1.0 + b_wk / 80.0))), 1.0)
                th_loc, V_loc, phi_loc = fit_weekly_basagana_ballester_irls(
                    X_d[wk_idx_m], b_2d, wk_val_m, wk_y_a,
                    ridge_lambda=w_sc * np.array([1.2, 2.0, 2.6, 3.2, 3.4, 4.0]),
                    nonneg_mask=np.ones(6, dtype=bool), n_iter=7,
                )
                Psi = mv_fit["Psi"]
                W_shr = Psi @ np.linalg.pinv(V_loc + Psi + 1e-6 * np.eye(6))
                theta_use = np.maximum(0.0, theta_prior + W_shr @ (th_loc - theta_prior))
                Sigma_use = Psi - W_shr @ Psi
                phi_eff = max(float(phi_loc) / 7.0, 1.5)

    X_all, cb_meta = build_daily_biophysical_cross_basis(
        wx_all["tavg"].to_numpy(float), wx_all["tmax"].to_numpy(float),
        wx_all["tmin"].to_numpy(float), wx_all["twb_max"].to_numpy(float),
        mmt_est, warm_h, _early_mask(dt_all, lat),
        t2mdew=wx_all["t2mdew"].to_numpy(float),
        solar_mj=wx_all["solar_mj"].to_numpy(float),
        wspd_kmh=wx_all["wspd"].to_numpy(float),
    )

    sl = slice(len(wx_all) - n_fc_days, len(wx_all))
    eta = np.clip(X_all[sl] @ theta_use, -0.35, 1.35)
    rr = np.exp(eta)
    bt = base_all[sl]
    mu = np.maximum(0.5, bt * rr)
    var_epi = np.maximum(0.0, np.einsum("np,pq,nq->n", X_all[sl], Sigma_use, X_all[sl]))
    ph_arr = 1.0 / np.maximum(1.0 / max(phi_eff, 1.0) + var_epi, 1e-4)
    pis = nb2_prediction_intervals(mu, ph_arr)
    p_surge = nb2_surge_probability_eb(bt, eta, ph_arr, rho_eb=0.75, thresh_rel=0.15)

    rows: List[Dict[str, Any]] = []
    dates_sl = wx_all["date"].iloc[sl].tolist()
    tx_sl = wx_all["tmax"].iloc[sl].to_numpy(float)
    tn_sl = wx_all["tmin"].iloc[sl].to_numpy(float)
    twb_sl = wx_all["twb_max"].iloc[sl].to_numpy(float)
    for j in range(len(dates_sl)):
        row = {
            "date": str(dates_sl[j]),
            "tmax_c": round(float(tx_sl[j]), 1),
            "tmin_c": round(float(tn_sl[j]), 1),
            "twb_max_c": round(float(twb_sl[j]), 1),
            "rr": round(float(rr[j]), 4),
            "surge_prob_15pct": round(float(p_surge[j]), 3),
            "alert_level": _alert_level(float(rr[j]), float(p_surge[j])),
        }
        if mode != "unmonitored":
            row["baseline_deaths"] = round(float(bt[j]), 1)
            row["expected_deaths"] = round(float(mu[j]), 1)
            row["excess_deaths"] = round(float(mu[j] - bt[j]), 1)
            row["pi95_lo"] = round(float(pis["95"][0][j]), 1)
            row["pi95_hi"] = round(float(pis["95"][1][j]), 1)
        rows.append(row)

    return {
        "region_name": region_name,
        "mode": mode,
        "lat": round(float(lat), 3),
        "lon": round(float(lon), 3),
        "mmt_c": round(mmt_est, 2),
        "mahalanobis_distance_6d": round(d_m, 3),
        "domain_status": domain_status,
        "theta_blup": [round(float(x), 5) for x in theta_use],
        "cross_basis_thresholds": {k: v for k, v in cb_meta.items() if not k.startswith("orth_")},
        "forecast_days": rows,
    }
