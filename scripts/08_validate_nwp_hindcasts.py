"""True archived operational NWP forecast hindcast validation (D+0..D+7) & clinical-feed outage audit for THERMA v1.0.0.

Evaluates frozen < 2022-05-01 THERMA v1.0.0 models on archived ECMWF IFS 0.25 deg runs across 3 operational summers
(2024, 2025, 2026: May 1 - Sep 30, n = 459 summer days, 41 ULS) with exact lag-stitched causal design matrices.
"""

import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from therma.config import DATA_CACHE_DIR, MACRO_TO_SNS_REGION, pt_sort_key
from therma.data.db import get_connection, utc_now_iso
from therma.data.nwp_hindcast import sync_nwp_hindcasts
from therma.data.weather_nwp import compute_noaa_heat_index_c, compute_stull_wet_bulb_c
from therma.learning.self_improver import AUDIT_REPORT_PATH
from therma.models.scoring_and_dca import (
    compute_crpss,
    compute_decision_curve_net_benefit,
    compute_reliability_bins,
    compute_winkler_skill,
    diebold_mariano_hac_pvalue,
    moving_block_bootstrap_auc_ci,
    moving_block_bootstrap_skill_ci,
)
from therma.models.daily_clinical_dlnm import (
    _build_lag_block,
    _calibrate_excess15_probability,
    _compute_causal_ar_offset,
    compute_causal_acclimatization_delta,
    compute_ipma_station_bias,
    compute_therma_score,
    detect_provisional_sico_mask,
    downscale_region_vulnerable_exposure,
    fit_mainland_national_prior,
    fit_serfling_and_dlnm,
    load_air_quality_pivots,
    load_national_metadata,
    load_regional_ed_series,
    load_synoptic_weather_pivots,
    precompute_dlnm_fold,
    solve_precomputed_dlnm,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

OUT_PATH = DATA_CACHE_DIR / "nwp_hindcast_validation.json"


def _rmse(y: np.ndarray, p: np.ndarray) -> float:
    d = y - p
    return float(math.sqrt(float(np.mean(d * d))))


def _project_causal(arr: np.ndarray, lead_k: int, phi: float) -> np.ndarray:
    """Project an air-quality or clinical ED series causally from t - lead_k - 1 via AR(1) damping."""
    if lead_k <= 0:
        return arr.copy()
    n = len(arr)
    out = np.zeros(n, dtype=float)
    shift = lead_k + 1
    if shift < n:
        out[shift:] = arr[:-shift] * (phi ** shift)
        out[:shift] = arr[0] * (phi ** shift)
    return out


def _build_lag_block_nwp(
    obs_arr: np.ndarray,
    lead_map: Dict[int, np.ndarray],
    lag_start: int,
    lag_end: int,
    lead_k: int,
) -> np.ndarray:
    """Strictly causal distributed lag average at forecast lead_k:
    lags >= lead_k come from observed history; lags < lead_k come from archived ECMWF IFS run at lead (lead_k - lag).
    """
    n = len(obs_arr)
    acc = np.zeros(n, dtype=float)
    cnt = lag_end - lag_start + 1
    for lag in range(lag_start, lag_end + 1):
        src = obs_arr if (lead_k <= 0 or lag >= lead_k) else lead_map[min(max(lead_k - lag, 1), 7)]
        if lag == 0:
            acc += src
        else:
            acc[lag:] += src[:-lag]
            acc[:lag] += src[0]
    return acc / float(cnt)


def _build_tent_lag_basis_nwp(
    obs_arr: np.ndarray,
    lead_map: Dict[int, np.ndarray],
    knots: Tuple[int, ...],
    lead_k: int,
) -> List[np.ndarray]:
    n = len(obs_arr)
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
    W = W / np.maximum(W.sum(axis=1, keepdims=True), 1.0)

    out: List[np.ndarray] = []
    for j in range(m):
        acc = np.zeros(n, dtype=float)
        for lag in range(max_lag + 1):
            w_jl = W[j, lag]
            if w_jl <= 0.0:
                continue
            src = obs_arr if (lead_k <= 0 or lag >= lead_k) else lead_map[min(max(lead_k - lag, 1), 7)]
            if lag == 0:
                acc += w_jl * src
            else:
                acc[lag:] += w_jl * src[:-lag]
                acc[:lag] += w_jl * src[0]
        out.append(acc)
    return out


def _build_nwp_design_for_lead(
    w_obs: Dict[str, np.ndarray],
    w_leads: Dict[int, Dict[str, np.ndarray]],
    ed_obs: Dict[str, np.ndarray],
    months: np.ndarray,
    is_summer: np.ndarray,
    pre: Dict[str, Any],
    lead_k: int,
    is_island: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct exact causal Stage-2 THERMA design matrix X_k and cool-relief column W_cool_k for forecast lead_k."""
    p68_tx = pre["p68_tmax"]
    p75_tx = pre["p75_tmax"]
    p90_tx = pre["p90_tmax"]
    p97_tx = pre["p97_tmax"]
    p85_tn = pre["p85_tmin"]
    p75_twb = pre["p75_twb"]
    p75_hi = pre["p75_hi"]
    p70_sol = pre["p70_solar"]
    p85_pm = pre["p85_pm25"]
    p85_o3 = pre["p85_o3"]
    p50_sum = pre["p50_sum_tmax"]

    # Causal 30-day rolling mean from observed Tmean shifted strictly behind issue date
    tmean_roll30_obs = pd.Series(w_obs["tmean_c"]).shift(max(1, lead_k + 1)).rolling(30, min_periods=7).mean().bfill().to_numpy(dtype=float)

    def _t_series(w_d: Dict[str, np.ndarray], roll30_ref: np.ndarray) -> Dict[str, np.ndarray]:
        tx = w_d["tmax_c"]
        tn = w_d["tmin_c"]
        tm = w_d["tmean_c"]
        twb = w_d["twb_max_c"]
        hi = 0.5 * (w_d["hi_max_c"] + w_d["tapp_max_c"])
        sol = w_d["solar_mj"]
        h_mmt = np.maximum(0.0, tx - p68_tx)
        h_p75 = np.maximum(0.0, tx - p75_tx)
        h_p90 = np.maximum(0.0, tx - p90_tx)
        h_p97 = np.maximum(0.0, tx - p97_tx) ** 1.15
        spell3 = (pd.Series(h_p75).rolling(3, min_periods=1).mean().to_numpy(dtype=float) ** 1.20) / 2.5
        trop20 = np.maximum(0.0, tn - 20.0)
        eq24 = np.maximum(0.0, tn - 24.0) ** 1.20
        loc_n = np.maximum(0.0, tn - min(20.0, p85_tn))
        twb_e = np.maximum(0.0, twb - p75_twb)
        hi_e = np.maximum(0.0, hi - p75_hi)
        sol3 = pd.Series(sol).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
        rad = np.maximum(0.0, sol3 - p70_sol) * (tx > p75_tx).astype(float) / 4.0
        acclim_d = np.maximum(0.0, tm - roll30_ref)
        acclim_sh = np.maximum(0.0, acclim_d - 2.0) * (tx > p68_tx).astype(float)
        early_w = np.where((months == 4) | (months == 5) | (months == 6), 1.35, 1.0)
        acclim_syn = early_w * (acclim_d * h_p75) / 6.0
        cool_s = np.maximum(0.0, p50_sum - tx) * is_summer.astype(float)
        return {
            "h_mmt": h_mmt,
            "h_p75": h_p75,
            "h_p90": h_p90,
            "h_p97": h_p97,
            "spell3": spell3,
            "trop20": trop20,
            "eq24": eq24,
            "loc_n": loc_n,
            "twb_e": twb_e,
            "hi_e": hi_e,
            "rad": rad,
            "acclim_sh": acclim_sh,
            "acclim_syn": acclim_syn,
            "cool_s": cool_s,
        }

    roll30_exact = pd.Series(w_obs["tmean_c"]).shift(1).rolling(30, min_periods=7).mean().bfill().to_numpy(dtype=float)
    obs_f = _t_series(w_obs, roll30_exact if lead_k == 0 else tmean_roll30_obs)
    lead_f = {m: _t_series(w_leads[m], tmean_roll30_obs) for m in range(1, 8)}

    def _lmap(key: str) -> Dict[int, np.ndarray]:
        return {m: lead_f[m][key] for m in range(1, 8)}

    cols: List[np.ndarray] = []
    # 1. Daytime heat
    for key in ("h_mmt", "h_p75", "h_p90", "h_p97"):
        cols.extend(_build_tent_lag_basis_nwp(obs_f[key], _lmap(key), (0, 1, 2, 3, 5), lead_k))
    cols.append(_build_lag_block_nwp(obs_f["spell3"], _lmap("spell3"), 0, 2, lead_k))

    # 2. Tropical/Equatorial nights, humid heat, solar, acclimatization
    for key, ls, le in [
        ("trop20", 0, 2),
        ("trop20", 1, 4),
        ("eq24", 0, 2),
        ("loc_n", 0, 2),
        ("twb_e", 0, 2),
        ("hi_e", 0, 2),
        ("rad", 0, 3),
        ("acclim_sh", 0, 2),
        ("acclim_syn", 0, 2),
    ]:
        cols.append(_build_lag_block_nwp(obs_f[key], _lmap(key), ls, le, lead_k))

    # 3. Wildfire Smoke & Ozone (strictly causal AR(1) projection from t - lead_k - 1)
    pm25_c = _project_causal(w_obs.get("pm25_max", np.zeros_like(w_obs["tmax_c"])), lead_k, phi=0.78)
    o3_c = _project_causal(w_obs.get("o3_max", np.zeros_like(w_obs["tmax_c"])), lead_k, phi=0.78)
    pm25_exc = np.clip(pm25_c - p85_pm, 0.0, 140.0) / 12.0
    o3_exc = np.clip(o3_c - p85_o3, 0.0, 80.0) / 15.0
    cols.append(_build_lag_block(pm25_exc, 0, 2))
    cols.append(_build_lag_block(pm25_exc, 2, 5))
    cols.append(_build_lag_block(o3_exc, 0, 3))
    h75_0_2 = _build_lag_block_nwp(obs_f["h_p75"], _lmap("h_p75"), 0, 2, lead_k)
    cols.append((h75_0_2 / 3.0) * _build_lag_block(pm25_exc + 0.70 * o3_exc, 0, 2))

    # 4. 24/7 Hospital ED (strictly causal AR(1) projection from t - lead_k - 1; Mainland only)
    if not is_island:
        ed_v = _project_causal(np.maximum(0.0, ed_obs.get("ed_vol_z", np.zeros_like(w_obs["tmax_c"]))), lead_k, phi=0.88)
        ed_a = _project_causal(np.maximum(0.0, ed_obs.get("ed_acuity_z", np.zeros_like(w_obs["tmax_c"]))), lead_k, phi=0.90)
        cols.append(_build_lag_block(ed_v, 0, 2))
        cols.append(_build_lag_block(ed_a, 0, 2))
        cols.append(_build_lag_block(ed_a, 2, 4))
        cols.append((h75_0_2 / 3.5) * _build_lag_block(ed_v + ed_a, 0, 2))

    X_k = np.nan_to_num(np.column_stack(cols), nan=0.0, posinf=0.0, neginf=0.0)
    W_cool_k = np.nan_to_num(
        -_build_lag_block_nwp(obs_f["cool_s"], _lmap("cool_s"), 0, 4, lead_k).reshape(-1, 1),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    return X_k, W_cool_k


def load_nwp_lead_pivots(conn, weather_pivots: Dict[str, Any]) -> Tuple[Dict[int, Dict[str, Any]], np.ndarray]:
    """Build per-lead weather_pivots (lead 1..7) and causal humid-heat reconstruction without future lookahead."""
    dates = weather_pivots["dates"]
    anchors = weather_pivots["anchors"]
    df = pd.read_sql_query(
        """
        SELECT anchor, date, lead_days, tmin_c, tmax_c, tmean_c
        FROM nwp_hindcast_daily
        ORDER BY date, anchor
        """,
        conn,
    )
    if df.empty:
        raise RuntimeError("nwp_hindcast_daily is empty. Run sync_nwp_hindcasts first.")

    lead_pivots: Dict[int, Dict[str, Any]] = {}
    avail_mask = np.ones(len(dates), dtype=bool)
    obs_mats = weather_pivots["mats"]
    obs_rh_min = obs_mats["rh_min_pct"]
    obs_rh_mean = obs_mats["rh_mean_pct"]
    obs_solar = obs_mats["solar_mj"]

    for k in range(1, 8):
        sub = df[df["lead_days"] == k]
        mats_k = {col: obs_mats[col].copy() for col in obs_mats}
        for col in ["tmin_c", "tmax_c", "tmean_c"]:
            piv = sub.pivot(index="date", columns="anchor", values=col).reindex(index=dates, columns=anchors)
            if col == "tmax_c":
                has_k = piv.notna().mean(axis=1).to_numpy(dtype=float) >= 0.85
                avail_mask &= has_k
            arr_k = piv.to_numpy(dtype=float)
            mats_k[col] = np.where(np.isnan(arr_k), obs_mats[col], arr_k)

        # Strictly causal moisture & solar state shifted by (k + 1) days (zero future lookahead)
        sh = k + 1
        rh_min_c = np.vstack([np.repeat(obs_rh_min[:1], sh, axis=0), obs_rh_min[:-sh]])
        rh_mean_c = np.vstack([np.repeat(obs_rh_mean[:1], sh, axis=0), obs_rh_mean[:-sh]])
        sol_c = np.vstack([np.repeat(obs_solar[:1], sh, axis=0), obs_solar[:-sh]])
        es_mean_c = 6.112 * np.exp((17.67 * mats_k["tmean_c"]) / (mats_k["tmean_c"] + 243.5))
        es_max_c = 6.112 * np.exp((17.67 * mats_k["tmax_c"]) / (mats_k["tmax_c"] + 243.5))
        rh_pk_c = np.clip(100.0 * (rh_mean_c / 100.0) * (es_mean_c / np.maximum(es_max_c, 0.1)), 5.0, rh_mean_c)

        mats_k["rh_min_pct"] = rh_min_c
        mats_k["rh_mean_pct"] = rh_mean_c
        mats_k["solar_mj"] = sol_c
        mats_k["twb_max_c"] = compute_stull_wet_bulb_c(mats_k["tmax_c"], rh_pk_c)
        mats_k["hi_max_c"] = compute_noaa_heat_index_c(mats_k["tmax_c"], rh_pk_c)
        mats_k["tapp_max_c"] = mats_k["hi_max_c"]
        mats_k["tapp_mean_c"] = mats_k["tmean_c"]

        lead_pivots[k] = {
            "dates": dates,
            "anchors": anchors,
            "anchor_lats": weather_pivots["anchor_lats"],
            "anchor_lons": weather_pivots["anchor_lons"],
            "anchor_elevs": weather_pivots["anchor_elevs"],
            "is_forecast": weather_pivots["is_forecast"],
            "mats": mats_k,
        }
    return lead_pivots, avail_mask


def run_validation() -> Dict[str, Any]:
    conn = get_connection()
    try:
        sync_info = sync_nwp_hindcasts(conn, force=False)
        logger.info("NWP summer hindcast sync status: %s", sync_info)

        meta = load_national_metadata()
        weather_pivots = load_synoptic_weather_pivots(conn)
        dates = weather_pivots["dates"]
        dt = pd.to_datetime(dates)
        months = dt.month.to_numpy()
        is_summer = (months >= 5) & (months <= 9)

        lead_pivots, nwp_avail = load_nwp_lead_pivots(conn, weather_pivots)
        aq_pivots = load_air_quality_pivots(conn, dates)
        ed_by_reg = load_regional_ed_series(conn, dates)
        ipma_bias = compute_ipma_station_bias(conn, weather_pivots, meta["uls_41"])

        sico_uls_df = pd.read_sql_query("SELECT uls, date, deaths FROM sico_uls_daily", conn)
        uls_piv = sico_uls_df.pivot(index="date", columns="uls", values="deaths").reindex(dates)
        provisional_mask, _ = detect_provisional_sico_mask(dates, uls_piv)

        audit = json.loads(AUDIT_REPORT_PATH.read_text(encoding="utf-8")) if AUDIT_REPORT_PATH.exists() else {}
        per_uls_audit = audit.get("per_uls", {})

        outer_tr = dt < pd.Timestamp("2022-05-01")
        outer_te_full = (dt >= pd.Timestamp("2022-05-01")) & (dt <= pd.Timestamp("2026-09-30")) & is_summer & (~provisional_mask)
        nwp_eval_mask = (dt >= pd.Timestamp("2024-05-01")) & (dt <= pd.Timestamp("2026-09-30")) & is_summer & (~provisional_mask) & nwp_avail

        muns_by_uls: Dict[str, List[Dict[str, Any]]] = {}
        mun_by_name: Dict[str, Dict[str, Any]] = {}
        for m in meta["municipalities_308"]:
            muns_by_uls.setdefault(m["uls"], []).append(m)
            mun_by_name.setdefault(m["name"], m)
        for u_m in meta["uls_41"]:
            if not muns_by_uls.get(u_m["id"]):
                muns_by_uls[u_m["id"]] = [mun_by_name[mn] for mn in u_m.get("municipalities", []) if mn in mun_by_name]

        mun_cache_obs: Dict[str, Dict[str, np.ndarray]] = {}
        mun_cache_lead: Dict[int, Dict[str, Dict[str, np.ndarray]]] = {k: {} for k in range(1, 8)}

        nat_prior_outer = fit_mainland_national_prior(
            dates=dates,
            uls_piv=uls_piv,
            meta_uls_41=meta["uls_41"],
            weather_pivots=weather_pivots,
            aq_pivots=aq_pivots,
            ed_by_reg=ed_by_reg,
            train_mask=outer_tr & (~provisional_mask),
            provisional_mask=provisional_mask,
            mun_weather_cache=mun_cache_obs,
        )
        # True National Clinical-Portal Blackout Prior: BOTH local ULS and Mainland National Prior lose ED post-2022-05-01
        outage_global_mask = dt >= pd.Timestamp("2022-05-01")
        ed_by_reg_blackout = {
            reg: {
                **ed_d,
                "ed_vol_z": np.where(outage_global_mask, 0.0, ed_d["ed_vol_z"]),
                "ed_acuity_z": np.where(outage_global_mask, 0.0, ed_d["ed_acuity_z"]),
                "clinical_avail": np.where(outage_global_mask, False, ed_d["clinical_avail"]),
            }
            for reg, ed_d in ed_by_reg.items()
        }
        nat_prior_blackout = fit_mainland_national_prior(
            dates=dates,
            uls_piv=uls_piv,
            meta_uls_41=meta["uls_41"],
            weather_pivots=weather_pivots,
            aq_pivots=aq_pivots,
            ed_by_reg=ed_by_reg_blackout,
            train_mask=outer_tr & (~provisional_mask),
            provisional_mask=provisional_mask,
            mun_weather_cache=mun_cache_obs,
        )

        # Fit Mainland National Prior weights once so national prior is projected causally at each NWP lead k
        mainland_ids = [
            u["id"] for u in meta["uls_41"]
            if ("Madeira" not in u["id"]) and ("Açores" not in u["id"]) and (u["id"] in uls_piv.columns)
        ]
        nat_y = uls_piv[mainland_ids].sum(axis=1, min_count=10).to_numpy(dtype=float)
        mainland_muns = [m for m in meta["municipalities_308"] if m.get("district") not in ("Açores", "Madeira")]
        w_nat_obs = downscale_region_vulnerable_exposure(
            mainland_muns, 39.6, -8.4, 220.0, weather_pivots, bias_c=0.0, aq_pivots=aq_pivots, mun_weather_cache=mun_cache_obs
        )
        w_nat_leads = {
            k: downscale_region_vulnerable_exposure(
                mainland_muns, 39.6, -8.4, 220.0, lead_pivots[k], bias_c=0.0, aq_pivots=aq_pivots, mun_weather_cache=mun_cache_lead[k]
            )
            for k in range(1, 8)
        }
        ed_nat = ed_by_reg.get("Nacional", next(iter(ed_by_reg.values())))
        pre_nat = precompute_dlnm_fold(
            dates=dates, deaths=nat_y, w=w_nat_obs,
            train_mask=outer_tr & (~provisional_mask), provisional_mask=provisional_mask,
            ed_extra=ed_nat, is_island=False,
        )
        sol_nat = solve_precomputed_dlnm(pre_nat, ridge_lambda=15.0)
        bw_nat = sol_nat["bw_harv"]
        nat_denom = np.maximum(pre_nat["baseline"], 10.0)
        nat_prior_by_lead: Dict[int, np.ndarray] = {}
        for k in range(0, 8):
            Xk_n, Wck_n = _build_nwp_design_for_lead(w_nat_obs, w_nat_leads, ed_nat, months, is_summer, pre_nat, k, is_island=False)
            ep_k = Xk_n @ sol_nat["coef"]
            h1_k = -_build_lag_block(np.maximum(0.0, ep_k), 6, 12)
            h2_k = -_build_lag_block(np.maximum(0.0, ep_k), 13, 21)
            hr_k = np.column_stack([Wck_n, h1_k, h2_k]) @ bw_nat
            nat_prior_by_lead[k] = (ep_k + hr_k) / nat_denom

        eval_leads = [0, 1, 3, 5, 7]
        lead_metrics: Dict[int, Dict[str, List[float]]] = {
            k: {
                "rmse_base": [], "rmse_pred": [], "rmse_3d_base": [], "rmse_3d_pred": [],
                "auc": [], "pr_auc": [], "brier": [], "tmax_mae": [], "tmin_mae": [],
            }
            for k in eval_leads
        }
        nat_obs_sum = np.zeros(len(dates), dtype=float)
        nat_base_sum = np.zeros(len(dates), dtype=float)
        nat_pred_sum_by_lead = {k: np.zeros(len(dates), dtype=float) for k in eval_leads}

        outage_res = {"full_v10": [], "failover_v10": [], "true_blackout_v10": [], "naive_zero": [], "baseline": []}
        outage_auc = {"full_v10": [], "failover_v10": [], "true_blackout_v10": [], "naive_zero": []}
        crps_list_m, crps_list_b, wis_list_m, wis_list_b = [], [], [], []
        nat_full_pred_22_26 = np.zeros(len(dates), dtype=float)
        nat_calor_pred_22_26 = np.zeros(len(dates), dtype=float)
        nat_lo_22_26 = np.zeros(len(dates), dtype=float)
        nat_hi_22_26 = np.zeros(len(dates), dtype=float)
        nat_base_22_26 = np.zeros(len(dates), dtype=float)
        nat_obs_22_26 = np.zeros(len(dates), dtype=float)

        for u in sorted(meta["uls_41"], key=lambda x: pt_sort_key(x["name"])):
            uid = u["id"]
            if uid not in uls_piv.columns:
                continue
            is_island = ("Madeira" in uid) or ("Açores" in uid)
            deaths_arr = uls_piv[uid].to_numpy(dtype=float)
            valid = ~np.isnan(deaths_arr)
            macro = u["macro_region"]
            ed_d = ed_by_reg.get(MACRO_TO_SNS_REGION.get(macro, "Nacional"), ed_by_reg["Nacional"])
            bias_c = ipma_bias.get(uid, 0.0)
            w_obs = downscale_region_vulnerable_exposure(
                muns_by_uls.get(uid, []), u["lat"], u["lon"], u["elev_m"],
                weather_pivots, bias_c=bias_c, aq_pivots=aq_pivots, mun_weather_cache=mun_cache_obs,
            )
            w_leads = {
                k: downscale_region_vulnerable_exposure(
                    muns_by_uls.get(uid, []), u["lat"], u["lon"], u["elev_m"],
                    lead_pivots[k], bias_c=bias_c, aq_pivots=aq_pivots, mun_weather_cache=mun_cache_lead[k],
                )
                for k in range(1, 8)
            }

            ua = per_uls_audit.get(uid, {})
            u_lam = float(ua.get("chosen_lambda", 45.0))
            u_pw = 0.0 if is_island else float(ua.get("chosen_prior_weight", 0.25))
            u_ar = float(ua.get("chosen_ar_alpha", 0.20))
            e65 = float(u.get("elderly_pct", 23.0))
            e75 = float(u.get("elderly_75_pct", round(e65 * 0.485, 1)))

            pre = precompute_dlnm_fold(
                dates=dates, deaths=deaths_arr, w=w_obs,
                train_mask=outer_tr & valid & (~provisional_mask), provisional_mask=provisional_mask,
                ed_extra=ed_d, is_island=is_island,
            )
            sol = solve_precomputed_dlnm(pre, ridge_lambda=u_lam)
            bw = sol["bw_harv"]
            baseline = pre["baseline"]
            base_struct = pre["baseline_structural"]
            cal_mask = pre["tr_eff"] & pre["not_covid"] & pre["is_summer_m"]

            exc_prev_by_k: Dict[int, np.ndarray] = {}
            pred_by_k: Dict[int, np.ndarray] = {}
            for k in range(0, 8):
                Xk, Wck = _build_nwp_design_for_lead(w_obs, w_leads, ed_d, months, is_summer, pre, k, is_island=is_island)
                ep_k = Xk @ sol["coef"]
                h1_k = -_build_lag_block(np.maximum(0.0, ep_k), 6, 12)
                h2_k = -_build_lag_block(np.maximum(0.0, ep_k), 13, 21)
                hr_k = np.column_stack([Wck, h1_k, h2_k]) @ bw
                dlnm_k = ep_k + hr_k
                if u_pw > 0.0:
                    dlnm_k = (1.0 - u_pw) * dlnm_k + u_pw * (nat_prior_by_lead[k] * baseline)
                pred_base_k = np.maximum(0.1, base_struct + dlnm_k)
                ar_k = _compute_causal_ar_offset(
                    deaths_arr, pred_base_k, pre["cons_obs"] & pre["not_covid"],
                    ar_alpha=u_ar, ar_decay=0.80, lead_shift=k,
                )
                pred_by_k[k] = np.maximum(0.1, pred_base_k + ar_k)
                exc_prev_by_k[k] = dlnm_k + ar_k

            _, _, knots_tr = compute_therma_score(
                exc_prev_by_k[0], baseline, pre["sigma_r"], w_obs["tmax_c"], w_obs["tmin_c"],
                pre["p75_tmax"], pre["p90_tmax"], pre["p97_tmax"], w_obs["phenom_code"],
                elderly_75_pct=e75, cal_mask=cal_mask, use_forward_window=True, meteo_weight=0.08, p68_tmax=pre["p68_tmax"],
            )

            te_m = nwp_eval_mask & valid
            nat_obs_sum += np.where(valid, deaths_arr, 0.0)
            nat_base_sum += baseline
            obs_3d = pd.Series(deaths_arr).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
            base_3d = pd.Series(baseline).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
            rel3_obs = 100.0 * (obs_3d - base_3d) / np.maximum(base_3d, 0.8)
            y_bin_te = (rel3_obs[te_m] >= 15.0).astype(int)

            for k in eval_leads:
                e0 = exc_prev_by_k[k]
                kp = max(k - 1, 0) if k > 0 else 0
                kn = min(k + 1, 7) if k > 0 else 0
                e_prev = np.empty_like(e0)
                e_prev[1:] = exc_prev_by_k[kp][:-1]
                e_prev[0] = exc_prev_by_k[kp][0]
                e_next = np.empty_like(e0)
                e_next[:-1] = exc_prev_by_k[kn][1:]
                e_next[-1] = exc_prev_by_k[kn][-1]
                exc_3d_k = 0.25 * e_prev + 0.50 * e0 + 0.25 * e_next

                tmax_k = w_obs["tmax_c"] if k == 0 else w_leads[k]["tmax_c"]
                tmin_k = w_obs["tmin_c"] if k == 0 else w_leads[k]["tmin_c"]
                therma_k, _, _ = compute_therma_score(
                    exc_3d_k, baseline, pre["sigma_r"], tmax_k, tmin_k,
                    pre["p75_tmax"], pre["p90_tmax"], pre["p97_tmax"], w_obs["phenom_code"],
                    elderly_75_pct=e75, cal_mask=cal_mask, knots=knots_tr, use_forward_window=False,
                    meteo_weight=0.08, p68_tmax=pre["p68_tmax"],
                )
                prob_k = _calibrate_excess15_probability(therma_k, deaths_arr, baseline, cal_mask) / 100.0

                pk = pred_by_k[k]
                nat_pred_sum_by_lead[k] += pk
                pk_3d = pd.Series(pk).rolling(3, min_periods=1).mean().to_numpy(dtype=float)

                lead_metrics[k]["rmse_base"].append(_rmse(deaths_arr[te_m], baseline[te_m]))
                lead_metrics[k]["rmse_pred"].append(_rmse(deaths_arr[te_m], pk[te_m]))
                lead_metrics[k]["rmse_3d_base"].append(_rmse(obs_3d[te_m], base_3d[te_m]))
                lead_metrics[k]["rmse_3d_pred"].append(_rmse(obs_3d[te_m], pk_3d[te_m]))
                lead_metrics[k]["tmax_mae"].append(float(np.mean(np.abs(tmax_k[te_m] - w_obs["tmax_c"][te_m]))))
                lead_metrics[k]["tmin_mae"].append(float(np.mean(np.abs(tmin_k[te_m] - w_obs["tmin_c"][te_m]))))
                if 3 <= int(y_bin_te.sum()) <= len(y_bin_te) - 3:
                    lead_metrics[k]["auc"].append(float(roc_auc_score(y_bin_te, therma_k[te_m])))
                    lead_metrics[k]["pr_auc"].append(float(average_precision_score(y_bin_te, therma_k[te_m])))
                    lead_metrics[k]["brier"].append(float(brier_score_loss(y_bin_te, prob_k[te_m])))

            # Simulated clinical-feed API outage across all 5 holdout summers (2022 - 2026)
            te_full = outer_te_full & valid
            fit_full = fit_serfling_and_dlnm(
                dates=dates, deaths=deaths_arr, w=w_obs,
                train_mask=outer_tr & valid & (~provisional_mask), provisional_mask=provisional_mask,
                ridge_lambda=u_lam, ar_alpha=u_ar, elderly_pct=e65, elderly_75_pct=e75,
                ed_extra=ed_d, prior_weight=u_pw, national_prior_rel=nat_prior_outer,
                is_island=is_island, compute_multistrata=True,
            )
            outage_mask = dt >= pd.Timestamp("2022-05-01")
            ed_fail = {
                **ed_d,
                "ed_vol_z": np.where(outage_mask, 0.0, ed_d["ed_vol_z"]),
                "ed_acuity_z": np.where(outage_mask, 0.0, ed_d["ed_acuity_z"]),
                "clinical_avail": np.where(outage_mask, False, ed_d["clinical_avail"]),
            }
            ed_naive = {**ed_fail, "clinical_avail": np.ones(len(dates), dtype=bool)}
            fit_fail = fit_serfling_and_dlnm(
                dates=dates, deaths=deaths_arr, w=w_obs,
                train_mask=outer_tr & valid & (~provisional_mask), provisional_mask=provisional_mask,
                ridge_lambda=u_lam, ar_alpha=u_ar, elderly_pct=e65, elderly_75_pct=e75,
                ed_extra=ed_fail, prior_weight=u_pw, national_prior_rel=nat_prior_outer,
                is_island=is_island, compute_multistrata=False,
            )
            fit_blackout = fit_serfling_and_dlnm(
                dates=dates, deaths=deaths_arr, w=w_obs,
                train_mask=outer_tr & valid & (~provisional_mask), provisional_mask=provisional_mask,
                ridge_lambda=u_lam, ar_alpha=u_ar, elderly_pct=e65, elderly_75_pct=e75,
                ed_extra=ed_fail, prior_weight=u_pw, national_prior_rel=nat_prior_blackout,
                is_island=is_island, compute_multistrata=False,
            )
            fit_naive = fit_serfling_and_dlnm(
                dates=dates, deaths=deaths_arr, w=w_obs,
                train_mask=outer_tr & valid & (~provisional_mask), provisional_mask=provisional_mask,
                ridge_lambda=u_lam, ar_alpha=u_ar, elderly_pct=e65, elderly_75_pct=e75,
                ed_extra=ed_naive, prior_weight=u_pw, national_prior_rel=nat_prior_outer,
                is_island=is_island, compute_multistrata=False,
            )
            y_f = deaths_arr[te_full]
            b_f = fit_full["baseline"][te_full]
            p_f = fit_full["pred_deaths"][te_full]
            outage_res["baseline"].append(_rmse(y_f, b_f))
            outage_res["full_v10"].append(_rmse(y_f, p_f))
            outage_res["failover_v10"].append(_rmse(y_f, fit_fail["pred_deaths"][te_full]))
            outage_res["true_blackout_v10"].append(_rmse(y_f, fit_blackout["pred_deaths"][te_full]))
            outage_res["naive_zero"].append(_rmse(y_f, fit_naive["pred_deaths"][te_full]))

            # Proper scoring per ULS (CRPS & Winkler 95% Interval Score)
            sig_m_u = np.maximum((fit_full["pred_hi"][te_full] - fit_full["pred_lo"][te_full]) / (2.0 * 1.96), 0.5)
            tr_f_m = outer_tr & valid & is_summer & (~provisional_mask)
            phi_b_u = float(np.clip(np.mean(((deaths_arr[tr_f_m] - fit_full["baseline"][tr_f_m]) ** 2) / np.maximum(fit_full["baseline"][tr_f_m], 0.8)), 1.0, 12.0))
            sig_b_u = np.sqrt(np.maximum(phi_b_u * b_f, 0.5))
            cm_u, cb_u, _ = compute_crpss(y_f, p_f, sig_m_u, b_f, sig_b_u)
            wm_u, wb_u, _ = compute_winkler_skill(
                y_f, fit_full["pred_lo"][te_full], fit_full["pred_hi"][te_full],
                np.maximum(0.0, b_f - 1.96 * sig_b_u), b_f + 1.96 * sig_b_u,
            )
            crps_list_m.append(cm_u)
            crps_list_b.append(cb_u)
            wis_list_m.append(wm_u)
            wis_list_b.append(wb_u)

            nat_obs_22_26 += np.where(valid, deaths_arr, 0.0)
            nat_base_22_26 += fit_full["baseline"]
            nat_full_pred_22_26 += fit_full["pred_deaths"]
            nat_calor_pred_22_26 += np.maximum(0.1, fit_full["baseline"] + fit_full["pure_heat_excess"])
            nat_lo_22_26 += fit_full["pred_lo"]
            nat_hi_22_26 += fit_full["pred_hi"]

            y_bin_f = (rel3_obs[te_full] >= 15.0).astype(int)
            if 3 <= int(y_bin_f.sum()) <= len(y_bin_f) - 3:
                outage_auc["full_v10"].append(float(roc_auc_score(y_bin_f, fit_full["therma"][te_full])))
                outage_auc["failover_v10"].append(float(roc_auc_score(y_bin_f, fit_fail["therma"][te_full])))
                outage_auc["true_blackout_v10"].append(float(roc_auc_score(y_bin_f, fit_blackout["therma"][te_full])))
                outage_auc["naive_zero"].append(float(roc_auc_score(y_bin_f, fit_naive["therma"][te_full])))

        n_eval_days = int(nwp_eval_mask.sum())
        nat_obs_3d = pd.Series(nat_obs_sum).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
        nat_base_3d = pd.Series(nat_base_sum).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
        nat_y_bin = ((100.0 * (nat_obs_3d[nwp_eval_mask] - nat_base_3d[nwp_eval_mask]) / np.maximum(nat_base_3d[nwp_eval_mask], 1.0)) >= 15.0).astype(int)

        by_lead_summary = {}
        for k in eval_leads:
            m = lead_metrics[k]
            rb = float(np.mean(m["rmse_base"]))
            rp = float(np.mean(m["rmse_pred"]))
            r3b = float(np.mean(m["rmse_3d_base"]))
            r3p = float(np.mean(m["rmse_3d_pred"]))
            np_k = nat_pred_sum_by_lead[k]
            np_k3 = pd.Series(np_k).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
            nat_exc_k = 100.0 * (np_k3[nwp_eval_mask] - nat_base_3d[nwp_eval_mask]) / np.maximum(nat_base_3d[nwp_eval_mask], 1.0)
            nat_auc = float(roc_auc_score(nat_y_bin, nat_exc_k)) if 3 <= int(nat_y_bin.sum()) <= len(nat_y_bin) - 3 else None
            nat_pr = float(average_precision_score(nat_y_bin, nat_exc_k)) if nat_auc is not None else None
            nat_rmse_b = _rmse(nat_obs_sum[nwp_eval_mask], nat_base_sum[nwp_eval_mask])
            nat_rmse_p = _rmse(nat_obs_sum[nwp_eval_mask], np_k[nwp_eval_mask])
            by_lead_summary[str(k)] = {
                "lead_days": k,
                "n_uls": len(m["rmse_pred"]),
                "n_eval_days": n_eval_days,
                "tmax_mae_c": round(float(np.mean(m["tmax_mae"])), 2),
                "tmin_mae_c": round(float(np.mean(m["tmin_mae"])), 2),
                "mean_uls_rmse_baseline": round(rb, 4),
                "mean_uls_rmse_pred": round(rp, 4),
                "mean_uls_daily_skill_pct": round(100.0 * (rb - rp) / max(rb, 1e-6), 2),
                "mean_uls_3d_rmse_baseline": round(r3b, 4),
                "mean_uls_3d_rmse_pred": round(r3p, 4),
                "mean_uls_3d_skill_pct": round(100.0 * (r3b - r3p) / max(r3b, 1e-6), 2),
                "mean_uls_roc_auc": round(float(np.mean(m["auc"])), 3) if m["auc"] else None,
                "mean_uls_pr_auc": round(float(np.mean(m["pr_auc"])), 3) if m["pr_auc"] else None,
                "mean_uls_brier": round(float(np.mean(m["brier"])), 4) if m["brier"] else None,
                "national_rmse_baseline": round(nat_rmse_b, 2),
                "national_rmse_pred": round(nat_rmse_p, 2),
                "national_rmse_skill_pct": round(100.0 * (nat_rmse_b - nat_rmse_p) / max(nat_rmse_b, 1e-6), 2),
                "national_roc_auc_15pct": round(nat_auc, 3) if nat_auc is not None else None,
                "national_pr_auc_15pct": round(nat_pr, 3) if nat_pr is not None else None,
            }

        # 2D Operational Predictability Horizon Surface: Lead (D+0..D+7) x Hazard-Severity Regime
        tx_n02 = _build_lag_block(w_nat_obs["tmax_c"], 0, 2)
        tn_n02 = _build_lag_block(w_nat_obs["tmin_c"], 0, 2)
        pm_n02 = _build_lag_block(w_nat_obs["pm25_max"], 0, 2)
        o3_n02 = _build_lag_block(w_nat_obs["o3_max"], 0, 2)
        sev_masks = {
            "all_summer": ("All Summer Days", nwp_eval_mask),
            "moderate_p75": ("Moderate Heat (>= P75)", nwp_eval_mask & (tx_n02 >= pre_nat["p75_tmax"])),
            "severe_p90": ("Severe Heat (>= P90)", nwp_eval_mask & (tx_n02 >= pre_nat["p90_tmax"])),
            "extreme_night": ("Extreme / Tropical Night", nwp_eval_mask & ((tx_n02 >= pre_nat["p97_tmax"] - 1.5) | (tn_n02 >= 20.0))),
            "compound_smoke_o3": ("Compound Heat + Smoke/O3", nwp_eval_mask & (tx_n02 >= pre_nat["p90_tmax"]) & ((pm_n02 > pre_nat["p85_pm25"]) | (o3_n02 > pre_nat["p85_o3"]))),
        }
        horizon_severity_matrix: Dict[str, Any] = {}
        for skey, (slabel, smask) in sev_masks.items():
            n_s = int(smask.sum())
            lead_row = {}
            for k in eval_leads:
                if n_s < 10:
                    lead_row[str(k)] = {"n_days": n_s, "rmse_skill_pct": None}
                    continue
                rb_s = _rmse(nat_obs_sum[smask], nat_base_sum[smask])
                rp_s = _rmse(nat_obs_sum[smask], nat_pred_sum_by_lead[k][smask])
                lead_row[str(k)] = {
                    "n_days": n_s,
                    "rmse_skill_pct": round(100.0 * (rb_s - rp_s) / max(rb_s, 1e-6), 2),
                }
            horizon_severity_matrix[skey] = {"label": slabel, "n_days": n_s, "by_lead": lead_row}

        # Proper Probabilistic Scoring, 1,000x Moving-Block Bootstrap CIs, Diebold-Mariano HAC & Vickers-Elkin DCA (2022 - 2026)
        nat_te_22_26 = outer_te_full
        y_n_te = nat_obs_22_26[nat_te_22_26]
        b_n_te = nat_base_22_26[nat_te_22_26]
        p_n_te = nat_full_pred_22_26[nat_te_22_26]
        pc_n_te = nat_calor_pred_22_26[nat_te_22_26]
        nat_ci_lo, nat_ci_hi = moving_block_bootstrap_skill_ci(y_n_te, p_n_te, b_n_te, block_len=7, n_boot=1000, seed=42)
        nat_dm_stat, nat_dm_p = diebold_mariano_hac_pvalue(y_n_te, p_n_te, b_n_te, max_lag=7)

        y3_n = pd.Series(nat_obs_22_26).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
        b3_n = pd.Series(nat_base_22_26).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
        p3_n = pd.Series(nat_full_pred_22_26).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
        pc3_n = pd.Series(nat_calor_pred_22_26).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
        y3_bin_n = ((100.0 * (y3_n[nat_te_22_26] - b3_n[nat_te_22_26]) / np.maximum(b3_n[nat_te_22_26], 1.0)) >= 15.0).astype(int)
        # Calibrate logistic P(Excess >= 15%) strictly on pre-2022 training summers!
        tr_sum_n = outer_tr & is_summer & (~provisional_mask)
        y3_bin_tr = ((100.0 * (y3_n[tr_sum_n] - b3_n[tr_sum_n]) / np.maximum(b3_n[tr_sum_n], 1.0)) >= 15.0).astype(int)
        rel3_full_all = 100.0 * (p3_n - b3_n) / np.maximum(b3_n, 1.0)
        rel3_calor_all = 100.0 * (pc3_n - b3_n) / np.maximum(b3_n, 1.0)

        from sklearn.linear_model import LogisticRegression
        lr_f = LogisticRegression(C=1.0).fit(rel3_full_all[tr_sum_n].reshape(-1, 1), y3_bin_tr)
        lr_c = LogisticRegression(C=1.0).fit(rel3_calor_all[tr_sum_n].reshape(-1, 1), y3_bin_tr)
        prob_full_te = lr_f.predict_proba(rel3_full_all[nat_te_22_26].reshape(-1, 1))[:, 1]
        prob_calor_te = lr_c.predict_proba(rel3_calor_all[nat_te_22_26].reshape(-1, 1))[:, 1]

        rel_bins = compute_reliability_bins(y3_bin_n, prob_full_te, n_bins=8)
        auc_ci_lo, auc_ci_hi = moving_block_bootstrap_auc_ci(y3_bin_n, prob_full_te, block_len=7, n_boot=1000, seed=42)
        dca_nat = compute_decision_curve_net_benefit(
            y3_bin_n, {"therma_full": prob_full_te, "therma_heat": prob_calor_te}
        )
        mean_crps_m = float(np.mean(crps_list_m))
        mean_crps_b = float(np.mean(crps_list_b))
        mean_wis_m = float(np.mean(wis_list_m))
        mean_wis_b = float(np.mean(wis_list_b))

        ob = float(np.mean(outage_res["baseline"]))
        of = float(np.mean(outage_res["full_v10"]))
        ofa = float(np.mean(outage_res["failover_v10"]))
        otb = float(np.mean(outage_res["true_blackout_v10"]))
        on = float(np.mean(outage_res["naive_zero"]))
        payload = {
            "generated_at": utc_now_iso(),
            "source": "Open-Meteo Historical Previous Runs API (ECMWF IFS 0.25 deg archived operational NWP forecasts D+1..D+7, summers 2024 - 2026)",
            "train_cutoff": "2022-05-01",
            "as_of_latency_protocol": {
                "mortality_sico_lag_days": 3,
                "clinical_ed_csh_lag_days": 3,
                "air_quality_cams_lag_days": 1,
                "nwp_weather_source": "Archived ECMWF IFS 0.25 deg (D+1..D+7)",
                "ar_decay_factor": 0.80,
                "true_national_blackout_tested": True,
            },
            "nwp_eval_window": {
                "start": str(dates[int(np.where(nwp_eval_mask)[0][0])]) if np.any(nwp_eval_mask) else None,
                "end": str(dates[int(np.where(nwp_eval_mask)[0][-1])]) if np.any(nwp_eval_mask) else None,
                "n_days": n_eval_days,
                "n_uls": 41,
                "nwp_db_rows": int(sync_info.get("rows", 0)),
            },
            "by_lead_days": by_lead_summary,
            "horizon_severity_matrix": horizon_severity_matrix,
            "proper_scoring_and_dca_2022_2026": {
                "mean_uls_crps_model": round(mean_crps_m, 4),
                "mean_uls_crps_baseline": round(mean_crps_b, 4),
                "mean_uls_crpss_pct": round(100.0 * (1.0 - mean_crps_m / max(mean_crps_b, 1e-6)), 2),
                "mean_uls_wis_model": round(mean_wis_m, 4),
                "mean_uls_wis_baseline": round(mean_wis_b, 4),
                "mean_uls_wis_skill_pct": round(100.0 * (1.0 - mean_wis_m / max(mean_wis_b, 1e-6)), 2),
                "national_1d_skill_ci95_lo": nat_ci_lo,
                "national_1d_skill_ci95_hi": nat_ci_hi,
                "national_dm_stat": nat_dm_stat,
                "national_dm_pvalue": round(nat_dm_p, 6),
                "national_roc_auc_15pct_ci95": [auc_ci_lo, auc_ci_hi],
                "reliability_calibration": rel_bins,
                "decision_curve_analysis": dca_nat,
            },
            "clinical_outage_resilience_2022_2026": {
                "n_uls": len(outage_res["full_v10"]),
                "mean_rmse_baseline": round(ob, 4),
                "mean_rmse_full_v10": round(of, 4),
                "mean_rmse_failover_v10": round(ofa, 4),
                "mean_rmse_true_blackout_v10": round(otb, 4),
                "mean_rmse_naive_zero": round(on, 4),
                "skill_full_v10_pct": round(100.0 * (ob - of) / ob, 2),
                "skill_failover_v10_pct": round(100.0 * (ob - ofa) / ob, 2),
                "skill_true_blackout_v10_pct": round(100.0 * (ob - otb) / ob, 2),
                "skill_naive_zero_pct": round(100.0 * (ob - on) / ob, 2),
                "mean_roc_auc_full_v10": round(float(np.mean(outage_auc["full_v10"])), 3),
                "mean_roc_auc_failover_v10": round(float(np.mean(outage_auc["failover_v10"])), 3),
                "mean_roc_auc_true_blackout_v10": round(float(np.mean(outage_auc["true_blackout_v10"])), 3),
                "mean_roc_auc_naive_zero": round(float(np.mean(outage_auc["naive_zero"])), 3),
            },
        }
        OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Saved archived NWP summer hindcast & outage validation to %s", OUT_PATH)
        print(json.dumps(payload, indent=2))
        return payload
    finally:
        conn.close()


if __name__ == "__main__":
    run_validation()
