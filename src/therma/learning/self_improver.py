"""Autonomous 5-Cycle Multi-Family Champion-Challenger Self-Improvement & Ledger Verifier for THERMA v1.0.0.

Strictly zero-leakage nested chronological CV:
- Rolling 4-Summer Expanding Inner CV strictly < 2022-05-01 (2018, 2019, 2020, 2021 summers; ZERO leakage from 2022 - 2026)
- Outer Train: < 2022-05-01
- Outer Blind Holdout: 5 untouched summers 2022-05-01 to 2026-09-30 (n = 765 summer days/ULS)
- Pre-2017 Untreated Backtest: train strictly on 2017-01-01..2022-04-30, test backward on 2014 - 2016 summers (pre-CSH ED).
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import brier_score_loss, roc_auc_score

from therma.config import DATA_CACHE_DIR, MACRO_TO_SNS_REGION, pt_sort_key
from therma.data.db import get_connection, set_meta, utc_now_iso
from therma.models.daily_clinical_dlnm import (
    COVID_EXCLUDE_WINDOWS,
    _compute_causal_ar_offset,
    compute_causal_acclimatization_delta,
    compute_ipma_station_bias,
    compute_national_models,
    detect_provisional_sico_mask,
    downscale_region_vulnerable_exposure,
    fit_mainland_national_prior,
    fit_serfling_and_dlnm,
    load_air_quality_pivots,
    load_national_metadata,
    load_regional_ed_series,
    load_synoptic_weather_pivots,
    precompute_dlnm_fold,
    serialize_model_state,
    solve_precomputed_dlnm,
)

AUDIT_REPORT_PATH = DATA_CACHE_DIR / "audit_report.json"


def _build_residual_features(
    dates: List[str],
    w: Dict[str, np.ndarray],
    ed_extra: Optional[Dict[str, np.ndarray]] = None,
) -> np.ndarray:
    dt = pd.to_datetime(dates)
    dow = dt.dayofweek.to_numpy(dtype=float)
    doy = dt.dayofyear.to_numpy(dtype=float)
    tmax = w["tmax_c"]
    tmin = w["tmin_c"]
    tmean = w["tmean_c"]
    twb = w["twb_max_c"]
    hi = w["hi_max_c"]
    solar = w["solar_mj"]
    pm25 = w.get("pm25_max", np.zeros_like(tmax))
    o3 = w.get("o3_max", np.zeros_like(tmax))

    s_tx = pd.Series(tmax)
    tx_3d = s_tx.rolling(3, min_periods=1).mean().to_numpy()
    tx_7d = s_tx.rolling(7, min_periods=1).mean().to_numpy()
    acclim = compute_causal_acclimatization_delta(tmean, window=30)
    diurnal = tmax - tmin
    pm25_3d = pd.Series(pm25).rolling(3, min_periods=1).mean().to_numpy()
    o3_3d = pd.Series(o3).rolling(3, min_periods=1).mean().to_numpy()
    ed_vol = ed_extra.get("ed_vol_z", np.zeros_like(tmax)) if ed_extra else np.zeros_like(tmax)
    ed_acq = ed_extra.get("ed_acuity_z", np.zeros_like(tmax)) if ed_extra else np.zeros_like(tmax)

    return np.column_stack(
        [
            tmax,
            tmin,
            tmean,
            twb,
            hi,
            tx_3d,
            tx_7d,
            acclim,
            diurnal,
            solar,
            pm25,
            pm25_3d,
            o3,
            o3_3d,
            ed_vol,
            ed_acq,
            np.sin(2.0 * np.pi * doy / 365.25),
            np.cos(2.0 * np.pi * doy / 365.25),
            (dow >= 5).astype(float),
        ]
    )


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    diff = y_true - y_pred
    return float(math.sqrt(float(np.mean(diff * diff))))


def log_forecasts_to_ledger(conn, state: Dict[str, Any]) -> int:
    today_date = state["today_date"]
    today_idx = state["today_idx"]
    dates = state["dates"]
    rows = []
    for level_name, bucket in [("uls", state["uls"]), ("district", state["districts"])]:
        for rid, r in bucket.items():
            for idx in range(today_idx, len(dates)):
                lead = idx - today_idx
                rows.append(
                    (
                        today_date,
                        dates[idx],
                        lead,
                        level_name,
                        rid,
                        round(float(r["pred_deaths"][idx]), 3),
                        round(float(r["therma"][idx]), 1),
                        round(float(r["baseline"][idx]), 3),
                    )
                )
    if rows:
        conn.executemany(
            """
            INSERT OR REPLACE INTO forecast_ledger
            (issued_date, target_date, lead_days, level, region_id, pred_deaths, pred_therma, baseline_deaths)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
    return len(rows)


def verify_forecast_ledger(conn, cons_cutoff_date: str) -> Dict[str, Any]:
    """Retrospectively evaluate logged forecasts against newly consolidated SICO observations."""
    df = pd.read_sql_query(
        """
        SELECT f.issued_date, f.target_date, f.lead_days, f.region_id,
               f.pred_deaths, f.baseline_deaths, s.deaths AS obs_deaths
        FROM forecast_ledger f
        JOIN sico_uls_daily s
          ON f.level = 'uls' AND f.region_id = s.uls AND f.target_date = s.date
        WHERE f.target_date <= ?
        """,
        conn,
        params=(cons_cutoff_date,),
    )
    if df.empty:
        return {"n_verified_forecasts": 0, "consolidated_cutoff_date": cons_cutoff_date}

    rmse_model = _rmse(df["obs_deaths"].to_numpy(), df["pred_deaths"].to_numpy())
    rmse_base = _rmse(df["obs_deaths"].to_numpy(), df["baseline_deaths"].to_numpy())
    mae_model = float(np.mean(np.abs(df["obs_deaths"].to_numpy() - df["pred_deaths"].to_numpy())))
    by_lead = {}
    for lead, grp in df.groupby("lead_days"):
        by_lead[int(lead)] = {
            "n": int(len(grp)),
            "rmse": round(_rmse(grp["obs_deaths"].to_numpy(), grp["pred_deaths"].to_numpy()), 3),
        }
    return {
        "n_verified_forecasts": int(len(df)),
        "consolidated_cutoff_date": cons_cutoff_date,
        "realized_rmse": round(rmse_model, 4),
        "realized_baseline_rmse": round(rmse_base, 4),
        "realized_mae": round(mae_model, 4),
        "by_lead_days": by_lead,
    }


def evaluate_pre2017_untreated_backtest(conn, per_uls_params: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Pre-portal untreated historical summer backtest: train strictly on 2017-01-01..2022-04-30,
    evaluate backward out-of-sample on summers 2014, 2015, and 2016 (pre-CSH 24/7 ED portal).
    Compares THERMA v1.0.0 automatic Meteo+AQ Failover Gate vs naive zero-imputation.
    """
    meta = load_national_metadata()
    weather_pivots = load_synoptic_weather_pivots(conn)
    dates = weather_pivots["dates"]
    dt = pd.to_datetime(dates)
    months = dt.month.to_numpy()
    is_summer = (months >= 5) & (months <= 9)

    aq_pivots = load_air_quality_pivots(conn, dates)
    ed_by_reg = load_regional_ed_series(conn, dates)
    sico_uls_df = pd.read_sql_query("SELECT uls, date, deaths FROM sico_uls_daily", conn)
    uls_piv = sico_uls_df.pivot(index="date", columns="uls", values="deaths").reindex(dates)

    tr_period = (dt >= pd.Timestamp("2017-01-01")) & (dt < pd.Timestamp("2022-05-01"))
    te_period = (dt >= pd.Timestamp("2014-05-01")) & (dt <= pd.Timestamp("2016-09-30")) & is_summer

    muns_by_uls: Dict[str, List[Dict[str, Any]]] = {}
    mun_by_name: Dict[str, Dict[str, Any]] = {}
    for m in meta["municipalities_308"]:
        muns_by_uls.setdefault(m["uls"], []).append(m)
        mun_by_name.setdefault(m["name"], m)
    for u_m in meta["uls_41"]:
        if not muns_by_uls.get(u_m["id"]):
            muns_by_uls[u_m["id"]] = [mun_by_name[mn] for mn in u_m.get("municipalities", []) if mn in mun_by_name]
    mun_cache: Dict[str, Dict[str, np.ndarray]] = {}

    nat_prior_pre17 = fit_mainland_national_prior(
        dates=dates,
        uls_piv=uls_piv,
        meta_uls_41=meta["uls_41"],
        weather_pivots=weather_pivots,
        aq_pivots=aq_pivots,
        ed_by_reg=ed_by_reg,
        train_mask=tr_period,
        mun_weather_cache=mun_cache,
    )

    r_bases, r_fail, r_naive, aucs = [], [], [], []
    for u in sorted(meta["uls_41"], key=lambda x: pt_sort_key(x["name"])):
        uid = u["id"]
        if uid not in uls_piv.columns:
            continue
        is_island = ("Madeira" in uid) or ("Açores" in uid)
        deaths_arr = uls_piv[uid].to_numpy(dtype=float)
        valid = ~np.isnan(deaths_arr)
        tr_m = tr_period & valid
        te_m = te_period & valid
        if int(tr_m.sum()) < 200 or int(te_m.sum()) < 60:
            continue
        macro = u["macro_region"]
        ed_d = ed_by_reg.get(MACRO_TO_SNS_REGION.get(macro, "Nacional"), ed_by_reg["Nacional"])
        ed_naive = {**ed_d, "clinical_avail": np.ones(len(dates), dtype=bool)}
        w = downscale_region_vulnerable_exposure(
            muns_by_uls.get(uid, []),
            u["lat"],
            u["lon"],
            u["elev_m"],
            weather_pivots,
            bias_c=0.0,
            aq_pivots=aq_pivots,
            use_vulnerable_weights=True,
            mun_weather_cache=mun_cache,
        )
        up = per_uls_params.get(uid, {})
        e65 = float(u.get("elderly_pct", 23.0))
        e75 = float(u.get("elderly_75_pct", round(e65 * 0.485, 1)))
        fit_f = fit_serfling_and_dlnm(
            dates=dates,
            deaths=deaths_arr,
            w=w,
            train_mask=tr_m,
            ridge_lambda=float(up.get("ridge_lambda", 45.0)),
            recency_half_life_yr=None,
            include_dow=True,
            ar_alpha=float(up.get("ar_alpha", 0.20)),
            elderly_pct=e65,
            elderly_75_pct=e75,
            ed_extra=ed_d,
            prior_weight=0.0 if is_island else float(up.get("prior_weight", 0.0)),
            national_prior_rel=nat_prior_pre17,
            is_island=is_island,
            compute_multistrata=False,
        )
        fit_n = fit_serfling_and_dlnm(
            dates=dates,
            deaths=deaths_arr,
            w=w,
            train_mask=tr_m,
            ridge_lambda=float(up.get("ridge_lambda", 45.0)),
            recency_half_life_yr=None,
            include_dow=True,
            ar_alpha=float(up.get("ar_alpha", 0.20)),
            elderly_pct=e65,
            elderly_75_pct=e75,
            ed_extra=ed_naive,
            prior_weight=0.0 if is_island else float(up.get("prior_weight", 0.0)),
            national_prior_rel=nat_prior_pre17,
            is_island=is_island,
            compute_multistrata=False,
        )
        y_te = deaths_arr[te_m]
        r_bases.append(_rmse(y_te, fit_f["baseline"][te_m]))
        r_fail.append(_rmse(y_te, fit_f["pred_deaths"][te_m]))
        r_naive.append(_rmse(y_te, fit_n["pred_deaths"][te_m]))
        exc_obs = pd.Series(deaths_arr - fit_f["baseline"]).rolling(3, min_periods=1).mean().to_numpy()
        y_bin = ((100.0 * exc_obs[te_m] / np.maximum(fit_f["baseline"][te_m], 0.8)) >= 15.0).astype(int)
        if 3 <= int(y_bin.sum()) <= len(y_bin) - 3:
            aucs.append(float(roc_auc_score(y_bin, fit_f["therma"][te_m])))

    if not r_fail:
        return {"n_regions": 0}
    mb = float(np.mean(r_bases))
    mf = float(np.mean(r_fail))
    mn = float(np.mean(r_naive))
    return {
        "holdout_period": "2014-05-01 to 2016-09-30 (3 Pre-Portal Untreated Summers)",
        "train_period": "2017-01-01 to 2022-04-30",
        "n_regions": len(r_fail),
        "mean_rmse_baseline_pre17": round(mb, 4),
        "mean_rmse_failover_pre17": round(mf, 4),
        "mean_rmse_naive_zero_pre17": round(mn, 4),
        "skill_failover_pre17_pct": round(100.0 * (mb - mf) / max(mb, 1e-6), 2),
        "skill_naive_zero_pre17_pct": round(100.0 * (mb - mn) / max(mb, 1e-6), 2),
        "mean_roc_auc_15pct_pre17": round(float(np.mean(aucs)), 3) if aucs else None,
    }


def _get_inner_folds(
    dt: pd.DatetimeIndex, is_summer: np.ndarray, not_covid: np.ndarray, cv_mode: str
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Strictly pre-2022 (< 2022-05-01) expanding summer inner CV folds (ZERO leakage from 2022 - 2026)."""
    if cv_mode == "single_summer":
        return [
            (
                dt < pd.Timestamp("2021-04-15"),
                (dt >= pd.Timestamp("2021-05-01")) & (dt <= pd.Timestamp("2021-09-30")) & is_summer & not_covid,
            )
        ]
    return [
        (dt < pd.Timestamp("2018-04-15"), (dt >= pd.Timestamp("2018-05-01")) & (dt <= pd.Timestamp("2018-09-30")) & is_summer & not_covid),
        (dt < pd.Timestamp("2019-04-15"), (dt >= pd.Timestamp("2019-05-01")) & (dt <= pd.Timestamp("2019-09-30")) & is_summer & not_covid),
        (dt < pd.Timestamp("2020-04-15"), (dt >= pd.Timestamp("2020-05-16")) & (dt <= pd.Timestamp("2020-09-30")) & is_summer & not_covid),
        (dt < pd.Timestamp("2021-04-15"), (dt >= pd.Timestamp("2021-05-01")) & (dt <= pd.Timestamp("2021-09-30")) & is_summer & not_covid),
    ]


def run_champion_challenger_cycle(
    conn=None,
    cycle_label: str = "cycle_auto",
    ridge_lambda: float = 45.0,
    tune_lambda_cv: bool = True,
    recency_half_life_yr: Optional[float] = 4.5,
    include_dow: bool = True,
    tune_ar_cv: bool = True,
    use_smooth_splines: bool = True,
    use_night_humid_acclim: bool = True,
    use_wildfire_ozone: bool = True,
    use_clinical_ed: bool = True,
    use_harvesting: bool = True,
    use_vulnerable_exposure: bool = True,
    cv_mode: str = "rolling_4summer",
    enable_eb_pooling: bool = True,
    enable_hybrid_lgbm: bool = True,
    use_ipma_bias: bool = True,
) -> Dict[str, Any]:
    """Chronological nested-CV walk-forward validation across all 41 ULS with zero outer-test leakage."""
    own_conn = conn is None
    if own_conn:
        conn = get_connection()

    try:
        meta = load_national_metadata()
        weather_pivots = load_synoptic_weather_pivots(conn)
        dates = weather_pivots["dates"]
        dt = pd.to_datetime(dates)
        months = dt.month.to_numpy()
        is_summer = (months >= 5) & (months <= 9)

        aq_pivots = load_air_quality_pivots(conn, dates)
        ed_by_reg = load_regional_ed_series(conn, dates)
        ipma_bias = compute_ipma_station_bias(conn, weather_pivots, meta["uls_41"]) if use_ipma_bias else {}

        sico_uls_df = pd.read_sql_query("SELECT uls, date, deaths FROM sico_uls_daily", conn)
        uls_piv = sico_uls_df.pivot(index="date", columns="uls", values="deaths").reindex(dates)
        provisional_mask, cons_cutoff = detect_provisional_sico_mask(dates, uls_piv)

        not_covid = np.ones(len(dates), dtype=bool)
        for c_start, c_end in COVID_EXCLUDE_WINDOWS:
            not_covid &= ~((dt >= pd.Timestamp(c_start)) & (dt <= pd.Timestamp(c_end)))

        muns_by_uls: Dict[str, List[Dict[str, Any]]] = {}
        mun_by_name: Dict[str, Dict[str, Any]] = {}
        for m in meta["municipalities_308"]:
            muns_by_uls.setdefault(m["uls"], []).append(m)
            mun_by_name.setdefault(m["name"], m)
        for u_m in meta["uls_41"]:
            if not muns_by_uls.get(u_m["id"]):
                muns_by_uls[u_m["id"]] = [mun_by_name[mn] for mn in u_m.get("municipalities", []) if mn in mun_by_name]
        mun_cache: Dict[str, Dict[str, np.ndarray]] = {}

        inner_folds = _get_inner_folds(dt, is_summer, not_covid, cv_mode=cv_mode)
        outer_tr_period = dt < pd.Timestamp("2022-05-01")
        outer_te_period = (dt >= pd.Timestamp("2022-05-01")) & (dt <= pd.Timestamp("2026-09-30")) & is_summer & (~provisional_mask)

        if tune_lambda_cv:
            lambda_grid = [25.0, 60.0, 180.0, 600.0, 2400.0]
        else:
            lambda_grid = [ridge_lambda]
        ar_grid = [0.0, 0.20, 0.40] if tune_ar_cv else [0.0]
        prior_grid_mainland = [0.15, 0.35, 0.55, 0.75] if enable_eb_pooling else [0.0]
        lgbm_grid = [0.15, 0.25] if enable_hybrid_lgbm else []

        # Precompute strictly in-fold Mainland National Priors (ZERO leakage!)
        nat_prior_by_fold: List[Optional[Dict[str, np.ndarray]]] = []
        if enable_eb_pooling:
            for tr_p, _ in inner_folds:
                nat_prior_by_fold.append(
                    fit_mainland_national_prior(
                        dates=dates,
                        uls_piv=uls_piv,
                        meta_uls_41=meta["uls_41"],
                        weather_pivots=weather_pivots,
                        aq_pivots=aq_pivots,
                        ed_by_reg=ed_by_reg,
                        train_mask=tr_p & (~provisional_mask),
                        provisional_mask=provisional_mask,
                        use_smooth_splines=use_smooth_splines,
                        use_night_humid_acclim=use_night_humid_acclim,
                        use_wildfire_ozone=use_wildfire_ozone,
                        use_clinical_ed=use_clinical_ed,
                        use_harvesting=use_harvesting,
                        mun_weather_cache=mun_cache,
                    )
                )
            nat_prior_outer = fit_mainland_national_prior(
                dates=dates,
                uls_piv=uls_piv,
                meta_uls_41=meta["uls_41"],
                weather_pivots=weather_pivots,
                aq_pivots=aq_pivots,
                ed_by_reg=ed_by_reg,
                train_mask=outer_tr_period & (~provisional_mask),
                provisional_mask=provisional_mask,
                use_smooth_splines=use_smooth_splines,
                use_night_humid_acclim=use_night_humid_acclim,
                use_wildfire_ozone=use_wildfire_ozone,
                use_clinical_ed=use_clinical_ed,
                use_harvesting=use_harvesting,
                mun_weather_cache=mun_cache,
            )
        else:
            nat_prior_by_fold = [None] * len(inner_folds)
            nat_prior_outer = None

        rmse_base_list: List[float] = []
        rmse_dlnm_list: List[float] = []
        rmse_champ_list: List[float] = []
        rmse_3d_base_list: List[float] = []
        rmse_3d_champ_list: List[float] = []
        pois_floor_list: List[float] = []
        brier_list: List[float] = []
        offpeak_r_list: List[float] = []
        floor_le5_list: List[float] = []
        qp_cov_list: List[float] = []
        per_uls_params: Dict[str, Dict[str, Any]] = {}
        hybrid_full_residuals: Dict[str, np.ndarray] = {}
        per_uls_report: Dict[str, Dict[str, Any]] = {}
        n_promoted_hybrid = 0
        n_eb_pooled = 0
        n_negative_skill = 0

        for u in sorted(meta["uls_41"], key=lambda x: pt_sort_key(x["name"])):
            uid = u["id"]
            if uid not in uls_piv.columns:
                continue
            is_island = ("Madeira" in uid) or ("Açores" in uid)
            deaths_arr = uls_piv[uid].to_numpy(dtype=float)
            valid = (~np.isnan(deaths_arr)) & (~provisional_mask)
            otr_mask = outer_tr_period & valid
            ote_mask = outer_te_period & valid
            if int(otr_mask.sum()) < 200 or int(ote_mask.sum()) < 60:
                continue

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
                mun_weather_cache=mun_cache,
            )

            e65 = float(u.get("elderly_pct", 23.0))
            e75 = float(u.get("elderly_75_pct", round(e65 * 0.485, 1)))

            # Classic unweighted 2-harmonic Serfling benchmark on outer split
            fit_classic_base = fit_serfling_and_dlnm(
                dates=dates,
                deaths=deaths_arr,
                w=w,
                train_mask=otr_mask,
                provisional_mask=provisional_mask,
                ridge_lambda=45.0,
                recency_half_life_yr=None,
                include_dow=False,
                ar_alpha=0.0,
                elderly_pct=e65,
                elderly_75_pct=e75,
                null_model=True,
                compute_multistrata=False,
            )
            y_ote = deaths_arr[ote_mask]
            b_ote = fit_classic_base["baseline"][ote_mask]
            r_base = _rmse(y_ote, b_ote)
            pois_floor_list.append(math.sqrt(max(float(np.mean(y_ote)), 0.5)))

            y3_all = pd.Series(deaths_arr).rolling(3, min_periods=1).mean().to_numpy()
            b3_all = pd.Series(fit_classic_base["baseline"]).rolling(3, min_periods=1).mean().to_numpy()
            r3_base = _rmse(y3_all[ote_mask], b3_all[ote_mask])

            # Step A: Fast Precomputed Multi-Summer Inner CV (< 2022-05-01 ONLY!)
            mean_daily_d = float(np.nanmean(deaths_arr[otr_mask & is_summer]))
            if is_island or (not enable_eb_pooling):
                prior_grid = [0.0]
            elif mean_daily_d < 6.0:
                prior_grid = [0.40, 0.60, 0.75]
            else:
                prior_grid = prior_grid_mainland

            fold_pre_list = []
            fold_val_masks = []
            for f_idx, (tr_p, val_p) in enumerate(inner_folds):
                tr_m = tr_p & valid
                va_m = val_p & valid
                if int(tr_m.sum()) >= 180 and int(va_m.sum()) >= 30:
                    pre_f = precompute_dlnm_fold(
                        dates=dates,
                        deaths=deaths_arr,
                        w=w,
                        train_mask=tr_m,
                        provisional_mask=provisional_mask,
                        recency_half_life_yr=recency_half_life_yr,
                        include_dow=include_dow,
                        ed_extra=ed_d,
                        use_smooth_splines=use_smooth_splines,
                        use_night_humid_acclim=use_night_humid_acclim,
                        use_wildfire_ozone=use_wildfire_ozone,
                        use_clinical_ed=use_clinical_ed,
                        use_harvesting=use_harvesting,
                        is_island=is_island,
                    )
                    fold_pre_list.append((f_idx, pre_f))
                    fold_val_masks.append(va_m)

            best_lam = ridge_lambda
            best_pw = 0.0
            best_ar = 0.0
            best_oof_preds_by_fold: List[np.ndarray] = []

            if fold_pre_list:
                sol_cache: Dict[Tuple[int, float], np.ndarray] = {}
                for k_i, (f_idx, pre_f) in enumerate(fold_pre_list):
                    for cand_lam in lambda_grid:
                        sol = solve_precomputed_dlnm(pre_f, ridge_lambda=cand_lam, null_model=False)
                        sol_cache[(k_i, cand_lam)] = (
                            sol["excess_heat_day"]
                            + sol["excess_night_acclim"]
                            + sol["excess_wildfire_o3"]
                            + sol["excess_ed"]
                            + sol["harvesting_relief"]
                        )

                y_oof_all = np.concatenate([deaths_arr[va_m] for va_m in fold_val_masks])
                best_oof_rmse = float("inf")

                for cand_lam in lambda_grid:
                    for cand_pw in prior_grid:
                        fold_pb_list = []
                        fold_ar1_list = []
                        for k_i, (f_idx, pre_f) in enumerate(fold_pre_list):
                            loc_exc = sol_cache[(k_i, cand_lam)]
                            if cand_pw > 0.0 and nat_prior_by_fold[f_idx] is not None:
                                np_rel = nat_prior_by_fold[f_idx]
                                nat_tot_rel = (
                                    np_rel["heat_day"]
                                    + np_rel["night_acclim"]
                                    + np_rel["wildfire_o3"]
                                    + np_rel["ed"]
                                    + np_rel["harv"]
                                )
                                blend_exc = (1.0 - cand_pw) * loc_exc + cand_pw * (nat_tot_rel * pre_f["baseline"])
                            else:
                                blend_exc = loc_exc
                            pb = np.maximum(0.1, pre_f["baseline_structural"] + blend_exc)
                            fold_pb_list.append(pb)
                            if tune_ar_cv:
                                ar1 = _compute_causal_ar_offset(
                                    deaths_arr, pb, pre_f["cons_obs"] & pre_f["not_covid"], ar_alpha=1.0
                                )
                            else:
                                ar1 = np.zeros_like(pb)
                            fold_ar1_list.append(ar1)

                        for cand_ar in ar_grid:
                            preds_cat = []
                            for k_i, va_m in enumerate(fold_val_masks):
                                p_k = np.maximum(0.1, fold_pb_list[k_i][va_m] + cand_ar * fold_ar1_list[k_i][va_m])
                                preds_cat.append(p_k)
                            r_oof = _rmse(y_oof_all, np.concatenate(preds_cat))
                            if r_oof < best_oof_rmse:
                                best_oof_rmse = r_oof
                                best_lam = cand_lam
                                best_pw = cand_pw
                                best_ar = cand_ar
                                best_oof_preds_by_fold = [
                                    np.maximum(0.1, fold_pb_list[k_i] + cand_ar * fold_ar1_list[k_i])
                                    for k_i in range(len(fold_pre_list))
                                ]

            # Step B: Fit inner-CV-selected model on outer_train (< 2022-05-01) and evaluate BLIND on 2022 - 2026
            fit_otr = fit_serfling_and_dlnm(
                dates=dates,
                deaths=deaths_arr,
                w=w,
                train_mask=otr_mask,
                provisional_mask=provisional_mask,
                ridge_lambda=best_lam,
                recency_half_life_yr=recency_half_life_yr,
                include_dow=include_dow,
                ar_alpha=best_ar,
                elderly_pct=e65,
                elderly_75_pct=e75,
                ed_extra=ed_d,
                use_smooth_splines=use_smooth_splines,
                use_night_humid_acclim=use_night_humid_acclim,
                use_wildfire_ozone=use_wildfire_ozone,
                use_clinical_ed=use_clinical_ed,
                use_harvesting=use_harvesting,
                prior_weight=best_pw,
                national_prior_rel=nat_prior_outer,
                is_island=is_island,
                compute_multistrata=True,
            )
            pred_ote_series = fit_otr["pred_deaths"].copy()
            r_dlnm = _rmse(y_ote, pred_ote_series[ote_mask])
            r_champ = r_dlnm
            chosen_lgb_w = 0.0
            if best_pw > 0.0:
                n_eb_pooled += 1
                champ_family = "EB-DLNM-THERMA-v1.0"
            else:
                champ_family = "DLNM-THERMA-v1.0"

            # Step C: 3-of-4 Stability-Gated LightGBM Residual Challenger (strictly inside pre-2022 inner CV)
            if enable_hybrid_lgbm and len(fold_pre_list) >= 1 and best_oof_preds_by_fold:
                X_res = _build_residual_features(dates, w, ed_extra=ed_d)
                fold_lgb_preds = []
                fold_base_rmses = []
                ok_folds = True
                for k_i, (f_idx, pre_f) in enumerate(fold_pre_list):
                    tr_res_m = pre_f["tr_eff"] & pre_f["not_covid"] & ((months >= 4) & (months <= 10))
                    va_m = fold_val_masks[k_i]
                    if int(tr_res_m.sum()) < 100:
                        ok_folds = False
                        break
                    y_res_tr = deaths_arr[tr_res_m] - best_oof_preds_by_fold[k_i][tr_res_m]
                    m_lgb = lgb.LGBMRegressor(
                        n_estimators=55,
                        learning_rate=0.04,
                        max_depth=3,
                        num_leaves=7,
                        min_child_samples=25,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_alpha=3.0,
                        reg_lambda=8.0,
                        random_state=42,
                        verbosity=-1,
                        n_jobs=1,
                    )
                    m_lgb.fit(X_res[tr_res_m], y_res_tr)
                    fold_lgb_preds.append(m_lgb.predict(X_res[va_m]))
                    fold_base_rmses.append(_rmse(deaths_arr[va_m], best_oof_preds_by_fold[k_i][va_m]))

                if ok_folds:
                    y_oof_all = np.concatenate([deaths_arr[va_m] for va_m in fold_val_masks])
                    base_oof_cat = np.concatenate(
                        [best_oof_preds_by_fold[k_i][va_m] for k_i, va_m in enumerate(fold_val_masks)]
                    )
                    base_oof_rmse = _rmse(y_oof_all, base_oof_cat)
                    min_wins_req = 3 if len(fold_val_masks) >= 4 else len(fold_val_masks)

                    best_val_w = 0.0
                    best_val_r = base_oof_rmse
                    for cw in lgbm_grid:
                        hyb_cat = []
                        n_wins_f = 0
                        for k_i, va_m in enumerate(fold_val_masks):
                            p_k = np.maximum(0.1, best_oof_preds_by_fold[k_i][va_m] + cw * fold_lgb_preds[k_i])
                            hyb_cat.append(p_k)
                            if _rmse(deaths_arr[va_m], p_k) < fold_base_rmses[k_i]:
                                n_wins_f += 1
                        cr_pooled = _rmse(y_oof_all, np.concatenate(hyb_cat))
                        if (cr_pooled < best_val_r * 0.995) and (n_wins_f >= min_wins_req):
                            best_val_r = cr_pooled
                            best_val_w = cw

                    if best_val_w > 0.0:
                        out_res_mask = otr_mask & not_covid & ((months >= 4) & (months <= 10))
                        y_res_out = deaths_arr[out_res_mask] - fit_otr["pred_deaths"][out_res_mask]
                        m_lgb_out = lgb.LGBMRegressor(
                            n_estimators=55,
                            learning_rate=0.04,
                            max_depth=3,
                            num_leaves=7,
                            min_child_samples=25,
                            subsample=0.8,
                            colsample_bytree=0.8,
                            reg_alpha=3.0,
                            reg_lambda=8.0,
                            random_state=42,
                            verbosity=-1,
                            n_jobs=1,
                        )
                        m_lgb_out.fit(X_res[out_res_mask], y_res_out)
                        pred_ote_series = np.maximum(0.1, fit_otr["pred_deaths"] + best_val_w * m_lgb_out.predict(X_res))
                        r_champ = _rmse(y_ote, pred_ote_series[ote_mask])
                        chosen_lgb_w = best_val_w
                        champ_family = "Hybrid-THERMA-v1.0 (EB-DLNM+LGBM)"
                        n_promoted_hybrid += 1

                        nat_prior_prod = fit_mainland_national_prior(
                            dates=dates,
                            uls_piv=uls_piv,
                            meta_uls_41=meta["uls_41"],
                            weather_pivots=weather_pivots,
                            aq_pivots=aq_pivots,
                            ed_by_reg=ed_by_reg,
                            train_mask=~provisional_mask,
                            provisional_mask=provisional_mask,
                            mun_weather_cache=mun_cache,
                        ) if enable_eb_pooling else None
                        fit_full = fit_serfling_and_dlnm(
                            dates=dates,
                            deaths=deaths_arr,
                            w=w,
                            train_mask=valid,
                            provisional_mask=provisional_mask,
                            ridge_lambda=best_lam,
                            recency_half_life_yr=recency_half_life_yr,
                            include_dow=include_dow,
                            ar_alpha=best_ar,
                            elderly_pct=e65,
                            elderly_75_pct=e75,
                            ed_extra=ed_d,
                            prior_weight=best_pw,
                            national_prior_rel=nat_prior_prod,
                            is_island=is_island,
                            compute_multistrata=False,
                        )
                        full_mask = valid & not_covid & ((months >= 4) & (months <= 10))
                        m_lgb_full = lgb.LGBMRegressor(
                            n_estimators=55,
                            learning_rate=0.04,
                            max_depth=3,
                            num_leaves=7,
                            min_child_samples=25,
                            subsample=0.8,
                            colsample_bytree=0.8,
                            reg_alpha=3.0,
                            reg_lambda=8.0,
                            random_state=42,
                            verbosity=-1,
                            n_jobs=1,
                        )
                        m_lgb_full.fit(X_res[full_mask], deaths_arr[full_mask] - fit_full["pred_deaths"][full_mask])
                        hybrid_full_residuals[uid] = m_lgb_full.predict(X_res)

            p3_all = pd.Series(pred_ote_series).rolling(3, min_periods=1).mean().to_numpy()
            r3_champ = _rmse(y3_all[ote_mask], p3_all[ote_mask])

            # Blind OOS Brier, off-peak tracking (<15%), and 95% Quasi-Poisson interval coverage
            exc3_te = pd.Series(deaths_arr - fit_classic_base["baseline"]).rolling(3, min_periods=1).mean().to_numpy()
            rel3_te = 100.0 * exc3_te / np.maximum(fit_classic_base["baseline"], 0.8)
            y15_te = (rel3_te[ote_mask] >= 15.0).astype(int)
            p15_te = np.clip(fit_otr["prob_excess_15pct"][ote_mask] / 100.0, 0.0, 1.0)
            brier_u = float(brier_score_loss(y15_te, p15_te))
            brier_list.append(brier_u)

            in_pi = (y_ote >= fit_otr["pred_lo"][ote_mask]) & (y_ote <= fit_otr["pred_hi"][ote_mask])
            qp_cov_u = float(np.mean(in_pi))
            qp_cov_list.append(qp_cov_u)

            off_m = ote_mask & (rel3_te < 15.0)
            if int(off_m.sum()) >= 15 and float(np.std(fit_otr["therma"][off_m])) > 1e-6:
                offpeak_r = float(pearsonr(fit_otr["therma"][off_m], exc3_te[off_m])[0])
            else:
                offpeak_r = 0.0
            floor_le5 = round(100.0 * float(np.mean(fit_otr["therma"][off_m] <= 5.0)), 1) if int(off_m.sum()) >= 10 else 0.0
            offpeak_r_list.append(offpeak_r)
            floor_le5_list.append(floor_le5)

            skill_pct = round(100.0 * (r_base - r_champ) / max(r_base, 1e-6), 2)
            if skill_pct < 0:
                n_negative_skill += 1

            rmse_base_list.append(r_base)
            rmse_dlnm_list.append(r_dlnm)
            rmse_champ_list.append(r_champ)
            rmse_3d_base_list.append(r3_base)
            rmse_3d_champ_list.append(r3_champ)

            per_uls_params[uid] = {
                "ridge_lambda": best_lam,
                "prior_weight": best_pw,
                "ar_alpha": best_ar,
                "recency_half_life_yr": recency_half_life_yr,
                "include_dow": include_dow,
                "lgbm_weight": chosen_lgb_w,
                "champion_family": champ_family,
            }
            per_uls_report[uid] = {
                "n_train_days": int(otr_mask.sum()),
                "n_test_days": int(ote_mask.sum()),
                "rmse_baseline": round(r_base, 4),
                "rmse_dlnm": round(r_dlnm, 4),
                "rmse_champion": round(r_champ, 4),
                "skill_gain_pct": skill_pct,
                "rmse_3d_baseline": round(r3_base, 4),
                "rmse_3d_champion": round(r3_champ, 4),
                "skill_3d_pct": round(100.0 * (r3_base - r3_champ) / max(r3_base, 1e-6), 2),
                "brier_15pct": round(brier_u, 4),
                "offpeak_r": round(offpeak_r, 3),
                "floor_le5_pct": floor_le5,
                "qp_95_coverage_pct": round(100.0 * qp_cov_u, 1),
                "chosen_lambda": best_lam,
                "chosen_prior_weight": best_pw,
                "chosen_ar_alpha": best_ar,
                "promoted_hybrid_weight": chosen_lgb_w,
                "champion_family": champ_family,
            }

        mean_base = float(np.mean(rmse_base_list))
        mean_dlnm = float(np.mean(rmse_dlnm_list))
        mean_champ = float(np.mean(rmse_champ_list))
        mean_3d_base = float(np.mean(rmse_3d_base_list))
        mean_3d_champ = float(np.mean(rmse_3d_champ_list))
        pois_floor = float(np.mean(pois_floor_list))
        exp_var_cap = 100.0 * (mean_base**2 - mean_champ**2) / max(mean_base**2 - pois_floor**2, 1e-6)
        skill_gain = round(100.0 * (mean_base - mean_champ) / max(mean_base, 1e-6), 2)
        skill_3d = round(100.0 * (mean_3d_base - mean_3d_champ) / max(mean_3d_base, 1e-6), 2)

        # Build production state on full consolidated history using inner-CV-selected hyperparameters
        state = compute_national_models(
            conn=conn,
            ridge_lambda=ridge_lambda,
            recency_half_life_yr=recency_half_life_yr,
            include_dow=include_dow,
            ar_alpha=0.20,
            use_smooth_splines=use_smooth_splines,
            use_night_humid_acclim=use_night_humid_acclim,
            use_wildfire_ozone=use_wildfire_ozone,
            use_clinical_ed=use_clinical_ed,
            use_harvesting=use_harvesting,
            use_vulnerable_exposure=use_vulnerable_exposure,
            per_uls_params=per_uls_params,
            hybrid_residuals=hybrid_full_residuals,
            use_ipma_bias=use_ipma_bias,
        )
        serialize_model_state(state)
        n_logged = log_forecasts_to_ledger(conn, state)
        ledger_ver = verify_forecast_ledger(conn, cons_cutoff)

        pre17_report = evaluate_pre2017_untreated_backtest(conn, per_uls_params)

        summary = {
            "cycle_label": cycle_label,
            "run_at": utc_now_iso(),
            "cv_mode": cv_mode,
            "train_cutoff": "2022-05-01",
            "holdout_window": "2022-05-01 to 2026-09-30 (5 summers)",
            "n_regions": len(rmse_champ_list),
            "mean_rmse_baseline": round(mean_base, 4),
            "mean_rmse_dlnm": round(mean_dlnm, 4),
            "mean_rmse_champion": round(mean_champ, 4),
            "skill_gain_vs_baseline_pct": skill_gain,
            "mean_rmse_3d_baseline": round(mean_3d_base, 4),
            "mean_rmse_3d_champion": round(mean_3d_champ, 4),
            "skill_gain_3d_spell_pct": skill_3d,
            "theoretical_poisson_floor_rmse": round(pois_floor, 4),
            "explainable_variance_captured_pct": round(min(exp_var_cap, 100.0), 1),
            "mean_brier_15pct": round(float(np.mean(brier_list)), 4),
            "mean_offpeak_r_rel3": round(float(np.mean(offpeak_r_list)), 3),
            "mean_floor_le5_pct": round(float(np.mean(floor_le5_list)), 1),
            "mean_qp_95_coverage_pct": round(100.0 * float(np.mean(qp_cov_list)), 1),
            "n_promoted_hybrid": n_promoted_hybrid,
            "n_eb_pooled_uls": n_eb_pooled,
            "n_negative_skill_uls": n_negative_skill,
            "provisional_cutoff_date": cons_cutoff,
            "forecast_ledger_rows": n_logged,
            "ledger_verification": ledger_ver,
        }

        audit_payload = {
            "summary": summary,
            "pre2017_untreated_holdout": pre17_report,
            "per_uls": per_uls_report,
        }

        conn.execute(
            """
            INSERT INTO self_improvement_runs(
                run_at, cycle_label, n_regions, mean_rmse_baseline, mean_rmse_dlnm,
                mean_rmse_champion, skill_gain_vs_baseline_pct, n_promoted_hybrid, details_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                summary["run_at"],
                cycle_label,
                summary["n_regions"],
                summary["mean_rmse_baseline"],
                summary["mean_rmse_dlnm"],
                summary["mean_rmse_champion"],
                summary["skill_gain_vs_baseline_pct"],
                summary["n_promoted_hybrid"],
                json.dumps(audit_payload, ensure_ascii=False),
            ),
        )
        conn.commit()
        set_meta(conn, "latest_champion_summary", summary)
        AUDIT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        AUDIT_REPORT_PATH.write_text(json.dumps(audit_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary
    finally:
        if own_conn:
            conn.close()
