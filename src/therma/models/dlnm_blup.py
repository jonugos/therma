"""Two-Stage Biophysical Quasi-Poisson / NB2 DLNM, Basagana-Ballester (2024) Daily-Summed Temporal Aggregation,
and Full-Covariance Multivariate Random-Effects Meta-Regression (mvmeta BLUP) for THERMA v1.0.0.

Implements:
1. Stage 0: Mortality-derived empirical Minimum Mortality Temperature (MMT) via 3-df natural cubic B-splines
   stabilized by cohort multivariate BLUP (eliminating fixed climatological temperature-percentile tautologies).
2. Stage 1: Unified 6-parameter daily biophysical cross-basis (acute supra-MMT heat, extreme curvature,
   psychrometric wet-bulb excess, nocturnal minimum deficit, 30-day acclimatization anomaly, and 6-21d harvesting),
   fitted either directly on daily mortality via damped log-link NB2/Quasi-Poisson IRLS or on weekly mortality
   via the Basagana-Ballester (2024) daily-summed nonlinear link:
       mu_{i,w}(theta_i) = sum_{d in w} B_{i,d} * exp(x_{i,d}^T theta_i)
   returning daily-scale parameter vectors theta_i and p x p Fisher inverse-information covariance matrices V_i.
3. Stage 2: Full-covariance multivariate random-effects meta-regression (Gasparrini et al., 2012; Sera et al., 2019):
       theta_hat_i ~ N_p(M_i Gamma, V_i + Psi)
   estimating between-location covariance Psi >= 0 via spectral-projected multivariate DerSimonian-Laird /
   Jackson-White method-of-moments, Cochran's Q, Higgins' I^2, in-sample location BLUPs (theta_BLUP_i, Sigma_BLUP_i),
   and Leave-One-Country-Out out-of-sample spatial meta-predictions (theta_meta_i*, V_meta_i*, Mahalanobis distance).
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from therma.models.discrete_nb2_scoring import estimate_nb2_dispersion_phi


def _shift_arr(x: np.ndarray, lag: int) -> np.ndarray:
    if lag <= 0:
        return x.copy()
    out = np.zeros_like(x, dtype=float)
    if lag < len(x):
        out[lag:] = x[:-lag]
    return out


def _lag_mean(x: np.ndarray, l_start: int, l_end: int) -> np.ndarray:
    acc = np.zeros_like(x, dtype=float)
    cnt = 0
    for l in range(l_start, l_end + 1):
        acc += _shift_arr(x, l)
        cnt += 1
    return acc / max(cnt, 1)


def _natural_cubic_basis_3df(t_arr: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Well-scaled 3-df smooth spline basis + intercept over standardized temperature u = (T - k1) / sd."""
    k0, k1, k2, k3 = [float(k) for k in knots]
    sc = max((k3 - k0) / 3.0, 2.0)
    u = (np.asarray(t_arr, dtype=float) - k1) / sc
    u_lo = (k0 - k1) / sc
    u_hi = (k2 - k1) / sc
    b1 = u
    b2 = (u ** 2) / 2.0
    b3 = (np.maximum(0.0, u - u_hi) ** 2 - np.maximum(0.0, u_lo - u) ** 2) / 2.0
    return np.column_stack([np.ones_like(u), b1, b2, b3])


def fit_mvmeta_blup(
    thetas: np.ndarray,
    covs: List[np.ndarray],
    M: np.ndarray,
    min_eig: float = 1e-6,
) -> Dict[str, Any]:
    """Full-covariance multivariate random-effects meta-regression (Gasparrini et al., 2012; Sera et al., 2019).

    thetas: (N, p) matrix of Stage-1 parameter vectors
    covs: list of N (p, p) Stage-1 asymptotic covariance matrices V_i
    M: (N, q) design matrix of standardized jurisdiction-level meta-predictors (including intercept)
    """
    N, p = thetas.shape
    q = M.shape[1]
    if N < max(q + 2, 4):
        gamma = np.zeros((q, p), dtype=float)
        gamma[0, :] = np.mean(thetas, axis=0)
        psi = np.diag(np.maximum(np.var(thetas, axis=0), min_eig))
        return {
            "Gamma": gamma,
            "Psi": psi,
            "blups": thetas.copy(),
            "blup_covs": [c.copy() for c in covs],
            "cochran_Q": 0.0,
            "df_Q": 0,
            "higgins_I2_pct": 0.0,
            "cov_gamma_inv": np.eye(q * p) * 1e-4,
        }

    # Step 1: Fixed-effect GLS estimate of Gamma (q x p)
    def _solve_gls(psi_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        XtWX = np.zeros((q * p, q * p), dtype=float)
        XtWy = np.zeros(q * p, dtype=float)
        for i in range(N):
            S_inv = np.linalg.pinv(covs[i] + psi_mat + 1e-7 * np.eye(p))
            Mi = np.kron(M[i : i + 1, :], np.eye(p))  # (p, q*p)
            XtWX += Mi.T @ S_inv @ Mi
            XtWy += Mi.T @ (S_inv @ thetas[i])
        reg = 1e-5 * np.eye(q * p)
        g_vec = np.linalg.solve(XtWX + reg, XtWy)
        return g_vec.reshape(q, p), np.linalg.pinv(XtWX + reg)

    gamma_fe, _ = _solve_gls(np.zeros((p, p), dtype=float))

    # Step 2: Multivariate Cochran's Q and Jackson-White / DerSimonian-Laird Psi estimation
    Q_stat = 0.0
    S_res = np.zeros((p, p), dtype=float)
    V_mean = np.zeros((p, p), dtype=float)
    w_sum = 0.0
    for i in range(N):
        r_i = thetas[i] - M[i] @ gamma_fe
        Vi_inv = np.linalg.pinv(covs[i] + 1e-7 * np.eye(p))
        Q_stat += float(r_i @ Vi_inv @ r_i)
        w_i = 1.0 / max(float(np.trace(covs[i])) / p, 1e-5)
        S_res += w_i * np.outer(r_i, r_i)
        V_mean += w_i * covs[i]
        w_sum += w_i

    df_Q = max(1, (N - q) * p)
    higgins_I2 = max(0.0, 100.0 * (Q_stat - df_Q) / max(Q_stat, 1e-6))

    scale_dof = max(float(N - q), 1.0) / float(N)
    psi_raw = (S_res / max(w_sum, 1e-9)) / max(scale_dof, 0.25) - (V_mean / max(w_sum, 1e-9))
    psi_sym = 0.5 * (psi_raw + psi_raw.T)
    eigvals, eigvecs = np.linalg.eigh(psi_sym)
    eigvals_psd = np.maximum(eigvals, min_eig)
    psi_hat = (eigvecs * eigvals_psd[None, :]) @ eigvecs.T

    # Step 3: Random-effects GLS Gamma and posterior location-specific BLUPs
    gamma_re, cov_gamma = _solve_gls(psi_hat)
    blups = np.zeros_like(thetas)
    blup_covs: List[np.ndarray] = []
    for i in range(N):
        prior_i = M[i] @ gamma_re
        tot_inv = np.linalg.pinv(covs[i] + psi_hat + 1e-7 * np.eye(p))
        W_shrink = psi_hat @ tot_inv
        blups[i] = prior_i + W_shrink @ (thetas[i] - prior_i)
        sigma_i = psi_hat - W_shrink @ psi_hat
        sigma_i = 0.5 * (sigma_i + sigma_i.T)
        blup_covs.append(sigma_i)

    return {
        "Gamma": gamma_re,
        "Psi": psi_hat,
        "cov_gamma": cov_gamma,
        "blups": blups,
        "blup_covs": blup_covs,
        "cochran_Q": round(float(Q_stat), 2),
        "df_Q": int(df_Q),
        "higgins_I2_pct": round(float(higgins_I2), 1),
    }


def predict_out_of_sample_meta(
    mvmeta_fit: Dict[str, Any],
    m_star: np.ndarray,
    M_train: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Out-of-sample multivariate meta-regression prediction for an unmonitored location (V_i*^-1 = 0).
    Returns (theta_meta, V_meta, mahalanobis_distance)."""
    Gamma = mvmeta_fit["Gamma"]
    Psi = mvmeta_fit["Psi"]
    cov_gamma = mvmeta_fit["cov_gamma"]
    p = Psi.shape[0]

    theta_meta = m_star @ Gamma
    M_kron = np.kron(m_star[None, :], np.eye(p))
    V_meta = Psi + M_kron @ cov_gamma @ M_kron.T
    V_meta = 0.5 * (V_meta + V_meta.T)

    # Mahalanobis distance in non-intercept covariate space
    if M_train.shape[1] > 1:
        Z_tr = M_train[:, 1:]
        z_s = m_star[1:]
        mu_z = np.mean(Z_tr, axis=0)
        cov_z = np.cov(Z_tr.T) + 1e-4 * np.eye(Z_tr.shape[1])
        diff = z_s - mu_z
        d_m = float(np.sqrt(max(0.0, diff @ np.linalg.pinv(cov_z) @ diff)))
    else:
        d_m = 0.0
    return theta_meta, V_meta, round(d_m, 3)


def fit_daily_irls_nb2(
    X: np.ndarray,
    y: np.ndarray,
    baseline: np.ndarray,
    weights_time: Optional[np.ndarray] = None,
    ridge_lambda: Any = 25.0,
    nonneg_mask: Optional[np.ndarray] = None,
    n_iter: int = 7,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Damped Gauss-Newton Quasi-Poisson / NB2 IRLS for daily mortality:
        mu_d(theta) = B_d * exp(X_d theta)
    Returns (theta_hat, Fisher_cov_V, phi_nb2)."""
    n, p = X.shape
    b = np.maximum(np.asarray(baseline, dtype=float), 0.5)
    yv = np.maximum(np.asarray(y, dtype=float), 0.0)
    wt = np.ones(n, dtype=float) if weights_time is None else np.asarray(weights_time, dtype=float)
    Xc = np.nan_to_num(X, nan=0.0)
    theta = np.zeros(p, dtype=float)
    phi = 50.0
    if np.ndim(ridge_lambda) == 1:
        P_mat = np.diag(np.asarray(ridge_lambda, dtype=float))
    else:
        P_mat = float(ridge_lambda) * np.eye(p)

    for it in range(n_iter):
        eta = np.clip(Xc @ theta, -0.50, 1.30)
        mu = np.maximum(0.5, b * np.exp(eta))
        if it == 2:
            phi = estimate_nb2_dispersion_phi(yv, mu)
        w = wt * (mu / (1.0 + mu / max(phi, 0.5)))
        z_work = eta + np.clip((yv - mu) / np.maximum(mu, 0.5), -1.5, 2.5)
        XtWX = (Xc.T * w[None, :]) @ Xc + P_mat
        XtWz = Xc.T @ (w * z_work)
        try:
            theta_new = np.linalg.solve(XtWX, XtWz)
        except np.linalg.LinAlgError:
            theta_new = np.linalg.lstsq(XtWX, XtWz, rcond=None)[0]
        if nonneg_mask is not None:
            theta_new = np.where(nonneg_mask, np.maximum(0.0, theta_new), theta_new)
        theta = 0.70 * theta_new + 0.30 * theta

    eta_f = np.clip(Xc @ theta, -0.50, 1.30)
    mu_f = np.maximum(0.5, b * np.exp(eta_f))
    phi_f = estimate_nb2_dispersion_phi(yv, mu_f)
    w_f = wt * (mu_f / (1.0 + mu_f / max(phi_f, 0.5)))
    H_f = (Xc.T * w_f[None, :]) @ Xc + P_mat
    V_hat = np.linalg.pinv(H_f)
    return theta, V_hat, phi_f


def fit_weekly_basagana_ballester_irls(
    X_daily_3d: np.ndarray,
    B_daily_2d: np.ndarray,
    day_valid_2d: np.ndarray,
    y_week: np.ndarray,
    weights_time: Optional[np.ndarray] = None,
    ridge_lambda: Any = 25.0,
    nonneg_mask: Optional[np.ndarray] = None,
    n_iter: int = 7,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Basagana & Ballester (Lancet Planetary Health, 2024) Daily-Summed Temporal-Aggregation-Consistent
    Quasi-Poisson / NB2 Gauss-Newton IRLS:
        mu_{w,d}(theta) = B_{w,d} * exp(x_{w,d}^T theta)
        mu_w(theta) = sum_{d in w} mu_{w,d}(theta)
        J_w(theta) = d(mu_w)/d(theta) = sum_{d in w} mu_{w,d}(theta) * x_{w,d}

    X_daily_3d: (W, 7, p) daily cross-basis tensor for each ISO week w
    B_daily_2d: (W, 7) daily baseline deaths (B_w / n_valid_days_w)
    day_valid_2d: (W, 7) binary mask of valid days in each week
    y_week: (W,) observed weekly mortality counts
    Returns daily-scale (theta_hat, Fisher_cov_V, phi_nb2).
    """
    W, D, p = X_daily_3d.shape
    Xc = np.nan_to_num(X_daily_3d, nan=0.0)
    Bd = np.maximum(np.nan_to_num(B_daily_2d, nan=0.0), 0.0) * day_valid_2d
    yv = np.maximum(np.asarray(y_week, dtype=float), 0.0)
    wt = np.ones(W, dtype=float) if weights_time is None else np.asarray(weights_time, dtype=float)
    theta = np.zeros(p, dtype=float)
    phi = 50.0
    if np.ndim(ridge_lambda) == 1:
        P_mat = np.diag(np.asarray(ridge_lambda, dtype=float))
    else:
        P_mat = float(ridge_lambda) * np.eye(p)

    for it in range(n_iter):
        eta_d = np.clip(np.einsum("wdp,p->wd", Xc, theta), -0.50, 1.35)
        mu_d = Bd * np.exp(eta_d)
        mu_w = np.maximum(0.5, np.sum(mu_d, axis=1))
        if it == 2:
            phi = estimate_nb2_dispersion_phi(yv, mu_w)
        # Jacobian of log(mu_w) w.r.t. theta: (1/mu_w) * sum_d mu_{w,d} x_{w,d}
        J_log = np.einsum("wd,wdp->wp", mu_d, Xc) / mu_w[:, None]
        w_nb = wt * (mu_w / (1.0 + mu_w / max(phi, 0.5)))
        grad_step = np.clip((yv - mu_w) / mu_w, -1.5, 2.5)
        H_gn = (J_log.T * w_nb[None, :]) @ J_log + P_mat
        rhs = J_log.T @ (w_nb * grad_step) - P_mat @ theta
        try:
            delta = np.linalg.solve(H_gn, rhs)
        except np.linalg.LinAlgError:
            delta = np.linalg.lstsq(H_gn, rhs, rcond=None)[0]
        theta_new = theta + 0.75 * delta
        if nonneg_mask is not None:
            theta_new = np.where(nonneg_mask, np.maximum(0.0, theta_new), theta_new)
        theta = np.clip(theta_new, -1.5, 2.5)

    eta_df = np.clip(np.einsum("wdp,p->wd", Xc, theta), -0.50, 1.35)
    mu_df = Bd * np.exp(eta_df)
    mu_wf = np.maximum(0.5, np.sum(mu_df, axis=1))
    phi_f = estimate_nb2_dispersion_phi(yv, mu_wf)
    J_log_f = np.einsum("wd,wdp->wp", mu_df, Xc) / mu_wf[:, None]
    w_f = wt * (mu_wf / (1.0 + mu_wf / max(phi_f, 0.5)))
    H_f = (J_log_f.T * w_f[None, :]) @ J_log_f + P_mat
    V_hat = np.linalg.pinv(H_f)
    return theta, V_hat, phi_f


def predict_weekly_basagana_ballester(
    X_daily_3d: np.ndarray,
    B_daily_2d: np.ndarray,
    day_valid_2d: np.ndarray,
    theta: np.ndarray,
    Sigma_theta: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict weekly expected mortality mu_w = sum_d B_{w,d} exp(x_{w,d}^T theta) and Delta-method log-rate
    epistemic variance sigma_epi_w^2 = J_log_w^T Sigma_theta J_log_w."""
    Xc = np.nan_to_num(X_daily_3d, nan=0.0)
    Bd = np.maximum(np.nan_to_num(B_daily_2d, nan=0.0), 0.0) * day_valid_2d
    eta_d = np.clip(np.einsum("wdp,p->wd", Xc, theta), -0.45, 1.30)
    mu_d = Bd * np.exp(eta_d)
    mu_w = np.maximum(0.5, np.sum(mu_d, axis=1))
    if Sigma_theta is not None:
        J_log = np.einsum("wd,wdp->wp", mu_d, Xc) / mu_w[:, None]
        var_epi = np.maximum(0.0, np.einsum("wp,pq,wq->w", J_log, Sigma_theta, J_log))
    else:
        var_epi = np.zeros(len(mu_w), dtype=float)
    return mu_w, var_epi


def estimate_empirical_mmt_cohort(
    unit_daily_frames: Dict[str, Dict[str, Any]],
    train_cutoff: str = "2022-01-01",
    covid_start: str = "2020-03-01",
    covid_end: str = "2022-03-15",
) -> Dict[str, Dict[str, float]]:
    """Stage 0: Estimate mortality-derived empirical MMT and MMP across a cohort using 3-df natural cubic
    B-splines stabilized by multivariate BLUP strictly on pre-cutoff non-pandemic training data.
    NEVER hardcodes MMT to a fixed climatological percentile."""
    cut_ts = pd.Timestamp(train_cutoff)
    c0, c1 = pd.Timestamp(covid_start), pd.Timestamp(covid_end)

    stage1_ids: List[str] = []
    stage1_gammas: List[np.ndarray] = []
    stage1_covs: List[np.ndarray] = []
    stage1_meta: List[List[float]] = []
    unit_knots: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for uid, u in sorted(unit_daily_frames.items()):
        t_daily = u["tavg_daily"]
        dt_d = u["dates_daily"]
        y_p = u["y_period"]
        b_p = u["b_period"]
        dt_p = u["dates_period"]
        tr_d = dt_d < cut_ts
        if int(tr_d.sum()) < 250:
            continue
        t_tr_valid = t_daily[tr_d]
        t_tr_valid = t_tr_valid[np.isfinite(t_tr_valid)]
        if len(t_tr_valid) < 180:
            continue
        knots = np.percentile(t_tr_valid, [30, 60, 82, 97])
        if knots[3] - knots[0] < 3.0:
            continue
        unit_knots[uid] = (knots, t_tr_valid)

        # Evaluate 3-df natural cubic B-spline on blended acute (0-3d) + sub-acute (4-14d) daily temperature
        t_l07 = 0.65 * _lag_mean(t_daily, 0, 3) + 0.35 * _lag_mean(t_daily, 4, 14)
        B_spl_d = _natural_cubic_basis_3df(t_l07, knots)

        # Restrict Stage-0 U-curve estimation to non-winter warm half-year (Apr-Oct Boreal / Oct-Apr Austral / all Tropical)
        # to exclude winter respiratory/influenza confounding while preserving the cool-to-hot mortality minimum
        lat_u = float(u.get("lat", 40.0))
        mos_p = dt_p.month.to_numpy()
        if lat_u >= 15.0:
            non_winter = (mos_p >= 4) & (mos_p <= 10)
        elif lat_u <= -15.0:
            non_winter = (mos_p >= 10) | (mos_p <= 4)
        else:
            non_winter = np.ones(len(dt_p), dtype=bool)

        tr_p = (dt_p < cut_ts) & non_winter & (~((dt_p >= c0) & (dt_p <= c1))) & np.isfinite(y_p) & np.isfinite(b_p) & (b_p > 0.5)
        if int(tr_p.sum()) < 24:
            tr_p = (dt_p < cut_ts) & (~((dt_p >= c0) & (dt_p <= c1))) & np.isfinite(y_p) & np.isfinite(b_p) & (b_p > 0.5)
        if int(tr_p.sum()) < 24:
            continue

        # Fit against secular linear trend ONLY (not seasonal sinusoid) so the true U-shaped cold + heat
        # mortality curve is preserved (Gasparrini et al. Lancet 2015; Masselot et al. Lancet Planet Health 2023)
        t_yr_p = (dt_p.year.to_numpy(dtype=float) - 2015.0) + dt_p.dayofyear.to_numpy(dtype=float) / 365.25
        A_tr = np.column_stack([np.ones(int(tr_p.sum())), t_yr_p[tr_p]])
        c_tr = np.linalg.lstsq(A_tr, y_p[tr_p], rcond=None)[0]
        b_trend = np.maximum(1.0, c_tr[0] + c_tr[1] * t_yr_p)

        if u["resolution"] == "daily":
            g_hat, V_hat, _ = fit_daily_irls_nb2(B_spl_d[tr_p], y_p[tr_p], b_trend[tr_p], ridge_lambda=2.0, nonneg_mask=None, n_iter=7)
        else:
            wk_idx = u["week_day_indices"]
            wk_val = u["week_day_valid"]
            B_spl_3d = B_spl_d[wk_idx]
            b_2d = (b_trend / np.maximum(np.sum(wk_val, axis=1), 1.0))[:, None] * wk_val
            g_hat, V_hat, _ = fit_weekly_basagana_ballester_irls(
                B_spl_3d[tr_p], b_2d[tr_p], wk_val[tr_p], y_p[tr_p], ridge_lambda=2.0, nonneg_mask=None, n_iter=7
            )

        stage1_ids.append(uid)
        stage1_gammas.append(g_hat[1:])
        stage1_covs.append(V_hat[1:, 1:])
        stage1_meta.append([1.0, float(u.get("warm_tmean_c", 20.0)), float(u.get("elderly_pct", 18.0))])

    out: Dict[str, Dict[str, float]] = {}
    if len(stage1_ids) >= 5:
        M_mat = np.asarray(stage1_meta, dtype=float)
        M_std = M_mat.copy()
        for j in range(1, M_mat.shape[1]):
            sd = float(np.std(M_mat[:, j]))
            M_std[:, j] = (M_mat[:, j] - float(np.mean(M_mat[:, j]))) / max(sd, 1e-4)
        mv = fit_mvmeta_blup(np.vstack(stage1_gammas), stage1_covs, M_std)
        blup_g = mv["blups"]
    else:
        blup_g = np.vstack(stage1_gammas) if stage1_gammas else np.zeros((0, 3))

    for i, uid in enumerate(stage1_ids):
        knots, t_tr_valid = unit_knots[uid]
        p50_t = float(np.percentile(t_tr_valid, 50))
        lo_pct = 35.0 if p50_t >= 22.0 else 45.0
        t_lo = float(np.percentile(t_tr_valid, lo_pct))
        t_hi = float(np.percentile(t_tr_valid, 92))
        grid = np.linspace(t_lo, t_hi, 81)
        curve = _natural_cubic_basis_3df(grid, knots)[:, 1:] @ blup_g[i]
        best_idx = int(np.argmin(curve))
        mmt_est = float(grid[best_idx])
        mmp_est = float(100.0 * np.mean(t_tr_valid <= mmt_est))
        out[uid] = {"mmt_c": round(mmt_est, 2), "mmp_pct": round(mmp_est, 1)}
    return out


def build_daily_biophysical_cross_basis(
    tavg: np.ndarray,
    tmax: np.ndarray,
    tmin: np.ndarray,
    twb_max: np.ndarray,
    mmt_c: float,
    train_warm_mask: np.ndarray,
    early_warm_mask: np.ndarray,
    frozen_meta: Optional[Dict[str, Any]] = None,
    t2mdew: Optional[np.ndarray] = None,
    solar_mj: Optional[np.ndarray] = None,
    wspd_kmh: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Construct the nested 6-column daily biophysical heat-mortality cross-basis:
    [0] acute_mmt (0-3d lag mean of supra-MMT Tavg / 5; Stage-0 mortality-derived MMT)
    [1] tmax_curv (0-3d lag mean of supra-P88 Tmax^1.2 / 5)
    [2] night_ehf (dry-heat-orthogonalized 0.55 * 0-3d nocturnal Tmin excess + 0.45 * 1-6d heat-dome EHF storage)
    [3] humid_rad_stag (dry-heat-orthogonalized 0-3d observed vapour pressure + shortwave solar load
        + calm-wind stagnation + wet-bulb Twb excess above dry heat)
    [4] acclim_30d (dry-heat-orthogonalized 0-3d supra-MMT * causal 30-day thermal anomaly, upweighted early season)
    [5] harvesting_6_21d (negated 6-21d lagged heatwave shock above max(MMT+1.5, P85) / 5; non-negative coeff => <= 0)
    Note: meta also stores p75_tmax_c and p90_tmax_c for nested 'Just Max Temp' M1/M2/M3 comparators.
    """
    tw = train_warm_mask if int(np.sum(train_warm_mask)) >= 60 else np.ones(len(tavg), dtype=bool)
    td = np.asarray(t2mdew, dtype=float) if t2mdew is not None else (tmin - 2.0)
    td = np.where(np.isfinite(td), td, tmin - 2.0)
    sol = np.asarray(solar_mj, dtype=float) if solar_mj is not None else np.full(len(tavg), 20.0, dtype=float)
    sol = np.where(np.isfinite(sol), sol, 20.0)
    ws = np.asarray(wspd_kmh, dtype=float) if wspd_kmh is not None else np.full(len(tavg), 10.0, dtype=float)
    ws = np.where(np.isfinite(ws), ws, 10.0)

    ea_hpa = 6.112 * np.exp((17.67 * td) / np.maximum(td + 243.5, 50.0))
    u2 = np.clip(ws / 3.6, 0.3, 18.0)
    q_rad = np.maximum(0.0, sol - 16.0) * 0.18

    if frozen_meta is not None:
        p75_tx = float(frozen_meta["p75_tmax_c"])
        p88_tx = float(frozen_meta.get("p88_tmax_c", frozen_meta["p90_tmax_c"]))
        p90_tx = float(frozen_meta["p90_tmax_c"])
        p85_ta = float(frozen_meta["p85_tavg_c"])
        p82_twb = float(frozen_meta["p82_twb_c"])
        tn_thr = float(frozen_meta["tn_thr_c"])
        p72_hr = float(frozen_meta.get("p72_hr", frozen_meta.get("p70_hr", 0.0)))
    else:
        p75_tx = float(np.nanpercentile(tmax[tw], 75))
        p88_tx = float(np.nanpercentile(tmax[tw], 88))
        p90_tx = float(np.nanpercentile(tmax[tw], 90))
        p85_ta = float(np.nanpercentile(tavg[tw], 85))
        p82_twb = float(np.nanpercentile(twb_max[tw], 82))
        tn_thr = max(18.0, float(np.nanpercentile(tmin[tw], 80)))
        hr_tmp = np.maximum(0.0, 0.33 * ea_hpa - 0.70 * u2 + q_rad - 2.0) + 0.5 * np.maximum(0.0, twb_max - p82_twb)
        p72_hr = float(np.nanpercentile(hr_tmp[tw], 72))

    exc_mmt = np.maximum(0.0, tavg - float(mmt_c))
    exc_hw = np.maximum(0.0, tavg - max(float(mmt_c) + 1.5, p85_ta))

    x0 = _lag_mean(exc_mmt / 5.0, 0, 3)
    x1 = _lag_mean(np.power(np.maximum(0.0, tmax - p88_tx), 1.2) / 5.0, 0, 3)

    noc = _lag_mean(np.maximum(0.0, tmin - tn_thr) / 3.0, 0, 3)
    ehf_cum = _lag_mean(exc_mmt / 5.0, 1, 6) * (0.60 + 0.40 * noc)
    r2 = 0.55 * noc + 0.45 * ehf_cum

    hr_raw = np.maximum(0.0, 0.33 * ea_hpa - 0.70 * u2 + q_rad - 2.0) + 0.5 * np.maximum(0.0, twb_max - p82_twb)
    r3 = _lag_mean(np.maximum(0.0, hr_raw - p72_hr) / 3.0, 0, 3)

    t_roll30 = pd.Series(tavg).shift(1).rolling(30, min_periods=10).mean().bfill().to_numpy(dtype=float)
    early_w = np.where(early_warm_mask, 1.35, 1.00)
    r4 = _lag_mean((exc_mmt / 5.0) * (np.maximum(0.0, tavg - t_roll30) / 5.0) * early_w, 0, 3)

    A_all = np.column_stack([np.ones(len(x0)), x0, x1])
    if frozen_meta is not None and "orth_c2" in frozen_meta and "orth_c3" in frozen_meta and "orth_c4" in frozen_meta:
        c2 = np.asarray(frozen_meta["orth_c2"], dtype=float)
        c3 = np.asarray(frozen_meta["orth_c3"], dtype=float)
        c4 = np.asarray(frozen_meta["orth_c4"], dtype=float)
    else:
        c2 = np.linalg.lstsq(A_all[tw], r2[tw], rcond=None)[0]
        c3 = np.linalg.lstsq(A_all[tw], r3[tw], rcond=None)[0]
        c4 = np.linalg.lstsq(A_all[tw], r4[tw], rcond=None)[0]
    x2 = np.maximum(0.0, r2 - A_all @ c2)
    x3 = np.maximum(0.0, r3 - A_all @ c3)
    x4 = np.maximum(0.0, r4 - A_all @ c4)
    x5 = -_lag_mean(exc_hw, 6, 21) / 5.0

    X = np.column_stack([x0, x1, x2, x3, x4, x5])
    meta: Dict[str, Any] = {
        "p75_tmax_c": round(p75_tx, 2),
        "p85_tavg_c": round(p85_ta, 2),
        "p88_tmax_c": round(p88_tx, 2),
        "p90_tmax_c": round(p90_tx, 2),
        "p82_twb_c": round(p82_twb, 2),
        "tn_thr_c": round(tn_thr, 2),
        "p72_hr": round(p72_hr, 3),
        "orth_c2": c2.tolist(),
        "orth_c3": c3.tolist(),
        "orth_c4": c4.tolist(),
    }
    return X, meta
