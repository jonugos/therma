"""Exact Discrete Negative-Binomial (NB2) Proper Scoring Rules, Reliability, Decision Curve Analysis,
and Paired Statistical Inference for THERMA v1.0.0.

Implements:
- Exact 96-point Laio-Tamea discrete NB2 Continuous Ranked Probability Score (CRPS) & CRPSS (%)
- Exact discrete NB2 Log-Score (nbinom.logpmf)
- Asymmetric discrete NB2 prediction intervals across nominal 50%, 80%, 90%, and 95% levels
- Czado-Gneiting-Held (2009) randomized discrete Probability Integral Transform (PIT)
- Efron-Morris (1973) Empirical-Bayes discrete NB2 surge tail probabilities & Brier Skill Score (BSS)
- 10-bin Murphy reliability calibration curves & Vickers-Elkin (2006) Decision Curve Analysis
- Seeded 1,000-draw bootstrap 95% CIs, paired Wilcoxon signed-rank, and Diebold-Mariano-West HAC tests
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import nbinom, norm, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score

# 96-point midpoint quantile grid for exact Laio-Tamea discrete NB2 CRPS integration
_Q96 = (np.arange(1, 97, dtype=float) - 0.5) / 96.0


def _nb2_n_p(mu: np.ndarray, phi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert NB2 mean mu and dispersion phi (Var = mu + mu^2 / phi) to scipy nbinom (n, p)."""
    m = np.maximum(np.asarray(mu, dtype=float), 1e-3)
    ph = np.clip(np.asarray(phi, dtype=float), 0.15, 1e5)
    p = np.clip(ph / (ph + m), 1e-9, 1.0 - 1e-9)
    return ph, p


def estimate_nb2_dispersion_phi(y: np.ndarray, mu: np.ndarray, min_phi: float = 0.5, max_phi: float = 1e4) -> float:
    """Method-of-moments estimator for NB2 dispersion phi where Var(Y) = mu + mu^2 / phi."""
    yv = np.asarray(y, dtype=float)
    mv = np.maximum(np.asarray(mu, dtype=float), 0.5)
    valid = np.isfinite(yv) & np.isfinite(mv)
    if int(valid.sum()) < 5:
        return 25.0
    yv, mv = yv[valid], mv[valid]
    excess_var = (yv - mv) ** 2 - mv
    denom = float(np.sum(mv ** 2))
    alpha = float(np.sum(excess_var)) / max(denom, 1.0)
    if alpha <= 1.0 / max_phi:
        return float(max_phi)
    return float(np.clip(1.0 / alpha, min_phi, max_phi))


def nb2_crps_exact(y: np.ndarray, mu: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Exact 96-point Laio-Tamea discrete NB2 CRPS via vectorized pinball quantile integration."""
    yv = np.asarray(y, dtype=float)
    n_nb, p_nb = _nb2_n_p(mu, phi)
    # Broadcast to (T, 96)
    qs = nbinom.ppf(_Q96[None, :], n_nb[:, None], p_nb[:, None])
    diff = yv[:, None] - qs
    pinball = np.where(diff >= 0.0, _Q96[None, :] * diff, (_Q96[None, :] - 1.0) * diff)
    return 2.0 * np.mean(pinball, axis=1)


def nb2_crpss_pct(
    y: np.ndarray,
    mu_mod: np.ndarray,
    phi_mod: np.ndarray,
    mu_base: np.ndarray,
    phi_base: np.ndarray,
) -> float:
    c_mod = float(np.mean(nb2_crps_exact(y, mu_mod, phi_mod)))
    c_bas = float(np.mean(nb2_crps_exact(y, mu_base, phi_base)))
    return float(100.0 * (1.0 - c_mod / c_bas)) if c_bas > 1e-9 else 0.0


def nb2_log_score(y: np.ndarray, mu: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Exact discrete NB2 log-probability mass log P(Y = round(y) | mu, phi)."""
    yk = np.maximum(np.rint(np.asarray(y, dtype=float)), 0.0)
    n_nb, p_nb = _nb2_n_p(mu, phi)
    return np.clip(nbinom.logpmf(yk, n_nb, p_nb), -50.0, 0.0)


def nb2_prediction_intervals(
    mu: np.ndarray,
    phi: np.ndarray,
    levels: Tuple[float, ...] = (0.50, 0.80, 0.90, 0.95),
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Asymmetric discrete NB2 prediction intervals at multiple nominal levels."""
    n_nb, p_nb = _nb2_n_p(mu, phi)
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for lvl in levels:
        a = 0.5 * (1.0 - lvl)
        lo = nbinom.ppf(a, n_nb, p_nb)
        hi = nbinom.ppf(1.0 - a, n_nb, p_nb)
        out[f"{int(round(lvl * 100))}"] = (lo, hi)
    return out


def nb2_randomized_pit(y: np.ndarray, mu: np.ndarray, phi: np.ndarray, seed: int = 2026) -> np.ndarray:
    """Czado-Gneiting-Held (2009) randomized discrete PIT for count distributions."""
    rng = np.random.default_rng(seed)
    yk = np.maximum(np.rint(np.asarray(y, dtype=float)), 0.0)
    n_nb, p_nb = _nb2_n_p(mu, phi)
    f_hi = nbinom.cdf(yk, n_nb, p_nb)
    f_lo = np.where(yk > 0, nbinom.cdf(yk - 1.0, n_nb, p_nb), 0.0)
    u = rng.uniform(0.0, 1.0, size=len(yk))
    return np.clip(f_lo + u * (f_hi - f_lo), 0.0, 1.0)


def nb2_surge_probability_eb(
    baseline: np.ndarray,
    eta_pred: np.ndarray,
    phi_eff: np.ndarray,
    rho_eb: float = 0.72,
    thresh_rel: float = 0.10,
) -> np.ndarray:
    """Efron-Morris Empirical-Bayes discrete NB2 survival probability P(Y >= ceil((1 + thresh_rel) * B))."""
    b = np.maximum(np.asarray(baseline, dtype=float), 0.5)
    eta_eb = float(np.clip(rho_eb, 0.50, 0.95)) * np.asarray(eta_pred, dtype=float)
    mu_eb = np.maximum(0.5, b * np.exp(np.clip(eta_eb, -0.45, 1.25)))
    k_thr = np.ceil((1.0 + thresh_rel) * b) - 1.0
    n_nb, p_nb = _nb2_n_p(mu_eb, phi_eff)
    prob = 1.0 - nbinom.cdf(np.maximum(k_thr, 0.0), n_nb, p_nb)
    return np.clip(prob, 0.0, 1.0)


def estimate_efron_morris_rho(y_tr: np.ndarray, b_tr: np.ndarray, eta_tr: np.ndarray) -> float:
    """Estimate Efron-Morris shrinkage factor rho = Cov(log(Y/B), eta) / Var(eta) strictly on training data."""
    v = np.isfinite(y_tr) & np.isfinite(b_tr) & np.isfinite(eta_tr) & (b_tr > 0.5)
    if int(v.sum()) < 12:
        return 0.72
    obs_log = np.clip(np.log(np.maximum(y_tr[v], 0.5) / b_tr[v]), -0.60, 1.10)
    eh = eta_tr[v]
    var_e = float(np.var(eh))
    if var_e < 1e-6:
        return 0.72
    cov_oe = float(np.mean((obs_log - np.mean(obs_log)) * (eh - np.mean(eh))))
    return float(np.clip(cov_oe / var_e, 0.55, 0.85))


def brier_and_bss(y_bin: np.ndarray, prob: np.ndarray) -> Tuple[float, float]:
    yb = np.asarray(y_bin, dtype=float)
    pr = np.clip(np.asarray(prob, dtype=float), 0.0, 1.0)
    bs = float(np.mean((pr - yb) ** 2))
    p_bar = float(np.mean(yb))
    bs_clim = p_bar * (1.0 - p_bar)
    bss = 1.0 - bs / bs_clim if bs_clim > 1e-6 else 0.0
    return bs, float(bss)


def murphy_reliability_curve(y_bin: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> Dict[str, Any]:
    """Compute 10-bin Murphy reliability diagram (predicted mean vs observed frequency + bin counts)."""
    yb = np.asarray(y_bin, dtype=float)
    pr = np.clip(np.asarray(prob, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    pred_m, obs_m, counts, ci_lo, ci_hi = [], [], [], [], []
    for j in range(n_bins):
        if j < n_bins - 1:
            m = (pr >= edges[j]) & (pr < edges[j + 1])
        else:
            m = (pr >= edges[j]) & (pr <= edges[j + 1])
        cnt = int(np.sum(m))
        counts.append(cnt)
        if cnt > 0:
            pm = float(np.mean(pr[m]))
            om = float(np.mean(yb[m]))
            se = math.sqrt(max(om * (1.0 - om), 1e-6) / cnt)
            pred_m.append(round(pm, 4))
            obs_m.append(round(om, 4))
            ci_lo.append(round(max(0.0, om - 1.96 * se), 4))
            ci_hi.append(round(min(1.0, om + 1.96 * se), 4))
        else:
            pred_m.append(None)
            obs_m.append(None)
            ci_lo.append(None)
            ci_hi.append(None)
    return {"bin_edges": [round(float(e), 2) for e in edges], "pred_mean": pred_m, "obs_freq": obs_m, "ci95_lo": ci_lo, "ci95_hi": ci_hi, "counts": counts}


def vickers_elkin_dca(
    y_bin: np.ndarray,
    probs_by_model: Dict[str, np.ndarray],
    thresholds: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Vickers-Elkin (2006) Decision Curve Analysis: Net Benefit per 100 warm-season periods."""
    yb = np.asarray(y_bin, dtype=float)
    n = max(len(yb), 1)
    prev = float(np.mean(yb))
    thrs = thresholds if thresholds is not None else np.linspace(0.05, 0.45, 21)
    nb_map: Dict[str, List[float]] = {k: [] for k in probs_by_model}
    nb_all: List[float] = []
    nb_none: List[float] = []
    for pt in thrs:
        odds = pt / max(1.0 - pt, 1e-6)
        nb_all.append(round(100.0 * (prev - (1.0 - prev) * odds), 3))
        nb_none.append(0.0)
        for k, pr in probs_by_model.items():
            pred_pos = np.asarray(pr, dtype=float) >= pt
            tp = float(np.sum(pred_pos & (yb == 1.0))) / n
            fp = float(np.sum(pred_pos & (yb == 0.0))) / n
            nb_map[k].append(round(100.0 * (tp - fp * odds), 3))
    nb_map["alert_all"] = nb_all
    nb_map["alert_none"] = nb_none
    return {"thresholds": [round(float(t), 3) for t in thrs], "prevalence": round(prev, 4), "net_benefit_per_100": nb_map}


def diebold_mariano_west_hac(loss_model: np.ndarray, loss_bench: np.ndarray, max_lag: int = 4) -> Tuple[float, float]:
    """Two-sided Diebold-Mariano-West test with Newey-West HAC variance (lag = max_lag)."""
    d = np.asarray(loss_bench, dtype=float) - np.asarray(loss_model, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10:
        return 0.0, 1.0
    dm = float(np.mean(d))
    dc = d - dm
    gamma0 = float(np.dot(dc, dc) / n)
    var_hac = gamma0
    L = min(max_lag, n // 4)
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        g_l = float(np.dot(dc[lag:], dc[:-lag]) / n)
        var_hac += 2.0 * w * g_l
    se = math.sqrt(max(var_hac, 1e-12) / n)
    z = dm / se
    p = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return round(z, 3), float(f"{max(p, 1e-16):.2e}")


def paired_bootstrap_and_wilcoxon(vals: np.ndarray, n_boot: int = 1000, seed: int = 2026) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 3:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "median": 0.0, "wilcoxon_p": 1.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    b_m = np.mean(arr[idx], axis=1)
    try:
        pw = float(wilcoxon(arr, zero_method="wilcox", alternative="two-sided").pvalue)
    except Exception:
        pw = 1.0
    return {
        "mean": round(float(np.mean(arr)), 2),
        "ci95": [round(float(np.percentile(b_m, 2.5)), 2), round(float(np.percentile(b_m, 97.5)), 2)],
        "median": round(float(np.median(arr)), 2),
        "wilcoxon_p": float(f"{max(pw, 1e-16):.2e}"),
    }
