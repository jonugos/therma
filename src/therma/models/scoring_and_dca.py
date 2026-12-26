"""Proper probabilistic scoring rules, HAC inference, moving-block bootstrap CIs, and Vickers-Elkin DCA for THERMA v1.0.0."""

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.special import erf
from scipy.stats import norm
from sklearn.metrics import brier_score_loss, roc_auc_score


def _rmse(y: np.ndarray, p: np.ndarray) -> float:
    d = np.asarray(y, dtype=float) - np.asarray(p, dtype=float)
    return float(math.sqrt(float(np.mean(d * d))))


def gaussian_crps(y_true: np.ndarray, mu_pred: np.ndarray, sigma_pred: np.ndarray) -> np.ndarray:
    """Closed-form Continuous Ranked Probability Score (CRPS) for predictive Normal/Quasi-Poisson distributions.

    CRPS(N(mu, sigma^2), y) = sigma * [z * (2 * Phi(z) - 1) + 2 * phi(z) - 1 / sqrt(pi)], where z = (y - mu) / sigma.
    """
    y = np.asarray(y_true, dtype=float)
    mu = np.asarray(mu_pred, dtype=float)
    sig = np.maximum(np.asarray(sigma_pred, dtype=float), 1e-3)
    z = (y - mu) / sig
    phi = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    Phi = 0.5 * (1.0 + erf(z / math.sqrt(2.0)))
    return sig * (z * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / math.sqrt(math.pi))


def compute_crpss(
    y_true: np.ndarray,
    mu_pred: np.ndarray,
    sigma_pred: np.ndarray,
    mu_base: np.ndarray,
    sigma_base: np.ndarray,
) -> Tuple[float, float, float]:
    """Return (mean_crps_model, mean_crps_base, crpss_pct)."""
    c_m = float(np.mean(gaussian_crps(y_true, mu_pred, sigma_pred)))
    c_b = float(np.mean(gaussian_crps(y_true, mu_base, sigma_base)))
    crpss = 100.0 * (1.0 - c_m / max(c_b, 1e-6))
    return round(c_m, 4), round(c_b, 4), round(crpss, 2)


def winkler_interval_score(
    y_true: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    alpha: float = 0.05,
) -> float:
    """Proper (1 - alpha) Winkler Interval Score (lower is better; penalizes width and interval misses)."""
    y = np.asarray(y_true, dtype=float)
    l = np.asarray(lo, dtype=float)
    u = np.asarray(hi, dtype=float)
    width = np.maximum(u - l, 0.0)
    below = np.maximum(l - y, 0.0) * (2.0 / alpha)
    above = np.maximum(y - u, 0.0) * (2.0 / alpha)
    return float(np.mean(width + below + above))


def compute_winkler_skill(
    y_true: np.ndarray,
    lo_model: np.ndarray,
    hi_model: np.ndarray,
    lo_base: np.ndarray,
    hi_base: np.ndarray,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """Return (wis_model, wis_base, wis_skill_pct)."""
    w_m = winkler_interval_score(y_true, lo_model, hi_model, alpha=alpha)
    w_b = winkler_interval_score(y_true, lo_base, hi_base, alpha=alpha)
    skill = 100.0 * (1.0 - w_m / max(w_b, 1e-6))
    return round(w_m, 4), round(w_b, 4), round(skill, 2)


def diebold_mariano_hac_pvalue(
    y_true: np.ndarray,
    pred_model: np.ndarray,
    pred_base: np.ndarray,
    max_lag: int = 7,
) -> Tuple[float, float]:
    """Two-sided Diebold-Mariano test with Newey-West Bartlett-kernel HAC variance on squared errors.

    Negative DM statistic indicates pred_model has lower squared error than pred_base.
    """
    y = np.asarray(y_true, dtype=float)
    pm = np.asarray(pred_model, dtype=float)
    pb = np.asarray(pred_base, dtype=float)
    d = (y - pm) ** 2 - (y - pb) ** 2
    n = len(d)
    if n < 12:
        return 0.0, 1.0
    d_mean = float(np.mean(d))
    dc = d - d_mean
    gamma0 = float(np.dot(dc, dc)) / float(n)
    hac = gamma0
    L = min(int(max_lag), max(1, n // 4))
    for lag in range(1, L + 1):
        w = 1.0 - (lag / float(L + 1))
        cov = float(np.dot(dc[lag:], dc[:-lag])) / float(n)
        hac += 2.0 * w * cov
    if hac <= 1e-12:
        return 0.0, 1.0
    dm_stat = d_mean / math.sqrt(hac / float(n))
    p_val = float(2.0 * norm.sf(abs(dm_stat)))
    return round(dm_stat, 3), float(p_val)


def moving_block_bootstrap_skill_ci(
    y_true: np.ndarray,
    pred_model: np.ndarray,
    pred_base: np.ndarray,
    block_len: int = 7,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Deterministic moving-block bootstrap 95% confidence interval [ci_lo, ci_hi] for RMSE skill (%)."""
    y = np.asarray(y_true, dtype=float)
    pm = np.asarray(pred_model, dtype=float)
    pb = np.asarray(pred_base, dtype=float)
    n = len(y)
    if n < 10:
        return 0.0, 0.0
    bl = min(max(1, int(block_len)), max(1, n // 3))
    n_blocks = int(math.ceil(n / float(bl)))
    max_start = max(1, n - bl + 1)
    rng = np.random.default_rng(seed)

    se_m = (y - pm) ** 2
    se_b = (y - pb) ** 2
    skills = np.empty(n_boot, dtype=float)
    starts = rng.integers(0, max_start, size=(n_boot, n_blocks))
    offsets = np.arange(bl)
    for b in range(n_boot):
        idx = (starts[b][:, None] + offsets[None, :]).ravel()[:n]
        rm = math.sqrt(float(np.mean(se_m[idx])))
        rb = math.sqrt(float(np.mean(se_b[idx])))
        skills[b] = 100.0 * (rb - rm) / max(rb, 1e-6)
    lo, hi = np.percentile(skills, [2.5, 97.5])
    return round(float(lo), 2), round(float(hi), 2)


def moving_block_bootstrap_auc_ci(
    y_bin: np.ndarray,
    score: np.ndarray,
    block_len: int = 7,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[Optional[float], Optional[float]]:
    """Deterministic moving-block bootstrap 95% CI for ROC-AUC."""
    yb = np.asarray(y_bin, dtype=int)
    sc = np.asarray(score, dtype=float)
    n = len(yb)
    if n < 15 or int(yb.sum()) < 3 or int(yb.sum()) > n - 3:
        return None, None
    bl = min(max(1, int(block_len)), max(1, n // 3))
    n_blocks = int(math.ceil(n / float(bl)))
    max_start = max(1, n - bl + 1)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, max_start, size=(n_boot, n_blocks))
    offsets = np.arange(bl)
    aucs: List[float] = []
    for b in range(n_boot):
        idx = (starts[b][:, None] + offsets[None, :]).ravel()[:n]
        y_s = yb[idx]
        if 2 <= int(y_s.sum()) <= n - 2:
            aucs.append(float(roc_auc_score(y_s, sc[idx])))
    if len(aucs) < 50:
        return None, None
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return round(float(lo), 3), round(float(hi), 3)


def compute_reliability_bins(
    y_bin: np.ndarray,
    prob_pred: np.ndarray,
    n_bins: int = 8,
) -> Dict[str, Any]:
    """Compute quantile reliability curve, Expected Calibration Error (ECE), Brier Score, and Brier Skill Score (%)."""
    yb = np.asarray(y_bin, dtype=float)
    p = np.clip(np.asarray(prob_pred, dtype=float), 0.0, 1.0)
    n = len(yb)
    if n == 0:
        return {"bins": [], "ece": None, "brier": None, "brier_clim": None, "bss_pct": None}

    p_clim = float(np.mean(yb))
    brier = float(brier_score_loss(yb.astype(int), p))
    brier_clim = float(p_clim * (1.0 - p_clim))
    bss_pct = round(100.0 * (1.0 - brier / max(brier_clim, 1e-6)), 2)

    edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 3:
        edges = np.linspace(0.0, 1.0, min(n_bins + 1, 5))
    bins: List[Dict[str, Any]] = []
    ece = 0.0
    for j in range(len(edges) - 1):
        lo_e, hi_e = float(edges[j]), float(edges[j + 1])
        m = (p >= lo_e) & (p <= hi_e if j == len(edges) - 2 else p < hi_e)
        cnt = int(m.sum())
        if cnt == 0:
            continue
        mp = float(np.mean(p[m]))
        of = float(np.mean(yb[m]))
        ece += (cnt / float(n)) * abs(mp - of)
        bins.append({
            "bin": j + 1,
            "n": cnt,
            "mean_pred_prob": round(mp, 4),
            "obs_freq": round(of, 4),
        })
    return {
        "bins": bins,
        "ece": round(float(ece), 4),
        "brier": round(brier, 4),
        "brier_clim": round(brier_clim, 4),
        "bss_pct": bss_pct,
    }


def compute_decision_curve_net_benefit(
    y_bin: np.ndarray,
    prob_pred_dict: Dict[str, np.ndarray],
    thresholds: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Vickers-Elkin Decision Curve Analysis (Net Benefit per 100 days across alert thresholds p_t in [0.05, 0.40])."""
    yb = np.asarray(y_bin, dtype=int)
    n = len(yb)
    if thresholds is None:
        thresholds = np.round(np.linspace(0.05, 0.40, 36), 3)
    prev = float(np.mean(yb)) if n > 0 else 0.0

    curves: Dict[str, List[float]] = {k: [] for k in prob_pred_dict}
    curves["alert_all"] = []
    curves["alert_none"] = []

    for pt in thresholds:
        odds = float(pt) / max(1.0 - float(pt), 1e-6)
        nb_all = (prev - (1.0 - prev) * odds) * 100.0
        curves["alert_all"].append(round(nb_all, 3))
        curves["alert_none"].append(0.0)
        for name, probs in prob_pred_dict.items():
            p = np.asarray(probs, dtype=float)
            pred_pos = p >= pt
            tp = float(np.sum(pred_pos & (yb == 1))) / max(float(n), 1.0)
            fp = float(np.sum(pred_pos & (yb == 0))) / max(float(n), 1.0)
            nb = (tp - fp * odds) * 100.0
            curves[name].append(round(nb, 3))

    return {
        "thresholds": [round(float(t), 3) for t in thresholds],
        "prevalence": round(prev, 4),
        "net_benefit_per_100_days": curves,
    }
