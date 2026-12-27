"""Mathematical unit tests for THERMA v1.0.0 two-stage DLNM-BLUP engine, Basagana-Ballester (2024)
daily-summed temporal aggregation, mortality-derived B-spline MMT, and exact discrete NB2 CRPS."""

import numpy as np
import pandas as pd
from scipy.stats import nbinom

from therma.models.discrete_nb2_scoring import (
    diebold_mariano_west_hac,
    murphy_reliability_curve,
    nb2_crps_exact,
    nb2_prediction_intervals,
    nb2_randomized_pit,
    vickers_elkin_dca,
)
from therma.models.dlnm_blup import (
    estimate_empirical_mmt_cohort,
    fit_daily_irls_nb2,
    fit_mvmeta_blup,
    fit_weekly_basagana_ballester_irls,
    predict_out_of_sample_meta,
    predict_weekly_basagana_ballester,
)


def test_exact_discrete_nb2_crps_matches_pmf_summation():
    """Verify 96-point Laio-Tamea discrete NB2 CRPS matches exact discrete CDF summation."""
    ys = np.array([3.0, 14.0, 85.0, 420.0])
    mus = np.array([5.0, 12.0, 75.0, 400.0])
    phis = np.array([8.0, 15.0, 40.0, 120.0])
    crps_fast = nb2_crps_exact(ys, mus, phis)

    for i in range(len(ys)):
        n_nb = phis[i]
        p_nb = phis[i] / (phis[i] + mus[i])
        k_max = int(nbinom.ppf(0.9999, n_nb, p_nb)) + 10
        ks = np.arange(0, k_max + 1, dtype=float)
        cdf = nbinom.cdf(ks, n_nb, p_nb)
        exact = float(np.sum((cdf - (ks >= ys[i]).astype(float)) ** 2))
        assert abs(crps_fast[i] - exact) / max(exact, 1.0) < 0.025


def test_mortality_derived_mmt_recovers_true_minimum_not_p68():
    """Verify Stage-0 3-df B-spline MMT recovers planted mortality minimum (23 C) distinct from P68 (~18 C)."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2010-01-01", "2021-12-31", freq="D")
    doy = dates.dayofyear.to_numpy(dtype=float)
    tavg = 14.0 + 9.0 * np.sin(2.0 * np.pi * (doy - 105.0) / 365.25) + rng.normal(0.0, 2.5, size=len(dates))
    p68_temp = float(np.percentile(tavg, 68))
    true_mmt = 23.0
    assert abs(true_mmt - p68_temp) > 3.5

    units = {}
    for k in range(8):
        b = np.full(len(dates), 120.0 + 15.0 * k)
        # Convex U/J-shaped mortality curve centered strictly at true_mmt = 23.0 C
        eta = 0.0055 * ((tavg - true_mmt) ** 2)
        mu = b * np.exp(np.clip(eta, 0.0, 1.0))
        y = rng.poisson(mu).astype(float)
        units[f"U{k}"] = {
            "resolution": "daily",
            "tavg_daily": tavg,
            "dates_daily": dates,
            "y_period": y,
            "b_period": b,
            "dates_period": dates,
            "warm_tmean_c": float(np.mean(tavg[(dates.month >= 5) & (dates.month <= 9)])),
            "elderly_pct": 18.0 + k,
        }
    res = estimate_empirical_mmt_cohort(units, train_cutoff="2022-01-01")
    est_mmts = [v["mmt_c"] for v in res.values()]
    assert abs(float(np.mean(est_mmts)) - true_mmt) < 2.2
    assert abs(float(np.mean(est_mmts)) - p68_temp) > 2.0


def test_basagana_ballester_weekly_irls_recovers_daily_slope():
    """Verify Basagana-Ballester daily-summed weekly IRLS recovers daily exponential slope better than naive weekly-mean."""
    rng = np.random.default_rng(123)
    n_weeks = 320
    # Daily exposure with strong intra-week heatwave spikes (Jensen's inequality regime)
    x_daily = np.zeros((n_weeks, 7, 1), dtype=float)
    for w in range(n_weeks):
        if rng.random() < 0.35:
            # 2-day severe heatwave inside an otherwise mild week
            x_daily[w, :2, 0] = rng.uniform(1.8, 3.2, size=2)
    b_daily = np.full((n_weeks, 7), 40.0)
    day_valid = np.ones((n_weeks, 7), dtype=float)
    theta_true = np.array([0.45])
    mu_daily = b_daily * np.exp(x_daily[:, :, 0] * theta_true[0])
    y_week = rng.poisson(np.sum(mu_daily, axis=1)).astype(float)

    theta_bb, V_bb, _ = fit_weekly_basagana_ballester_irls(
        x_daily, b_daily, day_valid, y_week, ridge_lambda=0.5, nonneg_mask=np.array([True]), n_iter=10
    )
    # Naive weekly-mean regression
    x_naive = np.mean(x_daily, axis=1)
    theta_naive, _, _ = fit_daily_irls_nb2(
        x_naive, y_week, np.sum(b_daily, axis=1), ridge_lambda=0.5, nonneg_mask=np.array([True]), n_iter=10
    )
    assert abs(theta_bb[0] - theta_true[0]) < 0.05
    assert abs(theta_bb[0] - theta_true[0]) < abs(theta_naive[0] - theta_true[0])
    assert V_bb.shape == (1, 1) and V_bb[0, 0] > 0.0


def test_mvmeta_blup_shrinkage_and_out_of_sample_meta_prediction():
    """Verify full-covariance mvmeta BLUP shrinks high-variance units toward prior and preserves precise units."""
    rng = np.random.default_rng(7)
    N, p = 24, 3
    z_clim = rng.normal(0.0, 1.0, size=N)
    M = np.column_stack([np.ones(N), z_clim])
    Gamma_true = np.array([[0.25, 0.15, 0.10], [0.08, -0.05, 0.04]])
    thetas = np.zeros((N, p))
    covs = []
    for i in range(N):
        v_scale = 0.0005 if i < 12 else 0.08
        Vi = v_scale * np.eye(p)
        covs.append(Vi)
        thetas[i] = M[i] @ Gamma_true + rng.normal(0.0, 0.02, size=p) + rng.normal(0.0, np.sqrt(v_scale), size=p)

    mv = fit_mvmeta_blup(thetas, covs, M)
    # High-variance units (i >= 12) must shrink closer to M @ Gamma than raw Stage-1 thetas
    prior_hi = M[12:] @ mv["Gamma"]
    dist_raw = np.mean(np.linalg.norm(thetas[12:] - prior_hi, axis=1))
    dist_blup = np.mean(np.linalg.norm(mv["blups"][12:] - prior_hi, axis=1))
    assert dist_blup < 0.55 * dist_raw

    theta_meta, V_meta, d_m = predict_out_of_sample_meta(mv, np.array([1.0, 2.0]), M)
    assert theta_meta.shape == (p,)
    assert V_meta.shape == (p, p) and np.all(np.linalg.eigvalsh(V_meta) > 0.0)
    assert d_m > 1.0

    # Verify discrete intervals, PIT, reliability, DCA, and DMW HAC helpers execute cleanly
    mu_w, var_epi = predict_weekly_basagana_ballester(np.ones((10, 7, p)), np.full((10, 7), 10.0), np.ones((10, 7)), theta_meta, V_meta)
    assert len(mu_w) == 10 and np.all(var_epi >= 0.0)
    pis = nb2_prediction_intervals(mu_w, np.full(10, 30.0))
    assert set(pis.keys()) == {"50", "80", "90", "95"}
    pit = nb2_randomized_pit(mu_w, mu_w, np.full(10, 30.0))
    assert np.all((pit >= 0.0) & (pit <= 1.0))
    rel = murphy_reliability_curve(np.array([0, 1, 0, 1, 1, 0, 1, 0, 1, 1]), np.linspace(0.05, 0.95, 10))
    assert len(rel["counts"]) == 10
    dca = vickers_elkin_dca(np.array([0, 1, 0, 1, 1, 0, 1, 0, 1, 1]), {"therma": np.linspace(0.05, 0.95, 10)})
    assert "therma" in dca["net_benefit_per_100"]
    z_dmw, p_dmw = diebold_mariano_west_hac(np.ones(40), np.full(40, 1.5))
    assert z_dmw > 0 and p_dmw < 0.05
