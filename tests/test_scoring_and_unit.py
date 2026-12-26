"""Unit tests for THERMA psychrometrics, proper probabilistic scoring rules, and DCA."""

import numpy as np

from therma.data.weather_nwp import compute_noaa_heat_index_c, compute_stull_wet_bulb_c
from therma.models.global_multiscale import (
    _fao56_peak_rh_and_humid_indices,
    bioclimatic_heat_zone,
    crps_gaussian,
    crpss_score,
    winkler_interval_score,
)
from therma.models.scoring_and_dca import (
    compute_decision_curve_net_benefit,
    diebold_mariano_hac_pvalue,
    moving_block_bootstrap_skill_ci,
)


def test_psychrometric_wet_bulb_and_heat_index():
    tmax = np.array([25.0, 35.0, 42.0])
    rh = np.array([50.0, 60.0, 20.0])
    twb = compute_stull_wet_bulb_c(tmax, rh)
    hi = compute_noaa_heat_index_c(tmax, rh)
    assert np.all(twb < tmax)
    assert hi[1] > tmax[1]

    rh_est, twb_est, hi_b = _fao56_peak_rh_and_humid_indices(
        np.array([15.0, 24.0]), np.array([32.0, 36.0]), np.array([23.5, 30.0]), np.array([12.0, 5.0])
    )
    assert np.all((rh_est >= 8.0) & (rh_est <= 96.0))
    assert twb_est[1] > twb_est[0]
    assert hi_b[1] > hi_b[0]


def test_bioclimatic_zone_classifier():
    assert bioclimatic_heat_zone(4.7, 15.0, 1000.0) == "Tropical / Equatorial"
    assert bioclimatic_heat_zone(60.0, 14.0, 600.0) == "Boreal / Nordic"
    assert bioclimatic_heat_zone(40.4, 23.0, 450.0) == "Mediterranean / Warm Temperate"
    assert bioclimatic_heat_zone(33.4, 29.0, 200.0) == "Subtropical / Arid"


def test_proper_scoring_and_dca():
    rng = np.random.default_rng(42)
    y = 100.0 + rng.normal(0.0, 10.0, 200)
    mu_b = np.full(200, 100.0)
    mu_m = 0.6 * y + 0.4 * mu_b
    sig = np.full(200, 8.0)
    assert crpss_score(y, mu_m, sig, mu_b, np.full(200, 12.0)) > 15.0
    wis_m = float(np.mean(winkler_interval_score(y, mu_m - 1.96 * sig, mu_m + 1.96 * sig)))
    wis_b = float(np.mean(winkler_interval_score(y, mu_b - 1.96 * 12.0, mu_b + 1.96 * 12.0)))
    assert wis_m < wis_b
    dm_stat, p_val = diebold_mariano_hac_pvalue(y, mu_m, mu_b, max_lag=5)
    assert dm_stat < -2.0 and p_val < 0.05
    ci_lo, ci_hi = moving_block_bootstrap_skill_ci(y, mu_m, mu_b, block_len=7, n_boot=200)
    assert ci_lo > 0.0 and ci_hi >= ci_lo
    dca = compute_decision_curve_net_benefit((y > 110.0).astype(int), {"therma_full": np.clip((mu_m - 90.0) / 30.0, 0.0, 1.0)})
    assert len(dca["thresholds"]) > 5
