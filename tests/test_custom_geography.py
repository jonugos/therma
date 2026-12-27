"""Offline end-to-end tests for THERMA v1.0.0 custom-geography API across all 3 practitioner modes."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from therma.custom_geography import run_custom_geography_forecast


def _make_synthetic_prior(tmp_path: Path) -> Path:
    p = tmp_path / "prior.json"
    prior = {
        "meta_mean": [22.0, 10.0, 55.0, 18.0, 4.5, 5.7],
        "meta_sd": [4.0, 3.0, 15.0, 4.0, 0.3, 0.6],
        "Gamma": [
            [0.08, 0.05, 0.06, 0.03, 0.04, 0.02],
            [0.01, 0.01, 0.01, 0.00, 0.00, 0.00],
            [0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
            [0.00, 0.00, 0.01, 0.01, 0.00, 0.00],
            [0.01, 0.01, 0.01, 0.00, 0.00, 0.00],
            [-0.01, -0.01, 0.00, 0.00, 0.00, 0.00],
            [0.01, 0.00, 0.01, 0.00, 0.00, 0.00],
        ],
        "Psi": (0.0015 * np.eye(6)).tolist(),
        "cov_gamma": (0.0002 * np.eye(42)).tolist(),
        "cov_z_inv": np.eye(6).tolist(),
        "mmt_ols_intercept": 4.0,
        "mmt_ols_slope": 0.88,
        "default_phi_nb2": 40.0,
    }
    p.write_text(json.dumps(prior), encoding="utf-8")
    return p


def _make_synthetic_weather() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dts = pd.date_range("2018-01-01", "2023-09-30", freq="D")
    doy = dts.dayofyear.to_numpy(dtype=float)
    tavg = 16.0 + 9.0 * np.sin(2.0 * np.pi * (doy - 105.0) / 365.25) + rng.normal(0.0, 2.2, len(dts))
    return pd.DataFrame({
        "date": dts.strftime("%Y-%m-%d"),
        "tavg": tavg,
        "tmax": tavg + 5.5,
        "tmin": tavg - 4.8,
        "t2mdew": tavg - 5.0,
        "wspd": np.full(len(dts), 9.0),
        "solar_mj": 16.0 + 8.0 * np.sin(2.0 * np.pi * (doy - 80.0) / 365.25),
    })


def test_custom_geography_three_modes(tmp_path: Path):
    prior_p = _make_synthetic_prior(tmp_path)
    wx = _make_synthetic_weather()
    rng = np.random.default_rng(99)

    # Mode 1: Daily
    mort_d = pd.DataFrame({
        "date": wx["date"],
        "deaths": rng.poisson(100.0 * np.exp(0.03 * np.maximum(0.0, wx["tmax"] - 26.0))).astype(float),
    })
    res_d = run_custom_geography_forecast(
        "daily", 40.42, -3.70, wx, mortality_df=mort_d, prior_path=prior_p, region_name="Test Daily"
    )
    assert res_d["mode"] == "daily" and len(res_d["forecast_days"]) == 14
    assert "expected_deaths" in res_d["forecast_days"][0] and res_d["domain_status"] == "IN_DOMAIN"

    # Mode 2: Weekly (Basagana-Ballester -> daily forecast)
    dt_i = pd.to_datetime(wx["date"])
    iso = dt_i.dt.isocalendar()
    tmp_w = mort_d.copy()
    tmp_w["iso_week"] = [f"{int(y):04d}-W{int(w):02d}" for y, w in zip(iso["year"], iso["week"])]
    mort_w = tmp_w.groupby("iso_week", as_index=False)["deaths"].sum()
    res_w = run_custom_geography_forecast(
        "weekly", 45.76, 4.84, wx, mortality_df=mort_w, prior_path=prior_p, region_name="Test Weekly"
    )
    assert res_w["mode"] == "weekly" and len(res_w["forecast_days"]) == 14
    assert "expected_deaths" in res_w["forecast_days"][0]

    # Mode 3: Unmonitored (zero mortality records)
    res_u = run_custom_geography_forecast(
        "unmonitored", -1.29, 36.82, wx, mortality_df=None, elderly_pct=3.5, gdp_ppp_pc=6200.0,
        urban_pop=4500000.0, prior_path=prior_p, region_name="Test Unmonitored",
    )
    assert res_u["mode"] == "unmonitored" and len(res_u["forecast_days"]) == 14
    assert "rr" in res_u["forecast_days"][0] and "expected_deaths" not in res_u["forecast_days"][0]
    assert res_u["mahalanobis_distance_6d"] > 0.0
