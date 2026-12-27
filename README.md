# THERMA: Thermal Hazard and Excess-Risk Mortality Architecture (v1.0.0)

Open-source, country-agnostic, pure biostatistical **multi-scale probabilistic heat-mortality early-warning framework** trained across up to **27 years of homogeneous historical records (`2000 - 2026`)** and evaluated strictly out-of-sample across **1,161 primary daily and weekly jurisdictions** on 6 continents using 100% free, zero-API-key public vital-statistics, meteorological, psychrometric, socioeconomic, and numerical weather prediction (`NWP`) archives.

## Biostatistical Architecture

**THERMA v1.0.0** unifies three epidemiological stages into a single reproducible, zero-black-box probabilistic forecasting pipeline:

1. **Stage 0 - Mortality-Derived Empirical `MMT` (`3`-df Natural Cubic B-Spline BLUP):** Estimates location-specific Minimum Mortality Temperatures (`MMT`) directly from pre-2022 non-pandemic mortality curves stabilized via multivariate BLUP across 325 jurisdictions (`R^2 = 0.924` vs warm-season mean temperature; median `MMP = 85.2%`, IQR `83.6 - 87.6%`), avoiding circular climatological percentile hardcoding.
2. **Stage 1 - Temporal-Aggregation-Consistent Biophysical Cross-Basis (`Basagana-Ballester` Daily-Summed NB2 IRLS):** Fits a nested 6-parameter daily biophysical exposure-response cross-basis:
   - `x0`: Acute `0 - 3d` lag mean of supra-`MMT` daily temperature (`Tavg - MMT`).
   - `x1`: Extreme daytime `0 - 3d` `Tmax` curvature above local `P88`.
   - `x2`: Dry-heat-orthogonalized nocturnal heat retention (`Tmin`) plus cumulative `1 - 6d` heat-dome Excess Heat Factor (`EHF`) storage.
   - `x3`: Dry-heat-orthogonalized observed vapour pressure, shortwave solar radiative load, calm-wind stagnation, and Stull wet-bulb (`Twb`) excess from `NASA POWER` (`418` hubs, `4,117,718` observed daily station-days, `2000 - 2026`).
   - `x4`: Dry-heat-orthogonalized causal 30-day pre-acclimatization shock weighted upward in early warm season.
   - `x5`: Heatwave-anchored `6 - 21d` frailty harvesting displacement (`<= 0`).
   Parameters are fitted via exact daily Negative-Binomial (`NB2`) `IRLS` or Basagana-Ballester daily-summed weekly Gauss-Newton `IRLS` (`mu_w = sum_{d in w} B_{w,d} exp(x_{w,d}^T theta)`).
3. **Stage 2 - 6D Full-Covariance Multivariate Meta-Regression (`mvmeta` BLUP) and Exact Discrete `NB2` Scoring:** Pools location-specific parameter vectors and Fisher covariance matrices using six structural meta-predictors (`warm Tmean`, `diurnal temperature range`, `relative humidity`, true sub-national `% >= 65y`, `log10 World Bank GDP PPP per capita`, and `log10 GeoNames urban metro population`), propagating both aleatoric `NB2` dispersion and epistemic BLUP covariance into exact 96-point Laio-Tamea discrete `NB2` `CRPS`/`CRPSS`, asymmetric multi-level prediction intervals (`50/80/90/95%`), Murphy reliability diagrams, and Vickers-Elkin Decision Curve Analysis.

## Verified Out-of-Sample Performance (`2022 - 2026`, 5 Untouched Warm Seasons)

All primary models are trained strictly on `< 2022-01-01` (excluding the `2020-03-01` to `2022-03-15` acute COVID-19 pandemic window) and evaluated against an identical strictly causal 3-week reporting-lag-anchored seasonal reference baseline (`B_{i,t}`):

| Validation Cohort | Units | Positive `CRPSS` | Mean Discrete NB2 `CRPSS` (95% CI) | Wilcoxon `p` | `95%` PI Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Global Sovereign Weekly** (`WMD` + `Eurostat`) | `46` | `41 / 46 (89.1%)` | `+9.25% [+6.82, +11.52]` | `7.42e-08` | `85.7%` |
| **North America Weekly** (`53` US + `10` Canada) | `63` | `53 / 63 (84.1%)` | `+1.54% [+0.87, +2.18]` | `2.48e-06` | `89.6%` |
| **Pan-Europe `NUTS-2` Weekly** (`Eurostat`) | `216` | `195 / 216 (90.3%)` | `+8.80% [+7.82, +9.75]` | `< 1e-16` | `92.1%` |
| **Pan-Europe `NUTS-3` Weekly** (`Eurostat`) | `788` | `701 / 788 (89.0%)` | `+5.49% [+5.07, +5.93]` | `< 1e-16` | `94.3%` |
| **Germany Daily** (`Destatis`, `2000 - 2026`) | `16` | `15 / 16 (93.8%)` | `+7.08% [+4.92, +9.06]` (`3d +15.81%`) | `6.10e-05` | `93.7%` |
| **Spain Daily** (`ISCIII MoMo`, `2015 - 2026`) | `19` | `19 / 19 (100.0%)` | `+7.88% [+6.31, +9.30]` (`3d +14.05%`) | `1.32e-04` | `91.5%` |
| **France Daily** (`INSEE`, Weekly-Trained) | `13` | `12 / 13 (92.3%)` | `+12.58% [+9.29, +15.47]` (`3d +23.49%`) | `4.88e-04` | `98.8%` |

### Six-Step Reference Benchmark vs "Just Max Temp" (`M1 - M6`)

| Specification | Daily DE+ES (`n = 35`) | Global Weekly (`n = 46`) | Europe `NUTS-2` (`n = 216`) | North America (`n = 63`) |
| :--- | :---: | :---: | :---: | :---: |
| `M1` Static `Tmax >= P90` | `+3.92%` | `+5.94%` | `+5.70%` | `+0.80%` |
| `M2` Just Max Temp (`lag 0`) | `+4.27%` | `+8.14%` | `+7.09%` | `+0.79%` |
| `M3` Multi-Day `Tmax`-Only `DLNM` | `+6.16%` | `+9.03%` | `+7.95%` | `+1.14%` |
| `M4` + Stage-0 `MMT`, Night & `EHF` | `+7.17%` | `+8.83%` | `+8.08%` | `+0.79%` |
| `M5` Unpooled Full Biophysical | `+7.53%` | `+8.92%` | `+8.43%` | `+1.04%` |
| **`M6` Full `THERMA` 6D `BLUP`** | **`+7.51%`** (`3d +15.24%`) | **`+9.25%`** (`BSS +0.1516`) | **`+8.80%`** (`BSS +0.1277`) | **`+1.54%`** (`BSS +0.0692`) |

- **Weekly-to-Daily Temporal-Aggregation Recovery (`DE + ES`, `n = 35`):** `Basagana-Ballester` weekly-trained daily `CRPSS = +6.55%` (`87.2%` of Oracle Daily `+7.51%`) vs genuine naive weekly-mean `+4.25%` (`p = 3.55e-04`).
- **Dual-Continent Real Archived NWP Hindcasts (Fixed Pre-2022 BLUPs, `94,372` Rows):**
  - *Europe Daily (`ECMWF IFS 0.25 deg`, `25,012` rows, `2024 - 2026`):* `CRPSS` `+8.12%` (`D+0`, vs `M2 +3.28%`) -> `+7.37%` (`D+1`, `MAE 1.61 C`, `AUC 0.740` vs `M1 0.612`) -> `+6.84%` (`D+3`, `1.70 C`, `AUC 0.727`) -> `+7.20%` (`D+5`, `1.94 C`, `AUC 0.735`) -> `+4.14%` (`D+7`, `2.49 C`, `AUC 0.706` vs `M3 0.651`, `M2 0.607`, `M1 0.535`).
  - *US Weekly (`NOAA NCEP GFS-MEX 00 UTC`, `69,360` rows, `15` states, `2024 - 2026`):* `CRPSS` `+3.01%` (`D+0`, `RMSE +7.66%`) -> `+3.20%` (`D+1`, `MAE 2.31 C`) -> `+3.16%` (`D+3`, `2.37 C`) -> `+3.10%` (`D+5`, `2.47 C`) -> `+2.88%` (`D+7`, `2.80 C`, `RMSE +6.85%`).
- **Out-of-Sample Spatial Meta-Prediction (`Leave-One-Country-Out`):** `38 / 46 (82.6%)` unseen countries positive (`+8.07%` `CRPSS` `[+5.65, +10.85]`, `p = 4.42e-08`; `87.2%` of supervised skill retained with zero local mortality data).
- **27-Year `NASA POWER` Psychrometric Validation (`4,117,718` station-days, `418` hubs):** `Twb` `R^2 = 0.9670`, `MAE = 0.928 C`, `Bias = +0.225 C`.
- **International `CAMS PM2.5` Summer Co-Exposure Audit (`152,460` daily rows, `43` matched hubs):** `+1.78 pp [+0.95, +3.01]` incremental `CRPSS` (`p = 9.95e-07`; mean heat-alone excess `+8.40%` vs compound heat + high `PM2.5` `+11.77%`).

## Run THERMA on Your Own Geography (3 Turnkey Modes)

`THERMA v1.0.0` ships a lightweight tracked 6D global reference prior (`data/cache/therma_v10_reference_prior.json`) plus a one-command CLI (`scripts/10_run_custom_geography.py`) that fetches free historical daily weather (`NASA POWER`) and live 14-day forecasts (`Open-Meteo`) automatically. Every run outputs both JSON and CSV forecasts with `RR`, `surge_prob_15pct`, `alert_level`, `pi95_lo` / `pi95_hi` (Modes 1 - 2), and the 6D Mahalanobis domain check (`IN_DOMAIN` when `D_M <= 3.5`).

### Mode 1: Daily Mortality CSV (`date,deaths`)

Expected CSV format:
```csv
date,deaths
2018-05-01,24
2018-05-02,21
```
Run command:
```bash
python scripts/10_run_custom_geography.py \
  --mode daily --name "Lisbon" --lat 38.72 --lon -9.14 \
  --elderly-pct 23.1 --gdp-ppp 42000 --urban-pop 2800000 \
  --mortality-csv lisbon_daily.csv --out lisbon_forecast.json
```

### Mode 2: Weekly Mortality CSV (`iso_week,deaths` -> Daily 14-Day Forecast)

Uses the Basagana-Ballester daily-summed `IRLS` link shrunk via `mvmeta` BLUP to produce daily-resolved 14-day forecasts from weekly counts. Expected CSV format:
```csv
iso_week,deaths
2018-W18,162
2018-W19,154
```
Run command:
```bash
python scripts/10_run_custom_geography.py \
  --mode weekly --name "Lyon" --lat 45.76 --lon 4.84 \
  --elderly-pct 20.5 --gdp-ppp 54000 --urban-pop 1400000 \
  --mortality-csv lyon_weekly.csv --out lyon_forecast.json
```

### Mode 3: Unmonitored Geography (No Mortality CSV Required)

Applies 6D `mvmeta` spatial meta-prediction (`warm Tmean`, `DTR`, `RH`, `% >= 65y`, `log10 GDP PPP`, `log10 urban pop`) with an automatic Mahalanobis `D_M <= 3.5` domain check:
```bash
python scripts/10_run_custom_geography.py \
  --mode unmonitored --name "Nairobi" --lat -1.29 --lon 36.82 \
  --elderly-pct 3.2 --gdp-ppp 6200 --urban-pop 4900000 \
  --out nairobi_forecast.json
```

## Quickstart (Reproduce Full Validation)

```bash
# 1. Install package in editable mode
pip install -e .

# 2. Run unified 2000 - 2026 multi-scale biostatistical validation
python scripts/09_validate_global_multiscale.py

# 3. Export static dashboard snapshot and launch WebGL viewer at http://127.0.0.1:8772/
python scripts/06_export_static_snapshot.py
python scripts/05_serve.py --port 8772

# 4. Run full automated test suite (biostatistical unit, custom-geography, hygiene, and validation tests)
pytest -v
```

## License and Authorship

Distributed under the MIT License (`LICENSE`).

**Author:** João Rocha Gomes
