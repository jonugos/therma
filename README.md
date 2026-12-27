# THERMA: Thermal Hazard and Excess-Risk Mortality Architecture (v1.0.0)

Open-source, country-agnostic, pure biostatistical **multi-scale probabilistic heat-mortality early-warning framework** trained across up to **27 years of homogeneous historical records (`2000 - 2026`)** and evaluated strictly out-of-sample across **889 mutually exclusive non-overlapping spatial leaf jurisdictions** (`1,030,219` non-overlapping unit-periods; `177,710,504` non-overlapping recorded deaths across 6 continents, organized alongside nested national and `NUTS-2` aggregation tiers totaling `1,168` evaluated series) using 100% free, zero-API-key public vital-statistics, meteorological, psychrometric, socioeconomic, and numerical weather prediction (`NWP`) archives.

## Biostatistical Architecture

**THERMA v1.0.0** unifies three epidemiological stages into a single reproducible, zero-black-box probabilistic forecasting pipeline:

1. **Stage 0 - Mortality-Derived Empirical `MMT` (`3`-df Natural Cubic B-Spline BLUP):** Estimates location-specific Minimum Mortality Temperatures (`MMT`) directly from pre-2022 non-pandemic mortality curves stabilized via multivariate BLUP across 332 jurisdictions (`R^2 = 0.926` vs warm-season mean temperature; median `MMP = 85.2%`), avoiding circular climatological percentile hardcoding.
2. **Stage 1 - Temporal-Aggregation-Consistent Biophysical Cross-Basis (`Basagana-Ballester` Daily-Summed NB2 IRLS):** Fits a nested 6-parameter daily biophysical exposure-response cross-basis:
   - `x0`: Acute `0 - 3d` lag mean of supra-`MMT` daily temperature (`Tavg - MMT`).
   - `x1`: Extreme daytime `0 - 3d` `Tmax` curvature above local `P88`.
   - `x2`: Dry-heat-orthogonalized nocturnal heat retention (`Tmin`) plus cumulative `1 - 6d` heat-dome Excess Heat Factor (`EHF`) storage.
   - `x3`: Dry-heat-orthogonalized observed vapour pressure, shortwave solar radiative load, calm-wind stagnation, and Stull wet-bulb (`Twb`) excess from `NASA POWER` (`425` hubs, `4,186,675` observed daily station-days, `2000 - 2026`).
   - `x4`: Dry-heat-orthogonalized causal 30-day pre-acclimatization shock weighted upward in early warm season.
   - `x5`: Heatwave-anchored `6 - 21d` frailty harvesting displacement (`<= 0`).
   Parameters are fitted via exact daily Negative-Binomial (`NB2`) `IRLS` or Basagana-Ballester daily-summed weekly Gauss-Newton `IRLS` (`mu_w = sum_{d in w} B_{w,d} exp(x_{w,d}^T theta)`).
3. **Stage 2 - 6D Full-Covariance Multivariate Meta-Regression (`mvmeta` BLUP) and Exact Discrete `NB2` Scoring:** Pools location-specific parameter vectors and Fisher covariance matrices using six structural meta-predictors (`warm Tmean`, `diurnal temperature range`, `relative humidity`, true sub-national `% >= 65y`, `log10 World Bank GDP PPP per capita`, and `log10 GeoNames urban metro population`), propagating both aleatoric `NB2` dispersion and epistemic BLUP covariance into exact 96-point Laio-Tamea discrete `NB2` `CRPS`/`CRPSS`, asymmetric multi-level prediction intervals (`50/80/90/95%`), Murphy reliability diagrams, and Vickers-Elkin Decision Curve Analysis.

## Verified Out-of-Sample Performance (`2022 - 2026`, 5 Untouched Warm Seasons)

All primary models are trained strictly on `< 2022-01-01` (excluding the `2020-03-01` to `2022-03-15` acute COVID-19 pandemic window) and evaluated against an identical strictly causal 3-week reporting-lag-anchored seasonal reference baseline (`B_{i,t}`):

| Validation Cohort | Units | Positive `CRPSS` | Mean Discrete NB2 `CRPSS` (95% CI) | Wilcoxon `p` | `95%` PI Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Global Sovereign Weekly** (`WMD` + `Eurostat` + Tropical) | `53` | `48 / 53 (90.6%)` | `+8.15% [+6.10, +10.24]` | `3.57e-08` | `86.7%` |
| **North America Weekly** (`53` US + `10` Canada) | `63` | `50 / 63 (79.4%)` | `+1.93% [+1.26, +2.57]` | `8.00e-08` | `91.1%` |
| **Pan-Europe `NUTS-2` Weekly** (`Eurostat`) | `216` | `198 / 216 (91.7%)` | `+8.55% [+7.53, +9.50]` | `< 1e-16` | `92.5%` |
| **Pan-Europe `NUTS-3` Weekly** (`Eurostat`) | `788` | `700 / 788 (88.8%)` | `+5.12% [+4.72, +5.52]` | `< 1e-16` | `94.5%` |
| **Germany Daily** (`Destatis`, `2000 - 2026`) | `16` | `15 / 16 (93.8%)` | `+5.71% [+3.65, +7.72]` (`3d +13.55%`) | `2.14e-04` | `93.8%` |
| **Spain Daily** (`ISCIII MoMo`, `2015 - 2026`) | `19` | `19 / 19 (100.0%)` | `+7.34% [+5.79, +8.72]` (`3d +13.41%`) | `3.81e-06` | `91.4%` |
| **France Daily** (`INSEE`, Weekly-Trained) | `13` | `12 / 13 (92.3%)` | `+12.59% [+9.22, +15.53]` (`3d +23.63%`) | `4.88e-04` | `98.8%` |

### Six-Step Reference Benchmark vs "Just Max Temp" (`M1 - M6`)

| Specification | Daily DE+ES (`n = 35`) | Global Weekly (`n = 53`) | Europe `NUTS-2` (`n = 216`) | North America (`n = 63`) |
| :--- | :---: | :---: | :---: | :---: |
| `M1` Static `Tmax >= P90` | `+3.55%` | `+5.53%` | `+5.57%` | `+0.95%` |
| `M2` Just Max Temp (`lag 0`) | `+3.49%` | `+7.34%` | `+6.97%` | `+1.17%` |
| `M3` Multi-Day `Tmax`-Only `DLNM` | `+5.30%` | `+8.17%` | `+7.76%` | `+1.41%` |
| `M4` + Stage-0 `MMT`, Night & `EHF` | `+6.28%` | `+8.10%` | `+7.84%` | `+1.14%` |
| `M5` Unpooled Full Biophysical | `+6.62%` | `+7.83%` | `+8.04%` | `+1.47%` |
| **`M6` Full `THERMA` 6D `BLUP`** | **`+6.60%`** (`3d +13.48%`) | **`+8.15%`** (`BSS +0.1766`) | **`+8.55%`** (`BSS +0.1456`) | **`+1.93%`** (`BSS +0.0810`) |

- **Weekly-to-Daily Temporal-Aggregation Recovery (`DE + ES`, `n = 35`):** `Basagana-Ballester` weekly-trained daily `CRPSS = +5.16%` (`78.2%` of Oracle Daily `+6.60%`) vs genuine naive weekly-mean `+2.88%` (`p = 1.25e-03`).
- **Dual-Continent Real Archived NWP Hindcasts (Fixed Pre-2022 BLUPs, `244,712` Rows across `111` Sub-National Regions):**
  - *Europe Daily (`ECMWF IFS 0.25 deg`, `48` regions, `116,948` rows, `2024 - 2026`):* `CRPSS` `+7.48%` (`D+0`, vs `M2 +4.69%`, `AUC 0.751`) -> `+5.77%` (`D+1`, `MAE 1.67 C`, `AUC 0.750`) -> `+5.46%` (`D+3`, `1.77 C`, `AUC 0.750`) -> `+5.11%` (`D+5`, `2.07 C`, `AUC 0.745`) -> `+3.00%` (`D+7`, `2.69 C`, `AUC 0.731` vs `M3 0.716`, `M2 0.694`, `M1 0.652`).
  - *North America Weekly (`NOAA NCEP GFS 0.25 deg`, `63` jurisdictions: `53` US + `10` Canada, `127,764` rows, `2024 - 2026`):* `CRPSS` `+2.89% +/- 0.21%` (`D+0`) -> `+3.02% +/- 0.23%` (`D+1`, `MAE 1.44 C`) -> `+2.99% +/- 0.24%` (`D+3`, `1.83 C`) -> `+3.00% +/- 0.23%` (`D+5`, `2.03 C`) -> `+3.05% +/- 0.24%` (`D+7`, `2.27 C`).
- **Older-Adult Age-Stratified Cohorts (`>= 65y`, `>= 75y`, `>= 85y`):** Europe weekly (`n = 31`): `+11.44%` / `+10.70%` / `+3.80%` (`p = 0.0208`; monotonic `RR(+5 C)` `1.043 -> 1.051 -> 1.068`); Spain daily (`n = 19`): `+7.54%` / `+7.71%` / `+4.34%` (`p = 0.0141`; monotonic `RR(+5 C)` `1.105 -> 1.128 -> 1.163`); US weekly (`n = 53`): `+4.19%` / `+3.62%` / `+3.58%` (`p <= 3.5e-10`).
- **Out-of-Sample Spatial Meta-Prediction (`Leave-One-Country-Out`):** `43 / 53 (81.1%)` unseen countries positive (`+6.34%` `CRPSS` `[+4.18, +8.54]`, `p = 8.37e-07`; `77.8%` of supervised skill retained with zero local mortality data).
- **27-Year `NASA POWER` Psychrometric Validation (`4,186,675` station-days, `425` hubs):** `Twb` `R^2 = 0.9671`, `MAE = 0.942 C`, `Bias = +0.246 C`.
- **International `CAMS PM2.5` Summer Co-Exposure Audit (`152,460` daily rows, `83` international hubs across 6 continents):** `+1.38 pp [+0.84, +2.01]` incremental `CRPSS` (`p = 1.45e-09`; mean heat-alone excess `+8.33%` vs compound heat + high `PM2.5` `+13.20%`).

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
