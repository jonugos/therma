# THERMA: Thermal Hazard and Excess-Risk Mortality Architecture (v1.0.0)

Open-source, country-agnostic, pure biostatistical **multi-scale probabilistic heat-mortality early-warning framework** trained across up to **27 years of homogeneous historical records (`2000 - 2026`)** and evaluated strictly out-of-sample across **1,161 primary daily and weekly jurisdictions** on 6 continents using 100% free, zero-API-key public vital-statistics and meteorological archives.

## Biostatistical Architecture

**THERMA v1.0.0** unifies three epidemiological advances into a single reproducible, zero-black-box probabilistic forecasting pipeline:

1. **Stage 0 - Mortality-Derived Empirical `MMT` (`3`-df Natural Cubic B-Spline BLUP):** Estimates location-specific Minimum Mortality Temperatures (`MMT`) directly from pre-2022 non-pandemic mortality curves stabilized via multivariate BLUP across 325 jurisdictions (`R^2 = 0.923` vs warm-season mean temperature; median `MMP = 85.2%`, IQR `83.6 - 87.6%`), avoiding circular climatological percentile hardcoding.
2. **Stage 1 - Temporal-Aggregation-Consistent Biophysical Cross-Basis (`Basagana-Ballester` Daily-Summed NB2 IRLS):** Fits a unified 6-parameter daily biophysical exposure-response cross-basis (acute `0 - 3d` supra-`MMT` mean temperature, extreme daytime `Tmax` curvature, dry-heat-orthogonalized `Twb` wet-bulb humidity, nocturnal `Tmin` retention, supra-`MMT` 30-day acclimatization anomaly, and heatwave-anchored `6 - 21d` frailty harvesting) via exact daily Negative-Binomial (NB2) IRLS or daily-summed weekly Gauss-Newton IRLS (`mu_w = sum_{d in w} B_{w,d} exp(x_{w,d}^T theta)`).
3. **Stage 2 - Full-Covariance Multivariate Meta-Regression (`mvmeta` BLUP) and Exact Discrete NB2 Probabilistic Scoring:** Pools location-specific parameter vectors and Fisher covariance matrices using true sub-national elderly demography (`% >= 65y`) and local climate meta-predictors (`warm Tmean`, diurnal temperature range, relative humidity), propagating both aleatoric NB2 dispersion and epistemic BLUP covariance into exact 96-point Laio-Tamea discrete NB2 `CRPS`/`CRPSS`, asymmetric multi-level prediction intervals (`50/80/90/95%`), Murphy reliability diagrams, and Vickers-Elkin Decision Curve Analysis.

## Verified Out-of-Sample Performance (`2022 - 2026`, 5 Untouched Warm Seasons)

All primary models are trained strictly on `< 2022-01-01` (excluding the `2020-03-01` to `2022-03-15` acute COVID-19 pandemic window) and evaluated against an identical strictly causal 3-week reporting-lag-anchored seasonal reference baseline (`B_{i,t}`):

| Validation Cohort | Units | Positive `CRPSS` | Mean Discrete NB2 `CRPSS` (95% CI) | Wilcoxon `p` | `95%` PI Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Global Sovereign Weekly** (`WMD` + `Eurostat`) | `46` | `40 / 46 (87.0%)` | `+9.68% [+7.17, +11.98]` | `8.37e-08` | `85.7%` |
| **North America Weekly** (`53` US + `10` Canada) | `63` | `53 / 63 (84.1%)` | `+1.69% [+0.98, +2.33]` | `1.00e-07` | `89.2%` |
| **Pan-Europe `NUTS-2` Weekly** (`Eurostat`) | `216` | `201 / 216 (93.1%)` | `+9.08% [+8.19, +10.01]` | `< 1e-16` | `92.5%` |
| **Pan-Europe `NUTS-3` Weekly** (`Eurostat`) | `788` | `711 / 788 (90.2%)` | `+5.58% [+5.20, +5.97]` | `< 1e-16` | `94.6%` |
| **Germany Daily** (`Destatis`, `2000 - 2026`) | `16` | `15 / 16 (93.8%)` | `+7.56% [+5.37, +9.70]` (`3d +17.09%`) | `6.10e-05` | `94.0%` |
| **Spain Daily** (`ISCIII MoMo`, `2015 - 2026`) | `19` | `19 / 19 (100.0%)` | `+7.45% [+5.95, +8.86]` (`3d +13.23%`) | `3.81e-06` | `91.5%` |
| **France Daily** (`INSEE`, Weekly-Trained) | `13` | `12 / 13 (92.3%)` | `+9.11% [+5.93, +11.76]` (`3d +17.51%`) | `7.32e-04` | `98.5%` |

- **Competing Epidemiological Benchmark (`M1 - M5`):** Full `THERMA BLUP` (`M5`) outperforms static `Tmax >= P90` thresholds (`M1`), unpooled dry DLNM (`M2`), pure-temperature DLNM-BLUP (`M3`), and naive weekly-mean regression (`M4`) across Global Weekly (`+9.68%` vs `+9.47%` / `+9.17%` / `+7.08%` / `+6.07%`), North America (`+1.69%` vs `+1.64%` / `+1.39%` / `-0.62%` / `+0.90%`), and Europe `NUTS-2` (`+9.08%` vs `+8.68%` / `+8.37%` / `+7.42%` / `+5.78%`).
- **Dual-Continent Real Archived NWP Hindcasts (Fixed Pre-2022 BLUPs, `94,372` Rows):**
  - *Europe Daily (`ECMWF IFS 0.25 deg`, `25,012` rows, `2024 - 2026`):* `D+0 (+7.46%)` -> `D+1 (+6.90%, MAE 1.61 C)` -> `D+3 (+6.34%, 1.70 C)` -> `D+5 (+6.75%, 1.94 C)` -> `D+7 (+3.60%, 2.49 C)`.
  - *US Weekly (`NOAA NCEP GFS-MEX 00 UTC`, `69,360` rows, `15` states, `2024 - 2026`):* `D+0 (+2.31% CRPSS, +6.12% RMSE)` -> `D+1 (+2.85%, MAE 1.98 C)` -> `D+3 (+2.71%, 2.06 C)` -> `D+5 (+2.65%, 2.20 C)` -> `D+7 (+2.39%, 2.51 C)`.
- **Out-of-Sample Spatial Meta-Prediction (`Leave-One-Country-Out`):** `41 / 46 (89.1%)` unseen countries positive (`+8.28%` CRPSS `[+6.02, +10.74]`, `p = 4.21e-10`; `85.5%` of supervised skill retained with zero local mortality data).
- **27-Year `NASA POWER` Psychrometric Validation (`669,868` station-days, `68` hubs):** `Twb` `R^2 = 0.9291`, `MAE = 1.092 C`.
- **International `CAMS PM2.5` Summer Co-Exposure Audit (`152,460` daily rows, `84` hubs):** `+2.22 pp [+1.35, +3.53]` incremental CRPSS (`p = 1.48e-07`).

## Quickstart

```bash
# 1. Install package in editable mode
pip install -e .

# 2. Run unified 2000 - 2026 multi-scale biostatistical validation
python scripts/09_validate_global_multiscale.py

# 3. Export static dashboard snapshot and launch WebGL viewer at http://127.0.0.1:8772/
python scripts/06_export_static_snapshot.py
python scripts/05_serve.py --port 8772

# 4. Run full automated test suite (biostatistical unit, hygiene, and multi-scale validation tests)
pytest -v
```

## License and Authorship

Distributed under the MIT License (`LICENSE`).

**Author:** João Rocha Gomes
