# THERMA: Thermal Hazard & Excess-Risk Mortality Architecture (v1.0.0)

Open-source, country-agnostic, physiologically grounded **four-tier global, continental sub-national, and clinical heat-mortality early-warning platform** trained and validated exclusively on 100% free, zero-API-key publicly available data across **`1,150+` geographic jurisdictions spanning `6` continents and both hemispheres**.

## Four-Tier Global & Sub-National Architecture

**THERMA** decouples universal human thermal-humid-acclimatization-smoke physiology from local mortality registries so the exact same open-source engine operates seamlessly across any country, state, district, or daily clinical health catchment worldwide:

- **Tier 1 - Global Sovereign Nations (`~100+` Countries Across `6` Continents & Both Hemispheres):** Combines the open `World Mortality Dataset` (weekly & monthly across Boreal `May - Sep`, Austral `Nov - Mar`, and Equatorial warm seasons), `World Bank` `>= 65y` demography, `GeoNames cities15000` population-weighted multi-metro urban exposure (zero geometric desert/mountain polygon centroids), and elevation-screened `Meteostat` WMO physical daily weather stations (`2014 - 2026`) stitched live to `+14d` `ECMWF IFS` / `Open-Meteo` NWP forecasts.
- **Tier 2 - Multi-Continent Sub-National & Elderly Panels (`~1,015+` Sub-National Regions + `~31`-Country Elderly `65+` / `85+` Cohorts):**
  - **North America (`52` US States & Jurisdictions):** `US CDC / NCHS` open weekly all-cause mortality (`50 States + DC + NYC + PR`) with automated 21-day provisional right-censoring detection.
  - **Pan-Europe (`~211` `NUTS-2` Regions in `29` Countries & `~751` Fine `NUTS-3` Districts in `28` Countries):** `Eurostat` weekly regional mortality (`demo_r_mwk2_ts`, `demo_r_mwk3_t`) plus age-stratified `Age >= 65y` and `Age >= 85y` elderly surveillance (`demo_r_mwk_05`).
- **Tier 3 - Multi-Continent Archived `ECMWF IFS` NWP Hindcasts (`D+0..D+7`), `51`-Member Ensemble Variance & High-Resolution Daily Clinical Fusion:**
  - Strict `As-Of (t_now)` archived `ECMWF IFS 0.25 deg` hindcasts (`D+0..D+7`) and `51`-member `ECMWF IFS` 14-day ensemble variance propagation across `20` global sentinel metros on all `6` continents.
  - High-resolution daily sub-national clinical-syndromic deep-dive (`41` Local Health Units / `308` municipalities + `7` daily age/cause/setting cohorts including exact `>= 75y`, `>= 85y`, `Home + LTCF`, and `Hospital`) integrating `CAMS` wildfire smoke (`PM2.5_max`) + photochemical ozone (`O3_max`), live surface-station bias, and 24/7 Hospital ED syndromic surges protected by automatic **Air-Quality** and **Clinical-Feed Failover Gates** (`0.00` percentage-point drop under total portal blackout).
- **Tier 4 - Global Data-Sparse Zero-Shot Climate-Demographic Meta-Transfer (`Leave-One-Country-Out`):** Transfers a 4D Climate-Demographic Empirical-Bayes Hyper-Prior requiring **zero local mortality records**, enabling immediate equitable early-warning deployment in data-sparse low- and middle-income countries (LMICs).

## Calibrated Operational Indices (`0 - 100`)

- **`THERMA Global`**: Full multi-hazard calibrated heat, nocturnal retention, humid-heat psychrometrics (`Twb`, `HI`), causal 30-day acclimatization, wildfire smoke (`PM2.5_max`), ozone (`O3_max`), orthogonal post-heatwave frailty harvesting, and optional clinical ED index.
- **`THERMA-Heat`**: Stage-1 pure physiological thermal index (zero clinical ED, zero AR state) serving as the universal global core and automatic clinical-blackout failover backbone.
- **`THERMA 75+` / `THERMA 65+` / `THERMA 85+`**: Vulnerable older-adult cohort indices.

| `THERMA` Level | Scale | Color | Operational Guidance |
| :--- | :---: | :---: | :--- |
| **Level 0 - Low** | `0 - 34` | Green | Routine warm-season surveillance |
| **Level 1 - Moderate** | `35 - 59` | Yellow | Heightened monitoring for `>= 75y` and vulnerable populations |
| **Level 2 - Elevated** | `60 - 79` | Orange | `95%` UCL threshold - Regional preventive heat-health alert |
| **Level 3 - Critical** | `80 - 100` | Red | `99%` UCL threshold - Extreme heatwave / wildfire contingency activation |

## Quickstart

```bash
# 1. Install package in editable mode
pip install -e .

# 2. Run 4-tier global, North American, Pan-European, NWP, ensemble & Zero-Shot LOCO validation
python scripts/09_validate_global_multiscale.py

# 3. Run Tier-3B daily clinical sub-national 5-cycle tournament & blackout failover audit
python scripts/03_run_self_improvement_cycles.py
python scripts/08_validate_nwp_hindcasts.py

# 4. Launch interactive multi-scale WebGL dashboard at http://127.0.0.1:8772/
python scripts/05_serve.py --port 8772

# 5. Run automated test suite (hygiene, unit, daily clinical, and 4-tier global engine)
pytest -v
```

## License and Authorship

Distributed under the MIT License (`LICENSE`).

**Author:** João Rocha Gomes
