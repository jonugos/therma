# THERMA: Thermal Hazard & Excess-Risk Mortality Architecture (v1.0.0)

Open-source, country-agnostic, physiologically grounded **four-tier global, continental sub-national, and four-nation daily heat-mortality early-warning platform** trained, validated out-of-sample, and continuously outcome-verified exclusively on 100% free, zero-API-key publicly available data across **1,252 geographic jurisdictions spanning 6 continents and both hemispheres**.

## Four-Tier Global, Continental & Four-Nation Daily Architecture

**THERMA** decouples universal human thermal-humid-acclimatization-smoke physiology from local mortality registries using a variance-weighted multiplicative log-link Quasi-Poisson Distributed-Lag Non-Linear Model (`DLNM`) with non-winter spring-shoulder causal baseline anchoring, bioclimatic Empirical-Bayes shrinkage, and Negative-Binomial plus split-conformal prediction intervals:

- **Tier 1 - Global Sovereign Nations (106 Countries Across 6 Continents & Both Hemispheres):** Combines the open `World Mortality Dataset` (46 weekly + 60 monthly countries across Boreal May - Sep, Austral Nov - Mar, and Equatorial warm seasons), `World Bank` age >= 65y demography, `GeoNames cities15000` (34,310 cities) population-weighted multi-metro urban exposure, `1,279` elevation-screened `Meteostat` WMO physical daily weather stations (2014 - 2026) stitched live to `+14d` `ECMWF IFS` / `Open-Meteo` NWP forecasts, and `NASA POWER` (`MERRA-2/GEOS-IT`, 297,296 station-days across 68 hubs) observed daily psychrometrics (`Twb` validation `R^2 = 0.921`, `MAE = 1.13 C`).
- **Tier 2 - Multi-Continent Sub-National & Older-Adult Cohorts (1,057 Sub-National Regions + Transatlantic Elderly Surveillance):**
  - **North America (53 US States & Jurisdictions):** Full 13-year (2014 - 2026) `US CDC / NCHS` official weekly all-cause mortality (50 States + DC + NYC + PR; 5 blind holdout summers 2022 - 2026) plus age-stratified older-adult cohorts (`>= 65y` CRPSS `+14.53%`, `>= 75y` `+15.50%`, `>= 85y` `+13.31%`).
  - **Pan-Europe (216 `NUTS-2` Regions in 29 Countries & 788 Fine `NUTS-3` Districts in 28 Countries):** `Eurostat` weekly regional mortality plus age-stratified `>= 65y` (`+12.32%` CRPSS) and `>= 85y` (`+11.81%` CRPSS) surveillance.
- **Tier 3 - Real Archived `ECMWF IFS` NWP Hindcasts (`D+0..D+7`), 51-Member Ensemble Variance & Four-Nation Daily Validation (89 Daily Jurisdictions Across 4 Countries):**
  - Real archived `ECMWF IFS 0.25 deg` operational previous-run hindcasts (25,012 forecast rows across 21 global/European metros, `D+1..D+7` 3-day spell skill `+29.20%` to `+27.57%`, CRPSS `+19.02%` to `+17.81%`) and 51-member `ECMWF IFS` 14-day ensemble Law-of-Total-Variance propagation across 20 global sentinel metros on 6 continents.
  - Multi-country official daily-updated mortality validation across **89 sub-national jurisdictions in 4 countries**: **Spain `ISCIII MoMo` Daily** (19/19 Autonomous Communities positive, `p = 3.81e-6`, 3-day spell skill `+18.25%`, National `+30.64%`), **Germany `Destatis` Daily** (16/16 Federal States positive, `p = 0.000437`, 3-day spell skill `+25.11%`, National `+41.45%`, AUC `0.942`), **France `INSEE Melodi` Daily** (11/13 Metropolitan Regions positive in cross-border daily transfer, `p = 0.00244`, 3-day spell skill `+20.01%`), and **Portugal `DGS eVM/SICO` Daily** (41/41 Local Health Units / 308 municipalities + 7 daily cohorts integrating `CAMS` wildfire smoke `PM2.5_max` + photochemical ozone `O3_max` and 24/7 Hospital ED surges protected by automatic Air-Quality and Clinical-Feed Failover Gates, `0.00` pp loss under 100% portal outage).
  - **100% Empirical Multi-Country Distributed-Lag & Frailty Harvesting Profile (0 - 21 days, n = 75 daily regions):** Peak acute impact at lag 0 - 1 days (`RR = 1.041 / 1.042` per `+5 C` above MMT), cumulative acute `RR(0 - 5d) = 1.124`, and post-heatwave harvesting trough `RR(6 - 21d) = 0.974` (`22.3%` displacement offset).
- **Tier 4 - Global Data-Sparse Zero-Shot Climate-Demographic Meta-Transfer (`Leave-One-Country-Out`):** Transfers a 4D Climate-Demographic Empirical-Bayes Hyper-Prior requiring **zero local mortality records**, achieving positive blind skill in `44 / 46` (`95.7%`) unseen countries (`54.7%` supervised skill retained).
- **Closed-Loop Daily Outcome Verification & 5-Cycle Recurring Self-Improvement:** Logs prospective daily (`D+1..D+7`) and weekly (`W+1..W+2`) forecasts in SQLite, automatically verifies consolidated statutory outcomes (`40,148` verified forecasts across `387` jurisdictions in `7` active streams, `95.6%` interval coverage), and runs zero-leakage inner-CV gated Champion-Challenger self-improvement.

## Calibrated Operational Indices (0 - 100)

- **`THERMA Global`**: Full multi-hazard calibrated heat, nocturnal retention, humid-heat psychrometrics (`Twb`, `HI`), causal 30-day acclimatization, wildfire smoke (`PM2.5_max`), ozone (`O3_max`), orthogonal post-heatwave frailty harvesting, and optional clinical ED index.
- **`THERMA-Heat`**: Stage-1 pure physiological thermal index (zero clinical ED, zero AR state) serving as the universal global core and automatic clinical-blackout failover backbone.
- **`THERMA 75+` / `THERMA 65+` / `THERMA 85+`**: Vulnerable older-adult cohort indices.

| `THERMA` Level | Scale | Operational Guidance |
| :--- | :---: | :--- |
| **Level 0 - Low** | `0 - 34` | Routine warm-season surveillance |
| **Level 1 - Moderate** | `35 - 59` | Heightened monitoring for `>= 75y` and vulnerable populations |
| **Level 2 - Elevated** | `60 - 79` | `95%` UCL threshold - Regional preventive heat-health alert |
| **Level 3 - Critical** | `80 - 100` | `99%` UCL threshold - Extreme heatwave / wildfire contingency activation |

## Quickstart

```bash
# 1. Install package in editable mode
pip install -e .

# 2. Run 4-tier global, North American, Pan-European, 4-nation daily, NWP & Zero-Shot LOCO validation
python scripts/09_validate_global_multiscale.py

# 3. Run Tier-3B daily clinical sub-national 5-cycle tournament & blackout failover audit
python scripts/03_run_self_improvement_cycles.py
python scripts/08_validate_nwp_hindcasts.py

# 4. Run closed-loop daily public feed sync, consolidated outcome verification & gated self-improvement
python scripts/07_daily_sync_verify_and_improve.py

# 5. Launch interactive multi-scale WebGL dashboard at http://127.0.0.1:8772/
python scripts/05_serve.py --port 8772

# 6. Run automated test suite (hygiene, unit, daily clinical, and 4-tier global engine)
pytest -v
```

## License and Authorship

Distributed under the MIT License (`LICENSE`).

**Author:** João Rocha Gomes
