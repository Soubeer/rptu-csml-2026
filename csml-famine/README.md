# Calibrated famine forecasting from FEWS NET and satellite rainfall

CSML project (RPTU, WS 2026/27, Prof. Seth Flaxman), Project 6: uncertainty quantification.
Author: Soubeer Koley.

**Question.** How early can we warn that a district is heading into a food crisis
(IPC Phase 3+), and how much can each warning be trusted? Forecasts are probabilities,
scored with proper scoring rules (Brier, log loss), checked for calibration, and
compared head-to-head with FEWS NET's own projections.

## Data (all public, downloaded by `run_all.sh`)

| What | Source | Coverage |
|---|---|---|
| IPC phases + FEWS NET near-term (~4 mo) and medium-term (~8 mo) projections | World Bank, *Harmonized Sub-National Food Security Data* (June 2026 update, CC BY 4.0) | 22 countries, 5,716 districts, reports 2009-07 to 2026-06 |
| District polygons | same dataset, *FEWS NET Admin Boundaries* | all 5,716 codes |
| Rainfall | CHIRPS v3.0 monthly, 0.05 deg (UCSB Climate Hazards Center) | 2000-01 to 2026-10 |
| Vegetation (NDVI) | MODIS MOD13A3 via Google Earth Engine | not yet run (needs your GEE account), see `gee/` |

Reports: quarterly until 2015, then Feb/Jun/Oct. 2025 has only October (FEWS NET was
offline most of 2025); rows whose next report is more than 5 (h1) / 9 (h2) months away are dropped.

## Task and split

One row = district x report date (the forecast origin). Targets: Phase 3+ at the next
report (**h1**, ~4 months) and the one after (**h2**, ~8 months). Origins 2009-2018 = train,
2019-2020 = calibration set, 2021-2026 = test, with a purge so no training target falls after
the training period. Rainfall features use only months before the origin; the rainfall
climatology uses 2000-2015 only. "Onset" = districts not in Phase 3+ at the origin.

## Pipeline

```
src/build_labels.py       FEWS NET CSV -> data/processed/labels_panel.parquet
src/download_chirps.sh    CHIRPS monthly GeoTIFFs -> data/raw/chirps/
src/build_rainfall.py     district mean rainfall per month -> rain_monthly.parquet
src/build_features.py     rainfall anomalies (1/3/6/12 months) + labels -> model_table.parquet
src/run_baselines.py      baselines, logistic regression, LightGBM, Platt/isotonic recalibration,
                          metrics + reliability plots -> results/
src/bootstrap_compare.py  district block-bootstrap 95% CIs for Brier differences
src/run_bayes.py          Bayesian hierarchical logistic model (PyMC), country-varying
                          rainfall effects, 90% credible intervals per forecast
src/run_calibration.py    calibration under shift: Platt, isotonic, beta, rolling recalibration
gee/ndvi_to_drive.py      NDVI export from Earth Engine (run on your machine)
src/build_ndvi.py         NDVI anomalies -> model_table.parquet
```

Run everything: `pip install -r requirements.txt && bash run_all.sh`
