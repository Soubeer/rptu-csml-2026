# Calibrated famine forecasting from FEWS NET and satellite rainfall

CSML project (RPTU, WS 2026/27, Prof. Seth Flaxman), Project 6: uncertainty quantification.

**Status: work in progress.**

**Question.** How early can we warn that a district is heading into a food crisis
(IPC Phase 3+), and how much can each warning be trusted? Forecasts are probabilities,
scored with proper scoring rules (Brier, log loss), checked for calibration, and
compared with FEWS NET's own projections.

## Data (all public)

| What | Source | Coverage |
|---|---|---|
| IPC phases + FEWS NET near-term (~4 mo) and medium-term (~8 mo) projections | World Bank, *Harmonized Sub-National Food Security Data* (June 2026 update, CC BY 4.0) | 22 countries, 5,716 districts, reports 2009-07 to 2026-06 |
| District polygons | same dataset, *FEWS NET Admin Boundaries* | all 5,716 codes |
| Rainfall | CHIRPS v3.0 monthly, 0.05 deg (UCSB Climate Hazards Center) | 2000-01 to 2026-10 |

## Task and split

One row = district x FEWS NET report date (the forecast origin). Targets: Phase 3+ at the
next report (~4 months) and the one after (~8 months). Train on origins 2009-2018,
calibration set 2019-2020, test 2021-2026. Rainfall features use only months before the origin.

## Plan

- [x] Data pipeline: FEWS NET labels, district rainfall, features
- [x] Baselines (persistence, climatology, FEWS NET) and first models
- [ ] Calibration methods under changing crisis rates
- [ ] Bayesian hierarchical model
- [ ] Vegetation data (NDVI)
- [ ] Lead-time analysis
- [ ] Report

## Code so far

```
src/build_labels.py       FEWS NET CSV -> data/processed/labels_panel.parquet
src/download_chirps.sh    CHIRPS monthly rainfall -> data/raw/chirps/
src/build_rainfall.py     district mean rainfall per month
src/build_features.py     rainfall anomalies + labels -> model_table.parquet
src/run_baselines.py      baselines and first models, metrics, reliability plots
src/bootstrap_compare.py  bootstrap confidence intervals for model comparisons
```

Run: `pip install -r requirements.txt && bash run_all.sh`