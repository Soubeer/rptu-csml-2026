# Calibrated Sub-National Famine Forecasting

CSML project (RPTU Kaiserslautern-Landau, WS 2026/27, Prof. Seth Flaxman) — **Project 6: Uncertainty Quantification**.

**Status: Ready for Round 1 submission (Jan 8, 2027).**  
- **Official Jan 8 benchmark submission:** [submissions/6-uncertainty/forecasts.csv](../../submissions/6-uncertainty/forecasts.csv) and [submissions/6-uncertainty/model.yaml](../../submissions/6-uncertainty/model.yaml)
- **22-country live forecast (June 2026 origin):** [results/live_forecast_jan2027.csv](results/live_forecast_jan2027.csv) and [results/live_forecast_country_summary.csv](results/live_forecast_country_summary.csv)

## Research Question

How early can we warn that a district is heading into an acute food crisis (**IPC Phase 3+**), and how much can each warning be trusted? Under a nearly 3× increase in crisis prevalence (11.9% in 2009–2018 → 31.1% in 2021–2026), we combine **CHIRPS satellite rainfall anomalies**, **queen-contiguity spatial neighbor spillover**, **FEWS NET expert projections**, **causal rolling grouped Platt recalibration**, and **Bayesian hierarchical partial pooling** into a calibrated probabilistic ensemble scored with strictly proper rules, block-bootstrap CIs, and Murphy cost-loss decision value.

## Headline Results

### Main Study (22 Countries, 5,716 Districts, Test Set 2021–2026)

| Horizon | Model | Brier ↓ | Log Loss ↓ | AUC ↑ | ECE ↓ | Pop-Weighted Brier ↓ | People Missed / Report (`C/L=0.10`) ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| **h1 (~4 mo)** | FEWS NET (categorical) | 0.1014 | 1.4011 | 0.8795 | 0.1014 | 0.0788 | 31.8M (18.5%) |
| **h1 (~4 mo)** | Hybrid GBM (rolling grp) | **0.0836** | **0.2780** | **0.9412** | **0.0135** | **0.0623** | **10.0M (5.8%)** |
| **h1 (~4 mo)** | **Final Ensemble (logit 50/50)** | **0.0843** | **0.2800** | **0.9398** | **0.0170** | **0.0635** | **11.0M (6.4%)** |
| **h2 (~8 mo)** | FEWS NET (categorical) | 0.1185 | 1.6373 | 0.8577 | 0.1185 | 0.0904 | 38.6M (22.6%) |
| **h2 (~8 mo)** | Bayes Model 2 (rolling grp) | 0.1000 | 0.3218 | 0.9238 | **0.0178** | 0.0710 | 10.0M (5.9%) |
| **h2 (~8 mo)** | Hybrid GBM (rolling grp) | 0.1002 | 0.3198 | 0.9236 | 0.0225 | 0.0733 | 9.8M (5.8%) |
| **h2 (~8 mo)** | **Final Ensemble (logit 50/50)** | **0.0966** | **0.3098** | **0.9292** | **0.0270** | **0.0695** | **8.4M (4.9%)** |

- **New onsets (h2, IPC < 3 now):** Ensemble beats FEWS NET Brier by **-26.1%** (`0.0779` vs. `0.1054`, AUC `0.8631` vs. `0.7005`) and cuts missed crisis population from **59.9% → 16.6%**.
- **Transitioning (non-constant) districts (h2):** Ensemble beats FEWS NET Brier by **-21.8%** (`0.1982` vs. `0.2534`).
- **Jan 8 22-country live forecast (origin June 2026, h2):** Expected **240.66M** people in Phase 3+ (summed 90% CI: `[179.45M, 317.78M]`).

### Official 5-Phase Course Benchmark (10 Countries, 3,832 Areas, Pre-2025 Val 2023–2024)

Trained strictly on `truth_train.csv` through **2024-10** (obeying the 2024-12-31 training cutoff) with every input strictly before each task's `forecast_date`.

| Model | RPS ↓ | Log Score ↓ | Brier 3+ ↓ | RPS Skill vs. Persistence |
|---|---:|---:|---:|---:|
| Persistence | 0.2178 | 0.7319 | 0.1352 | 0.0% |
| Climatology | 0.2190 | 0.6897 | 0.1397 | -0.6% |
| Independent Ordinal Ensemble (no projections) | 0.1690 | 0.5421 | 0.1055 | +22.4% |
| **Hybrid Ordinal Ensemble (selected for Round 1)** | **0.1421** | **0.4704** | **0.0884** | **+34.8%** |

Output verified in [submissions/6-uncertainty/forecasts.csv](../../submissions/6-uncertainty/forecasts.csv) (61,312 rows, exact columns/keys, `min_p = 0.0010`, exact unit row sums).

## Data Sources (all public)

| Data | Source | Coverage |
|---|---|---|
| IPC phases + FEWS NET projections | World Bank *Harmonized Sub-National Food Security Data* (June 2026, CC BY 4.0) | 22 countries, 5,716 districts, 2009-07 to 2026-06 |
| District polygons | World Bank *FEWS NET Admin Boundaries* (`FEWS_Admin_LZ_v3.shp`) | 5,718 polygons (33,522 neighbor links) |
| Monthly rainfall | CHIRPS v3.0 monthly, 0.05° (UCSB Climate Hazards Center) | 2000-01 to 2026-11 (323 months) |
| Course benchmark task set | `Asim-2000/rptu-csml-2026/Asim/` | 10 countries, 3,832 areas, 61,312 tasks |
| Vegetation | MODIS MOD13A3 monthly NDVI via Google Earth Engine (`gee/ndvi_to_drive.py`) | 2002-01 to 2026 (25 CSVs, 0% missing) |

## Code Overview

```text
projects/csml-famine/
├── run_all.sh                 End-to-end storage-friendly pipeline (auto-deletes raw CHIRPS GeoTIFFs)
├── requirements.txt           Python dependencies
├── gee/
│   ├── prepare_boundaries.py  Simplify district polygons for GEE upload
│   ├── ndvi_to_drive.py       Optional Earth Engine MODIS NDVI export script
│   └── fews_districts_simplified.zip
├── src/
│   ├── build_labels.py        FEWS NET CSV -> labels_panel.parquet
│   ├── download_chirps.sh     CHIRPS v3.0 GeoTIFF downloader (handles paths with spaces)
│   ├── build_rainfall.py      Fast rasterized district-month rainfall aggregation
│   ├── build_features.py      Rainfall anomalies + queen-contiguity spatial neighbor spillover
│   ├── build_ndvi.py          Optional NDVI anomaly feature merger
│   ├── run_baselines.py       Baselines, ablations (incl. gbm_hist_spatial), Hybrid LightGBM
│   ├── bootstrap_compare.py   District-level block bootstrap CIs
│   ├── run_calibration.py     Static vs. causal rolling & grouped Platt recalibration
│   ├── run_bayes.py           Bayesian Model 1 (country intercepts + drought slopes)
│   ├── run_bayes_v2.py        Bayesian Model 2 (regime persistence + expert slopes + spatial)
│   ├── export_submission.py   50/50 Hybrid+Bayes ensemble, 90% CIs & 22-country live forecast
│   ├── run_leadtime.py        Exact lead-time (3–9 mo) & transitioning-district evaluation
│   ├── run_cost_benefit.py    Murphy V(C/L), pop-weighted Brier & people missed at C/L = 0.10
│   ├── make_final_charts.py   Generates 7 publication-ready 300-DPI figures (local report/)
│   └── run_benchmark.py       5-phase ordinal ensemble -> submissions/6-uncertainty/
└── results/                   Small result tables, diagnostic plots & live forecast CSVs
```

## Reproducing (Storage-Friendly)

```bash
pip install -r requirements.txt
bash run_all.sh
python3 src/run_benchmark.py
```

`run_all.sh` automatically deletes the ~7 GB raw CHIRPS GeoTIFFs right after `data/processed/rain_monthly.parquet` is built. Set `KEEP_CHIRPS=1 bash run_all.sh` to retain them.

## Optional MODIS NDVI (Google Earth Engine)

```bash
earthengine authenticate
python3 gee/ndvi_to_drive.py --asset projects/<your-project>/assets/fews_districts_simplified --project <your-project>
python3 src/build_ndvi.py
```
