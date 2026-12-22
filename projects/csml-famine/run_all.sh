#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/raw/boundaries data/processed results report/figures
WB=https://datacatalogfiles.worldbank.org/ddh-published/0064614
[ -s data/raw/fews_harmonized.csv ] || curl -L -o data/raw/fews_harmonized.csv "$WB/DR0091743/FEWS_June_2026_Update_TrueBoundaries_08-13-26.csv"
[ -s data/raw/column_descriptions.xlsx ] || curl -L -o data/raw/column_descriptions.xlsx "$WB/DR0091811/Column%20Descriptions.xlsx"
if [ ! -s data/raw/boundaries/FEWS_Admin_LZ_v3.shp ]; then
  curl -L -o data/raw/fews_admin_boundaries.zip "$WB/DR0091744/FEWS%20NET%20Admin%20Boundaries.zip"
  unzip -o -q data/raw/fews_admin_boundaries.zip -d data/raw/boundaries
  rm -f data/raw/fews_admin_boundaries.zip
fi
for i in 1 2 3; do bash src/download_chirps.sh 2000 2026 3; done
PYTHON="${PYTHON:-python3}"
"$PYTHON" src/build_labels.py
"$PYTHON" src/build_rainfall.py
if [ "${KEEP_CHIRPS:-0}" != "1" ] && [ -s data/processed/rain_monthly.parquet ]; then
  rm -rf data/raw/chirps
fi
"$PYTHON" src/build_features.py
"$PYTHON" src/run_baselines.py
"$PYTHON" src/bootstrap_compare.py
"$PYTHON" src/run_calibration.py
"$PYTHON" src/run_bayes.py h1 15000
"$PYTHON" src/run_bayes_v2.py h1 12000
"$PYTHON" src/run_bayes_v2.py h2 12000
"$PYTHON" src/export_submission.py
"$PYTHON" src/run_leadtime.py
"$PYTHON" src/run_cost_benefit.py
"$PYTHON" src/make_final_charts.py
