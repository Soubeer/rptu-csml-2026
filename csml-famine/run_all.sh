#!/usr/bin/env bash
# Rebuild everything from scratch: download -> labels -> rainfall -> features -> models -> evaluation.
# Takes ~30-45 min, most of it downloading ~7 GB of rainfall maps.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/raw/boundaries data/processed results
WB=https://datacatalogfiles.worldbank.org/ddh-published/0064614
[ -s data/raw/fews_harmonized.csv ] || curl -L -o data/raw/fews_harmonized.csv "$WB/DR0091743/FEWS_June_2026_Update_TrueBoundaries_08-13-26.csv"
[ -s data/raw/column_descriptions.xlsx ] || curl -L -o data/raw/column_descriptions.xlsx "$WB/DR0091811/Column%20Descriptions.xlsx"
if [ ! -s data/raw/boundaries/FEWS_Admin_LZ_v3.shp ]; then
  curl -L -o data/raw/fews_admin_boundaries.zip "$WB/DR0091744/FEWS%20NET%20Admin%20Boundaries.zip"
  unzip -o -q data/raw/fews_admin_boundaries.zip -d data/raw/boundaries
fi
for i in 1 2 3; do bash src/download_chirps.sh 2000 2026 3; done   # repeat: server drops some requests
python src/build_labels.py
python src/build_rainfall.py
python src/build_features.py
python src/run_baselines.py
python src/bootstrap_compare.py
python src/run_bayes.py h1 30000
python src/run_calibration.py
