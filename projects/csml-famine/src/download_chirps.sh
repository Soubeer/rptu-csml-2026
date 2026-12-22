#!/usr/bin/env bash
set -uo pipefail
FIRST=${1:-2000}; LAST=${2:-2026}; JOBS=${3:-3}
DIR="$(cd "$(dirname "$0")/.." && pwd)/data/raw/chirps"
BASE=https://data.chc.ucsb.edu/products/CHIRPS/v3.0/monthly/global/tifs
mkdir -p "$DIR"
cd "$DIR"
for y in $(seq "$FIRST" "$LAST"); do for m in 01 02 03 04 05 06 07 08 09 10 11 12; do
  f="chirps-v3.0.$y.$m.tif"; [ -s "$f" ] || echo "$f $BASE/$f"
done; done | xargs -P "$JOBS" -L 1 sh -c 'curl -sfL --retry 3 --max-time 600 -o "$0.part" "$1" && mv "$0.part" "$0" || rm -f "$0.part"'
echo "files: $(ls "$DIR"/*.tif 2>/dev/null | wc -l)"
