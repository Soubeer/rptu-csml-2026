"""Aggregate CHIRPS v3 monthly rainfall to FEWS NET districts.

Each district polygon is rasterized once onto the 0.05 deg CHIRPS grid; monthly
district means are then a fast np.bincount over that label raster. Districts too
small to contain a pixel centre fall back to the pixel under a point inside them.

Output: data/processed/rain_monthly.parquet  (admin_code, date, rain_mm)
Usage: python src/build_rainfall.py
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from rasterio.windows import from_bounds

ROOT = Path(__file__).resolve().parents[1]
CHIRPS_DIR = ROOT / "data" / "raw" / "chirps"
SHP = ROOT / "data" / "raw" / "boundaries" / "FEWS_Admin_LZ_v3.shp"
OUT = ROOT / "data" / "processed" / "rain_monthly.parquet"


def main():
    files = sorted(CHIRPS_DIR.glob("chirps-v3.0.*.tif"))
    assert files, "no CHIRPS files found; run src/download_chirps.sh first"
    g = gpd.read_file(SHP)[["admin_code", "geometry"]].to_crs("EPSG:4326")
    g["admin_code"] = g["admin_code"].astype("int64")
    with rasterio.open(files[0]) as src:
        minx, miny, maxx, maxy = g.total_bounds
        win = from_bounds(minx - 0.1, miny - 0.1, maxx + 0.1, maxy + 0.1, src.transform)
        win = win.round_offsets().round_lengths()
        transform = src.window_transform(win)
        shape = (int(win.height), int(win.width))

    g = g.reset_index(drop=True)
    g["idx"] = np.arange(1, len(g) + 1, dtype="int32")
    lab = rasterize(((geom, i) for geom, i in zip(g.geometry, g["idx"])),
                    out_shape=shape, transform=transform, fill=0, dtype="int32")
    n = len(g) + 1
    counts = np.bincount(lab.ravel(), minlength=n)
    missing = np.where(counts[1:] == 0)[0] + 1
    pts = g.set_index("idx").loc[missing].geometry.representative_point()
    inv = ~transform
    fallback = {}
    for i, pt in pts.items():
        col, row = inv * (pt.x, pt.y)
        fallback[i] = (int(row), int(col))
    print(f"districts {len(g)}, point fallback for {len(missing)}")

    flat = lab.ravel()
    rows = []
    for f in files:
        y, m = map(int, re.search(r"(\d{4})\.(\d{2})\.tif$", f.name).groups())
        with rasterio.open(f) as src:
            a = src.read(1, window=win).astype("float64")
        valid = (a >= 0).ravel()                      # -9999 = no data
        s = np.bincount(flat[valid], weights=a.ravel()[valid], minlength=n)
        c = np.bincount(flat[valid], minlength=n)
        mean = np.divide(s, c, out=np.full(n, np.nan), where=c > 0)
        for i, (r, cc) in fallback.items():
            v = a[r, cc] if 0 <= r < a.shape[0] and 0 <= cc < a.shape[1] else np.nan
            mean[i] = v if v >= 0 else np.nan
        rows.append(pd.DataFrame({"admin_code": g["admin_code"].to_numpy(),
                                  "date": pd.Timestamp(y, m, 1), "rain_mm": mean[1:]}))
    out = pd.concat(rows, ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False)
    print(f"months {out.date.nunique()} ({out.date.min():%Y-%m}..{out.date.max():%Y-%m}), "
          f"rows {len(out):,}, missing {out.rain_mm.isna().mean():.4f}")


if __name__ == "__main__":
    main()
