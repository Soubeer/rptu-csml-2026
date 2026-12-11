"""Turn the Earth Engine NDVI exports into features and add them to the model table.

Input : data/raw/ndvi/ndvi_*.csv  (from gee/ndvi_to_drive.py)
Output: data/processed/model_table.parquet gains ndvi_z1, ndvi_z3: standardized
        anomalies of mean NDVI over the last 1/3 complete months vs the 2002-2015
        same-calendar-month climatology (only data before the origin month).
Then add "ndvi_z1", "ndvi_z3" to the feature lists in src/run_baselines.py.
Usage: python src/build_ndvi.py
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
files = sorted((ROOT / "data" / "raw" / "ndvi").glob("ndvi_*.csv"))
assert files, "put the Earth Engine CSV exports in data/raw/ndvi/ first"
nd = pd.concat(pd.read_csv(f) for f in files)
nd["date"] = pd.to_datetime(nd["date"])
w = nd.pivot_table(index="date", columns="admin_code", values="ndvi").sort_index()
feats = []
for k in (1, 3):
    m = w.rolling(k, min_periods=k).mean().shift(1).stack().rename("v").reset_index()
    m["cal"] = m.date.dt.month
    clim = m[m.date.dt.year.between(2002, 2015)].groupby(["admin_code", "cal"])["v"].agg(["mean", "std"])
    m = m.join(clim, on=["admin_code", "cal"])
    m[f"ndvi_z{k}"] = ((m.v - m["mean"]) / m["std"].where(m["std"] > 1e-4)).clip(-5, 5)
    feats.append(m.set_index(["admin_code", "date"])[[f"ndvi_z{k}"]])
f = pd.concat(feats, axis=1).reset_index()
mt_path = ROOT / "data" / "processed" / "model_table.parquet"
mt = pd.read_parquet(mt_path).drop(columns=["ndvi_z1", "ndvi_z3"], errors="ignore")
mt = mt.merge(f, on=["admin_code", "date"], how="left")
mt.to_parquet(mt_path, index=False)
print("NDVI features added; missing share:", round(mt["ndvi_z3"].isna().mean(), 4))
