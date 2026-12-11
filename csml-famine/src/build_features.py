"""Join labels with rainfall features into the modelling table.

Rainfall features at forecast origin t (report month), using only months before t:
  rain_z1/z3/z6/z12 : standardized anomaly of total rainfall over the last 1/3/6/12
      complete months, versus the same calendar window in 2000-2015 (so test years
      never shape the baseline)
  rain_pct3/pct6    : same windows as percent of the climatological mean

Output: data/processed/model_table.parquet
Usage: python src/build_features.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
CLIM_YEARS = (2000, 2015)
WINDOWS = [1, 3, 6, 12]


def rainfall_features(rain):
    w = rain.pivot(index="date", columns="admin_code", values="rain_mm").sort_index()
    feats = []
    for k in WINDOWS:
        tot = w.rolling(k, min_periods=k).sum().shift(1)   # window ending at month t-1
        long = tot.stack().rename("tot").reset_index()
        long["cal_month"] = long["date"].dt.month
        clim = long[long.date.dt.year.between(*CLIM_YEARS)]
        stats = clim.groupby(["admin_code", "cal_month"])["tot"].agg(["mean", "std"]).reset_index()
        long = long.merge(stats, on=["admin_code", "cal_month"], how="left")
        sd = long["std"].where(long["std"] > 1e-6)
        long[f"rain_z{k}"] = ((long["tot"] - long["mean"]) / sd).clip(-5, 5)
        cols = ["admin_code", "date", f"rain_z{k}"]
        if k in (3, 6):
            long[f"rain_pct{k}"] = (100 * long["tot"] / long["mean"].where(long["mean"] > 1)).clip(0, 400)
            cols.append(f"rain_pct{k}")
        feats.append(long[cols].set_index(["admin_code", "date"]))
    return pd.concat(feats, axis=1).reset_index()


def main():
    lab = pd.read_parquet(P / "labels_panel.parquet")
    rain = pd.read_parquet(P / "rain_monthly.parquet")
    df = lab.merge(rainfall_features(rain), on=["admin_code", "date"], how="left")
    df["log_pop"] = np.log1p(df["pop"])
    df.to_parquet(P / "model_table.parquet", index=False)
    print(df.shape)
    print(df[[c for c in df.columns if c.startswith("rain_")]].describe().round(2).T)
    print("rain feature missing share:", round(df["rain_z3"].isna().mean(), 4))


if __name__ == "__main__":
    main()
