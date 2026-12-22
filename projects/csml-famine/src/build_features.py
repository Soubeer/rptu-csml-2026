from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
import geopandas as gpd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
SHP = ROOT / "data" / "raw" / "boundaries" / "FEWS_Admin_LZ_v3.shp"
SHP_FALLBACK = ROOT / "gee" / "fews_districts_simplified.zip"
CLIM_YEARS = (2000, 2015)
WINDOWS = [1, 3, 6, 12]

def rainfall_features(rain):
    w = rain.pivot(index="date", columns="admin_code", values="rain_mm").sort_index()
    feats = []
    for k in WINDOWS:
        tot = w.rolling(k, min_periods=k).sum().shift(1)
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

def spatial_neighbor_features(lab):
    src = SHP if SHP.exists() else f"zip://{SHP_FALLBACK}"
    g = gpd.read_file(src)[["admin_code", "geometry"]].to_crs("EPSG:4326")
    g["admin_code"] = g["admin_code"].astype("int64")
    g = g.drop_duplicates("admin_code").reset_index(drop=True)
    if hasattr(g.geometry, "make_valid"):
        g["geometry"] = g.geometry.make_valid()
    else:
        g["geometry"] = g.geometry.buffer(0)

    pairs = gpd.sjoin(
        g[["admin_code", "geometry"]],
        g[["admin_code", "geometry"]],
        how="inner",
        predicate="intersects",
    )
    pairs = pairs[pairs["admin_code_left"] != pairs["admin_code_right"]][
        ["admin_code_left", "admin_code_right"]
    ].drop_duplicates()

    codes = np.sort(g["admin_code"].unique())
    c2i = {c: i for i, c in enumerate(codes)}
    n = len(codes)
    rows = pairs["admin_code_left"].map(c2i).to_numpy()
    cols = pairs["admin_code_right"].map(c2i).to_numpy()
    A = sparse.csr_matrix((np.ones(len(rows), dtype=float), (rows, cols)), shape=(n, n))
    print(f"spatial graph: {n:,} districts, {A.nnz:,} directed neighbor links (avg {A.nnz / n:.1f} neighbors)")

    ipc_w = lab.pivot_table(index="date", columns="admin_code", values="fews_ipc", aggfunc="first")
    ipc_w = ipc_w.reindex(columns=codes).sort_index()
    c3_w = (ipc_w >= 3).astype(float).where(ipc_w.notna(), np.nan)

    ipc_mat = ipc_w.to_numpy(dtype=float)
    c3_mat = c3_w.to_numpy(dtype=float)
    valid = (~np.isnan(ipc_mat)).astype(float)
    ipc_zero = np.nan_to_num(ipc_mat, nan=0.0)
    c3_zero = np.nan_to_num(c3_mat, nan=0.0)

    AT = A.T
    denom = valid @ AT
    nb_ipc = np.divide(ipc_zero @ AT, denom, out=np.full_like(ipc_zero, np.nan), where=denom > 0)
    nb_c3 = np.divide(c3_zero @ AT, denom, out=np.full_like(c3_zero, np.nan), where=denom > 0)

    nb_ipc_long = (
        pd.DataFrame(nb_ipc, index=ipc_w.index, columns=codes)
        .stack(future_stack=True)
        .rename("neighbor_ipc_mean")
    )
    nb_c3_long = (
        pd.DataFrame(nb_c3, index=ipc_w.index, columns=codes)
        .stack(future_stack=True)
        .rename("neighbor_crisis_share")
    )
    out = pd.concat([nb_ipc_long, nb_c3_long], axis=1).reset_index()
    out = out.rename(columns={"level_1": "admin_code"})
    return out

def main():
    lab = pd.read_parquet(P / "labels_panel.parquet")
    rain = pd.read_parquet(P / "rain_monthly.parquet")
    df = lab.merge(rainfall_features(rain), on=["admin_code", "date"], how="left")
    nb = spatial_neighbor_features(lab)
    df = df.merge(nb, on=["admin_code", "date"], how="left")
    df["log_pop"] = np.log1p(df["pop"])
    df.to_parquet(P / "model_table.parquet", index=False)
    print(df.shape)
    print(df[[c for c in df.columns if c.startswith(("rain_", "neighbor_"))]].describe().round(2).T)
    print("rain feature missing share:", round(df["rain_z3"].isna().mean(), 4))
    print("neighbor feature missing share:", round(df["neighbor_ipc_mean"].isna().mean(), 4))
    print("neighbor_crisis_share missing share:", round(df["neighbor_crisis_share"].isna().mean(), 4))

if __name__ == "__main__":
    main()
