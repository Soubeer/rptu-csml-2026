"""Build the forecasting panel from the World Bank harmonized FEWS NET data.

One row = one district (admin_code) at one FEWS NET report date (the forecast origin).
Targets: IPC phase at the next report (horizon h1, ~3-4 months ahead) and at the
report after that (h2, ~6-8 months ahead), plus binary "Phase 3+" versions.
FEWS NET's own near-term / medium-term projections made at the origin are kept
as the expert benchmark for h1 / h2.

Usage: python src/build_labels.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "fews_harmonized.csv"
OUT = ROOT / "data" / "processed" / "labels_panel.parquet"


def main():
    df = pd.read_csv(RAW, low_memory=False)
    df["date"] = pd.to_datetime(df["year"].astype(str) + "-" + df["month"].astype(str) + "-01")
    df = df.sort_values(["admin_code", "date"]).reset_index(drop=True)

    # The report calendar is global (same dates for every district), so "next report"
    # is defined on the global list of report dates. A missing report for one district
    # then shows up as a missing target, not as a silent shift.
    dates = np.sort(df["date"].unique())
    nxt = {d: dates[i + 1] if i + 1 < len(dates) else pd.NaT for i, d in enumerate(dates)}
    nxt2 = {d: dates[i + 2] if i + 2 < len(dates) else pd.NaT for i, d in enumerate(dates)}
    prv = {d: dates[i - 1] if i > 0 else pd.NaT for i, d in enumerate(dates)}
    df["date_h1"] = df["date"].map(nxt)
    df["date_h2"] = df["date"].map(nxt2)
    df["date_prev"] = df["date"].map(prv)

    lut = df.set_index(["admin_code", "date"])["fews_ipc"]

    def lookup(col):
        idx = pd.MultiIndex.from_arrays([df["admin_code"], df[col]])
        return lut.reindex(idx).to_numpy()

    df["ipc_h1"] = lookup("date_h1")
    df["ipc_h2"] = lookup("date_h2")
    df["ipc_prev"] = lookup("date_prev")
    df["gap_h1_months"] = ((df["date_h1"] - df["date"]).dt.days / 30.44).round()
    df["gap_h2_months"] = ((df["date_h2"] - df["date"]).dt.days / 30.44).round()

    for h in ["h1", "h2"]:
        df[f"y3_{h}"] = np.where(df[f"ipc_{h}"].notna(), (df[f"ipc_{h}"] >= 3).astype(float), np.nan)
    df["ipc3_now"] = np.where(df["fews_ipc"].notna(), (df["fews_ipc"] >= 3).astype(float), np.nan)
    # Expert benchmark: FEWS NET projections issued at the origin.
    df["fews_y3_h1"] = np.where(df["fews_proj_near"].notna(), (df["fews_proj_near"] >= 3).astype(float), np.nan)
    df["fews_y3_h2"] = np.where(df["fews_proj_med"].notna(), (df["fews_proj_med"] >= 3).astype(float), np.nan)

    keep = ["country", "admin_code", "admin_name", "date", "year", "month", "pop",
            "fews_ipc", "fews_ha", "ipc_prev", "ipc3_now",
            "fews_proj_near", "fews_proj_med", "fews_y3_h1", "fews_y3_h2",
            "date_h1", "ipc_h1", "y3_h1", "gap_h1_months",
            "date_h2", "ipc_h2", "y3_h2", "gap_h2_months"]
    out = df[keep]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False)
    print(f"rows {len(out):,}  districts {out.admin_code.nunique():,}  countries {out.country.nunique()}")
    print(f"origins {out.date.min():%Y-%m} .. {out.date.max():%Y-%m}")
    for h in ["h1", "h2"]:
        v = out[out[f"y3_{h}"].notna() & out["fews_ipc"].notna()]
        print(f"{h}: usable rows {len(v):,}, Phase3+ rate {v[f'y3_{h}'].mean():.3f}, "
              f"onsets (now<3 -> 3+) {((v.fews_ipc < 3) & (v[f'y3_{h}'] == 1)).sum():,}")


if __name__ == "__main__":
    main()
