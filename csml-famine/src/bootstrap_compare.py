"""Are the differences between forecasts real? District-level block bootstrap.

Resamples whole districts (with replacement) from the test set, so the
correlation between a district's forecasts over time is respected, and reports
the Brier score difference (model minus reference) with a 95% interval.
Negative difference = model is better.

Usage: python src/bootstrap_compare.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1] / "results"
PAIRS = [("p_gbm_rain_platt", "p_fewsnet"), ("p_gbm_rain_platt", "p_fewsnet_prob"),
         ("p_gbm_rain_fews_platt", "p_fewsnet"), ("p_gbm_rain_fews_platt", "p_fewsnet_prob"),
         ("p_gbm_rain_platt", "p_gbm_hist_platt"), ("p_gbm_rain_platt", "p_gbm_rain"),
         ("p_gbm_rain_platt", "p_markov")]


def boot(df, a, b, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    d = (df[a] - df.y) ** 2 - (df[b] - df.y) ** 2
    g = d.groupby(df.admin_code).agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = rng.integers(0, len(g), size=(B, len(g)))
    est = s[idx].sum(1) / c[idx].sum(1)
    return d.mean(), np.quantile(est, 0.025), np.quantile(est, 0.975)


if __name__ == "__main__":
    rows = []
    for h in ("h1", "h2"):
        df = pd.read_parquet(R / f"test_predictions_{h}.parquet")
        for subset, m in [("all", np.ones(len(df), bool)), ("onset (now<3)", (df.ipc_now < 3).to_numpy())]:
            for a, b in PAIRS:
                if a in df and b in df:
                    est, lo, hi = boot(df[m], a, b)
                    rows.append({"horizon": h, "subset": subset, "model": a[2:], "vs": b[2:],
                                 "brier_diff": est, "ci95_lo": lo, "ci95_hi": hi,
                                 "rel_change_%": 100 * est / ((df[m][b] - df[m].y) ** 2).mean(),
                                 "significant": bool((hi < 0) or (lo > 0))})
    out = pd.DataFrame(rows)
    out.to_csv(R / "bootstrap_comparisons.csv", index=False)
    with pd.option_context("display.width", 200):
        print(out.round(4).to_string(index=False))
