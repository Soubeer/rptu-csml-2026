"""Step 4: calibration under distribution shift.

The share of districts in Phase 3+ rose from ~12% (training years) to ~31% (test
years), so a model trained on old years under-predicts. This script compares ways
of correcting ("recalibrating") the base models' probabilities over the test
period 2021-2026:

  raw           : no correction
  platt_static  : Platt scaling fitted once on the 2019-2020 calibration set
  iso_static    : isotonic regression, fitted once on 2019-2020
  beta_static   : beta calibration (Kull et al. 2017), fitted once on 2019-2020
  shift_roll    : rolling intercept-only shift: re-estimate one logit offset at every
                  report date from the most recent labelled forecasts
  platt_roll    : rolling Platt scaling (slope + offset) on the most recent forecasts
  platt_expand  : Platt refitted at every report date on ALL forecasts labelled so far
  platt_roll_grp: rolling Platt fitted separately for districts not in crisis now
                  (Phase < 3, the "onset" group) and for districts already in crisis

"Labelled so far" means: at forecast date t, only forecasts whose target report
date is <= t are used (their outcome is known by then), so nothing peeks ahead.
The rolling window is the last WINDOW report dates with known outcomes.

Base models: gbm_hist, gbm_rain, gbm_rain_fews (from run_baselines.py).
Outputs: results/calibration_metrics.csv, results/calibration_by_year.csv,
         results/calibration_bootstrap.csv, results/calibration_by_year_<h>.png,
         results/calibration_reliability_<h>.png, results/calibrated_predictions_<h>.parquet
Usage: python src/run_calibration.py
"""
from pathlib import Path
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_baselines import scores, reliability_plot, logit, R  # noqa: E402

warnings.filterwarnings("ignore")
BASES = ["gbm_hist", "gbm_rain", "gbm_rain_fews"]
WINDOW = 3          # report dates (~1 year since 2016)
MIN_ROWS = 2000     # minimum labelled rows to refit; otherwise keep the previous map


def fit_platt(p, y):
    return LogisticRegression(C=1e6).fit(logit(p).reshape(-1, 1), y)


def apply_platt(m, p):
    return m.predict_proba(logit(p).reshape(-1, 1))[:, 1]


def fit_beta(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return LogisticRegression(C=1e6).fit(np.c_[np.log(p), -np.log(1 - p)], y)


def apply_beta(m, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return m.predict_proba(np.c_[np.log(p), -np.log(1 - p)])[:, 1]


def fit_shift(p, y):
    """One logit offset c so that mean(sigmoid(logit p + c)) matches the observed rate."""
    z = logit(p); lo, hi = -10.0, 10.0
    target = y.mean()
    for _ in range(60):
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(z + mid)))).mean() < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def rolling(hist, test, col, kind):
    """Refit a map at every test origin date using only rows labelled by then."""
    out = np.full(len(test), np.nan)
    pool = pd.concat([hist[["date", "target_date", col, "y"]], test[["date", "target_date", col, "y"]]])
    model = None
    for t in np.sort(test["date"].unique()):
        known = pool[pool["target_date"] <= t]
        if kind in ("platt_roll", "shift_roll"):
            last = np.sort(known["date"].unique())[-WINDOW:]
            known = known[known["date"].isin(last)]
        if len(known) >= MIN_ROWS and 0 < known["y"].mean() < 1:
            p, y = known[col].to_numpy(), known["y"].to_numpy()
            model = fit_shift(p, y) if kind == "shift_roll" else fit_platt(p, y)
        m = (test["date"] == t).to_numpy()
        pt = test.loc[m, col].to_numpy()
        if model is None:
            out[m] = pt
        elif kind == "shift_roll":
            out[m] = 1 / (1 + np.exp(-(logit(pt) + model)))
        else:
            out[m] = apply_platt(model, pt)
    return out


def rolling_grouped(hist, test, col):
    """Rolling Platt, fitted separately for 'not in crisis now' and 'in crisis now'."""
    out = np.full(len(test), np.nan)
    for grp in (True, False):
        h = hist[(hist["ipc_now"] < 3) == grp]
        t = test[(test["ipc_now"] < 3) == grp]
        out[((test["ipc_now"] < 3) == grp).to_numpy()] = rolling(h, t.reset_index(drop=True), col, "platt_roll")
    return out


def boot_diff(df, a, b, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    d = (df[a] - df.y) ** 2 - (df[b] - df.y) ** 2
    g = d.groupby(df.admin_code).agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = rng.integers(0, len(g), size=(B, len(g)))
    est = s[idx].sum(1) / c[idx].sum(1)
    return d.mean(), np.quantile(est, 0.025), np.quantile(est, 0.975)


def run(h):
    te = pd.read_parquet(R / f"test_predictions_{h}.parquet")
    ca = pd.read_parquet(R / f"calib_predictions_{h}.parquet")
    methods = {}
    for base in BASES:
        col = "p_" + base
        pc, yc, pt = ca[col].to_numpy(), ca["y"].to_numpy(), te[col].to_numpy()
        methods[(base, "raw")] = pt
        methods[(base, "platt_static")] = apply_platt(fit_platt(pc, yc), pt)
        methods[(base, "iso_static")] = IsotonicRegression(out_of_bounds="clip", y_min=1e-4,
                                                           y_max=1 - 1e-4).fit(pc, yc).predict(pt)
        methods[(base, "beta_static")] = apply_beta(fit_beta(pc, yc), pt)
        for kind in ("shift_roll", "platt_roll", "platt_expand"):
            methods[(base, kind)] = rolling(ca, te, col, kind)
        methods[(base, "platt_roll_grp")] = rolling_grouped(ca, te, col)

    y = te["y"].to_numpy()
    onset = (te["ipc_now"] < 3).to_numpy()
    year = te["date"].dt.year.to_numpy()
    rows, yrows = [], []
    for (base, meth), p in methods.items():
        for sub, m in [("all", np.ones(len(y), bool)), ("onset (now<3)", onset)]:
            rows.append({"horizon": h, "base": base, "method": meth, "subset": sub, **scores(y[m], p[m])})
        for yr in np.unique(year):
            m = year == yr
            yrows.append({"horizon": h, "base": base, "method": meth, "year": int(yr),
                          **scores(y[m], p[m])})
    # FEWS NET reference rows
    for sub, m in [("all", np.ones(len(y), bool)), ("onset (now<3)", onset)]:
        rows.append({"horizon": h, "base": "fewsnet", "method": "categorical", "subset": sub,
                     **scores(y[m], te["p_fewsnet"].to_numpy()[m])})
    for yr in np.unique(year):
        m = year == yr
        yrows.append({"horizon": h, "base": "fewsnet", "method": "categorical", "year": int(yr),
                      **scores(y[m], te["p_fewsnet"].to_numpy()[m])})

    # bootstrap: each method vs static Platt, same base model
    brows = []
    df = te[["admin_code", "y", "ipc_now"]].copy()
    for (base, meth), p in methods.items():
        df[f"{base}|{meth}"] = p
    for base in BASES:
        for meth in ("raw", "iso_static", "beta_static", "shift_roll", "platt_roll", "platt_expand", "platt_roll_grp"):
            for sub, m in [("all", np.ones(len(df), bool)), ("onset (now<3)", onset)]:
                est, lo, hi = boot_diff(df[m], f"{base}|{meth}", f"{base}|platt_static")
                ref = ((df[m][f"{base}|platt_static"] - df[m].y) ** 2).mean()
                brows.append({"horizon": h, "base": base, "method": meth, "vs": "platt_static",
                              "subset": sub, "brier_diff": est, "ci95_lo": lo, "ci95_hi": hi,
                              "rel_change_%": 100 * est / ref, "significant": bool(hi < 0 or lo > 0)})

    # each method vs FEWS NET's categorical projection
    df["fewsnet"] = te["p_fewsnet"].to_numpy()
    for base in BASES:
        for meth in ("platt_static", "platt_roll", "platt_roll_grp"):
            for sub, m in [("all", np.ones(len(df), bool)), ("onset (now<3)", onset)]:
                est, lo, hi = boot_diff(df[m], f"{base}|{meth}", "fewsnet")
                ref = ((df[m]["fewsnet"] - df[m].y) ** 2).mean()
                brows.append({"horizon": h, "base": base, "method": meth, "vs": "fewsnet",
                              "subset": sub, "brier_diff": est, "ci95_lo": lo, "ci95_hi": hi,
                              "rel_change_%": 100 * est / ref, "significant": bool(hi < 0 or lo > 0)})
    keep = te[["country", "admin_code", "admin_name", "date", "target_date", "ipc_now", "y", "p_fewsnet"]].copy()
    for (base, meth), p in methods.items():
        keep[f"p_{base}__{meth}"] = p
    keep.to_parquet(R / f"calibrated_predictions_{h}.parquet", index=False)

    # figures for the main base model
    by = pd.DataFrame(yrows)
    sel = by[(by.base == "gbm_rain") | (by.base == "fewsnet")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for (base, meth), g in sel.groupby(["base", "method"]):
        if meth in ("raw", "platt_static", "platt_roll", "platt_roll_grp", "categorical"):
            lab = "FEWS NET (yes/no)" if base == "fewsnet" else meth
            axes[0].plot(g.year, g.brier, marker="o", label=lab)
            axes[1].plot(g.year, g.ece, marker="o", label=lab)
    axes[0].set_title(f"Brier score by test year ({h})", fontsize=10); axes[0].set_ylabel("Brier (lower is better)")
    axes[1].set_title(f"Calibration error by test year ({h})", fontsize=10); axes[1].set_ylabel("ECE (lower is better)")
    for ax in axes:
        ax.set_xlabel("Forecast year")
        ax.set_xticks(sorted(sel.year.unique()))
    axes[1].legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout(); fig.savefig(R / f"calibration_by_year_{h}.png", dpi=150); plt.close(fig)
    reliability_plot(y, {m: methods[("gbm_rain", m)] for m in ("raw", "platt_static", "platt_roll", "platt_roll_grp")},
                     f"gbm_rain recalibrated, test 2021-2026, {h}", R / f"calibration_reliability_{h}.png")
    return pd.DataFrame(rows), by, pd.DataFrame(brows)


if __name__ == "__main__":
    res = [run(h) for h in ("h1", "h2")]
    met = pd.concat([r[0] for r in res]); by = pd.concat([r[1] for r in res]); bs = pd.concat([r[2] for r in res])
    met.to_csv(R / "calibration_metrics.csv", index=False)
    by.to_csv(R / "calibration_by_year.csv", index=False)
    bs.to_csv(R / "calibration_bootstrap.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(met.round(4).to_string(index=False))
