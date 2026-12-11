"""Baselines, first ML models, recalibration and evaluation.

Task: at each FEWS NET report date (origin), predict P(district is in IPC Phase 3+)
at the next report (h1, ~4 months) and the one after (h2, ~8 months).

Time-based split on the origin date, with a purge so no training target falls
inside a later period:
  train  : origins 2009-2018   (targets must be < 2019-01-01)
  calib  : origins 2019-2020   (used only to fit recalibration maps; targets < 2021-01-01)
  test   : origins 2021-2026

Forecasts compared:
  persistence      : 1 if Phase 3+ now, else 0            (categorical)
  fewsnet          : 1 if FEWS NET projection >= 3, else 0 (categorical, the expert benchmark)
  climatology      : district's Phase-3+ rate in training years (shrunk to country rate)
  markov           : P(Phase 3+ later | phase now, country), estimated on train
  fewsnet_prob     : P(Phase 3+ later | FEWS NET projected phase, country), estimated on train
  logit_hist       : logistic regression, history + season + country
  logit_rain       : + rainfall anomalies (satellite)
  gbm_hist         : LightGBM, history only (ablation: what does rainfall add?)
  gbm_rain         : LightGBM, history + rainfall
  gbm_rain_fews    : LightGBM, history + rainfall + FEWS NET projection (hybrid)
  *_platt / *_iso  : the ML models recalibrated on the calib period

Outputs: results/metrics_h{1,2}.csv, reliability plots, results/test_predictions_h{1,2}.parquet,
         results/calib_predictions_h{1,2}.parquet
Usage: python src/run_baselines.py
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
import lightgbm as lgb

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
R = ROOT / "results"
R.mkdir(exist_ok=True)
SEED = 0

RAIN = ["rain_z1", "rain_z3", "rain_z6", "rain_z12", "rain_pct3", "rain_pct6"]
GAP_OK = {"h1": (3, 5), "h2": (6, 9)}
PROJ = {"h1": "fews_proj_near", "h2": "fews_proj_med"}
HIST = ["ipc_now", "ipc_prev_f", "delta_ipc", "ha", "m_sin", "m_cos", "log_pop"]


# ---------------------------------------------------------------- metrics
def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e


def scores(y, p, clim_brier=None):
    y = np.asarray(y); p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    out = {"n": len(y), "base_rate": y.mean(),
           "brier": brier_score_loss(y, p),
           "log_loss": log_loss(y, p, labels=[0, 1]),
           "auc": roc_auc_score(y, p) if 0 < y.mean() < 1 else np.nan,
           "ece": ece(y, p)}
    if clim_brier is not None:
        out["bss_vs_clim"] = 1 - out["brier"] / clim_brier
    return out


# ---------------------------------------------------------------- data
def load(h):
    df = pd.read_parquet(P / "model_table.parquet")
    y = f"y3_{h}"
    lo, hi = GAP_OK[h]
    df = df[df["fews_ipc"].notna() & df[y].notna() & df[f"gap_{h}_months"].between(lo, hi)].copy()
    df["y"] = df[y].astype(int)
    df["target_date"] = df[f"date_{h}"]
    df["split"] = np.select(
        [df.date.dt.year <= 2018, df.date.dt.year.between(2019, 2020), df.date.dt.year >= 2021],
        ["train", "calib", "test"], "drop")
    df = df[~((df.split == "train") & (df.target_date >= "2019-01-01"))]
    df = df[~((df.split == "calib") & (df.target_date >= "2021-01-01"))]
    df["ipc_now"] = df["fews_ipc"]
    df["ipc_prev_f"] = df["ipc_prev"].fillna(df["fews_ipc"])
    df["delta_ipc"] = df["ipc_now"] - df["ipc_prev_f"]
    df["ha"] = df["fews_ha"].fillna(0)
    df["m_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["m_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["proj"] = df[PROJ[h]]
    for c in RAIN:
        df[c + "_miss"] = df[c].isna().astype(int)
        df[c] = df[c].fillna(0.0 if "z" in c else 100.0)
    return df


# ---------------------------------------------------------------- simple baselines
def table_prob(train, test, keys, alpha=1.0, prior=None):
    """Empirical P(y=1 | keys) from train with additive smoothing toward a prior."""
    prior = train["y"].mean() if prior is None else prior
    g = train.groupby(keys)["y"].agg(["sum", "count"])
    g["p"] = (g["sum"] + alpha * prior) / (g["count"] + alpha)
    return test.join(g["p"], on=keys)["p"].fillna(prior).to_numpy()


def climatology(train, test):
    ctry = train.groupby("country")["y"].mean()
    d = train.groupby(["country", "admin_code"])["y"].agg(["sum", "count"]).reset_index()
    k = 5.0  # pseudo-observations pulled toward the country rate
    d["p"] = (d["sum"] + k * d["country"].map(ctry)) / (d["count"] + k)
    p = test.merge(d[["admin_code", "p"]], on="admin_code", how="left")["p"]
    p = p.fillna(test["country"].map(ctry).reset_index(drop=True)).fillna(train["y"].mean())
    return p.to_numpy()


# ---------------------------------------------------------------- ML models
def design(df, cols, countries):
    X = df[cols].astype(float).copy()
    for c in countries[1:]:
        X["ctry_" + c] = (df["country"] == c).astype(float)
    for k in (2, 3, 4, 5):
        X[f"ipc_eq{k}"] = (df["ipc_now"] == k).astype(float)
    return X


def fit_logit(tr, te_list, cols):
    countries = sorted(tr["country"].unique())
    Xtr = design(tr, cols, countries)
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(Xtr), tr["y"])
    return [m.predict_proba(sc.transform(design(te, cols, countries)))[:, 1] for te in te_list]


def fit_gbm(tr, te_list, cols):
    cats = sorted(tr["country"].unique())

    def X(d):
        x = d[cols].copy()
        x["country"] = pd.Categorical(d["country"], categories=cats)
        return x
    # early stopping on the last training year (still strictly before calib)
    last = tr.date.dt.year == tr.date.dt.year.max()
    m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=31,
                           min_child_samples=100, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, verbose=-1)
    m.fit(X(tr[~last]), tr.loc[~last, "y"], eval_set=[(X(tr[last]), tr.loc[last, "y"])],
          eval_metric="binary_logloss", callbacks=[lgb.early_stopping(100, verbose=False)])
    return [m.predict_proba(X(te))[:, 1] for te in te_list], m


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def platt(p_cal, y_cal, p_test):
    m = LogisticRegression(C=1e6).fit(logit(p_cal).reshape(-1, 1), y_cal)
    return m.predict_proba(logit(p_test).reshape(-1, 1))[:, 1]


def isotonic(p_cal, y_cal, p_test):
    return IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(p_cal, y_cal).predict(p_test)


# ---------------------------------------------------------------- plotting
def reliability_plot(y, preds, title, path, bins=10):
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--")
    edges = np.linspace(0, 1, bins + 1)
    for name, p in preds.items():
        idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
        xs, ys = [], []
        for b in range(bins):
            m = idx == b
            if m.sum() >= 30:
                xs.append(p[m].mean()); ys.append(y[m].mean())
        ax.plot(xs, ys, marker="o", ms=3.5, lw=1.4, label=name)
    ax.set_xlabel("Forecast probability of Phase 3+")
    ax.set_ylabel("Observed frequency")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7.5, frameon=False)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ---------------------------------------------------------------- main
def run(h):
    df = load(h)
    tr, ca, te = (df[df.split == s].copy().reset_index(drop=True) for s in ("train", "calib", "test"))
    print(f"\n=== {h}: train {len(tr):,} | calib {len(ca):,} | test {len(te):,} "
          f"| base rate train {tr.y.mean():.3f}, calib {ca.y.mean():.3f}, test {te.y.mean():.3f}")

    preds, cal_preds = {}, {}
    preds["persistence"] = te["ipc3_now"].to_numpy()
    preds["climatology"] = climatology(tr, te)
    preds["markov"] = table_prob(tr, te, ["country", "ipc_now"])
    cal_preds["markov"] = table_prob(tr, ca, ["country", "ipc_now"])
    has_proj = te["proj"].notna().to_numpy()
    preds["fewsnet"] = np.where(has_proj, (te["proj"] >= 3).astype(float), te["ipc3_now"])
    trp = tr[tr.proj.notna()]
    preds["fewsnet_prob"] = np.where(has_proj, table_prob(trp, te.assign(proj=te.proj.fillna(te.ipc_now)),
                                                          ["country", "proj"]), preds["markov"])

    rain = RAIN + [c + "_miss" for c in RAIN]
    for name, cols in [("logit_hist", HIST), ("logit_rain", HIST + rain)]:
        pc, pt = fit_logit(tr, [ca, te], cols)
        preds[name], cal_preds[name] = pt, pc
        preds[name + "_platt"] = platt(pc, ca.y, pt)

    for name, cols in [("gbm_hist", HIST), ("gbm_rain", HIST + rain), ("gbm_rain_fews", HIST + rain + ["proj"])]:
        (pc, pt), model = fit_gbm(tr, [ca, te], cols)
        preds[name], cal_preds[name] = pt, pc
        preds[name + "_platt"] = platt(pc, ca.y, pt)
        preds[name + "_iso"] = isotonic(pc, ca.y.to_numpy(), pt)
        if name == "gbm_rain":
            imp = pd.Series(model.booster_.feature_importance("gain"), index=model.booster_.feature_name())
            (imp / imp.sum()).sort_values(ascending=False).round(4).to_csv(R / f"gbm_importance_{h}.csv")

    y = te["y"].to_numpy()
    onset = (te["ipc_now"] < 3).to_numpy()
    rows = []
    clim_b = brier_score_loss(y, preds["climatology"])
    clim_b_on = brier_score_loss(y[onset], preds["climatology"][onset])
    for k, p in preds.items():
        rows.append({"model": k, "subset": "all", **scores(y, p, clim_b)})
        rows.append({"model": k, "subset": "onset (now<3)", **scores(y[onset], p[onset], clim_b_on)})
    met = pd.DataFrame(rows)
    met.to_csv(R / f"metrics_{h}.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(met.round(4).to_string(index=False))

    reliability_plot(y, {k: preds[k] for k in ["markov", "fewsnet_prob", "gbm_rain", "gbm_rain_platt",
                                                "gbm_rain_fews_platt"]},
                     f"Reliability, test {te.date.min():%Y}-{te.date.max():%Y}, horizon {h}",
                     R / f"reliability_{h}.png")
    reliability_plot(y[onset], {k: preds[k][onset] for k in ["markov", "gbm_rain", "gbm_rain_platt",
                                                              "gbm_rain_fews_platt"]},
                     f"Reliability on onsets (Phase<3 now), horizon {h}", R / f"reliability_onset_{h}.png")

    base = ["country", "admin_code", "admin_name", "date", "target_date", "ipc_now", "proj", "y"]
    out = te[base].copy()
    for k, p in preds.items():
        out["p_" + k] = p
    out.to_parquet(R / f"test_predictions_{h}.parquet", index=False)
    cal = ca[base].copy()
    for k, p in cal_preds.items():
        cal["p_" + k] = p
    cal.to_parquet(R / f"calib_predictions_{h}.parquet", index=False)
    return met


if __name__ == "__main__":
    for h in ("h1", "h2"):
        run(h)
    print("\nDone. Results in", R)
