from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import yaml

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
BDIR = ROOT / "data" / "raw" / "benchmark"
SHP = ROOT / "data" / "raw" / "boundaries" / "FEWS_Admin_LZ_v3.shp"
RAIN_PATH = ROOT / "data" / "processed" / "rain_monthly.parquet"
NDVI_DIR = ROOT / "data" / "raw" / "ndvi"
RES_DIR = ROOT / "results"
SUB_DIR = REPO / "submissions" / "6-uncertainty"
SEED = 42
PROB_FLOOR = 0.001
RAIN_WINDOWS = [1, 3, 6, 12]
HIST_COLS = [
    "last_phase",
    "prev_phase",
    "delta_phase",
    "last_assistance",
    "months_since_obs",
    "hist_p1",
    "hist_p2",
    "hist_p3",
    "hist_p4",
    "hist_p5",
    "hist_count",
    "nb_phase_mean",
    "nb_crisis_share",
    "nb_miss",
]
RAIN_COLS = [
    "rain_z1",
    "rain_z3",
    "rain_z6",
    "rain_z12",
    "rain_pct3",
    "rain_pct6",
    "rain_miss",
]
NDVI_COLS = ["ndvi_z1", "ndvi_z3", "ndvi_miss"]
CAL_COLS = ["lead_months", "tm_sin", "tm_cos"]
PROJ_COLS = ["proj_phase", "proj_has", "proj_age_months"]

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

def logit(p):
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))

def rps_score(y_phase, probs):
    cdf_p = np.cumsum(probs, axis=1)[:, :4]
    y_col = np.asarray(y_phase, dtype=int)[:, None]
    k = np.arange(1, 5)[None, :]
    cdf_t = (y_col <= k).astype(float)
    return float(np.mean(np.sum((cdf_p - cdf_t) ** 2, axis=1)))

def log_score(y_phase, probs):
    idx = np.asarray(y_phase, dtype=int) - 1
    p_true = np.clip(probs[np.arange(len(idx)), idx], PROB_FLOOR, 1.0)
    return float(-np.mean(np.log(p_true)))

def brier_3plus(y_phase, probs):
    p3p = probs[:, 2] + probs[:, 3] + probs[:, 4]
    y3p = (np.asarray(y_phase, dtype=int) >= 3).astype(float)
    return float(np.mean((p3p - y3p) ** 2))

def floor_and_norm(probs):
    p = np.maximum(np.asarray(probs, dtype=float), PROB_FLOOR)
    p = p / p.sum(axis=1, keepdims=True)
    return p

def cum_to_probs(cum_ge):
    c = np.clip(np.asarray(cum_ge, dtype=float), 0.0, 1.0)
    for j in range(1, 4):
        c[:, j] = np.minimum(c[:, j], c[:, j - 1])
    p = np.empty((len(c), 5), dtype=float)
    p[:, 0] = 1.0 - c[:, 0]
    p[:, 1] = c[:, 0] - c[:, 1]
    p[:, 2] = c[:, 1] - c[:, 2]
    p[:, 3] = c[:, 2] - c[:, 3]
    p[:, 4] = c[:, 3]
    return floor_and_norm(p)

def persistence_probs(last_phase):
    lp = np.clip(np.round(np.nan_to_num(last_phase, nan=1.0)).astype(int), 1, 5)
    p = np.zeros((len(lp), 5), dtype=float)
    for i, ph in enumerate(lp):
        k = ph - 1
        p[i, k] = 0.8
        if k - 1 >= 0:
            p[i, k - 1] = 0.1
        if k + 1 < 5:
            p[i, k + 1] = 0.1
    return floor_and_norm(p)

def build_rain_for_fnid(areas_g):
    bound = gpd.read_file(SHP)[["admin_code", "geometry"]].to_crs("EPSG:4326")
    bound["admin_code"] = bound["admin_code"].astype("int64")
    ag = areas_g[["fnid", "geometry"]].to_crs("EPSG:4326").copy()
    if hasattr(ag.geometry, "make_valid"):
        ag["geometry"] = ag.geometry.make_valid()
    pts = gpd.GeoDataFrame({"fnid": ag["fnid"]}, geometry=ag.geometry.representative_point(), crs="EPSG:4326")
    m = gpd.sjoin(pts, bound, how="left", predicate="within")
    m = m.drop_duplicates("fnid")[["fnid", "admin_code"]]
    miss_mask = m["admin_code"].isna()
    if miss_mask.any():
        miss_pts = pts[pts["fnid"].isin(m.loc[miss_mask, "fnid"])]
        near = gpd.sjoin_nearest(
            miss_pts.to_crs("EPSG:3857"),
            bound.to_crs("EPSG:3857"),
            how="left",
        ).drop_duplicates("fnid")[["fnid", "admin_code"]]
        m = pd.concat([m[~miss_mask], near], ignore_index=True)
    matched = int(m["admin_code"].notna().sum())
    print(f"spatial rain match: {matched}/{len(ag)} fnid matched ({100.0 * matched / len(ag):.2f}%)")
    m["admin_code"] = m["admin_code"].astype("int64")
    rain = pd.read_parquet(RAIN_PATH)
    keep_codes = set(m["admin_code"].unique())
    rain = rain[rain["admin_code"].isin(keep_codes)].copy()
    w = rain.pivot(index="date", columns="admin_code", values="rain_mm").sort_index()
    feats = []
    for k in RAIN_WINDOWS:
        tot = w.rolling(k, min_periods=k).sum().shift(1)
        long = tot.stack().rename("tot").reset_index()
        long["cal_month"] = long["date"].dt.month
        clim = long[long["date"].dt.year.between(2000, 2015)]
        stats = clim.groupby(["admin_code", "cal_month"])["tot"].agg(["mean", "std"]).reset_index()
        long = long.merge(stats, on=["admin_code", "cal_month"], how="left")
        sd = long["std"].where(long["std"] > 1e-6)
        long[f"rain_z{k}"] = ((long["tot"] - long["mean"]) / sd).clip(-5, 5)
        cols = ["admin_code", "date", f"rain_z{k}"]
        if k in (3, 6):
            long[f"rain_pct{k}"] = (100.0 * long["tot"] / long["mean"].where(long["mean"] > 1.0)).clip(0, 400)
            cols.append(f"rain_pct{k}")
        feats.append(long[cols].set_index(["admin_code", "date"]))
    rf = pd.concat(feats, axis=1).reset_index()
    rf_fnid = m.merge(rf, on="admin_code", how="left").drop(columns=["admin_code"])
    rf_fnid = rf_fnid.rename(columns={"date": "forecast_date"})
    ndvi_files = sorted(NDVI_DIR.glob("ndvi_*.csv")) if NDVI_DIR.exists() else []
    if ndvi_files:
        nd = pd.concat((pd.read_csv(f) for f in ndvi_files), ignore_index=True)
        nd["date"] = pd.to_datetime(nd["date"])
        nd = nd[nd["admin_code"].isin(keep_codes)].copy()
        nw = nd.pivot_table(index="date", columns="admin_code", values="ndvi").sort_index()
        nfeats = []
        for k in (1, 3):
            nm = nw.rolling(k, min_periods=k).mean().shift(1).stack().rename("v").reset_index()
            nm["cal"] = nm["date"].dt.month
            nclim = nm[nm["date"].dt.year.between(2002, 2015)].groupby(["admin_code", "cal"])["v"].agg(["mean", "std"])
            nm = nm.join(nclim, on=["admin_code", "cal"])
            nm[f"ndvi_z{k}"] = ((nm["v"] - nm["mean"]) / nm["std"].where(nm["std"] > 1e-4)).clip(-5, 5)
            nfeats.append(nm.set_index(["admin_code", "date"])[[f"ndvi_z{k}"]])
        nf = pd.concat(nfeats, axis=1).reset_index()
        nf_fnid = m.merge(nf, on="admin_code", how="left").drop(columns=["admin_code"]).rename(columns={"date": "forecast_date"})
        rf_fnid = rf_fnid.merge(nf_fnid, on=["fnid", "forecast_date"], how="outer")
        print(f"spatial ndvi match: {len(ndvi_files)} files merged onto {rf_fnid['fnid'].nunique()} fnids")
    return rf_fnid

def build_neighbor_graph(areas_g):
    g = areas_g[["fnid", "geometry"]].to_crs("EPSG:4326").drop_duplicates("fnid").reset_index(drop=True)
    if hasattr(g.geometry, "make_valid"):
        g["geometry"] = g.geometry.make_valid()
    pairs = gpd.sjoin(g, g, how="inner", predicate="intersects")
    pairs = pairs[pairs["fnid_left"] != pairs["fnid_right"]][["fnid_left", "fnid_right"]].drop_duplicates()
    fnids = np.sort(g["fnid"].unique())
    f2i = {f: i for i, f in enumerate(fnids)}
    n = len(fnids)
    rows = pairs["fnid_left"].map(f2i).to_numpy()
    cols = pairs["fnid_right"].map(f2i).to_numpy()
    A = sparse.csr_matrix((np.ones(len(rows), dtype=float), (rows, cols)), shape=(n, n))
    print(f"benchmark neighbor graph: {n} fnids, {A.nnz} directed links (avg {A.nnz / n:.1f})")
    return fnids, A

def compute_history_snapshots(truth_obs, fnids, A):
    obs = truth_obs.sort_values(["obs_date", "fnid"]).copy()
    obs["obs_ym"] = obs["obs_date"]
    phase_w = obs.pivot_table(index="obs_date", columns="fnid", values="phase", aggfunc="first").reindex(columns=fnids).sort_index()
    assist_w = obs.pivot_table(index="obs_date", columns="fnid", values="assistance", aggfunc="first").reindex(columns=fnids).sort_index()
    p_mat = phase_w.to_numpy(dtype=float)
    a_mat = assist_w.fillna(0.0).to_numpy(dtype=float)
    valid = (~np.isnan(p_mat)).astype(float)
    p_zero = np.nan_to_num(p_mat, nan=0.0)
    c3_zero = np.where(np.isnan(p_mat), 0.0, (p_mat >= 3).astype(float))
    AT = A.T
    denom = valid @ AT
    nb_mean = np.divide(p_zero @ AT, denom, out=np.full_like(p_zero, np.nan), where=denom > 0)
    nb_c3 = np.divide(c3_zero @ AT, denom, out=np.full_like(c3_zero, np.nan), where=denom > 0)
    nb_mean_ff = pd.DataFrame(nb_mean, index=phase_w.index, columns=fnids).ffill()
    nb_c3_ff = pd.DataFrame(nb_c3, index=phase_w.index, columns=fnids).ffill()
    p_ff = pd.DataFrame(p_mat, index=phase_w.index, columns=fnids).ffill()
    p_prev_ff = p_ff.shift(1).bfill()
    a_ff = pd.DataFrame(a_mat, index=phase_w.index, columns=fnids).where(phase_w.notna(), np.nan).ffill().fillna(0.0)
    obs_date_mat = pd.DataFrame(
        np.where(np.isnan(p_mat), np.nan, phase_w.index.to_numpy()[:, None].astype("datetime64[ns]").astype("float64")),
        index=phase_w.index,
        columns=fnids,
    ).ffill()
    counts = []
    for k in range(1, 6):
        ind = (phase_w == k).astype(float)
        counts.append(ind.cumsum().to_numpy())
    cnt_stack = np.stack(counts, axis=-1)
    tot_cnt = cnt_stack.sum(axis=-1, keepdims=True)
    snap_dates = phase_w.index.to_numpy()
    frames = []
    for ti, dt in enumerate(snap_dates):
        od = pd.to_datetime(obs_date_mat.iloc[ti].to_numpy())
        d = pd.DataFrame({
            "fnid": fnids,
            "snap_date": dt,
            "last_obs_date": od,
            "last_phase": p_ff.iloc[ti].to_numpy(),
            "prev_phase": p_prev_ff.iloc[ti].to_numpy(),
            "last_assistance": a_ff.iloc[ti].to_numpy(),
            "nb_phase_mean": nb_mean_ff.iloc[ti].to_numpy(),
            "nb_crisis_share": nb_c3_ff.iloc[ti].to_numpy(),
            "hist_count": tot_cnt[ti, :, 0],
        })
        for k in range(5):
            d[f"cnt_{k + 1}"] = cnt_stack[ti, :, k]
        frames.append(d)
    snaps = pd.concat(frames, ignore_index=True)
    snaps = snaps[snaps["last_phase"].notna()].copy()
    snaps["delta_phase"] = snaps["last_phase"] - snaps["prev_phase"].fillna(snaps["last_phase"])
    snaps = snaps.sort_values("snap_date").reset_index(drop=True)
    return snaps

def build_country_priors(snaps, fnid_to_cc):
    s = snaps.copy()
    s["country_code"] = s["fnid"].map(fnid_to_cc)
    g = s.groupby(["country_code", "snap_date"])[[f"cnt_{k}" for k in range(1, 6)]].sum().reset_index()
    tot = g[[f"cnt_{k}" for k in range(1, 6)]].sum(axis=1).replace(0, np.nan)
    for k in range(1, 6):
        g[f"cc_p{k}"] = (g[f"cnt_{k}"] / tot).fillna(0.2)
    return g[["country_code", "snap_date"] + [f"cc_p{k}" for k in range(1, 6)]].sort_values("snap_date")

def prepare_projection_lookup(proj_raw, fnid_map, valid_fnids):
    p = proj_raw.copy()
    p["fnid_current"] = p["fnid"].map(fnid_map)
    p.loc[p["fnid"].isin(valid_fnids), "fnid_current"] = p.loc[p["fnid"].isin(valid_fnids), "fnid"]
    p = p[p["fnid_current"].notna() & p["phase"].between(1, 5)].copy()
    p["reporting_date"] = pd.to_datetime(p["reporting_date"])
    p["projection_start"] = pd.to_datetime(p["projection_start"])
    p["projection_end"] = pd.to_datetime(p["projection_end"])
    p = p.drop(columns=["fnid"]).rename(columns={"fnid_current": "fnid"})
    p["scen_rank"] = np.where(p["scenario"] == "ML1", 1, 2)
    p = p[["fnid", "reporting_date", "projection_start", "projection_end", "scen_rank", "phase"]]
    return p.sort_values(["fnid", "reporting_date", "scen_rank"]).reset_index(drop=True)

def attach_projections(df, proj_lut):
    out = df.copy()
    out["proj_phase"] = np.nan
    out["proj_has"] = 0.0
    out["proj_age_months"] = 12.0
    target_months = np.sort(out["target_date"].unique())
    p_by_tm = {}
    for tm in target_months:
        tm_ts = pd.Timestamp(tm)
        sub = proj_lut[(proj_lut["projection_start"] <= tm_ts) & (proj_lut["projection_end"] >= tm_ts)]
        if len(sub):
            p_by_tm[tm] = sub[["fnid", "reporting_date", "phase", "scen_rank"]].sort_values("reporting_date")
    parts = []
    for tm, g in out.groupby("target_date"):
        if tm not in p_by_tm:
            parts.append(g)
            continue
        p_sub = p_by_tm[tm]
        g_s = g.sort_values("forecast_date").copy()
        m = pd.merge_asof(
            g_s,
            p_sub.rename(columns={"reporting_date": "proj_date", "phase": "p_ph"}),
            left_on="forecast_date",
            right_on="proj_date",
            by="fnid",
            direction="backward",
            allow_exact_matches=False,
        )
        has = m["p_ph"].notna()
        m["proj_phase"] = np.where(has, m["p_ph"], m["last_phase"])
        m["proj_has"] = has.astype(float)
        m["proj_age_months"] = np.where(
            has,
            ((m["forecast_date"] - m["proj_date"]).dt.days / 30.44).clip(0, 24),
            12.0,
        )
        parts.append(m.drop(columns=["proj_date", "p_ph", "scen_rank"]))
    res = pd.concat(parts, ignore_index=True).sort_values("_row_id").reset_index(drop=True)
    return res

def attach_features(panel, snaps, cc_priors, rain_fnid, proj_lut):
    df = panel.copy().reset_index(drop=True)
    df["_row_id"] = np.arange(len(df))
    df["forecast_date"] = pd.to_datetime(df["forecast_date"])
    df["target_date"] = pd.to_datetime(df["target_date"])
    df = df.sort_values("forecast_date")
    df = pd.merge_asof(
        df,
        snaps.sort_values("snap_date"),
        left_on="forecast_date",
        right_on="snap_date",
        by="fnid",
        direction="backward",
        allow_exact_matches=False,
    )
    df = pd.merge_asof(
        df,
        cc_priors.sort_values("snap_date"),
        left_on="forecast_date",
        right_on="snap_date",
        by="country_code",
        direction="backward",
        allow_exact_matches=False,
        suffixes=("", "_cc"),
    )
    df = df.drop(columns=[c for c in ["snap_date", "snap_date_cc"] if c in df.columns])
    for k in range(1, 6):
        df[f"cc_p{k}"] = df[f"cc_p{k}"].fillna(0.2)
    alpha = 5.0
    hc = df["hist_count"].fillna(0.0)
    for k in range(1, 6):
        ck = df[f"cnt_{k}"].fillna(0.0)
        df[f"hist_p{k}"] = (ck + alpha * df[f"cc_p{k}"]) / (hc + alpha)
    df["hist_count"] = np.log1p(hc)
    df["months_since_obs"] = ((df["forecast_date"] - df["last_obs_date"]).dt.days / 30.44).clip(0, 36).fillna(12.0)
    df["last_phase"] = df["last_phase"].fillna(1.0)
    df["prev_phase"] = df["prev_phase"].fillna(df["last_phase"])
    df["delta_phase"] = df["delta_phase"].fillna(0.0)
    df["last_assistance"] = df["last_assistance"].fillna(0.0)
    df["nb_miss"] = df["nb_phase_mean"].isna().astype(float)
    df["nb_phase_mean"] = df["nb_phase_mean"].fillna(df["last_phase"])
    df["nb_crisis_share"] = df["nb_crisis_share"].fillna((df["last_phase"] >= 3).astype(float))
    df = df.merge(rain_fnid, on=["fnid", "forecast_date"], how="left")
    df["rain_miss"] = df["rain_z3"].isna().astype(float)
    for c in ["rain_z1", "rain_z3", "rain_z6", "rain_z12"]:
        df[c] = df[c].fillna(0.0)
    for c in ["rain_pct3", "rain_pct6"]:
        df[c] = df[c].fillna(100.0)
    if "ndvi_z1" in df.columns:
        df["ndvi_miss"] = df["ndvi_z3"].isna().astype(float)
        df["ndvi_z1"] = df["ndvi_z1"].fillna(0.0)
        df["ndvi_z3"] = df["ndvi_z3"].fillna(0.0)
    else:
        df["ndvi_miss"] = 1.0
        df["ndvi_z1"] = 0.0
        df["ndvi_z3"] = 0.0
    tm_month = df["target_date"].dt.month
    df["tm_sin"] = np.sin(2.0 * np.pi * tm_month / 12.0)
    df["tm_cos"] = np.cos(2.0 * np.pi * tm_month / 12.0)
    df = attach_projections(df, proj_lut)
    df = df.sort_values("_row_id").drop(columns=["_row_id"]).reset_index(drop=True)
    return df

def make_logit_X(df, feat_cols, countries):
    X = df[feat_cols].astype(float).copy()
    for k in (2, 3, 4, 5):
        X[f"lp_eq{k}"] = (np.round(df["last_phase"]) == k).astype(float)
    if "proj_phase" in feat_cols:
        for k in (2, 3, 4, 5):
            X[f"pr_eq{k}"] = ((np.round(df["proj_phase"]) == k) & (df["proj_has"] > 0.5)).astype(float)
    for c in countries[1:]:
        X[f"cc_{c}"] = (df["country_code"] == c).astype(float)
    return X.to_numpy(dtype=float)

def fit_predict_ordinal(tr, eval_list, feat_cols, countries):
    y_tr = tr["phase"].astype(int).to_numpy()
    Xtr_lg = tr[feat_cols].copy()
    Xtr_lg["country_code"] = pd.Categorical(tr["country_code"], categories=countries)
    Xtr_lr = make_logit_X(tr, feat_cols, countries)
    sc = StandardScaler().fit(Xtr_lr)
    Xtr_lr_s = sc.transform(Xtr_lr)
    eval_lg = []
    eval_lr = []
    for ev in eval_list:
        xe = ev[feat_cols].copy()
        xe["country_code"] = pd.Categorical(ev["country_code"], categories=countries)
        eval_lg.append(xe)
        eval_lr.append(sc.transform(make_logit_X(ev, feat_cols, countries)))
    lg_preds = [np.zeros((len(ev), 4), dtype=float) for ev in eval_list]
    lr_preds = [np.zeros((len(ev), 4), dtype=float) for ev in eval_list]
    for j, thresh in enumerate([2, 3, 4, 5]):
        yb = (y_tr >= thresh).astype(int)
        if yb.sum() < 20 or yb.mean() > 0.999:
            rate = float(yb.mean())
            for ei in range(len(eval_list)):
                lg_preds[ei][:, j] = rate
                lr_preds[ei][:, j] = rate
            continue
        gbm = lgb.LGBMClassifier(
            n_estimators=500,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=80,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            random_state=SEED + j,
            verbose=-1,
        )
        gbm.fit(Xtr_lg, yb)
        lr = LogisticRegression(C=0.5, max_iter=1500)
        lr.fit(Xtr_lr_s, yb)
        for ei in range(len(eval_list)):
            lg_preds[ei][:, j] = gbm.predict_proba(eval_lg[ei])[:, 1]
            lr_preds[ei][:, j] = lr.predict_proba(eval_lr[ei])[:, 1]
    out_lg, out_lr, out_ens = [], [], []
    for ei in range(len(eval_list)):
        c_lg = lg_preds[ei]
        c_lr = lr_preds[ei]
        c_en = sigmoid(0.5 * logit(c_lg) + 0.5 * logit(c_lr))
        out_lg.append(cum_to_probs(c_lg))
        out_lr.append(cum_to_probs(c_lr))
        out_ens.append(cum_to_probs(c_en))
    return out_lg, out_lr, out_ens

def eval_metrics(name, y_true, probs, p_ref):
    rps = rps_score(y_true, probs)
    ls = log_score(y_true, probs)
    bs = brier_3plus(y_true, probs)
    return {
        "model": name,
        "n": len(y_true),
        "rps": rps,
        "log_score": ls,
        "brier_3plus": bs,
        "rps_skill_vs_pers": 1.0 - rps / p_ref["rps"],
        "log_skill_vs_pers": 1.0 - ls / p_ref["log_score"],
        "brier_skill_vs_pers": 1.0 - bs / p_ref["brier_3plus"],
    }

def validate_submission(sub, tasks):
    expected_cols = ["forecast_date", "fnid", "target_month", "p1", "p2", "p3", "p4", "p5"]
    assert list(sub.columns) == expected_cols, f"bad columns: {list(sub.columns)}"
    assert len(sub) == len(tasks), f"row count mismatch: {len(sub)} vs {len(tasks)}"
    p_cols = ["p1", "p2", "p3", "p4", "p5"]
    assert not sub[p_cols].isna().any().any(), "NaNs found in probabilities"
    vals = sub[p_cols].to_numpy(dtype=float)
    assert vals.min() >= PROB_FLOOR - 1e-9, f"min prob below floor: {vals.min()}"
    assert vals.max() <= 1.0 + 1e-9, f"max prob above 1: {vals.max()}"
    max_sum_err = float(np.abs(vals.sum(axis=1) - 1.0).max())
    assert max_sum_err < 1e-5, f"row sums deviate from 1: {max_sum_err}"
    k1 = set(zip(tasks["forecast_date"].astype(str), tasks["fnid"].astype(str), tasks["target_month"].astype(str)))
    k2 = set(zip(sub["forecast_date"].astype(str), sub["fnid"].astype(str), sub["target_month"].astype(str)))
    assert k1 == k2, "task key mismatch"
    print(f"OK: submission valid ({len(sub):,} rows, min_p={vals.min():.4f}, max_p={vals.max():.4f}, max_sum_err={max_sum_err:.2e})")

def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    areas = pd.read_csv(BDIR / "areas.csv")
    areas_g = gpd.read_file(BDIR / "areas_simplified.geojson")
    tasks = pd.read_csv(BDIR / "tasks.csv")
    truth_raw = pd.read_csv(BDIR / "truth_train.csv", low_memory=False)
    proj_raw = pd.read_csv(BDIR / "fewsnet_projections.csv", low_memory=False)

    valid_fnids = set(areas["fnid"].unique())
    fnid_to_cc = dict(zip(areas["fnid"], areas["country_code"]))
    fnid_map = (
        truth_raw[truth_raw["fnid_current"].notna()][["fnid", "fnid_current"]]
        .drop_duplicates("fnid")
        .set_index("fnid")["fnid_current"]
        .to_dict()
    )

    tr_clean = truth_raw[
        truth_raw["fnid_current"].notna()
        & truth_raw["fnid_current"].isin(valid_fnids)
        & truth_raw["phase"].isin([1, 2, 3, 4, 5])
        & (truth_raw["target_month"] <= "2024-12")
    ].copy()
    tr_clean["obs_date"] = pd.to_datetime(tr_clean["target_month"] + "-01")
    tr_clean["link_rank"] = np.where(tr_clean["link"] == "same_fnid", 0, 1)
    tr_clean = tr_clean.sort_values(["fnid_current", "obs_date", "link_rank"]).drop_duplicates(
        ["fnid_current", "obs_date"], keep="first"
    )
    tr_clean = tr_clean.drop(columns=["fnid"]).rename(columns={"fnid_current": "fnid"})
    tr_clean["country_code"] = tr_clean["fnid"].map(fnid_to_cc)
    tr_clean["assistance"] = tr_clean["assistance"].fillna(False).astype(float)
    truth_obs = tr_clean[["fnid", "country_code", "obs_date", "phase", "assistance"]].reset_index(drop=True)
    print(f"truth_obs: {len(truth_obs):,} rows, {truth_obs.fnid.nunique():,} areas, {truth_obs.obs_date.min():%Y-%m}..{truth_obs.obs_date.max():%Y-%m}")

    rain_fnid = build_rain_for_fnid(areas_g)
    fnids, A = build_neighbor_graph(areas_g)
    snaps = compute_history_snapshots(truth_obs, fnids, A)
    cc_priors = build_country_priors(snaps, fnid_to_cc)
    proj_lut = prepare_projection_lookup(proj_raw, fnid_map, valid_fnids)

    base_targets = truth_obs[truth_obs["obs_date"] >= "2013-01-01"][["fnid", "country_code", "obs_date", "phase"]].copy()
    base_targets = base_targets.rename(columns={"obs_date": "target_date"})
    panel_parts = []
    for lead in (1, 2, 3, 4):
        part = base_targets.copy()
        part["lead_months"] = lead
        part["forecast_date"] = part["target_date"] - pd.DateOffset(months=lead)
        panel_parts.append(part)
    tr_panel = pd.concat(panel_parts, ignore_index=True)
    tr_df = attach_features(tr_panel, snaps, cc_priors, rain_fnid, proj_lut)
    tr_df = tr_df[tr_df["last_obs_date"].notna()].reset_index(drop=True)

    tasks_in = tasks.copy()
    tasks_in["target_date"] = pd.to_datetime(tasks_in["target_month"] + "-01")
    tasks_in["forecast_date"] = pd.to_datetime(tasks_in["forecast_date"])
    te_df = attach_features(tasks_in, snaps, cc_priors, rain_fnid, proj_lut)

    countries = sorted(areas["country_code"].unique())
    has_ndvi = bool(NDVI_DIR.exists() and any(NDVI_DIR.glob("ndvi_*.csv")))
    ind_cols = HIST_COLS + RAIN_COLS + (NDVI_COLS if has_ndvi else []) + CAL_COLS
    hyb_cols = ind_cols + PROJ_COLS

    val_cut = pd.Timestamp("2023-01-01")
    val_tr = tr_df[tr_df["target_date"] < val_cut].reset_index(drop=True)
    val_ev = tr_df[tr_df["target_date"] >= val_cut].reset_index(drop=True)
    y_val = val_ev["phase"].astype(int).to_numpy()
    print(f"pre-2025 validation: train {len(val_tr):,} rows (<=2022-12) | val {len(val_ev):,} rows (2023-01..2024-10)")

    p_pers = persistence_probs(val_ev["last_phase"].to_numpy())
    p_clim = floor_and_norm(val_ev[[f"hist_p{k}" for k in range(1, 6)]].to_numpy(dtype=float))
    p_ref = {
        "rps": rps_score(y_val, p_pers),
        "log_score": log_score(y_val, p_pers),
        "brier_3plus": brier_3plus(y_val, p_pers),
    }

    (ind_lg,), (ind_lr,), (ind_ens,) = fit_predict_ordinal(val_tr, [val_ev], ind_cols, countries)
    (hyb_lg,), (hyb_lr,), (hyb_ens,) = fit_predict_ordinal(val_tr, [val_ev], hyb_cols, countries)

    rows = [
        eval_metrics("persistence", y_val, p_pers, p_ref),
        eval_metrics("climatology", y_val, p_clim, p_ref),
        eval_metrics("ind_ordinal_logit", y_val, ind_lr, p_ref),
        eval_metrics("ind_ordinal_lgbm", y_val, ind_lg, p_ref),
        eval_metrics("independent_ensemble", y_val, ind_ens, p_ref),
        eval_metrics("hyb_ordinal_logit", y_val, hyb_lr, p_ref),
        eval_metrics("hyb_ordinal_lgbm", y_val, hyb_lg, p_ref),
        eval_metrics("hybrid_ensemble", y_val, hyb_ens, p_ref),
    ]
    val_df = pd.DataFrame(rows)
    val_df.to_csv(RES_DIR / "benchmark_val_metrics.csv", index=False)
    print("\n=== Pre-2025 Validation (2023-01..2024-10, exact benchmark metrics) ===")
    with pd.option_context("display.width", 200):
        print(val_df.round(4).to_string(index=False))

    rps_ind = float(val_df.loc[val_df["model"] == "independent_ensemble", "rps"].iloc[0])
    rps_hyb = float(val_df.loc[val_df["model"] == "hybrid_ensemble", "rps"].iloc[0])
    use_hybrid = (rps_hyb < 0.95 * rps_ind)
    selected_name = "hybrid_ensemble" if use_hybrid else "independent_ensemble"
    selected_cols = hyb_cols if use_hybrid else ind_cols
    print(f"\nSelected for Round 1 submission: {selected_name} (ind RPS={rps_ind:.4f}, hyb RPS={rps_hyb:.4f})")

    _, _, (test_probs,) = fit_predict_ordinal(tr_df, [te_df], selected_cols, countries)
    test_probs = floor_and_norm(test_probs)
    test_probs = np.round(test_probs, 6)
    max_idx = np.argmax(test_probs, axis=1)
    rows_i = np.arange(len(test_probs))
    test_probs[rows_i, max_idx] = np.round(test_probs[rows_i, max_idx] + (1.0 - test_probs.sum(axis=1)), 6)

    sub = pd.DataFrame({
        "forecast_date": tasks["forecast_date"].astype(str),
        "fnid": tasks["fnid"].astype(str),
        "target_month": tasks["target_month"].astype(str),
        "p1": test_probs[:, 0],
        "p2": test_probs[:, 1],
        "p3": test_probs[:, 2],
        "p4": test_probs[:, 3],
        "p5": test_probs[:, 4],
    })
    validate_submission(sub, tasks)
    sub.to_csv(SUB_DIR / "forecasts.csv", index=False)

    meta = {
        "team": "6-uncertainty",
        "data_sources": (
            "CHIRPS v3.0 monthly rainfall (2000-2026), "
            + ("MODIS MOD13A3 monthly NDVI (2002-2026), " if has_ndvi else "")
            + "truth_train.csv historical IPC phases (up to 2024-10), "
            "areas_simplified.geojson queen-contiguity neighbor features"
            + (", fewsnet_projections.csv (strictly reporting_date < forecast_date)" if use_hybrid else "")
        ),
        "method": (
            "50/50 logit-pool ensemble of ordinal cumulative LightGBM and regularized ordinal "
            "logistic regression (P(phase>=k), k=2..5), with causal spatial spillover, "
            "shrunk area climatology, and lagged CHIRPS rainfall anomalies; floored at 0.001"
        ),
        "uses_fewsnet_projections": "yes" if use_hybrid else "no",
        "notes": (
            "Trained strictly on truth_train.csv (target_month <= 2024-10) and rainfall ending "
            "strictly before each forecast_date. CHIRPS v3.0 monthly files are final historical "
            "products mapped from FEWS_Admin_LZ_v3 polygons to task fnids. Pre-2025 validation "
            f"(2023-2024) RPS={rps_hyb if use_hybrid else rps_ind:.4f}."
        ),
    }
    with open(SUB_DIR / "model.yaml", "w") as f:
        yaml.safe_dump(meta, f, sort_keys=False)
    print(f"Wrote {SUB_DIR / 'forecasts.csv'} and {SUB_DIR / 'model.yaml'}")

if __name__ == "__main__":
    main()
