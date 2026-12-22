from pathlib import Path
import sys
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import brier_score_loss

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_baselines import RAIN, SPATIAL, NDVI, HIST, PROJ, GAP_OK, scores, logit, R, P
from run_calibration import fit_platt, apply_platt, WINDOW, MIN_ROWS, boot_diff
from run_bayes_v2 import RAIN_B, OTHER as BAYES_OTHER, prep_extra

warnings.filterwarnings("ignore")

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

def pool_probs(p_gbm, p_bayes):
    p_lin = 0.5 * p_gbm + 0.5 * p_bayes
    p_log = sigmoid(0.5 * logit(p_gbm) + 0.5 * logit(p_bayes))
    return p_lin, p_log

def ensemble_ci90(p_ens, p_gbm, p_bayes, lo_bayes, hi_bayes):
    z_ens = logit(p_ens)
    z_lo = logit(lo_bayes)
    z_hi = logit(hi_bayes)
    hw_lo = np.maximum(0.5 * (z_hi - z_lo), 1e-4)
    disagree = 0.5 * np.abs(logit(p_gbm) - logit(p_bayes))
    hw_ens = np.sqrt(hw_lo ** 2 + disagree ** 2)
    return sigmoid(z_ens - hw_ens), sigmoid(z_ens + hw_ens)

def evaluate_horizon(h):
    cal = pd.read_parquet(R / f"calibrated_predictions_{h}.parquet")
    bv2 = pd.read_parquet(R / f"bayes_v2_predictions_{h}.parquet")
    te = pd.read_parquet(R / f"test_predictions_{h}.parquet")
    df = cal.merge(
        bv2[["admin_code", "date", "p_bayes_v2", "p_bayes_v2_platt_roll_grp", "p_bayes_v2_lo90", "p_bayes_v2_hi90"]],
        on=["admin_code", "date"], how="inner",
    ).merge(
        te[["admin_code", "date", "p_climatology"]],
        on=["admin_code", "date"], how="left",
    )
    p_gbm = df["p_gbm_rain_fews__platt_roll_grp"].to_numpy()
    p_bay = df["p_bayes_v2_platt_roll_grp"].to_numpy()
    p_lin, p_log = pool_probs(p_gbm, p_bay)
    df["p_ens_linear"] = p_lin
    df["p_ens_logit"] = p_log
    return df

def fit_latest_rolling_grouped(hist_df, col, cutoff_date):
    models = {}
    for grp in (True, False):
        known = hist_df[((hist_df["ipc_now"] < 3) == grp) & (hist_df["target_date"] <= cutoff_date)]
        last_dates = np.sort(known["date"].unique())[-WINDOW:]
        recent = known[known["date"].isin(last_dates)]
        if len(recent) >= MIN_ROWS and 0 < recent["y"].mean() < 1:
            models[grp] = fit_platt(recent[col].to_numpy(), recent["y"].to_numpy())
        elif len(known) >= 100 and 0 < known["y"].mean() < 1:
            models[grp] = fit_platt(known[col].to_numpy(), known["y"].to_numpy())
        else:
            models[grp] = None
    return models

def apply_grouped_cal(models, p_raw, ipc_now):
    out = np.asarray(p_raw, dtype=float).copy()
    is_onset = (np.asarray(ipc_now) < 3)
    for grp in (True, False):
        m = (is_onset == grp)
        if m.any() and models[grp] is not None:
            out[m] = apply_platt(models[grp], p_raw[m])
    return out

def predict_bayes_v2_draws(d, draws_path, chunk=4000):
    dr = np.load(draws_path, allow_pickle=True)
    A, AP, PH, B, D, G = dr["A"], dr["AP"], dr["PH"], dr["B"], dr["D"], dr["G"]
    countries = list(dr["countries"])
    lp_mean, lp_sd = float(dr["lp_mean"]), float(dr["lp_sd"])
    ncs_mean, ncs_sd = float(dr["ncs_mean"]), float(dr["ncs_sd"])
    cidx = {c: i for i, c in enumerate(countries)}

    dp = prep_extra(d, lp_mean, lp_sd, ncs_mean, ncs_sd)
    keep = np.linspace(0, A.shape[-1] - 1, min(800, A.shape[-1])).astype(int)
    A_, AP_, PH_, B_, D_, G_ = A[..., keep], AP[..., keep], PH[..., keep], B[..., keep], D[..., keep], G[..., keep]

    c_arr = dp["country"].map(cidx).to_numpy()
    unknown = np.isnan(c_arr)
    c_safe = np.where(unknown, 0, c_arr).astype(int)
    reg = dp["in_crisis"].to_numpy(float)
    ph = np.clip((dp["ipc_now"].astype(int) - 1).to_numpy(), 0, 4)
    r = dp[RAIN_B].to_numpy(float)
    pr = dp["proj_bin"].to_numpy(float)
    o = dp[BAYES_OTHER].to_numpy(float)

    mean, lo, hi = (np.empty(len(dp)) for _ in range(3))
    for s in range(0, len(dp), chunk):
        sl = slice(s, s + chunk)
        a_s = A_[c_safe[sl]]
        ap_s = AP_[c_safe[sl]]
        b_s = B_[c_safe[sl]]
        d_s = D_[c_safe[sl]]
        if unknown[sl].any():
            um = unknown[sl]
            a_s = a_s.copy(); a_s[um] = A_.mean(0)
            ap_s = ap_s.copy(); ap_s[um] = AP_.mean(0)
            b_s = b_s.copy(); b_s[um] = B_.mean(0)
            d_s = d_s.copy(); d_s[um] = D_.mean(0)
        eta = (
            a_s
            + reg[sl, None] * ap_s
            + PH_[ph[sl]]
            + np.einsum("nk,nks->ns", r[sl], b_s)
            + pr[sl, None] * d_s
            + o[sl] @ G_
        )
        p = sigmoid(eta)
        mean[sl], lo[sl], hi[sl] = p.mean(1), np.quantile(p, 0.05, 1), np.quantile(p, 0.95, 1)
    return mean, lo, hi

def prep_live_features(df_all, h, train_countries):
    df = df_all.copy()
    df["ipc_now"] = df["fews_ipc"]
    df["ipc_prev_f"] = df["ipc_prev"].fillna(df["fews_ipc"])
    df["delta_ipc"] = df["ipc_now"] - df["ipc_prev_f"]
    df["ipc3_now"] = np.where(df["fews_ipc"].notna(), (df["fews_ipc"] >= 3).astype(float), np.nan)
    df["ha"] = df["fews_ha"].fillna(0)
    df["m_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["m_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["proj"] = df[PROJ[h]]
    for c in RAIN:
        df[c + "_miss"] = df[c].isna().astype(int)
        df[c] = df[c].fillna(0.0 if "z" in c else 100.0)
    if "neighbor_ipc_mean" in df.columns:
        df["neighbor_miss"] = df["neighbor_ipc_mean"].isna().astype(int)
        df["neighbor_ipc_mean"] = df["neighbor_ipc_mean"].fillna(df["ipc_now"])
        df["neighbor_crisis_share"] = df["neighbor_crisis_share"].fillna(df["ipc3_now"])
    for c in NDVI:
        if c in df.columns:
            df[c + "_miss"] = df[c].isna().astype(int)
            df[c] = df[c].fillna(0.0)
    rain_cols = RAIN + [c + "_miss" for c in RAIN]
    spatial_cols = SPATIAL + ["neighbor_miss"] if "neighbor_ipc_mean" in df.columns else []
    ndvi_cols = [c for c in NDVI if c in df.columns] + [c + "_miss" for c in NDVI if c in df.columns]
    feat_cols = HIST + rain_cols + spatial_cols + ndvi_cols + ["proj"]
    X = df[feat_cols].copy()
    X["country"] = pd.Categorical(df["country"], categories=train_countries)
    return df, X

def main():
    dfs = {h: evaluate_horizon(h) for h in ("h1", "h2")}
    b_lin = np.mean([brier_score_loss(dfs[h]["y"], dfs[h]["p_ens_linear"]) for h in ("h1", "h2")])
    b_log = np.mean([brier_score_loss(dfs[h]["y"], dfs[h]["p_ens_logit"]) for h in ("h1", "h2")])
    winner = "linear" if b_lin <= b_log else "logit"
    print(f"50/50 pooling mean Brier — linear: {b_lin:.5f} | logit: {b_log:.5f} -> selected: {winner}")

    met_rows, boot_rows = [], []
    for h in ("h1", "h2"):
        df = dfs[h]
        p_gbm = df["p_gbm_rain_fews__platt_roll_grp"].to_numpy()
        p_bay = df["p_bayes_v2_platt_roll_grp"].to_numpy()
        p_ens = df["p_ens_linear"].to_numpy() if winner == "linear" else df["p_ens_logit"].to_numpy()
        lo_ens, hi_ens = ensemble_ci90(
            p_ens, p_gbm, p_bay,
            df["p_bayes_v2_lo90"].to_numpy(),
            df["p_bayes_v2_hi90"].to_numpy(),
        )
        df["p_ens"] = p_ens
        df["p_ens_lo90"] = lo_ens
        df["p_ens_hi90"] = hi_ens
        df["ci90_width"] = hi_ens - lo_ens
        df["pooling_selected"] = winner

        y = df["y"].to_numpy()
        onset = (df["ipc_now"] < 3).to_numpy()
        for name, col in [
            ("fewsnet_categorical", "p_fewsnet"),
            ("gbm_rain_fews_roll_grp", "p_gbm_rain_fews__platt_roll_grp"),
            ("bayes_v2_roll_grp", "p_bayes_v2_platt_roll_grp"),
            ("ensemble_linear_50_50", "p_ens_linear"),
            ("ensemble_logit_50_50", "p_ens_logit"),
            ("ensemble_selected", "p_ens"),
        ]:
            for sub, m in [("all", np.ones(len(y), bool)), ("onset (now<3)", onset)]:
                clim_b = float(np.mean((df["p_climatology"].to_numpy()[m] - y[m]) ** 2))
                s = scores(y[m], df[col].to_numpy()[m], clim_brier=clim_b)
                met_rows.append({
                    "horizon": h, "model": name, "subset": sub,
                    "mean_ci90_width": float(df["ci90_width"].to_numpy()[m].mean()) if name == "ensemble_selected" else np.nan,
                    "pooling": winner if name == "ensemble_selected" else "",
                    **s,
                })

        for ref in ("p_fewsnet", "p_gbm_rain_fews__platt_roll_grp", "p_bayes_v2_platt_roll_grp"):
            for sub, m in [("all", np.ones(len(y), bool)), ("onset (now<3)", onset)]:
                est, lo, hi = boot_diff(df[m], "p_ens", ref)
                ref_b = float(np.mean((df[m][ref] - df[m]["y"]) ** 2))
                boot_rows.append({
                    "horizon": h, "subset": sub, "model": f"ensemble_{winner}",
                    "vs": ref, "brier_diff": est, "ci95_lo": lo, "ci95_hi": hi,
                    "rel_change_%": 100.0 * est / ref_b,
                    "significant": bool(hi < 0 or lo > 0),
                })

        keep_cols = [
            "country", "admin_code", "admin_name", "date", "target_date", "ipc_now", "y",
            "p_fewsnet", "p_gbm_rain_fews__platt_roll_grp", "p_bayes_v2_platt_roll_grp",
            "p_ens_linear", "p_ens_logit", "p_ens", "p_ens_lo90", "p_ens_hi90", "ci90_width",
        ]
        df[keep_cols].to_parquet(R / f"ensemble_predictions_{h}.parquet", index=False)

    met_df = pd.DataFrame(met_rows)
    met_df.to_csv(R / "ensemble_metrics.csv", index=False)
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(R / "ensemble_bootstrap.csv", index=False)

    print("\n=== Ensemble Test-Set Metrics (2021-2026) ===")
    with pd.option_context("display.width", 220, "display.max_rows", 100):
        print(met_df[["horizon", "subset", "model", "brier", "log_loss", "auc", "ece", "bss_vs_clim", "mean_ci90_width"]].round(4).to_string(index=False))
    print("\n=== Ensemble Bootstrap Comparisons (negative = ensemble better) ===")
    with pd.option_context("display.width", 220):
        print(boot_df.round(4).to_string(index=False))

    mt = pd.read_parquet(P / "model_table.parquet")
    latest_date = mt["date"].max()
    live_raw = mt[(mt["date"] == latest_date) & (mt["fews_ipc"].notna())].copy().reset_index(drop=True)
    print(f"\nGenerating live forecast from latest origin date: {latest_date:%Y-%m-%d} ({len(live_raw):,} districts, {live_raw['country'].nunique()} countries)")

    train_countries = sorted(mt[mt["date"].dt.year <= 2018]["country"].unique())
    out = live_raw[[
        "country", "admin_code", "admin_name", "date", "pop",
        "fews_ipc", "fews_proj_near", "fews_proj_med",
        "rain_z3", "rain_z6", "neighbor_ipc_mean", "neighbor_crisis_share",
    ]].copy()
    out = out.rename(columns={"date": "origin_date"})

    for h in ("h1", "h2"):
        live_df, X_live = prep_live_features(live_raw, h, train_countries)

        booster = lgb.Booster(model_file=str(P / f"gbm_hybrid_{h}.txt"))
        p_gbm_raw = booster.predict(X_live)

        gbm_ca = pd.read_parquet(R / f"calib_predictions_{h}.parquet")[["date", "target_date", "ipc_now", "y", "p_gbm_rain_fews"]]
        gbm_te = pd.read_parquet(R / f"test_predictions_{h}.parquet")[["date", "target_date", "ipc_now", "y", "p_gbm_rain_fews"]]
        gbm_hist = pd.concat([gbm_ca, gbm_te], ignore_index=True)
        gbm_cal_models = fit_latest_rolling_grouped(gbm_hist, "p_gbm_rain_fews", latest_date)
        p_gbm_cal = apply_grouped_cal(gbm_cal_models, p_gbm_raw, live_df["ipc_now"].to_numpy())

        p_bay_raw, lo_bay_raw, hi_bay_raw = predict_bayes_v2_draws(live_df, R / f"bayes_v2_draws_{h}.npz")
        bv2_ca = pd.read_parquet(R / f"bayes_v2_calib_predictions_{h}.parquet")[["date", "target_date", "ipc_now", "y", "p_bayes_v2"]]
        bv2_te = pd.read_parquet(R / f"bayes_v2_predictions_{h}.parquet")[["date", "target_date", "ipc_now", "y", "p_bayes_v2"]]
        bv2_hist = pd.concat([bv2_ca, bv2_te], ignore_index=True)
        bay_cal_models = fit_latest_rolling_grouped(bv2_hist, "p_bayes_v2", latest_date)
        p_bay_cal = apply_grouped_cal(bay_cal_models, p_bay_raw, live_df["ipc_now"].to_numpy())
        bay_shift = logit(p_bay_cal) - logit(p_bay_raw)
        lo_bay_cal = sigmoid(logit(lo_bay_raw) + bay_shift)
        hi_bay_cal = sigmoid(logit(hi_bay_raw) + bay_shift)

        p_lin, p_log = pool_probs(p_gbm_cal, p_bay_cal)
        p_ens = p_lin if winner == "linear" else p_log
        lo_ens, hi_ens = ensemble_ci90(p_ens, p_gbm_cal, p_bay_cal, lo_bay_cal, hi_bay_cal)

        lead_label = "4mo" if h == "h1" else "8mo"
        out[f"target_window_{h}"] = f"~{lead_label} after {latest_date:%Y-%m}"
        out[f"p_gbm_{h}"] = np.round(p_gbm_cal, 4)
        out[f"p_bayes_v2_{h}"] = np.round(p_bay_cal, 4)
        out[f"p_ens_{h}"] = np.round(p_ens, 4)
        out[f"p_ens_lo90_{h}"] = np.round(lo_ens, 4)
        out[f"p_ens_hi90_{h}"] = np.round(hi_ens, 4)
        out[f"ci90_width_{h}"] = np.round(hi_ens - lo_ens, 4)
        out[f"alert_cl010_{h}"] = (p_ens >= 0.10).astype(int)
        pop_safe = out["pop"].fillna(0.0).clip(lower=0.0)
        out[f"expected_pop_at_risk_{h}"] = np.round(pop_safe * p_ens, 0)
        out[f"pop_lo90_{h}"] = np.round(pop_safe * lo_ens, 0)
        out[f"pop_hi90_{h}"] = np.round(pop_safe * hi_ens, 0)

    out = out.sort_values(["p_ens_h2", "expected_pop_at_risk_h2"], ascending=False).reset_index(drop=True)
    out.to_csv(R / "live_forecast_jan2027.csv", index=False)

    csum = out.groupby("country").agg(
        n_districts=("admin_code", "count"),
        total_pop_M=("pop", lambda s: s.fillna(0).sum() / 1e6),
        current_crisis_districts=("fews_ipc", lambda s: int((s >= 3).sum())),
        mean_p_ens_h1=("p_ens_h1", "mean"),
        alerts_h1_cl010=("alert_cl010_h1", "sum"),
        exp_pop_h1_M=("expected_pop_at_risk_h1", lambda s: s.sum() / 1e6),
        mean_p_ens_h2=("p_ens_h2", "mean"),
        alerts_h2_cl010=("alert_cl010_h2", "sum"),
        exp_pop_h2_M=("expected_pop_at_risk_h2", lambda s: s.sum() / 1e6),
        exp_pop_h2_lo90_M=("pop_lo90_h2", lambda s: s.sum() / 1e6),
        exp_pop_h2_hi90_M=("pop_hi90_h2", lambda s: s.sum() / 1e6),
        mean_ci90_width_h2=("ci90_width_h2", "mean"),
    ).sort_values("exp_pop_h2_M", ascending=False).reset_index()
    csum.round(4).to_csv(R / "live_forecast_country_summary.csv", index=False)

    print(f"\nSaved live_forecast_jan2027.csv ({len(out):,} districts)")
    print(f"Total expected population in Phase 3+ (h2): "
          f"{csum['exp_pop_h2_M'].sum():.2f}M "
          f"(90% CI sum: [{csum['exp_pop_h2_lo90_M'].sum():.2f}M, {csum['exp_pop_h2_hi90_M'].sum():.2f}M])")
    print("\n=== Top 12 Countries by Expected Population in Phase 3+ (h2, ~8 mo ahead) ===")
    with pd.option_context("display.width", 220):
        print(csum.head(12).round(3).to_string(index=False))

if __name__ == "__main__":
    main()
