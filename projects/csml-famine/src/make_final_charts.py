from pathlib import Path
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_baselines import load, RAIN, SPATIAL, NDVI, HIST, R, P

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

COL = {
    "fews": "#444444",
    "fews_prob": "#888888",
    "raw": "#A8B5C9",
    "static": "#5B8FF9",
    "gbm_rain": "#1F57C3",
    "hybrid": "#D94E4E",
    "bayes": "#2A9D8F",
    "ens": "#7B2CBF",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})

def fig1_distribution_shift():
    mt = pd.read_parquet(P / "model_table.parquet", columns=["date", "fews_ipc"])
    mt = mt[mt["fews_ipc"].notna()].copy()
    mt["crisis"] = (mt["fews_ipc"] >= 3).astype(float)
    ts = mt.groupby("date")["crisis"].mean().sort_index()

    by = pd.read_csv(R / "calibration_by_year.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), gridspec_kw={"width_ratios": [1.35, 1, 1]})

    ax = axes[0]
    ax.axvspan(pd.Timestamp("2009-01-01"), pd.Timestamp("2018-12-31"), color="#EBF2FA", alpha=0.85, label="Train (2009–2018)")
    ax.axvspan(pd.Timestamp("2019-01-01"), pd.Timestamp("2020-12-31"), color="#FEF5E7", alpha=0.9, label="Calib (2019–2020)")
    ax.axvspan(pd.Timestamp("2021-01-01"), ts.index.max(), color="#FDEDEC", alpha=0.85, label="Test (2021–2026)")
    ax.plot(ts.index, 100 * ts.values, color="#1D3557", lw=2.0)
    tr_mean = 100 * ts[ts.index.year <= 2018].mean()
    te_mean = 100 * ts[ts.index.year >= 2021].mean()
    ax.axhline(tr_mean, xmin=0, xmax=0.56, color="#1F57C3", ls=":", lw=1.3)
    ax.axhline(te_mean, xmin=0.69, xmax=1.0, color="#D94E4E", ls=":", lw=1.3)
    ax.text(pd.Timestamp("2010-03-01"), tr_mean + 2.5, f"Train avg: {tr_mean:.1f}%", fontsize=8.3, color="#1F57C3", fontweight="bold")
    ax.text(pd.Timestamp("2021-04-01"), te_mean + 2.5, f"Test avg: {te_mean:.1f}%", fontsize=8.3, color="#D94E4E", fontweight="bold")
    ax.set_title("A. Distribution Shift in IPC Phase 3+ Rate")
    ax.set_ylabel("Share of districts in Phase 3+ (%)")
    ax.set_xlabel("FEWS NET report date")
    ax.set_ylim(0, max(45, 100 * ts.max() + 7))
    ax.legend(fontsize=7.8, loc="upper left")
    ax.grid(True, alpha=0.2)

    sel = by[((by.base == "gbm_rain_fews") | (by.base == "fewsnet")) & (by.horizon == "h1")]
    specs = [
        ("fewsnet", "categorical", "FEWS NET (yes/no)", COL["fews"], "--"),
        ("gbm_rain_fews", "raw", "Hybrid raw", COL["raw"], ":"),
        ("gbm_rain_fews", "platt_static", "Hybrid static Platt", COL["static"], "-."),
        ("gbm_rain_fews", "platt_roll_grp", "Hybrid rolling grp", COL["hybrid"], "-"),
    ]
    for idx, (metric, title, ylab) in enumerate([
        ("brier", "B. Brier Score by Test Year (h1)", "Brier score (lower is better)"),
        ("ece", "C. Calibration Error (ECE) by Test Year (h1)", "ECE (lower is better)"),
    ], start=1):
        ax = axes[idx]
        for base, meth, lab, color, ls in specs:
            g = sel[(sel.base == base) & (sel.method == meth)].sort_values("year")
            if len(g):
                ax.plot(g["year"], g[metric], marker="o", ms=4.5, lw=1.9, color=color, ls=ls, label=lab)
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.set_xlabel("Forecast origin year")
        ax.set_xticks(sorted(sel["year"].unique()))
        ax.grid(True, alpha=0.2)
    axes[2].legend(fontsize=8.0, loc="upper right")

    fig.suptitle("Non-Stationary Food Crisis Rates & Dynamic Recalibration Performance", fontsize=12.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_distribution_shift.png")
    plt.close(fig)

def _plot_rel_curve(ax, y, p, label, color, ls="-", lw=1.8, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    xs, ys, ece = [], [], 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
        if m.sum() >= 30:
            xs.append(p[m].mean()); ys.append(y[m].mean())
    ax.plot(xs, ys, marker="o", ms=3.5, lw=lw, ls=ls, color=color, label=f"{label} (ECE {ece:.3f})")

def fig2_reliability_calibration():
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 10.0), sharex=True, sharey=True)
    for ri, h in enumerate(["h1", "h2"]):
        cal = pd.read_parquet(R / f"calibrated_predictions_{h}.parquet")
        te = pd.read_parquet(R / f"test_predictions_{h}.parquet")
        ens = pd.read_parquet(R / f"ensemble_predictions_{h}.parquet")
        df = cal.merge(te[["admin_code", "date", "p_fewsnet_prob"]], on=["admin_code", "date"], how="left")
        df = df.merge(ens[["admin_code", "date", "p_bayes_v2_platt_roll_grp", "p_ens"]], on=["admin_code", "date"], how="left")

        for ci, (sub, mask) in enumerate([
            ("All districts", np.ones(len(df), bool)),
            ("New onsets (IPC < 3 now)", (df["ipc_now"] < 3).to_numpy()),
        ]):
            ax = axes[ri, ci]
            ax.plot([0, 1], [0, 1], color="0.55", lw=1.0, ls="--", label="Perfect calibration")
            y = df["y"].to_numpy()[mask]
            _plot_rel_curve(ax, y, df["p_fewsnet_prob"].to_numpy()[mask], "FEWS NET (prob)", COL["fews_prob"], ":")
            _plot_rel_curve(ax, y, df["p_gbm_rain_fews__raw"].to_numpy()[mask], "Hybrid raw", COL["raw"], "-.")
            _plot_rel_curve(ax, y, df["p_gbm_rain_fews__platt_static"].to_numpy()[mask], "Hybrid static Platt", COL["static"], "--")
            _plot_rel_curve(ax, y, df["p_gbm_rain_fews__platt_roll_grp"].to_numpy()[mask], "Hybrid rolling grp", COL["hybrid"], "-")
            _plot_rel_curve(ax, y, df["p_bayes_v2_platt_roll_grp"].to_numpy()[mask], "Bayes v2 rolling grp", COL["bayes"], "-.")
            _plot_rel_curve(ax, y, df["p_ens"].to_numpy()[mask], "Final Ensemble", COL["ens"], "-", lw=2.3)
            ax.set_title(f"{h.upper()} (~{'4' if h == 'h1' else '8'} mo) — {sub}")
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.2)
            ax.legend(fontsize=7.3, loc="upper left")
            if ri == 1:
                ax.set_xlabel("Forecast probability of IPC Phase 3+")
            if ci == 0:
                ax.set_ylabel("Observed crisis frequency")

    fig.suptitle("Reliability Diagrams: Recalibration, Bayes Model 2 & Final Ensemble (Test 2021–2026)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_reliability_calibration.png")
    plt.close(fig)

def fig3_shap_importance():
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), gridspec_kw={"width_ratios": [1.0, 1.35]})
    rng = np.random.default_rng(42)

    pretty = {
        "proj": "FEWS NET projection",
        "ipc_now": "Current IPC phase",
        "ipc_prev_f": "Previous IPC phase",
        "delta_ipc": "IPC change (Δ)",
        "ha": "Humanitarian assist.",
        "m_sin": "Season (sin)",
        "m_cos": "Season (cos)",
        "log_pop": "Log population",
        "neighbor_ipc_mean": "Neighbor IPC mean",
        "neighbor_crisis_share": "Neighbor crisis share",
        "neighbor_miss": "Neighbor missing flag",
        "rain_z1": "Rain anomaly (1 mo z)",
        "rain_z3": "Rain anomaly (3 mo z)",
        "rain_z6": "Rain anomaly (6 mo z)",
        "rain_z12": "Rain anomaly (12 mo z)",
        "rain_pct3": "Rain % normal (3 mo)",
        "rain_pct6": "Rain % normal (6 mo)",
        "ndvi_z1": "NDVI anomaly (1 mo z)",
        "ndvi_z3": "NDVI anomaly (3 mo z)",
        "country": "Country (cat.)",
    }

    for ri, h in enumerate(["h1", "h2"]):
        df = load(h)
        tr = df[df.split == "train"]
        te = df[df.split == "test"].reset_index(drop=True)
        cats = sorted(tr["country"].unique())
        rain = RAIN + [c + "_miss" for c in RAIN]
        spatial = SPATIAL + ["neighbor_miss"] if "neighbor_ipc_mean" in tr.columns else []
        ndvi = [c for c in NDVI if c in tr.columns] + [c + "_miss" for c in NDVI if c in tr.columns]
        cols = HIST + rain + spatial + ndvi + ["proj"]

        idx = rng.choice(len(te), size=min(4000, len(te)), replace=False)
        samp = te.iloc[idx].copy()
        X = samp[cols].copy()
        X["country"] = pd.Categorical(samp["country"], categories=cats)

        booster = lgb.Booster(model_file=str(P / f"gbm_hybrid_{h}.txt"))
        contrib = booster.predict(X, pred_contrib=True)
        shap_vals = contrib[:, :-1]
        feat_names = booster.feature_name()

        mean_abs = np.abs(shap_vals).mean(axis=0)
        order = np.argsort(mean_abs)[::-1][:12]
        top_names = [pretty.get(feat_names[i], feat_names[i]) for i in order][::-1]
        top_abs = mean_abs[order][::-1]

        ax_b = axes[ri, 0]
        bar_colors = [
            COL["hybrid"] if "FEWS" in n else (COL["ens"] if "Neighbor" in n else (COL["bayes"] if "NDVI" in n else (COL["gbm_rain"] if "Rain" in n else "#5A6778")))
            for n in top_names
        ]
        ax_b.barh(top_names, top_abs, color=bar_colors, alpha=0.88)
        ax_b.set_title(f"{h.upper()}: Mean |SHAP| (log-odds impact)")
        ax_b.set_xlabel("Mean |SHAP value|")
        ax_b.grid(True, axis="x", alpha=0.2)

        ax_s = axes[ri, 1]
        ax_s.axvline(0, color="0.5", lw=0.9, ls="--")
        cmap = plt.get_cmap("coolwarm")
        for yi, fi in enumerate(order[::-1]):
            sv = shap_vals[:, fi]
            fname = feat_names[fi]
            if fname == "country":
                c_vals = np.full(len(sv), 0.5)
            else:
                fv = X[fname].to_numpy(dtype=float)
                p5, p95 = np.nanpercentile(fv, [5, 95])
                if p95 > p5:
                    c_vals = np.clip((fv - p5) / (p95 - p5), 0, 1)
                else:
                    c_vals = np.full(len(sv), 0.5)
            sub = rng.choice(len(sv), size=min(800, len(sv)), replace=False)
            jitter = rng.normal(0, 0.14, size=len(sub))
            ax_s.scatter(sv[sub], yi + jitter, c=c_vals[sub], cmap=cmap, s=6, alpha=0.55, linewidths=0)
        ax_s.set_yticks(range(len(top_names)))
        ax_s.set_yticklabels([""] * len(top_names))
        ax_s.set_title(f"{h.upper()}: TreeSHAP Directionality (blue=low, red=high value)")
        ax_s.set_xlabel("SHAP value (impact on crisis log-odds)")
        ax_s.grid(True, axis="x", alpha=0.2)

    legend_handles = [
        mpatches.Patch(color=COL["hybrid"], label="FEWS NET projection"),
        mpatches.Patch(color=COL["ens"], label="Spatial neighbor"),
        mpatches.Patch(color=COL["bayes"], label="MODIS NDVI"),
        mpatches.Patch(color=COL["gbm_rain"], label="Satellite rainfall"),
        mpatches.Patch(color="#5A6778", label="History / context"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.01), fontsize=8.6)
    fig.suptitle("TreeSHAP Feature Attribution for Hybrid LightGBM (4,000 Test Rows per Horizon)", fontsize=12.5, fontweight="bold", y=1.04)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_shap_importance.png")
    plt.close(fig)

def fig4_bayes_forest_plots():
    e2 = pd.read_csv(R / "bayes_v2_country_effects_h1.csv").sort_values("delta_fews")
    er = pd.read_csv(R / "bayes_country_rain_effects_h1.csv").rename(columns={"Unnamed: 0": "country"})
    er = er.sort_values("beta_rain_z6")

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 6.8))

    ax = axes[0]
    y_pos = np.arange(len(e2))
    mu = e2["delta_fews"].mean()
    ax.axvline(0, color="0.65", ls="--", lw=1.0)
    ax.axvline(mu, color=COL["hybrid"], ls=":", lw=1.4, label=f"Cross-country mean ({mu:.2f})")
    xerr = np.vstack([e2["delta_fews"] - e2["delta_fews_lo90"], e2["delta_fews_hi90"] - e2["delta_fews"]])
    ax.errorbar(e2["delta_fews"], y_pos, xerr=xerr, fmt="o", color=COL["bayes"], ecolor=COL["bayes"], elinewidth=1.4, capsize=2.5, ms=5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(e2["country"], fontsize=8.5)
    ax.set_xlabel("Log-odds slope on FEWS NET Phase 3+ warning (90% CI)")
    ax.set_title("A. Country-Varying FEWS NET Warning Effect (Bayes v2, h1)")
    ax.legend(fontsize=8.2, loc="lower right")
    ax.grid(True, axis="x", alpha=0.2)

    ax = axes[1]
    y_pos = np.arange(len(er))
    mu_r = er["beta_rain_z6"].mean()
    ax.axvline(0, color="0.65", ls="--", lw=1.0)
    ax.axvline(mu_r, color=COL["gbm_rain"], ls=":", lw=1.4, label=f"Cross-country mean ({mu_r:.2f})")
    xerr_r = np.vstack([er["beta_rain_z6"] - er["beta_rain_z6_lo90"], er["beta_rain_z6_hi90"] - er["beta_rain_z6"]])
    colors_r = [COL["hybrid"] if hi < 0 else (COL["gbm_rain"] if lo > 0 else "#6C757D")
                for lo, hi in zip(er["beta_rain_z6_lo90"], er["beta_rain_z6_hi90"])]
    for i in range(len(er)):
        ax.errorbar(er["beta_rain_z6"].iloc[i], y_pos[i],
                    xerr=[[xerr_r[0, i]], [xerr_r[1, i]]],
                    fmt="o", color=colors_r[i], ecolor=colors_r[i], elinewidth=1.4, capsize=2.5, ms=5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(er["country"], fontsize=8.5)
    ax.set_xlabel("Log-odds slope on 6-mo rainfall z-score (90% CI)")
    ax.set_title("B. Country-Varying Drought Sensitivity (Bayes v1, h1)")
    ax.text(0.02, 0.03, "← Drier than normal raises risk", transform=ax.transAxes, fontsize=7.8, color=COL["hybrid"])
    ax.legend(fontsize=8.2, loc="lower right")
    ax.grid(True, axis="x", alpha=0.2)

    fig.suptitle("Bayesian Hierarchical Partial Pooling: Heterogeneous Effects Across 22 Countries", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_bayes_forest_plots.png")
    plt.close(fig)

def fig5_leadtime_skill():
    gap = pd.read_csv(R / "leadtime_by_gap.csv")
    summ = pd.read_csv(R / "leadtime_summary.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    line_specs = [
        ("p_fewsnet", "FEWS NET (cat.)", COL["fews"], "--"),
        ("p_gbm_rain__platt_roll_grp", "GBM+Rain (roll grp)", COL["gbm_rain"], "-"),
        ("p_gbm_rain_fews__platt_roll_grp", "Hybrid (roll grp)", COL["hybrid"], "-"),
        ("p_bayes_v2_platt_roll_grp", "Bayes v2 (roll grp)", COL["bayes"], "-."),
        ("p_ens", "Final Ensemble", COL["ens"], "-"),
    ]
    for idx, (metric, title, ylab) in enumerate([
        ("brier", "A. Brier Score vs Exact Lead Time (All)", "Brier score (lower is better)"),
        ("ece", "B. ECE vs Exact Lead Time (All)", "ECE (lower is better)"),
    ]):
        ax = axes[idx]
        sub = gap[gap["subset"] == "all"]
        for mcol, lab, color, ls in line_specs:
            mg = sub[sub["model"] == mcol].sort_values("lead_months")
            if len(mg):
                ax.plot(mg["lead_months"], mg[metric], marker="o", ms=4.5, lw=1.9 if mcol != "p_ens" else 2.3,
                        color=color, ls=ls, label=lab)
        ax.set_title(title)
        ax.set_xlabel("Forecast lead time (months)")
        ax.set_ylabel(ylab)
        ax.grid(True, alpha=0.2)
    axes[0].legend(fontsize=7.8, loc="upper left")

    ax = axes[2]
    regimes = ["all", "onset (now<3)", "transitioning (non-constant)"]
    rlabels = ["All\ndistricts", "New onsets\n(IPC < 3)", "Transitioning\n(non-constant)"]
    bar_models = [
        ("p_fewsnet", "FEWS NET", COL["fews"]),
        ("p_gbm_rain__platt_roll_grp", "GBM+Rain", COL["gbm_rain"]),
        ("p_gbm_rain_fews__platt_roll_grp", "Hybrid", COL["hybrid"]),
        ("p_bayes_v2_platt_roll_grp", "Bayes v2", COL["bayes"]),
        ("p_ens", "Ensemble", COL["ens"]),
    ]
    x = np.arange(len(regimes))
    w = 0.16
    s1 = summ[summ["horizon"] == "h1"]
    for i, (mcol, lab, color) in enumerate(bar_models):
        vals = []
        for reg in regimes:
            row = s1[(s1["subset"] == reg) & (s1["model"] == mcol)]
            vals.append(row["brier"].iloc[0] if len(row) else np.nan)
        ax.bar(x + (i - 2) * w, vals, width=w, color=color, alpha=0.9, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels(rlabels, fontsize=8.8)
    ax.set_ylabel("Brier score (lower is better)")
    ax.set_title("C. H1 Brier by District Regime")
    ax.grid(True, axis="y", alpha=0.2)
    ax.legend(fontsize=7.4, loc="upper left")

    fig.suptitle("Lead-Time Degradation & Performance on Transitioning Districts (Test 2021–2026)", fontsize=12.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_leadtime_skill.png")
    plt.close(fig)

def fig6_cost_benefit_pop():
    cb = pd.read_csv(R / "cost_benefit_curves.csv")
    pm = pd.read_csv(R / "cost_benefit_pop_metrics.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), gridspec_kw={"width_ratios": [1.3, 1, 1]})

    ax = axes[0]
    ax.axhline(0, color="0.65", lw=1.0)
    ax.axvline(0.10, color="#6C757D", ls=":", lw=1.2, label="C/L = 0.10 benchmark")
    sub = cb[(cb["horizon"] == "h2") & (cb["subset"] == "all")]
    specs = [
        ("p_fewsnet", "FEWS NET (cat.)", COL["fews"], "--", 1.8),
        ("p_fewsnet_prob", "FEWS NET (prob)", COL["fews_prob"], "-.", 1.5),
        ("p_gbm_rain__platt_roll_grp", "GBM+Rain (roll grp)", COL["gbm_rain"], "-", 1.8),
        ("p_gbm_rain_fews__platt_roll_grp", "Hybrid (roll grp)", COL["hybrid"], "-", 1.9),
        ("p_bayes_v2_platt_roll_grp", "Bayes v2 (roll grp)", COL["bayes"], "-.", 1.8),
        ("p_ens", "Final Ensemble", COL["ens"], "-", 2.3),
    ]
    for mcol, lab, color, ls, lw in specs:
        mg = sub[sub["model"] == mcol]
        if len(mg):
            ax.plot(mg["cost_loss_ratio"], mg["relative_value"], color=color, ls=ls, lw=lw, label=lab)
    ax.set_title("A. Relative Economic Value V(C/L), H2 (~8 mo)")
    ax.set_xlabel("Cost-loss ratio (C / L)")
    ax.set_ylabel("Relative value V (1 = perfect)")
    ax.set_xlim(0, 0.90); ax.set_ylim(-0.15, 0.80)
    ax.grid(True, alpha=0.2)
    ax.legend(fontsize=7.6, loc="lower center", ncol=2)

    ax = axes[1]
    order = [
        ("p_fewsnet", "FEWS NET\n(cat.)"),
        ("p_gbm_rain__platt_roll_grp", "GBM+Rain\n(roll grp)"),
        ("p_gbm_rain_fews__platt_roll_grp", "Hybrid\n(roll grp)"),
        ("p_bayes_v2_platt_roll_grp", "Bayes v2\n(roll grp)"),
        ("p_ens", "Final\nEnsemble"),
    ]
    ps = pm[(pm["horizon"] == "h2") & (pm["subset"] == "all")]
    labels, unw, wgt = [], [], []
    for mcol, lab in order:
        r = ps[ps["model"] == mcol]
        if len(r):
            labels.append(lab)
            unw.append(r["brier_unweighted"].iloc[0])
            wgt.append(r["brier_pop_weighted"].iloc[0])
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, unw, width=w, color="#8DA9C4", label="Unweighted Brier")
    ax.bar(x + w / 2, wgt, width=w, color=COL["ens"], alpha=0.88, label="Pop-weighted Brier")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Brier score (lower is better)")
    ax.set_title("B. District vs. Population-Weighted Brier (H2)")
    ax.grid(True, axis="y", alpha=0.2)
    ax.legend(fontsize=8.0, loc="upper right")

    ax = axes[2]
    missed, pcts, cols_c = [], [], []
    cmap_c = {
        "p_fewsnet": COL["fews"],
        "p_gbm_rain__platt_roll_grp": COL["gbm_rain"],
        "p_gbm_rain_fews__platt_roll_grp": COL["hybrid"],
        "p_bayes_v2_platt_roll_grp": COL["bayes"],
        "p_ens": COL["ens"],
    }
    short_l = []
    for mcol, lab in order:
        r = ps[ps["model"] == mcol]
        if len(r):
            short_l.append(lab)
            missed.append(r["people_missed_per_report_M"].iloc[0])
            pcts.append(r["pct_crisis_pop_missed"].iloc[0])
            cols_c.append(cmap_c[mcol])
    bars = ax.bar(short_l, missed, color=cols_c, alpha=0.9)
    for b, m, p in zip(bars, missed, pcts):
        ax.text(b.get_x() + b.get_width() / 2, m + 0.4, f"{m:.1f}M\n({p:.1f}%)", ha="center", va="bottom", fontsize=7.3)
    ax.set_ylabel("Millions of crisis people missed / report")
    ax.set_title("C. People Missed at C/L = 0.10 (H2, ~8 mo)")
    ax.set_ylim(0, max(missed) * 1.25)
    ax.tick_params(axis="x", labelsize=7.8)
    ax.grid(True, axis="y", alpha=0.2)

    fig.suptitle("Humanitarian Decision Value & Population-Weighted Impact (Murphy 1993 Framework)", fontsize=12.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_cost_benefit_pop.png")
    plt.close(fig)

def fig7_live_forecast_summary():
    csum = pd.read_csv(R / "live_forecast_country_summary.csv").head(12).iloc[::-1]
    live = pd.read_csv(R / "live_forecast_jan2027.csv", nrows=1)
    origin = pd.to_datetime(live["origin_date"].iloc[0]).strftime("%b %Y")

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.6), gridspec_kw={"width_ratios": [1.3, 1.0]})

    ax = axes[0]
    y_pos = np.arange(len(csum))
    vals = csum["exp_pop_h2_M"].to_numpy()
    err_lo = np.maximum(vals - csum["exp_pop_h2_lo90_M"].to_numpy(), 0)
    err_hi = np.maximum(csum["exp_pop_h2_hi90_M"].to_numpy() - vals, 0)
    ax.barh(y_pos, vals, color=COL["ens"], alpha=0.82, label="Expected pop. in Phase 3+")
    ax.errorbar(vals, y_pos, xerr=[err_lo, err_hi], fmt="none", ecolor="#222222", elinewidth=1.4, capsize=3, label="90% credible interval")
    ax.set_yticks(y_pos); ax.set_yticklabels(csum["country"], fontsize=9)
    ax.set_xlabel("Expected population in IPC Phase 3+ (millions)")
    ax.set_title(f"A. Expected Population at Risk — H2 (~8 mo from {origin})")
    ax.grid(True, axis="x", alpha=0.2)
    ax.legend(fontsize=8.2, loc="lower right")

    ax = axes[1]
    cur_pct = 100 * csum["current_crisis_districts"] / csum["n_districts"]
    alr_pct = 100 * csum["alerts_h2_cl010"] / csum["n_districts"]
    h_bar = 0.36
    ax.barh(y_pos - h_bar / 2, cur_pct, height=h_bar, color="#8DA9C4", label=f"Currently Phase 3+ ({origin})")
    ax.barh(y_pos + h_bar / 2, alr_pct, height=h_bar, color=COL["hybrid"], alpha=0.88, label="H2 Alert (P ≥ 0.10)")
    ax.set_yticks(y_pos); ax.set_yticklabels([""] * len(csum))
    ax.set_xlabel("Share of country's districts (%)")
    ax.set_title("B. Current Crisis Share vs. Anticipatory Alerts (C/L = 0.10)")
    ax.set_xlim(0, 108)
    ax.grid(True, axis="x", alpha=0.2)
    ax.legend(fontsize=8.2, loc="lower right")

    fig.suptitle(f"Jan 8, 2027 Live Forecast Submission — Top 12 Countries (Origin: {origin}, Ensemble H2)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_live_forecast_summary.png")
    plt.close(fig)

def main():
    for name, fn in [
        ("fig1_distribution_shift", fig1_distribution_shift),
        ("fig2_reliability_calibration", fig2_reliability_calibration),
        ("fig3_shap_importance", fig3_shap_importance),
        ("fig4_bayes_forest_plots", fig4_bayes_forest_plots),
        ("fig5_leadtime_skill", fig5_leadtime_skill),
        ("fig6_cost_benefit_pop", fig6_cost_benefit_pop),
        ("fig7_live_forecast_summary", fig7_live_forecast_summary),
    ]:
        fn()
        out_p = FIG_DIR / f"{name}.png"
        print(f"Wrote {out_p} ({out_p.stat().st_size / 1024:.0f} KB)")

if __name__ == "__main__":
    main()
