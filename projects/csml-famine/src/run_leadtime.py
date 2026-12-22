from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_baselines import scores, R, P

MODELS = [
    ("p_fewsnet", "FEWS NET (categorical)"),
    ("p_fewsnet_prob", "FEWS NET (prob)"),
    ("p_gbm_rain__platt_static", "GBM+Rain (static Platt)"),
    ("p_gbm_rain__platt_roll_grp", "GBM+Rain (rolling grp)"),
    ("p_gbm_rain_fews__platt_static", "Hybrid (static Platt)"),
    ("p_gbm_rain_fews__platt_roll_grp", "Hybrid (rolling grp)"),
    ("p_bayes_v2_platt_roll_grp", "Bayes v2 (rolling grp)"),
    ("p_ens", "Ensemble (Hybrid+Bayes)"),
]

def load_horizon(h):
    cal = pd.read_parquet(R / f"calibrated_predictions_{h}.parquet")
    te = pd.read_parquet(R / f"test_predictions_{h}.parquet")
    mt = pd.read_parquet(P / "model_table.parquet",
                         columns=["admin_code", "date", f"gap_{h}_months"])
    df = cal.merge(
        te[["admin_code", "date", "p_climatology", "p_persistence", "p_markov", "p_fewsnet_prob"]],
        on=["admin_code", "date"], how="left"
    ).merge(
        mt.rename(columns={f"gap_{h}_months": "lead_months"}),
        on=["admin_code", "date"], how="left"
    )
    bv2_path = R / f"bayes_v2_predictions_{h}.parquet"
    if bv2_path.exists():
        bv2 = pd.read_parquet(bv2_path)[["admin_code", "date", "p_bayes_v2_platt_roll_grp"]]
        df = df.merge(bv2, on=["admin_code", "date"], how="left")
    ens_path = R / f"ensemble_predictions_{h}.parquet"
    if ens_path.exists():
        ens = pd.read_parquet(ens_path)[["admin_code", "date", "p_ens"]]
        df = df.merge(ens, on=["admin_code", "date"], how="left")

    df["horizon"] = h
    df["lead_months"] = df["lead_months"].round().astype(int)
    ymin = df.groupby("admin_code")["y"].transform("min")
    ymax = df.groupby("admin_code")["y"].transform("max")
    df["is_transitioning"] = ((ymin == 0) & (ymax == 1)).astype(bool)
    return df

def main():
    df = pd.concat([load_horizon("h1"), load_horizon("h2")], ignore_index=True)

    def subsets(g):
        return [
            ("all", np.ones(len(g), bool)),
            ("onset (now<3)", (g["ipc_now"] < 3).to_numpy()),
            ("persistence (now>=3)", (g["ipc_now"] >= 3).to_numpy()),
            ("transitioning (non-constant)", g["is_transitioning"].to_numpy()),
        ]

    gap_rows = []
    for lead, g in df.groupby("lead_months"):
        if len(g) < 1000:
            continue
        for sub, m in subsets(g):
            sub_g = g[m]
            if len(sub_g) < 200:
                continue
            y = sub_g["y"].to_numpy()
            clim_b = float(np.mean((sub_g["p_climatology"].to_numpy() - y) ** 2))
            for col, label in MODELS:
                if col in sub_g.columns and sub_g[col].notna().all():
                    s = scores(y, sub_g[col].to_numpy(), clim_brier=clim_b)
                    gap_rows.append({"lead_months": int(lead), "subset": sub,
                                     "model": col, "label": label, **s})
    gap_df = pd.DataFrame(gap_rows)
    gap_df.to_csv(R / "leadtime_by_gap.csv", index=False)

    sum_rows = []
    for h, g in df.groupby("horizon"):
        mean_lead = g["lead_months"].mean()
        tr_g = g[g["is_transitioning"]]
        print(f"{h}: transitioning districts = {tr_g['admin_code'].nunique():,} / "
              f"{g['admin_code'].nunique():,} ({len(tr_g):,} / {len(g):,} rows, "
              f"base rate {tr_g['y'].mean():.3f})")
        for sub, m in subsets(g):
            sub_g = g[m]
            y = sub_g["y"].to_numpy()
            clim_b = float(np.mean((sub_g["p_climatology"].to_numpy() - y) ** 2))
            for col, label in MODELS + [("p_persistence", "Persistence"), ("p_markov", "Markov")]:
                if col in sub_g.columns and sub_g[col].notna().all():
                    s = scores(y, sub_g[col].to_numpy(), clim_brier=clim_b)
                    sum_rows.append({"horizon": h, "mean_lead_mo": round(mean_lead, 2),
                                     "subset": sub, "model": col, "label": label, **s})
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(R / "leadtime_summary.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.5), sharex=True)
    plot_models = [
        ("p_fewsnet", "FEWS NET (categorical)", "#444444", "--"),
        ("p_gbm_rain__platt_roll_grp", "GBM+Rain (rolling grp)", "#1F57C3", "-"),
        ("p_gbm_rain_fews__platt_roll_grp", "Hybrid (rolling grp)", "#D94E4E", "-"),
        ("p_bayes_v2_platt_roll_grp", "Bayes v2 (rolling grp)", "#2A9D8F", "-."),
        ("p_ens", "Ensemble (Hybrid+Bayes)", "#7B2CBF", "-"),
    ]
    for col_idx, sub in enumerate(["all", "onset (now<3)", "transitioning (non-constant)"]):
        sub_df = gap_df[gap_df["subset"] == sub]
        for mcol, lab, color, ls in plot_models:
            mg = sub_df[sub_df["model"] == mcol].sort_values("lead_months")
            if len(mg) == 0:
                continue
            axes[0, col_idx].plot(mg["lead_months"], mg["brier"], marker="o",
                                  color=color, ls=ls, lw=1.8, label=lab)
            axes[1, col_idx].plot(mg["lead_months"], mg["ece"], marker="o",
                                  color=color, ls=ls, lw=1.8, label=lab)
        axes[0, col_idx].set_title(f"Brier score vs lead time ({sub})", fontsize=10.5)
        axes[1, col_idx].set_title(f"Calibration error (ECE) vs lead time ({sub})", fontsize=10.5)
        axes[1, col_idx].set_xlabel("Forecast lead time (months)")
        for r in (0, 1):
            axes[r, col_idx].grid(True, alpha=0.25)
    axes[0, 0].set_ylabel("Brier score (lower is better)")
    axes[1, 0].set_ylabel("ECE (lower is better)")
    axes[0, 2].legend(fontsize=8, frameon=False)
    fig.suptitle("Forecast Skill & Calibration Across Lead Times (Test 2021–2026)", fontsize=12)
    fig.tight_layout()
    fig.savefig(R / "leadtime_analysis.png", dpi=160)
    plt.close(fig)

    print("=== Lead-time summary (h1 vs h2, all, onset & transitioning) ===")
    with pd.option_context("display.width", 220, "display.max_rows", 120):
        print(sum_df[sum_df["subset"].isin(["all", "onset (now<3)", "transitioning (non-constant)"])][
            ["horizon", "mean_lead_mo", "subset", "label", "brier", "log_loss", "auc", "ece", "bss_vs_clim"]
        ].round(4).to_string(index=False))
    print("\nLead-time gaps covered:", sorted(gap_df["lead_months"].unique().tolist()))

if __name__ == "__main__":
    main()
