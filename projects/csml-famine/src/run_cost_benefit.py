from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_baselines import R, P

RATIOS = np.round(np.linspace(0.02, 0.90, 45), 4)
MODELS = [
    ("p_fewsnet", "FEWS NET (categorical)"),
    ("p_fewsnet_prob", "FEWS NET (prob)"),
    ("p_gbm_rain__platt_static", "GBM+Rain (static Platt)"),
    ("p_gbm_rain__platt_roll_grp", "GBM+Rain (rolling grp)"),
    ("p_gbm_rain_fews__platt_roll_grp", "Hybrid (rolling grp)"),
    ("p_bayes_v2_platt_roll_grp", "Bayes v2 (rolling grp)"),
    ("p_ens", "Ensemble (Hybrid+Bayes)"),
]

def eval_curve(y, p, ratios):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    base = y.mean()
    out = []
    for r in ratios:
        act = (p >= r).astype(float)
        e_model = np.mean(r * act + (1.0 - act) * y)
        e_perf = r * base
        e_clim = min(r, base)
        denom = e_clim - e_perf
        rel_val = (e_clim - e_model) / denom if denom > 1e-9 else np.nan

        tp = np.mean((act == 1) & (y == 1))
        fp = np.mean((act == 1) & (y == 0))
        nb = tp - (r / (1.0 - r)) * fp
        nb_all = base - (r / (1.0 - r)) * (1.0 - base)
        out.append((r, e_model, rel_val, nb, nb_all, act.mean()))
    return out

def pop_metrics(y, p, pop, dates, r=0.10):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    pop = np.asarray(pop, dtype=float)
    valid = np.isfinite(pop) & (pop > 0) & np.isfinite(p)
    yv, pv, w = y[valid], p[valid], pop[valid]
    n_dates = max(int(pd.Series(dates[valid]).nunique()), 1)

    brier_unw = float(np.mean((pv - yv) ** 2))
    brier_pop = float(np.sum(w * (pv - yv) ** 2) / np.sum(w))

    act = (pv >= r).astype(float)
    crisis_pop = float(np.sum(w[yv == 1]))
    missed_pop = float(np.sum(w[(yv == 1) & (act == 0)]))
    acted_pop = float(np.sum(w[act == 1]))

    base_w = float(np.sum(w * yv) / np.sum(w))
    e_mod_w = float(np.sum(w * (r * act + (1.0 - act) * yv)) / np.sum(w))
    e_perf_w = r * base_w
    e_clim_w = min(r, base_w)
    v_pop = (e_clim_w - e_mod_w) / (e_clim_w - e_perf_w) if (e_clim_w - e_perf_w) > 1e-9 else np.nan

    return {
        "n_valid_pop": int(valid.sum()),
        "n_reports": n_dates,
        "brier_unweighted": brier_unw,
        "brier_pop_weighted": brier_pop,
        "crisis_pop_per_report_M": (crisis_pop / n_dates) / 1e6,
        "people_missed_total_M": missed_pop / 1e6,
        "people_missed_per_report_M": (missed_pop / n_dates) / 1e6,
        "pct_crisis_pop_missed": 100.0 * missed_pop / max(crisis_pop, 1.0),
        "people_acted_per_report_M": (acted_pop / n_dates) / 1e6,
        "pop_weighted_rel_value_010": v_pop,
    }

def main():
    rows, pop_rows = [], []
    pop_tbl = pd.read_parquet(P / "model_table.parquet", columns=["admin_code", "date", "pop"])

    for h in ("h1", "h2"):
        cal = pd.read_parquet(R / f"calibrated_predictions_{h}.parquet")
        te = pd.read_parquet(R / f"test_predictions_{h}.parquet")
        df = cal.merge(
            te[["admin_code", "date", "p_fewsnet_prob"]],
            on=["admin_code", "date"], how="left"
        ).merge(pop_tbl, on=["admin_code", "date"], how="left")

        bv2_path = R / f"bayes_v2_predictions_{h}.parquet"
        if bv2_path.exists():
            bv2 = pd.read_parquet(bv2_path)[["admin_code", "date", "p_bayes_v2_platt_roll_grp"]]
            df = df.merge(bv2, on=["admin_code", "date"], how="left")
        ens_path = R / f"ensemble_predictions_{h}.parquet"
        if ens_path.exists():
            ens = pd.read_parquet(ens_path)[["admin_code", "date", "p_ens"]]
            df = df.merge(ens, on=["admin_code", "date"], how="left")

        for sub, m in [("all", np.ones(len(df), bool)), ("onset (now<3)", (df["ipc_now"] < 3).to_numpy())]:
            sub_df = df[m]
            y = sub_df["y"].to_numpy()
            for col, label in MODELS:
                if col not in sub_df.columns or sub_df[col].isna().any():
                    continue
                for r, e_mod, rel_val, nb, nb_all, act_rate in eval_curve(y, sub_df[col].to_numpy(), RATIOS):
                    rows.append({
                        "horizon": h, "subset": sub, "model": col, "label": label,
                        "cost_loss_ratio": r, "expected_expense": e_mod,
                        "relative_value": rel_val, "net_benefit": nb,
                        "net_benefit_all": nb_all, "action_rate": act_rate,
                    })
                pm = pop_metrics(
                    y, sub_df[col].to_numpy(),
                    sub_df["pop"].to_numpy(), sub_df["date"].to_numpy(), r=0.10
                )
                pop_rows.append({"horizon": h, "subset": sub, "model": col, "label": label, **pm})

    res = pd.DataFrame(rows)
    res.to_csv(R / "cost_benefit_curves.csv", index=False)

    pop_df = pd.DataFrame(pop_rows)
    pop_df.to_csv(R / "cost_benefit_pop_metrics.csv", index=False)

    key_r = [0.05, 0.10, 0.20, 0.30, 0.50]
    summ = res[res["cost_loss_ratio"].isin(key_r)].pivot_table(
        index=["horizon", "subset", "label"],
        columns="cost_loss_ratio",
        values="relative_value"
    ).round(4)
    summ.to_csv(R / "cost_benefit_summary.csv")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, sharey=True)
    style = {
        "p_fewsnet": ("#444444", "--", 1.8),
        "p_fewsnet_prob": ("#888888", "-.", 1.5),
        "p_gbm_rain__platt_roll_grp": ("#1F57C3", "-", 1.8),
        "p_gbm_rain_fews__platt_roll_grp": ("#D94E4E", "-", 1.9),
        "p_bayes_v2_platt_roll_grp": ("#2A9D8F", "-.", 1.8),
        "p_ens": ("#7B2CBF", "-", 2.2),
    }
    for row_i, h in enumerate(["h1", "h2"]):
        for col_i, sub in enumerate(["all", "onset (now<3)"]):
            ax = axes[row_i, col_i]
            ax.axhline(0, color="0.7", lw=1)
            sub_r = res[(res["horizon"] == h) & (res["subset"] == sub)]
            for mcol, (color, ls, lw) in style.items():
                mg = sub_r[sub_r["model"] == mcol]
                if len(mg):
                    ax.plot(mg["cost_loss_ratio"], mg["relative_value"],
                            color=color, ls=ls, lw=lw, label=mg["label"].iloc[0])
            ax.set_title(f"Economic value V(C/L) — {h}, {sub}", fontsize=10.5)
            ax.set_ylim(-0.15, 0.85)
            ax.set_xlim(0, 0.90)
            ax.grid(True, alpha=0.25)
            if row_i == 1:
                ax.set_xlabel("Cost-loss ratio (C / L)")
            if col_i == 0:
                ax.set_ylabel("Relative economic value V")
    axes[0, 1].legend(fontsize=8, frameon=False, loc="upper right")
    fig.suptitle("Cost-Benefit Analysis: Calibrated Probabilities vs. Categorical FEWS NET Warnings", fontsize=12)
    fig.tight_layout()
    fig.savefig(R / "cost_benefit_curves.png", dpi=160)
    plt.close(fig)

    print("=== Relative Economic Value V(r) at key C/L ratios (higher is better, max 1.0) ===")
    with pd.option_context("display.width", 200):
        print(summ.to_string())

    print("\n=== Population-Weighted Brier & People Missed at C/L = 0.10 ===")
    with pd.option_context("display.width", 220, "display.max_rows", 100):
        cols = ["horizon", "subset", "label", "brier_unweighted", "brier_pop_weighted",
                "people_missed_per_report_M", "pct_crisis_pop_missed", "pop_weighted_rel_value_010"]
        print(pop_df[cols].round(4).to_string(index=False))

if __name__ == "__main__":
    main()
