import sys
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import pymc as pm
import arviz as az

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_baselines import load, scores, platt, logit, reliability_plot, R
from run_calibration import rolling_grouped

warnings.filterwarnings("ignore")
RAIN_B = ["rain_z3", "rain_z6", "rain_z12"]
OTHER = ["delta_ipc", "ha", "m_sin", "m_cos", "log_pop_std", "neighbor_crisis_share_std"]

def prep_extra(df, tr_mean_lp, tr_sd_lp, tr_mean_ncs=0.0, tr_sd_ncs=1.0):
    d = df.copy()
    d["in_crisis"] = (d["ipc_now"] >= 3).astype(float)
    d["proj_bin"] = np.where(d["proj"].notna(), (d["proj"] >= 3).astype(float), d["ipc3_now"])
    d["log_pop_std"] = ((d["log_pop"].fillna(tr_mean_lp) - tr_mean_lp) / max(tr_sd_lp, 1e-6)).clip(-4, 4)
    if "neighbor_crisis_share" in d.columns:
        ncs = d["neighbor_crisis_share"].fillna(d["ipc3_now"])
    else:
        ncs = d["ipc3_now"]
    d["neighbor_crisis_share_std"] = ((ncs - tr_mean_ncs) / max(tr_sd_ncs, 1e-6)).clip(-4, 4)
    return d

def sample_v2(tr, n_countries, c_tr, reg_tr, ph_tr, r_tr, pr_tr, o_tr, h, seed):
    with pm.Model():
        mu_a = pm.Normal("mu_a", 0, 2)
        sd_a = pm.HalfNormal("sd_a", 1)
        z_a = pm.Normal("z_a", 0, 1, shape=n_countries)
        a_c = pm.Deterministic("a_c", mu_a + sd_a * z_a)

        sd_p = pm.HalfNormal("sd_p", 0.7)
        z_p = pm.Normal("z_p", 0, 1, shape=n_countries)
        a_pers_c = pm.Deterministic("a_pers_c", sd_p * z_p)

        phase = pm.ZeroSumNormal("phase", sigma=2, shape=5)

        mu_b = pm.Normal("mu_b", 0, 1, shape=len(RAIN_B))
        sd_b = pm.HalfNormal("sd_b", 0.5, shape=len(RAIN_B))
        z_b = pm.Normal("z_b", 0, 1, shape=(n_countries, len(RAIN_B)))
        b_c = pm.Deterministic("b_c", mu_b + sd_b * z_b)

        mu_d = pm.Normal("mu_d", 1.5, 1.0)
        sd_d = pm.HalfNormal("sd_d", 0.7)
        z_d = pm.Normal("z_d", 0, 1, shape=n_countries)
        d_c = pm.Deterministic("d_c", mu_d + sd_d * z_d)

        g = pm.Normal("g", 0, 1, shape=len(OTHER))

        eta = (
            a_c[c_tr]
            + a_pers_c[c_tr] * reg_tr
            + phase[ph_tr]
            + (b_c[c_tr] * r_tr).sum(1)
            + d_c[c_tr] * pr_tr
            + o_tr @ g
        )
        pm.Bernoulli("y", logit_p=eta, observed=tr["y"].to_numpy())
        idata = pm.sample(
            500, tune=500, chains=2, cores=2, target_accept=0.90,
            random_seed=seed, progressbar=False
        )

    summ = az.summary(idata, var_names=["mu_a", "sd_a", "sd_p", "mu_d", "sd_d", "phase", "mu_b", "sd_b", "g"])
    summ.to_csv(R / f"bayes_v2_summary_{h}.csv")
    disp_cols = [c for c in ["mean", "sd", "hdi_3%", "hdi_97%", "eti3%", "eti97%", "r_hat", "ess_bulk"] if c in summ.columns]
    print(summ[disp_cols].round(3) if disp_cols else summ.round(3))
    post = idata.posterior
    if hasattr(post, "to_dataset"):
        post = post.to_dataset()
    post = post.stack(s=("chain", "draw"))
    return tuple(post[v].transpose(..., "s").to_numpy() for v in ("a_c", "a_pers_c", "phase", "b_c", "d_c", "g"))

def main(h="h1", n_sub=15000, seed=0):
    df = load(h)
    tr_raw = df[df.split == "train"]
    lp_mean = float(tr_raw["log_pop"].mean())
    lp_sd = float(tr_raw["log_pop"].std())
    if "neighbor_crisis_share" in tr_raw.columns:
        ncs_tr = tr_raw["neighbor_crisis_share"].fillna(tr_raw["ipc3_now"])
        ncs_mean, ncs_sd = float(ncs_tr.mean()), float(ncs_tr.std())
    else:
        ncs_mean, ncs_sd = 0.0, 1.0
    df = prep_extra(df, lp_mean, lp_sd, ncs_mean, ncs_sd)

    tr, ca, te = (df[df.split == s].copy().reset_index(drop=True) for s in ("train", "calib", "test"))
    rng = np.random.default_rng(seed)
    if len(tr) > n_sub:
        tr = tr.iloc[rng.choice(len(tr), n_sub, replace=False)].reset_index(drop=True)

    countries = sorted(df["country"].unique())
    cidx = {c: i for i, c in enumerate(countries)}

    def arrays(d):
        return (
            d["country"].map(cidx).to_numpy(),
            d["in_crisis"].to_numpy(float),
            (d["ipc_now"].astype(int) - 1).to_numpy(),
            d[RAIN_B].to_numpy(float),
            d["proj_bin"].to_numpy(float),
            d[OTHER].to_numpy(float),
        )

    c_tr, reg_tr, ph_tr, r_tr, pr_tr, o_tr = arrays(tr)
    cache = R / f"bayes_v2_draws_{h}.npz"
    if cache.exists():
        dr = np.load(cache, allow_pickle=True)
        A, AP, PH, B, D, G = dr["A"], dr["AP"], dr["PH"], dr["B"], dr["D"], dr["G"]
        print("loaded posterior draws from", cache)
    else:
        A, AP, PH, B, D, G = sample_v2(tr, len(countries), c_tr, reg_tr, ph_tr, r_tr, pr_tr, o_tr, h, seed)
        np.savez_compressed(
            cache, A=A, AP=AP, PH=PH, B=B, D=D, G=G,
            lp_mean=np.array(lp_mean), lp_sd=np.array(lp_sd),
            ncs_mean=np.array(ncs_mean), ncs_sd=np.array(ncs_sd),
            countries=np.array(countries, dtype=object),
        )

    eff = pd.DataFrame({
        "country": countries,
        "alpha_base": A.mean(1),
        "alpha_persist_offset": AP.mean(1),
        "delta_fews": D.mean(1),
        "delta_fews_lo90": np.quantile(D, 0.05, 1),
        "delta_fews_hi90": np.quantile(D, 0.95, 1),
        "beta_rain_z6": B[:, 1, :].mean(1),
    }).round(3)
    eff.to_csv(R / f"bayes_v2_country_effects_{h}.csv", index=False)

    keep = np.linspace(0, A.shape[-1] - 1, min(800, A.shape[-1])).astype(int)
    A_, AP_, PH_, B_, D_, G_ = A[..., keep], AP[..., keep], PH[..., keep], B[..., keep], D[..., keep], G[..., keep]

    def predict(d, chunk=4000):
        c, reg, ph, r, pr, o = arrays(d)
        mean, lo, hi = (np.empty(len(d)) for _ in range(3))
        for s in range(0, len(d), chunk):
            sl = slice(s, s + chunk)
            eta = (
                A_[c[sl]]
                + reg[sl, None] * AP_[c[sl]]
                + PH_[ph[sl]]
                + np.einsum("nk,nks->ns", r[sl], B_[c[sl]])
                + pr[sl, None] * D_[c[sl]]
                + o[sl] @ G_
            )
            p = 1.0 / (1.0 + np.exp(-eta))
            mean[sl], lo[sl], hi[sl] = p.mean(1), np.quantile(p, 0.05, 1), np.quantile(p, 0.95, 1)
        return mean, lo, hi

    pc, _, _ = predict(ca)
    pt, lo, hi = predict(te)

    pt_platt = platt(pc, ca["y"].to_numpy(), pt)
    ca_df = ca[["date", "target_date", "ipc_now", "y"]].copy()
    ca_df["p_bayes_v2"] = pc
    te_df = te[["date", "target_date", "ipc_now", "y"]].copy()
    te_df["p_bayes_v2"] = pt
    pt_roll_grp = rolling_grouped(ca_df, te_df, "p_bayes_v2")

    shift = logit(pt_roll_grp) - logit(pt)
    lo_cal = 1.0 / (1.0 + np.exp(-(logit(lo) + shift)))
    hi_cal = 1.0 / (1.0 + np.exp(-(logit(hi) + shift)))

    y = te["y"].to_numpy()
    onset = (te["ipc_now"] < 3).to_numpy()
    rows = []
    for name, p in [
        ("bayes_v2_raw", pt),
        ("bayes_v2_platt_static", pt_platt),
        ("bayes_v2_platt_roll_grp", pt_roll_grp),
    ]:
        rows.append({"horizon": h, "model": name, "subset": "all", **scores(y, p)})
        rows.append({"horizon": h, "model": name, "subset": "onset (now<3)", **scores(y[onset], p[onset])})

    met = pd.DataFrame(rows)
    met.to_csv(R / f"metrics_bayes_v2_{h}.csv", index=False)
    print(f"\n=== Bayesian Model 2 ({h}) ===")
    print(met.round(4).to_string(index=False))
    print(f"Mean 90% CI width — raw: {(hi - lo).mean():.4f} | calibrated: {(hi_cal - lo_cal).mean():.4f}")

    cal_out = ca[["country", "admin_code", "admin_name", "date", "target_date", "ipc_now", "y"]].copy()
    cal_out["p_bayes_v2"] = pc
    cal_out.to_parquet(R / f"bayes_v2_calib_predictions_{h}.parquet", index=False)

    out = te[["country", "admin_code", "admin_name", "date", "target_date", "ipc_now", "y"]].copy()
    out["p_bayes_v2"] = pt
    out["p_bayes_v2_platt_static"] = pt_platt
    out["p_bayes_v2_platt_roll_grp"] = pt_roll_grp
    out["p_bayes_v2_lo90"] = lo_cal
    out["p_bayes_v2_hi90"] = hi_cal
    out.to_parquet(R / f"bayes_v2_predictions_{h}.parquet", index=False)

    reliability_plot(
        y,
        {
            "bayes_v2_raw": pt,
            "bayes_v2_platt_static": pt_platt,
            "bayes_v2_platt_roll_grp": pt_roll_grp,
        },
        f"Bayesian Model 2 (Regime + FEWS NET Hybrid), {h}",
        R / f"reliability_bayes_v2_{h}.png",
    )

if __name__ == "__main__":
    h = sys.argv[1] if len(sys.argv) > 1 else "h1"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 15000
    main(h, n)
