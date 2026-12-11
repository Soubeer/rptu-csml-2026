"""Bayesian hierarchical logistic regression for P(Phase 3+).

logit p = intercept[country] + phase_effect[phase now] + beta[country] . rainfall
          + gamma . (change since last report, humanitarian assistance flag, season)

Country intercepts and country rainfall slopes are partially pooled toward global
means (non-centred parametrisation), so countries with little data borrow strength
from the rest and get wider uncertainty. Each forecast comes with a posterior mean
and a 90% credible interval. Same split, purge and features as run_baselines.py.

Posterior draws are cached in results/bayes_draws_<h>.npz; delete it to re-sample.
Usage: python src/run_bayes.py [h1|h2] [n_train_subsample]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pymc as pm
import arviz as az

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_baselines import load, scores, platt, reliability_plot, R  # noqa: E402

RAIN_B = ["rain_z3", "rain_z6", "rain_z12"]
OTHER = ["delta_ipc", "ha", "m_sin", "m_cos"]


def sample(tr, countries, c_tr, ph_tr, r_tr, o_tr, h, seed):
    with pm.Model():
        mu_a = pm.Normal("mu_a", 0, 2)
        sd_a = pm.HalfNormal("sd_a", 1)
        z_a = pm.Normal("z_a", 0, 1, shape=len(countries))
        a_c = pm.Deterministic("a_c", mu_a + sd_a * z_a)
        phase = pm.ZeroSumNormal("phase", sigma=2, shape=5)
        mu_b = pm.Normal("mu_b", 0, 1, shape=len(RAIN_B))
        sd_b = pm.HalfNormal("sd_b", 0.5, shape=len(RAIN_B))
        z_b = pm.Normal("z_b", 0, 1, shape=(len(countries), len(RAIN_B)))
        b_c = pm.Deterministic("b_c", mu_b + sd_b * z_b)
        g = pm.Normal("g", 0, 1, shape=len(OTHER))
        eta = a_c[c_tr] + phase[ph_tr] + (b_c[c_tr] * r_tr).sum(1) + o_tr @ g
        pm.Bernoulli("y", logit_p=eta, observed=tr["y"].to_numpy())
        idata = pm.sample(1000, tune=1000, chains=4, cores=2, target_accept=0.95,
                          random_seed=seed, progressbar=False)
    summ = az.summary(idata, var_names=["mu_a", "sd_a", "phase", "mu_b", "sd_b", "g"])
    summ.to_csv(R / f"bayes_summary_{h}.csv")
    print(summ)
    rh = [c for c in summ.columns if "hat" in c.lower()]
    es = [c for c in summ.columns if "ess" in c.lower() and "bulk" in c.lower()]
    if rh and es:
        print("max r_hat:", summ[rh[0]].max(), " min ess_bulk:", summ[es[0]].min())
    post = idata.posterior
    if hasattr(post, "to_dataset"):  # newer arviz returns a DataTree
        post = post.to_dataset()
    post = post.stack(s=("chain", "draw"))
    return tuple(post[v].transpose(..., "s").to_numpy() for v in ("a_c", "phase", "b_c", "g"))


def main(h="h1", n_sub=30000, seed=0):
    df = load(h)
    tr, ca, te = (df[df.split == s].copy() for s in ("train", "calib", "test"))
    rng = np.random.default_rng(seed)
    if len(tr) > n_sub:
        tr = tr.iloc[rng.choice(len(tr), n_sub, replace=False)]
    countries = sorted(df["country"].unique())
    cidx = {c: i for i, c in enumerate(countries)}

    def arrays(d):
        return (d["country"].map(cidx).to_numpy(), (d["ipc_now"].astype(int) - 1).to_numpy(),
                d[RAIN_B].to_numpy(float), d[OTHER].to_numpy(float))

    c_tr, ph_tr, r_tr, o_tr = arrays(tr)
    cache = R / f"bayes_draws_{h}.npz"
    if cache.exists():
        dr = np.load(cache)
        A, PH, B, G = dr["A"], dr["PH"], dr["B"], dr["G"]
        print("loaded posterior draws from", cache)
    else:
        A, PH, B, G = sample(tr, countries, c_tr, ph_tr, r_tr, o_tr, h, seed)
        np.savez_compressed(cache, A=A, PH=PH, B=B, G=G)

    slopes = pd.DataFrame(B.mean(2), index=countries, columns=[f"beta_{c}" for c in RAIN_B])
    lo_b, hi_b = np.quantile(B, 0.05, 2), np.quantile(B, 0.95, 2)
    for j, c in enumerate(RAIN_B):
        slopes[f"beta_{c}_lo90"], slopes[f"beta_{c}_hi90"] = lo_b[:, j], hi_b[:, j]
    slopes.round(3).to_csv(R / f"bayes_country_rain_effects_{h}.csv")
    print("country rainfall effects (negative = drier than normal -> higher crisis risk):")
    print(slopes[[f"beta_{c}" for c in RAIN_B]].round(2).sort_values(f"beta_{RAIN_B[1]}").to_string())

    keep = np.linspace(0, A.shape[-1] - 1, min(1000, A.shape[-1])).astype(int)  # thin draws
    A_, PH_, B_, G_ = A[..., keep], PH[..., keep], B[..., keep], G[..., keep]

    def predict(d, chunk=4000):
        c, ph, r, o = arrays(d)
        mean, lo, hi = (np.empty(len(d)) for _ in range(3))
        for s in range(0, len(d), chunk):
            sl = slice(s, s + chunk)
            eta = A_[c[sl]] + PH_[ph[sl]] + np.einsum("nk,nks->ns", r[sl], B_[c[sl]]) + o[sl] @ G_
            p = 1 / (1 + np.exp(-eta))
            mean[sl], lo[sl], hi[sl] = p.mean(1), np.quantile(p, 0.05, 1), np.quantile(p, 0.95, 1)
        return mean, lo, hi

    pc, _, _ = predict(ca)
    pt, lo, hi = predict(te)
    y = te["y"].to_numpy()
    onset = (te["ipc_now"] < 3).to_numpy()
    pt_pl = platt(pc, ca["y"], pt)
    rows = []
    for name, p in [("bayes_hier", pt), ("bayes_hier_platt", pt_pl)]:
        rows.append({"model": name, "subset": "all", **scores(y, p)})
        rows.append({"model": name, "subset": "onset (now<3)", **scores(y[onset], p[onset])})
    met = pd.DataFrame(rows)
    met.to_csv(R / f"metrics_bayes_{h}.csv", index=False)
    print(met.round(4).to_string(index=False))
    print("mean 90% interval width:", np.round((hi - lo).mean(), 3))
    out = te[["country", "admin_code", "admin_name", "date", "target_date", "ipc_now", "y"]].copy()
    out["p_bayes"], out["p_bayes_lo90"], out["p_bayes_hi90"] = pt, lo, hi
    out.to_parquet(R / f"bayes_predictions_{h}.parquet", index=False)
    reliability_plot(y, {"bayes_hier": pt, "bayes_hier_platt": pt_pl},
                     f"Bayesian hierarchical model, horizon {h}", R / f"reliability_bayes_{h}.png")


if __name__ == "__main__":
    h = sys.argv[1] if len(sys.argv) > 1 else "h1"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 30000
    main(h, n)
