"""Third benchmark: our model vs the NEON Ecological Forecasting Challenge 2023
submissions (Zenodo 11087208) on daily surface DO, lakes LIRO and PRPO.

Matching: a challenge forecast is (site, reference_datetime=issue day, datetime=target day).
Our preds rows are (target=site, forecast_day=issue day, H). Horizon H = datetime - reference_datetime
(days). A cell is scored only if both sides have it; metrics for each challenge model and for our
arms are computed on exactly that shared cell set (our arms: per seed, then mean +- sd over 5 seeds).
Challenge point forecast = the 'mean' column, observation = the challenge 'observation' column
(also checked against our do_obs).

Out: results/neon_benchmark_v1/{neon_compare_long.csv, neon_compare_table.csv, obs_agreement.csv, neon_bootstrap_vs_best.csv}
Bootstrap vs the best challenge model per site x H: stats_main.compare (moving-block, block 14 d, B=2000,
rng seed 0, paired days, metric = mean over our 5 seeds per resample); A = ours C_satcap, B = challenge model.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SC = ROOT / "data/external/neon_challenge_2023_zenodo11087208/scores"
PRED = ROOT / "results/v3_rerun/fix_neon_v1/gpu/preds"
OUT = ROOT / "results/neon_benchmark_v1"
SITES = ["LIRO", "PRPO"]
HS = [1, 3, 5, 7, 14]
SEEDS = [1337, 42, 123, 7, 2024]
ARMS = {"ours_C_satcap": "abl_C_satcap_neon_imp0", "ours_ta_satcap": "abl_ta_satcap_neon_imp0"}


def met(o, p):
    o, p = np.asarray(o, float), np.asarray(p, float)
    e = p - o
    rmse = float(np.sqrt(np.mean(e ** 2)))
    mae = float(np.mean(np.abs(e)))
    nse = float(1 - np.sum(e ** 2) / np.sum((o - o.mean()) ** 2))
    r = float(np.corrcoef(o, p)[0, 1])
    kge = float(1 - np.sqrt((r - 1) ** 2 + (p.std() / o.std() - 1) ** 2 + (p.mean() / o.mean() - 1) ** 2))
    return dict(RMSE=rmse, MAE=mae, R2=r ** 2, NSE=nse, KGE=kge)


def load_challenge():
    fr = []
    for d in sorted(SC.glob("model_id=*")):
        s = pd.read_parquet(d, columns=["reference_datetime", "site_id", "datetime", "variable", "observation", "mean"])
        s = s[(s.variable == "oxygen") & s.site_id.isin(SITES)].dropna(subset=["observation", "mean"])
        if s.empty:
            continue
        s["model_id"] = d.name.split("=", 1)[1]
        fr.append(s)
    c = pd.concat(fr, ignore_index=True)
    c["issue"] = pd.to_datetime(c.reference_datetime).dt.tz_localize(None).dt.normalize()
    c["tday"] = pd.to_datetime(c.datetime).dt.tz_localize(None).dt.normalize()
    c["H"] = (c.tday - c.issue).dt.days
    c = c[c.H.isin(HS)]
    # some models issued more than once per day: keep the last row per cell
    return c.drop_duplicates(["model_id", "site_id", "issue", "H"], keep="last")


def load_ours():
    fr = []
    for arm, stem in ARMS.items():
        for s in SEEDS:
            for site in SITES:
                p = pd.read_csv(PRED / f"{stem}_s{s}_{site}.csv")
                p["arm"] = arm
                fr.append(p)
    o = pd.concat(fr, ignore_index=True)
    o["issue"] = pd.to_datetime(o.forecast_day)
    return o.rename(columns={"target": "site_id"})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    c, o = load_challenge(), load_ours()
    key = ["site_id", "issue", "H"]
    # observation agreement (same NEON daily mean on both sides?)
    ob = o[o.seed == SEEDS[0]][o.arm == "ours_C_satcap"][key + ["do_obs"]].merge(
        c.drop_duplicates(key)[key + ["observation"]], on=key)
    ag = ob.assign(d=(ob.do_obs - ob.observation).abs()).groupby("site_id").d.agg(["count", "mean", "max"])
    ag.to_csv(OUT / "obs_agreement.csv")
    print("[NEON] |our do_obs - challenge observation| (mg/L) on shared cells:\n", ag)

    rows = []
    for (m, site, H), g in c.groupby(["model_id", "site_id", "H"]):
        cells = g[key + ["observation", "mean"]]
        rows.append(dict(model=m, site=site, H=H, seed="", N=len(cells), **met(cells.observation, cells["mean"])))
        for arm in ARMS:
            for s in SEEDS:
                j = o[(o.arm == arm) & (o.seed == s)].merge(cells, on=key)
                if len(j) < 10:
                    continue
                rows.append(dict(model=f"{arm}|vs:{m}", site=site, H=H, seed=s, N=len(j),
                                 **met(j.observation, j.do_pred)))
    L = pd.DataFrame(rows)
    L.to_csv(OUT / "neon_compare_long.csv", index=False, float_format="%.6f")

    # summary: per site x H x challenge model, the model's metrics and our arms' mean+-sd on that model's cells
    M = ["RMSE", "MAE", "R2", "NSE", "KGE"]
    ch = L[L.seed == ""].set_index(["model", "site", "H"])
    ou = L[L.seed != ""].copy()
    ou["arm"] = ou.model.str.split("|").str[0]
    ou["vs"] = ou.model.str.split("vs:").str[1]
    agg = ou.groupby(["arm", "vs", "site", "H"])[M + ["N"]].agg(["mean", "std"])
    out = []
    for (m, site, H), r in ch.iterrows():
        d = dict(site=site, H=H, challenge_model=m, N=int(r.N), **{f"ch_{k}": r[k] for k in M})
        for arm in ARMS:
            if (arm, m, site, H) in agg.index:
                a = agg.loc[(arm, m, site, H)]
                for k in M:
                    d[f"{arm}_{k}"] = a[(k, "mean")]
                    d[f"{arm}_{k}_sd"] = a[(k, "std")]
        out.append(d)
    T = pd.DataFrame(out).sort_values(["site", "H", "ch_RMSE"])
    T["ours_C_beats_RMSE"] = T.ours_C_satcap_RMSE + T.ours_C_satcap_RMSE_sd < T.ch_RMSE
    T.to_csv(OUT / "neon_compare_table.csv", index=False, float_format="%.6f")
    print(f"[NEON] {T.challenge_model.nunique()} challenge models with LIRO/PRPO DO at H in {HS}.")
    for (site, H), g in T.groupby(["site", "H"]):
        best = g.iloc[0]
        print(f"[NEON] {site} H={H}d: best challenge {best.challenge_model} RMSE={best.ch_RMSE:.3f} "
              f"(N={best.N}) vs ours C_satcap {best.ours_C_satcap_RMSE:.3f}+-{best.ours_C_satcap_RMSE_sd:.3f} "
              f"on same cells; ours beats {int(g.ours_C_beats_RMSE.sum())}/{len(g)} models (mean+sd < theirs)")

    bootstrap(c, o, T)


def bootstrap(c, o, T):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from stats_main import RNG, compare
    rng = np.random.default_rng(RNG)
    key = ["site_id", "issue", "H"]
    rows = []
    best = T.sort_values("ch_RMSE").groupby(["site", "H"]).head(1).sort_values(["site", "H"])
    for _, b in best.iterrows():
        cells = c[(c.model_id == b.challenge_model) & (c.site_id == b.site) & (c.H == b.H)][key + ["observation", "mean"]]
        A = []
        for s in SEEDS:
            j = o[(o.arm == "ours_C_satcap") & (o.seed == s)].merge(cells, on=key)
            A.append(pd.DataFrame({"forecast_day": j.issue, "do_obs": j.observation, "do_pred": j.do_pred}))
        Bf = [pd.DataFrame({"forecast_day": cells.issue, "do_obs": cells.observation, "do_pred": cells["mean"]})]
        rows += compare(f"NEON {b.site} H{b.H}", "ours C_satcap", A, b.challenge_model, Bf, rng)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "neon_bootstrap_vs_best.csv", index=False, float_format="%.6f")
    for _, x in R[R.metric == "RMSE"].iterrows():
        print(f"[NEON boot] {x.comparison} vs {x.B}: dRMSE {x.diff_point:+.3f} [{x.diff_lo:+.3f}, {x.diff_hi:+.3f}] p={x.p_boot:.4f}")


if __name__ == "__main__":
    main()
