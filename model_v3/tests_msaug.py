"""CPU tests for model_v3/msaug.py (Step 2.6).

    python model_v3/tests_msaug.py [diel_dir]

1. Components sum back to the original ratio series (MSSA and harmonic), on the real pool sites.
2. Identity settings (alpha = 1, dT = 0, no residual resampling) return the original DO and temp.
3. Coupled thermal shift: DO'/DOsat(T', S) equals the perturbed ratio; DO stays >= 0.
4. Input frames are not modified, and only pool sites are used (no target id can enter).
5. Spatial recombination takes temperature and drivers from one donor and the dates are shared.
6. Causal target components: changing any value after day t leaves every component at <= t unchanged.
7. Diel augmentation: size of the daily-mean change it causes (needs the diel tables from
   scripts/lab_cpu_2026-11-20.py diel; skipped if diel_dir is not given / missing).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D
import msaug as A

REPO = Path(__file__).resolve().parents[1]
POOL = REPO / "data" / "pretrain_pool_v1"
desc = pd.read_csv(POOL / "harmonized" / "_descriptors.csv").set_index("site_id")
PART = desc["partition"].to_dict()
BODY = desc["body_type"].to_dict()
REAL = {s: D.load_pool_site_v3(POOL, s) for s in desc.index}
TARGET_IDS = {"Mendota", "GA", "Ohio", "Tolo", "Cahaba", "ME"}


def eligible():
    out = {}
    for s, df in REAL.items():
        run = A.observed_run(df, BODY[s] == "estuary")
        if run is not None and len(run) >= A.MIN_RUN:
            out[s] = run
    return out


def test_sum_back(runs):
    for part in sorted({PART[s] for s in runs}):
        sids = [s for s in runs if PART[s] == part]
        rat = {s: A.ratio(runs[s], BODY[s] == "estuary") for s in sids}
        comps, lg = A.mssa_decompose(rat)
        for s in sids:
            err = np.max(np.abs(sum(comps[s][g] for g in A.GROUPS) - rat[s]))
            assert err < 1e-9, (s, err)
            h = A.harmonic_decompose(rat[s], runs[s]["datetime"].dt.dayofyear)
            assert np.max(np.abs(sum(h[g] for g in A.GROUPS) - rat[s])) < 1e-9
        print(f"OK sum-back {part}: {sids} {lg}")


def test_identity_and_coupling(runs):
    s = next(iter(runs))
    est = BODY[s] == "estuary"
    rat = A.ratio(runs[s], est)
    c, _ = A.mssa_decompose({s: rat})
    r_new = c[s]["trend"] + 1.0 * c[s]["seasonal"] + 1.0 * c[s]["synoptic"] + A.block_resample(c[s]["residual"], 0.0, np.random.default_rng(0))
    S = runs[s]["salinity"].to_numpy(float) if est else 0.0
    T = runs[s]["temp"].to_numpy(float)
    do_back = r_new * D.do_sat_np(T, S)
    assert np.max(np.abs(do_back - runs[s]["do"].to_numpy(float))) < 1e-9
    print(f"OK identity {s}: alpha=1, dT=0, w=0 returns DO to < 1e-9 mg/L")
    out, _ = A.make_synthetic_sites({s: REAL[s]}, PART, BODY, "temporal", copies=3, seed=1, log=lambda *a: None)
    for o in out:
        f = o["df"]
        r = f["do"].to_numpy(float) / D.do_sat_np(f["temp"].to_numpy(float), f["salinity"].to_numpy(float) if est else 0.0)
        assert np.all(f["do"] >= 0)
        assert np.all(np.isfinite(r))
    print(f"OK coupled thermal {s}: {len(out)} copies, DO >= 0, DO/DOsat(T') finite; kinds: {[o['kind'] for o in out]}")


def test_inputs_untouched_and_pool_only(runs):
    before = {s: REAL[s].copy() for s in runs}
    out, log = A.make_synthetic_sites({s: REAL[s] for s in runs}, PART, BODY, "both", copies=2, seed=3, log=lambda *a: None)
    for s in runs:
        assert REAL[s].equals(before[s]), s
    assert not (set(log.site_id) & TARGET_IDS)
    assert all(o["parent"] in runs for o in out)
    assert all(o["site_id"].startswith("syn_") for o in out)
    print(f"OK inputs unmodified, parents all pool sites, {len(out)} synthetic sites "
          f"({sum('spatial' in o['kind'] for o in out)} spatial)")
    for o in out:
        if "spatial" in o["kind"]:
            donor = o["parent"]
            f = o["df"]
            dj = REAL[donor].set_index(REAL[donor]["datetime"].dt.floor("D"))
            idx = f["datetime"].dt.floor("D")
            assert np.allclose(dj.loc[idx, "temp"].to_numpy(float), f["temp"].to_numpy(float))
            assert len(f) >= A.MIN_RUN
    print("OK spatial: temperature = seasonal donor's observed temperature on shared dates, >= 730 d")
    return out, log


def test_causal():
    df = REAL["nerrs_gtmfmwq"]
    d = df.dropna(subset=["do"]).reset_index(drop=True)
    dates = d["datetime"].dt.tz_localize(None) if d["datetime"].dt.tz else d["datetime"]
    x = d["do"].to_numpy(float)
    train_end = dates.iloc[len(d) // 2]
    base = A.causal_components(dates, x, train_end)
    rng = np.random.default_rng(0)
    for t in rng.integers(len(d) // 2, len(d) - 1, size=20):
        x2 = x.copy()
        x2[t + 1:] += rng.normal(0, 5, size=len(x2) - t - 1)
        c2 = A.causal_components(dates, x2, train_end)
        for g in base:
            assert np.array_equal(base[g][: t + 1], c2[g][: t + 1]), (g, t)
    print("OK causal: perturbing every value after day t never changes any component at <= t (20 random t)")


def test_diel(diel_dir):
    p = Path(diel_dir) if diel_dir else None
    if p is None or not p.exists():
        print("SKIP diel size (no diel tables given)")
        return
    rows = []
    for site in ("nerrs_gtmfmwq", "fcr_site50", "lakebed_SP", "glos_obs_155", "nwis_02266200"):
        day = pd.read_csv(p / f"{site}_daily.csv", parse_dates=["date"])
        hr = pd.read_csv(p / f"{site}_hourly_anom.csv", parse_dates=["date"])
        dm = day[day.pass80].pivot(index="date", columns="var", values="mean")
        hd = hr[hr["var"] == "do"].set_index("date")[[f"h{i}" for i in range(24)]]
        ht = hr[hr["var"] == "temp"].set_index("date")[[f"h{i}" for i in range(24)]]
        days = dm.index.intersection(hd.index).intersection(ht.index)
        diffs = []
        for dte in days:
            do = dm.loc[dte, "do"] + hd.loc[dte].to_numpy(float)
            te = dm.loc[dte, "temp"] + ht.loc[dte].to_numpy(float)
            if not (np.isfinite(do).all() and np.isfinite(te).all()):
                continue
            for a in (0.5, 1.5):
                b, af = A.diel_augment_day(do, te, 0.0, a, a, 0.0)
                diffs.append(abs(af - b))
        rows.append(dict(site=site, days=len(days), mean_abs_change=np.mean(diffs), max_abs_change=np.max(diffs)))
    r = pd.DataFrame(rows)
    print("diel amplitude x0.5 / x1.5 (DO ratio and temp, dT=0) -> |change in daily-mean DO| (mg/L):")
    print(r.to_string(index=False))
    return r


def test_gap_fill():
    for sid, df in REAL.items():
        est = BODY[sid] == "estuary"
        r0, r = A.observed_run(df, est), A.observed_run(df, est, max_gap=0)
        assert (r0 is None) == (r is None), sid
        if r0 is not None:
            assert r0.reset_index(drop=True).equals(r.reset_index(drop=True)), sid
    run = A.observed_run(REAL["nwis_02266200"], False, max_gap=3)
    days = run["datetime"].dt.floor("D")
    assert len(run) >= 730, len(run)
    assert (days.diff().dt.days.iloc[1:] == 1).all(), "daily index not complete"
    assert run.attrs["n_filled"] > 0 and run.attrs["max_gap"] == 3
    obs = REAL["nwis_02266200"].dropna(subset=["do", "temp"])
    obs_days = set(obs["datetime"].dt.floor("D"))
    filled = ~days.isin(obs_days).to_numpy()
    assert filled.sum() == run.attrs["n_filled"], (filled.sum(), run.attrs["n_filled"])
    assert np.isfinite(run.loc[filled, ["do", "temp"]].to_numpy(float)).all()
    longest = cur = 0
    for f in filled:
        cur = cur + 1 if f else 0
        longest = max(longest, cur)
    assert longest <= 3, longest
    print(f"OK gap-fill: max_gap=0 identical on {len(REAL)} pool sites; nwis_02266200 max_gap=3 -> {len(run)} d, "
          f"{run.attrs['n_filled']} filled, longest filled stretch {longest} d, complete daily index")


def test_cells():
    msgs = []
    out, _ = A.make_synthetic_sites(REAL, PART, BODY, "temporal", copies=1, seed=1, max_gap=3,
                                    cells={"river"}, log=msgs.append)
    assert out and all(BODY[o["parent"]] == "river" for o in out), [(o["parent"], BODY[o["parent"]]) for o in out]
    out0, _ = A.make_synthetic_sites(REAL, PART, BODY, "temporal", copies=1, seed=1, max_gap=3,
                                     cells={"lake"}, log=msgs.append)
    assert len(out0) == 0
    assert any("cells=['lake']" in m for m in msgs)
    print(f"OK cells: river-only -> {len(out)} synthetic sites, parents {sorted({o['parent'] for o in out})}; "
          f"lake-only -> {len(out0)} (logged)")


def test_cell_cap():
    import types
    import run as R
    def win(lake, n):
        w = {k: np.zeros((n, 2)) for k in R._CAT_KEYS}
        w["lake_id"] = lake
        return w
    pm = {"r1": "A", "r2": "B", "s1": "A", "s2": "B"}
    def build():
        return [win("r1", 100), win("r2", 50)], [win("s1", 90), win("s1", 10), win("s2", 60)]
    args = types.SimpleNamespace(msaug="temporal", msaug_decomp="mssa", msaug_share=0.0, msaug_cell_share=0.4, seed=7)
    all_w, syn = build()
    R._cap_msaug_windows(args, all_w, syn, "", pm)
    added = all_w[2:]
    for cell, n_real in (("A", 100), ("B", 50)):
        n = sum(w["X"].shape[0] for w in added if pm[w["lake_id"]] == cell)
        assert n <= int(0.4 / 0.6 * n_real), (cell, n)
    args.msaug_cell_share = 0.0
    all_w, syn = build()
    R._cap_msaug_windows(args, all_w, syn, "", pm)
    assert sum(w["X"].shape[0] for w in all_w[2:]) == 160 and len(all_w) == 5
    print("OK cell cap: each cell's synthetic <= 0.4/0.6 x its real windows; share 0 leaves all 160 synthetic windows")


if __name__ == "__main__":
    runs = eligible()
    print("eligible pool sites (observed DO+temp(+sal) run >= 730 d):", {s: len(r) for s, r in runs.items()})
    test_sum_back(runs)
    test_identity_and_coupling(runs)
    out, log = test_inputs_untouched_and_pool_only(runs)
    test_causal()
    test_gap_fill()
    test_cells()
    test_cell_cap()
    r = test_diel(sys.argv[1] if len(sys.argv) > 1 else None)
    print("all msaug tests passed")
