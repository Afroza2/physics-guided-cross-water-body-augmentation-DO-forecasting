"""CPU tests for model_v3/haraug.py.    python model_v3/tests_haraug.py

1. fit_ar recovers a known AR(2) from a series with 20 % random gaps (within 0.05).
2. shrink: huge se -> phi_bar, tiny se -> phi_hat.
3. redress(anomaly) round trip: z' = observed z gives the observed DO on observed days (max abs diff < 1e-8).
4. simulate: length n, finite.
5. make_synthetic_sites on 3 real pool-v2 sites (one lake, lakebed_SP) returns the msaug schema.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D
import haraug as H

REPO = Path(__file__).resolve().parents[1]
POOL2 = REPO / "data" / "pretrain_pool_v2_rivers"


def test_fit_ar():
    rng = np.random.default_rng(0)
    phi = np.array([0.6, 0.25])
    z = np.zeros(6000)
    e = rng.standard_normal(6000)
    for t in range(2, 6000):
        z[t] = phi[0] * z[t - 1] + phi[1] * z[t - 2] + e[t]
    z[rng.random(6000) < 0.2] = np.nan
    ph, se, res, m = H.fit_ar(z, 2)
    assert np.max(np.abs(ph - phi)) < 0.05, ph
    print(f"OK fit_ar: phi_hat={np.round(ph, 3)} true={phi} se={np.round(se, 4)} lag-complete rows={m}")


def test_shrink():
    bar, tau2 = np.array([0.5, 0.1]), np.array([0.01, 0.01])
    hat = np.array([0.9, -0.3])
    a, _ = H.shrink(hat, np.array([1e3, 1e3]), bar, tau2)
    b, _ = H.shrink(hat, np.array([1e-4, 1e-4]), bar, tau2)
    assert np.allclose(a, bar, atol=1e-6) and np.allclose(b, hat, atol=1e-6), (a, b)
    print(f"OK shrink: huge se -> {a.round(6)} (phi_bar), tiny se -> {b.round(6)} (phi_hat)")


def test_redress_roundtrip():
    df = D.load_pool_site_v3(POOL2, "lakebed_SP")
    a = H.anomaly(df, False)
    idx, z, par = a["index"], a["z"], a["params"]
    d = df.copy()
    d["day"] = H._naive_days(d["datetime"])
    d = d.drop_duplicates("day").set_index("day").reindex(idx)
    ok = np.isfinite(z)
    Tn = d["temp"].to_numpy(float)
    out = H.redress(idx[ok], Tn[ok], 0.0, par, z[ok])
    diff = np.max(np.abs(out - d["do"].to_numpy(float)[ok]))
    assert diff < 1e-8, diff
    print(f"OK redress round trip lakebed_SP: N={int(ok.sum())} observed days, max |DO' - DO| = {diff:.2e} mg/L")


def test_simulate():
    rng = np.random.default_rng(1)
    z = H.simulate(np.array([0.5, 0.2]), rng.standard_normal(100), rng.standard_normal(500), 0.3, 1234, rng)
    assert len(z) == 1234 and np.isfinite(z).all() and H.is_stationary([0.5, 0.2]) and not H.is_stationary([1.1])
    print(f"OK simulate: n={len(z)} finite, sd={z.std():.3f}")


def test_make_synthetic():
    desc = pd.read_csv(POOL2 / "harmonized" / "_descriptors.csv").set_index("site_id")
    sids = ["lakebed_SP", "nwis_02266200", "nerrs_gtmfmwq"]
    real = {s: D.load_pool_site_v3(POOL2, s) for s in sids}
    part, body = desc["partition"].to_dict(), desc["body_type"].to_dict()
    lines = []
    syn, lg = H.make_synthetic_sites(real, part, body, copies=2, seed=0, log=lines.append)
    assert len(syn) == 6, len(syn)
    for s in syn:
        assert set(s) == {"site_id", "df", "parent", "kind", "partition", "descriptors"}
        assert s["site_id"].startswith("syn_h") and s["parent"] in sids
        assert {"temp_mean", "temp_seasonal_amp", "ts90"} <= set(s["descriptors"])
        assert {"datetime", "do", "temp", "chla_ugl", "salinity"} <= set(s["df"].columns)
        assert np.isfinite(s["df"]["do"]).all() and (s["df"]["do"] >= 0).all() and len(s["df"]) > 100
    assert {"site_id", "cell", "p", "phi_hat", "phi_shrunk", "w", "n_fit_rows"} <= set(lg.columns) and len(lg) == 3
    print("OK make_synthetic_sites:", [(s["site_id"], len(s["df"]), s["partition"]) for s in syn])
    print("\n".join(lines))


if __name__ == "__main__":
    test_fit_ar(); test_shrink(); test_redress_roundtrip(); test_simulate(); test_make_synthetic()
    print("ALL OK")
