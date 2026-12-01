"""Build pretraining pool v2 = pool v1 + a few USGS river sites (temporal-MSSA donors for river targets).

Re-runnable: raw USGS responses are cached in data_build/reference/pool_extension_2026-12-01/ (delete a file to refetch).
Writes: data/pretrain_pool_v2_rivers/ (v1 byte-copied, new rows appended), selection_table.csv, POOL_V2_BEFORE_AFTER.md.
Never writes into data/pretrain_pool_v1. No interpolation anywhere (gap filling is msaug's job, flag-controlled).

    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 codebase/.venv/bin/python data_build/build_pool_v2_rivers.py

Selection rule (plan: scratchpad handoff-plan.md, 2026-12-01):
  candidates = eligible_usgs_river_donors.csv (244 USGS stream sites, >= 730 d run of daily DO+temp, gaps <= 3 d).
  exclude: (v1) already in pool v1; (a) same HUC8 as a target station or Mendota HUC8 07090002; (b) < 50 km from a
  target station; (c) longest gap<=3 run ends before 2010-01-01; (d) provisional share of DO days > 20 %
  (DO_qualifiers column of the csv = whole-record counts of A/P first letters).
  thermal class from Ts90 (0.90 quantile of daily temp over the longest gap<=3 run), harmonize.py cuts.
  pick up to 4 per class in Cool/Warm/Hot (Cold: up to 2 if any), ranked by run_gap3 desc, <= 1 per HUC4, <= 2 per state.
"""
import ast
import io
import math
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "data_build"))
sys.path.insert(0, str(REPO / "model_v3"))
from pool_extension_runlengths import read_rdb, longest_run  # noqa: E402

REF = REPO / "data_build" / "reference" / "pool_extension_2026-12-01"
V1 = REPO / "data" / "pretrain_pool_v1"
V2 = REPO / "data" / "pretrain_pool_v2_rivers"
RES = REPO / "results" / "lab_pc_2026-11-20" / "inputs" / "lab-gpu-results_76a7f4e"
CHECK_DIR = Path("pool2_check")
FETCH_DATE = "2026-12-01"
SITE_URL = "https://waterservices.usgs.gov/nwis/site/?format=rdb&siteOutput=expanded&sites={ids}"
DV_URL = ("https://waterservices.usgs.gov/nwis/dv/?format=rdb&sites={ids}&parameterCd=00060&statCd=00003"
          "&startDT=1990-01-01&endDT=2026-11-30&siteStatus=all")
CAHABA = ["02423130", "02423160", "02423496"]
MENDOTA_HUC8 = "07090002"
CFS_TO_M3S = 0.0283168
COLS = ["date", "do", "chla_ugl", "temp", "tn", "tp", "discharge_m3s", "par", "phyco", "fdom", "chla_rfu"]
MIN_RUN = 730


# ------------------------------------------------------------------ helpers
def thermal_class(ts90):  # copy of data/pretrain_pool_v1/harmonize.py:239 (Cold <4 | Cool <25 | Warm <28 | Hot)
    if pd.isna(ts90):
        return "unknown"
    if ts90 < 4:
        return "Cold"
    if ts90 < 25:
        return "Cool"
    if ts90 < 28:
        return "Warm"
    return "Hot"


def get(url, out):
    if out.exists() and out.stat().st_size > 0:
        return out.read_text()
    for i in range(4):
        try:
            with urllib.request.urlopen(url, timeout=180) as r:
                txt = r.read().decode("utf-8")
            out.write_text(txt)
            return txt
        except Exception as e:  # network hiccup: wait and retry, no workaround beyond that
            print("  fetch retry", i, e)
            time.sleep(5)
    raise SystemExit(f"fetch failed: {url}")


def read_site_rdb(txt):
    lines = [l for l in txt.splitlines() if l and not l.startswith("#")]
    df = pd.read_csv(io.StringIO("\n".join([lines[0]] + lines[2:])), sep="\t", dtype=str)
    return df


def hav_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))


def dv_blocks(path):
    """yield (site, DataFrame) per header block of a USGS dv rdb file (same splitting as read_rdb)."""
    blocks, cur = [], []
    for line in open(path):
        if line.startswith("#"):
            continue
        if line.startswith("agency_cd"):
            cur = [line]
            blocks.append(cur)
        elif cur and not line.startswith("5s"):
            cur.append(line)
    for blk in blocks:
        g = pd.read_csv(io.StringIO("".join(blk)), sep="\t", dtype=str)
        if not g.empty:
            yield g.site_no.iloc[0], g


def series(g, param, keep_qual=True):
    """first non-null across the time series of one parameter; values with qualifier not starting A/P -> NaN."""
    cols = [c for c in g.columns if c.endswith(f"_{param}_00003")]
    val = np.full(len(g), np.nan)
    for c in cols:
        v = pd.to_numeric(g[c], errors="coerce").to_numpy()
        q = g[c + "_cd"].fillna("").str.strip().str[:1].to_numpy() if c + "_cd" in g else np.full(len(g), "")
        if keep_qual:
            v = np.where(np.isin(q, ["A", "P"]), v, np.nan)
        val = np.where(np.isnan(val), v, val)
    return pd.Series(val, index=pd.to_datetime(g.datetime.values, format="%Y-%m-%d"))


def seasonal_amp(temp):  # balanced_sampler.write_cond_descriptors: half peak-to-peak of monthly-mean climatology
    mon = temp.groupby(temp.index.month).mean()
    return (mon.max() - mon.min()) / 2 if mon.notna().any() else np.nan


def fmt(x, nd):
    return "" if pd.isna(x) else repr(round(float(x), nd))


def append_rows(src, dst, rows):
    """dst = byte copy of src with rows (list of str lines) appended; v1 bytes untouched."""
    b = src.read_bytes()
    assert b.endswith(b"\n") and b"\r\n" not in b
    dst.write_bytes(b + "".join(r + "\n" for r in rows).encode())


# ------------------------------------------------------------------ step 1: HUC / site info
def fetch_site_info(ids, tag):
    frames = []
    for i in range(0, len(ids), 100):
        chunk = ids[i:i + 100]
        txt = get(SITE_URL.format(ids=",".join(chunk)), REF / f"site_info_{tag}_{i // 100 + 1}.rdb")
        frames.append(read_site_rdb(txt))
    return pd.concat(frames, ignore_index=True)


def target_ids():
    ids = []
    for t in ("GA", "Ohio"):
        s = pd.read_csv(RES / f"abl_C_satcap_s1337_{t}.csv", usecols=["station"], dtype=str).station.unique().tolist()
        assert len(s) == {"GA": 24, "Ohio": 14}[t], (t, len(s))
        # the csv drops the leading zero of the USGS number: 7 digits -> 8 digits; 8 digits (23362095) -> 9 digits
        ids += [x.zfill(8) if len(x) < 8 else "0" + x for x in s]
    return ids + CAHABA


# ------------------------------------------------------------------ steps 2-3: exclusions + selection
def select():
    cand = pd.read_csv(REF / "eligible_usgs_river_donors.csv", dtype={"site": str})
    tinfo = fetch_site_info(target_ids(), "targets")
    cinfo = fetch_site_info(cand.site.tolist(), "candidates")
    tinfo = tinfo[tinfo.site_tp_cd.notna()]
    assert len(tinfo) == 41, f"expected 41 target stations, site service returned {len(tinfo)}"
    thuc8 = set(tinfo.huc_cd.str[:8]) | {MENDOTA_HUC8}
    tlat = tinfo.dec_lat_va.astype(float).to_numpy()
    tlon = tinfo.dec_long_va.astype(float).to_numpy()
    ci = cinfo.drop_duplicates("site_no").set_index("site_no")
    v1_sites = set(pd.read_csv(V1 / "harmonized" / "_descriptors.csv").site_id)
    # dv series for all candidates (parse once)
    dv = {}
    for p in sorted((REF / "dv").glob("*.rdb")):
        for site, g in dv_blocks(p):
            dv[site] = g
    rows = []
    for _, r in cand.iterrows():
        s = r.site
        why = []
        if f"nwis_{s}" in v1_sites:
            why.append("already in pool v1")
        if s not in ci.index:
            why.append("no site info")
            lat = lon = np.nan
            huc = area = ""
        else:
            lat, lon = float(ci.loc[s, "dec_lat_va"]), float(ci.loc[s, "dec_long_va"])
            huc, area = ci.loc[s, "huc_cd"], ci.loc[s, "drain_area_va"]
            huc = "" if pd.isna(huc) else huc
            area = "" if pd.isna(area) else area
            if huc[:8] in thuc8:
                why.append(f"HUC8 {huc[:8]} shared with target/Mendota")
            d = hav_km(lat, lon, tlat, tlon).min()
            if d < 50:
                why.append(f"{d:.1f} km from a target station (<50)")
        span = r.run_gap3_span.split("..")
        if pd.Timestamp(span[1]) < pd.Timestamp("2010-01-01"):
            why.append(f"run_gap3 ends {span[1]} (<2010)")
        q = ast.literal_eval(r.DO_qualifiers) if isinstance(r.DO_qualifiers, str) else {}
        pshare = q.get("P", 0) / max(sum(q.values()), 1)
        if pshare > 0.2:
            why.append(f"provisional share {100 * pshare:.0f}% (>20%)")
        ts90 = np.nan
        if s in dv:
            t = series(dv[s], "00010")
            t = t[(t.index >= span[0]) & (t.index <= span[1])].dropna()
            ts90 = t.quantile(0.9) if len(t) else np.nan
        rows.append(dict(site=s, name=r.station_nm, state=str(r.state).upper(), lat=lat, lon=lon, huc_cd=huc,
                         drain_area=area, run_gap0=int(r.run_gap0), run_gap3=int(r.run_gap3),
                         span=r.run_gap3_span, ts90=round(ts90, 2) if pd.notna(ts90) else np.nan,
                         **{"class": thermal_class(ts90)}, selected=False, reason="; ".join(why)))
    tab = pd.DataFrame(rows)
    ok = tab[tab.reason == ""].sort_values("run_gap3", ascending=False)
    chosen, huc4, st = [], {}, {}
    for cls, cap in (("Cool", 4), ("Warm", 4), ("Hot", 4), ("Cold", 2)):
        n = 0
        for i, r in ok[ok["class"] == cls].iterrows():
            h4 = r.huc_cd[:4]
            if n >= cap:
                tab.loc[i, "reason"] = f"not selected: class cap {cap} reached"
            elif h4 in huc4:
                tab.loc[i, "reason"] = f"not selected: HUC4 {h4} already has {huc4[h4]}"
            elif st.get(r.state, 0) >= 2:
                tab.loc[i, "reason"] = f"not selected: state {r.state} already has 2"
            else:
                n += 1
                huc4[h4] = r.site
                st[r.state] = st.get(r.state, 0) + 1
                chosen.append(r.site)
                tab.loc[i, "selected"] = True
                tab.loc[i, "reason"] = f"fills {cls}; gap<=3 run {r.run_gap3} d ({r.span})"
    tab["selected"] = tab.site.isin(chosen)
    tab = tab.sort_values(["selected", "run_gap3"], ascending=[False, False])
    tab.to_csv(REF / "selection_table.csv", index=False)
    return tab, chosen, dv


# ------------------------------------------------------------------ step 4: harmonize
def harmonize(chosen, dv):
    txt = get(DV_URL.format(ids=",".join(chosen)), REF / "dv_00060_selected_sites.rdb")
    del txt
    q = {s: g for s, g in dv_blocks(REF / "dv_00060_selected_sites.rdb")}
    out = {}
    for s in chosen:
        g = dv[s]
        do, t = series(g, "00300"), series(g, "00010")
        ex = pd.concat([do, t], axis=1).dropna(how="all")
        idx = pd.date_range(ex.index.min(), ex.index.max(), freq="D")
        df = pd.DataFrame(index=idx)
        df["do"], df["temp"] = do.reindex(idx), t.reindex(idx)
        df["discharge_m3s"] = (series(q[s], "00060").reindex(idx) * CFS_TO_M3S) if s in q else np.nan
        for c in COLS[1:]:
            if c not in df:
                df[c] = np.nan
        df = df[COLS[1:]]
        df.index.name = "date"
        df.reset_index().assign(date=lambda x: x.date.dt.strftime("%Y-%m-%d"))[COLS].to_csv(
            V2 / "harmonized" / f"nwis_{s}.csv", index=False)
        out[s] = df
    return out


# ------------------------------------------------------------------ step 5: descriptors
def descriptors(chosen, tab, frames):
    d_rows, m_rows, s_rows, a_rows = [], [], [], []
    for s in chosen:
        df = frames[s]
        t = df["temp"]
        ts90 = t.quantile(0.9)
        cls = thermal_class(ts90)
        n = len(df)
        da = tab.loc[tab.site == s, "drain_area"].iloc[0]  # USGS drain_area_va, sq mi (same unit as Ohio drain_area_sqmi)
        sid = f"nwis_{s}"
        d_rows.append(",".join([sid, "river", "", str(n), fmt(df.do.notna().mean() * 100, 1), "0.0",
                                fmt(t.notna().mean() * 100, 1), fmt(ts90, 2), fmt(t.mean(), 2), "", "",
                                cls, "unknown", f"river|{cls}"]))
        m_rows.append(",".join([sid, "river", cls.lower(), "", str(n), fmt(df.do.notna().mean() * 100, 1), "0.0",
                                fmt(t.notna().mean() * 100, 1)]))
        base = [sid, fmt(t.mean(), 3), fmt(seasonal_amp(t), 3), "", "river", "" if da == "" else repr(float(da))]
        s_rows.append(",".join(base))
        a_rows.append(",".join(base + ["", "", "", ""]))
    h = V2 / "harmonized"
    append_rows(V1 / "harmonized" / "_descriptors.csv", h / "_descriptors.csv", d_rows)
    append_rows(V1 / "harmonized" / "_manifest.csv", h / "_manifest.csv", m_rows)
    append_rows(V1 / "site_descriptors_pool_v1.csv", V2 / "site_descriptors_pool_v1.csv", s_rows)
    append_rows(V1 / "site_descriptors_pool_v1_arch.csv", V2 / "site_descriptors_pool_v1_arch.csv", a_rows)


# ------------------------------------------------------------------ step 6/7: report
def cell_stats(pool):
    import msaug
    desc = pd.read_csv(pool / "harmonized" / "_descriptors.csv")
    rows = []
    for _, r in desc.iterrows():
        df = pd.read_csv(pool / "harmonized" / f"{r.site_id}.csv", low_memory=False)
        df["datetime"] = pd.to_datetime(df["date"])
        est = r.body_type == "estuary"
        n_both = int((df.do.notna() & df.temp.notna()).sum())
        el = {}
        for g in (0, 3):
            run = msaug.observed_run(df, est, max_gap=g)
            el[g] = int(run is not None and len(run) >= MIN_RUN)
        rows.append(dict(cell=r.partition, site=r.site_id, both=n_both, d0=el[0], d3=el[3]))
    return pd.DataFrame(rows).groupby("cell").agg(n=("site", "count"), days=("both", "sum"),
                                                  d0=("d0", "sum"), d3=("d3", "sum"))


def report(tab, chosen, frames):
    sel = tab[tab.selected].copy()
    L = ["# Pool v2 (river-extended pretraining pool): before / after", "",
         f"Generated by data_build/build_pool_v2_rivers.py, USGS data fetched {FETCH_DATE}. "
         "Focus: more MSSA-eligible river donors for temporal augmentation of river targets (GA 24, Ohio 14, Cahaba 3 stations).",
         "", "## Selected sites", "",
         "Area = USGS HUC4 code + state (no HUC4 name table on disk). Years = first..last day with DO or temp in the harmonized file. "
         "Run = longest run of days with DO+temp observed, gaps <= 3 d (from the csv, before the A/P qualifier filter); "
         "'run after filter' = same, recomputed by msaug.observed_run (max_gap 3, linearly filled in msaug only) on the harmonized file.",
         "",
         "| site | river | state | area (HUC4) | lat, lon | class (run Ts90) | class (full-record Ts90) | years of record | run gap<=3 (d) | run after filter (d) | why |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    import msaug
    for _, r in sel.iterrows():
        df = frames[r.site]
        ex = df.index[df.do.notna() | df.temp.notna()]
        d2 = df.reset_index()
        d2["datetime"] = pd.to_datetime(d2["date"])
        run = msaug.observed_run(d2, False, max_gap=3)
        full_cls = thermal_class(df.temp.quantile(0.9))
        L.append(f"| {r.site} | {r['name'].title()} | {r.state} | HUC4 {r.huc_cd[:4]}, {r.state} | {r.lat:.3f}, {r.lon:.3f} | "
                 f"{r['class']} (Ts90 {r.ts90:.2f}) | {full_cls} | {ex.min().date()}..{ex.max().date()} "
                 f"({(ex.max() - ex.min()).days / 365.25:.1f} y) | {r.run_gap3} | {0 if run is None else len(run)} | "
                 f"fills {r['class']}; run {r.run_gap3} d |")
    L += ["", f"Selection funnel (N sites): candidates {len(tab)}; selected {len(sel)}; "
          f"excluded by a hard rule {int((~tab.selected & ~tab.reason.str.startswith('not selected') & (tab.reason != '')).sum())}; "
          f"eligible but not picked {int(tab.reason.str.startswith('not selected').sum())}. "
          "Per-site reasons: data_build/reference/pool_extension_2026-12-01/selection_table.csv.", "",
          "Excluded counts by rule (a site can hit several):", ""]
    for key in ("already in pool v1", "HUC8", "km from a target", "ends", "provisional share"):
        L.append(f"- {key}: {int(tab.reason.str.contains(key, regex=False).sum())}")
    L += ["", "## Per partition cell, v1 vs v2", "",
          "n = sites; days = sum over sites of days with DO and temp both observed (N days); "
          "donors = sites with an observed run >= 730 d via msaug.observed_run (estuary = body_type 'estuary'), "
          "at gap 0 and gap <= 3 d.", "",
          "| cell | v1 n | v1 days | v1 donors gap0 | v1 donors gap<=3 | v2 n | v2 days | v2 donors gap0 | v2 donors gap<=3 |",
          "|---|---|---|---|---|---|---|---|---|"]
    a, b = cell_stats(V1), cell_stats(V2)
    cells = sorted(set(a.index) | set(b.index))
    z = pd.Series(dict(n=0, days=0, d0=0, d3=0))
    for c in cells:
        x, y = (a.loc[c] if c in a.index else z), (b.loc[c] if c in b.index else z)
        L.append(f"| {c.replace(chr(124), chr(92) + chr(124))} | {int(x.n)} | {int(x.days)} | {int(x.d0)} | {int(x.d3)} | {int(y.n)} | {int(y.days)} | {int(y.d0)} | {int(y.d3)} |")
    t1, t2 = a.sum(), b.sum()
    L.append(f"| **total** | {int(t1.n)} | {int(t1.days)} | {int(t1.d0)} | {int(t1.d3)} | {int(t2.n)} | {int(t2.days)} | {int(t2.d0)} | {int(t2.d3)} |")
    logs = sorted(CHECK_DIR.glob("*.log")) if CHECK_DIR.exists() else []
    if logs:
        L += ["", "## Pretraining windows (1-epoch CPU check, seed 1337 — counts only, not results)", ""]
        for lg in logs:
            L += [f"### {lg.name}", "", "```"]
            for line in lg.read_text(errors="replace").splitlines():
                if "pool balance" in line or "[msaug]" in line or "synthetic" in line.lower() or "Traceback" in line:
                    L.append(line)
            L += ["```", ""]
    (REF / "POOL_V2_BEFORE_AFTER.md").write_text("\n".join(L) + "\n")


def provenance(chosen):
    rev = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    L = ["# pretrain_pool_v2_rivers: provenance", "",
         f"Built {FETCH_DATE} by data_build/build_pool_v2_rivers.py; repo git rev (HEAD at build; working tree had uncommitted changes) {rev}.", "",
         "Pool v1 (data/pretrain_pool_v1, read only) + river sites. Purpose: more MSSA-eligible river donors for temporal augmentation.", "",
         "## Files", "",
         "- harmonized/<every v1 file>: byte copies of data/pretrain_pool_v1/harmonized/ (checked with cmp).",
         "- harmonized/_descriptors.csv, _manifest.csv: v1 bytes + appended rows for the new sites. Manifest `climate` column for new rows = "
         "lower-case thermal class (v1 manifest uses legacy labels warm/temperate/tropical; the model reads _descriptors.csv, not _manifest.csv).",
         "- site_descriptors_pool_v1.csv, site_descriptors_pool_v1_arch.csv: v1 bytes + appended rows (file names kept: run.py looks them up by name). "
         "temp_seasonal_amp = half peak-to-peak of monthly-mean temp (data/pretrain_pool_v1/balanced_sampler.py:write_cond_descriptors). "
         "drain_area = USGS drain_area_va in square miles (v1 pool rows have it empty; run.py does not read drain_area for pool sites).",
         "- target_station_morphology.csv: byte copy.",
         "- harmonized/nwis_<site>.csv (new): USGS NWIS daily values. do = 00300 mean (mg/L), temp = 00010 mean (deg C), "
         "discharge_m3s = 00060 mean (cfs x 0.0283168). Values kept only if qualifier starts with A or P. Daily index first..last day with DO or "
         "temp; missing stays empty (no interpolation).", "",
         "## Sources", "",
         f"- Site info (HUC, coordinates, drainage area), fetched {FETCH_DATE}: {SITE_URL.format(ids='<ids, <=100 per call>')}; "
         "raw: data_build/reference/pool_extension_2026-12-01/site_info_*.rdb",
         f"- DO + temp daily values (fetched earlier on {FETCH_DATE}): data_build/reference/pool_extension_2026-12-01/dv/*.rdb",
         f"- Discharge, fetched {FETCH_DATE}: {DV_URL.format(ids='<selected ids>')}; raw: dv_00060_selected_sites.rdb",
         "- Candidate list + run lengths: eligible_usgs_river_donors.csv, runlengths_candidates.tsv (data_build/pool_extension_runlengths.py)", "",
         "## Selection", "",
         "Rule in the docstring of data_build/build_pool_v2_rivers.py; per-site decision and reason for all 244 candidates: "
         "data_build/reference/pool_extension_2026-12-01/selection_table.csv. Before/after report: POOL_V2_BEFORE_AFTER.md in the same folder.", "",
         "Selected sites (N = %d): %s" % (len(chosen), ", ".join(chosen)), "",
         "run.py reads raw/nerrs/.../sampling_stations.csv through a default argument bound at import, so it still reads the v1 copy "
         "when --pool-dir is given; this folder has no raw/ directory."]
    (V2 / "PROVENANCE.md").write_text("\n".join(L) + "\n")


def main():
    if (V2 / "harmonized").exists():
        shutil.rmtree(V2)  # only the v2 build dir; v1 is never touched
    (V2 / "harmonized").mkdir(parents=True)
    for f in (V1 / "harmonized").iterdir():
        if f.is_file():
            shutil.copyfile(f, V2 / "harmonized" / f.name)
    shutil.copyfile(V1 / "target_station_morphology.csv", V2 / "target_station_morphology.csv")
    tab, chosen, dv = select()
    print(f"selected {len(chosen)}:", chosen)
    frames = harmonize(chosen, dv)
    descriptors(chosen, tab, frames)
    provenance(chosen)
    report(tab, chosen, frames)
    print(tab[tab.selected][["site", "name", "state", "huc_cd", "run_gap3", "ts90", "class"]].to_string(index=False))


if __name__ == "__main__":
    main()
