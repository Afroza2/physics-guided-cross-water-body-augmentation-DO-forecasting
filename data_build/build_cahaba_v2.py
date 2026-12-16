"""Cahaba River daily panel v2: the 4 USGS daily-value (dv) stations of v1 (rows copied unchanged) plus Helena 02423555
and West Blocton 02423647, which USGS publishes only as instantaneous values (IV), turned into daily means.

    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 codebase/.venv/bin/python data_build/build_cahaba_v2.py

1. Fetch USGS IV (DO 00300, temperature 00010, discharge 00060), per site and year, 2017-01-01..2026-11-30. Raw responses are
   cached gzipped in data_build/reference/cahaba_v2_2026-12-03/ (delete a file to refetch); the URLs go to query.txt.
2. Calibrate the valid-day rule: for the 4 dv stations, daily means from IV under several minimum shares of the day's
   expected readings are compared with the dv values already in data/cahaba_v1/Cahaba_wq_v3.csv. The expected number of
   readings per day is 1440 / (median reading interval of that site, parameter and year), so hourly sensors are not penalised.
   The threshold with the best F1 of day presence (DO and temperature pooled) is chosen; ties go to the lower MAE.
3. Write data/cahaba_v2/Cahaba_wq_v3.csv and SOURCE.md. data/cahaba_v1 is never written.
A reading counts only if its USGS qualifier starts with A (approved) or P (provisional). Days are local calendar days as
stamped by USGS (the dateTime string, local clock).
"""
import gzip
import io
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
REFDIR = REPO / "data_build" / "reference" / "cahaba_v2_2026-12-03"
V1 = REPO / "data" / "cahaba_v1" / "Cahaba_wq_v3.csv"
OUT = REPO / "data" / "cahaba_v2"
SITES = ["02423130", "02423160", "02423380", "02423496", "02423555", "02423647"]
DV_SITES = ["02423130", "02423160", "02423380", "02423496"]
NEW_SITES = ["02423555", "02423647"]
PARAMS = {"00300": "do", "00010": "temp", "00060": "discharge_cfs"}
START_YEAR, END_DATE = 2017, "2026-11-30"
PANEL_START, PANEL_END = "2017-01-01", "2026-11-04"   # same day grid as v1
THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
IV = "https://waterservices.usgs.gov/nwis/iv/?format=json&sites={site}&parameterCd=00300,00010,00060&startDT={y}-01-01&endDT={e}"
SITE_INFO = "https://waterservices.usgs.gov/nwis/site/?format=rdb&sites={ids}&siteOutput=expanded&siteStatus=all"
COLS = ["datetime", "station_id", "do", "temp", "discharge_cfs", "EC", "PH", "lat", "lon", "drain_area_sqmi", "discharge_m3s", "do_provisional"]


def fetch(url, out):
    if out.exists() and out.stat().st_size > 0:
        return
    for i in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "do-forecasting-data-build", "Accept-Encoding": "gzip"})
            with urllib.request.urlopen(req, timeout=300) as r:   # waterservices.usgs.gov answers 301 -> nwis.waterservices.usgs.gov; urllib follows it
                raw = r.read()
                if r.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
            out.write_bytes(gzip.compress(raw) if out.suffix == ".gz" else raw)
            return
        except Exception as e:
            print(f"  fetch retry {i} {out.name}: {e}", flush=True)
            time.sleep(10)
    raise SystemExit(f"fetch failed: {url}")


def fetch_all():
    REFDIR.mkdir(parents=True, exist_ok=True)
    jobs, lines = [], []
    for s in SITES:
        for y in range(START_YEAR, int(END_DATE[:4]) + 1):
            e = END_DATE if y == int(END_DATE[:4]) else f"{y}-12-31"
            url = IV.format(site=s, y=y, e=e)
            jobs.append((url, REFDIR / f"iv_{s}_{y}.json.gz"))
            lines.append(f"{date.today()}  {url}   -> {jobs[-1][1].name}")
    info_url = SITE_INFO.format(ids=",".join(SITES))
    lines.append(f"{date.today()}  {info_url}   -> site_info.rdb")
    (REFDIR / "query.txt").write_text(
        "USGS NWIS instantaneous values, one request per site and year. waterservices.usgs.gov answers 301 to "
        "nwis.waterservices.usgs.gov (followed).\nFetch date " + str(date.today()) + "\n" + "\n".join(lines) + "\n")
    fetch(info_url, REFDIR / "site_info.rdb")
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda j: fetch(*j), jobs))
    print(f"[CAHABA v2] Raw IV responses: {len(jobs)} files in {REFDIR.relative_to(REPO)} (gzipped, one per site and year); queries in query.txt.")


def read_iv(site):
    """{col: DataFrame(day, ts, value, prov)} with A / P readings only; local day from the dateTime string."""
    parts = {c: [] for c in PARAMS.values()}
    for y in range(START_YEAR, int(END_DATE[:4]) + 1):
        d = json.loads(gzip.decompress((REFDIR / f"iv_{site}_{y}.json.gz").read_bytes()))
        for t in d["value"]["timeSeries"]:
            col = PARAMS[t["variable"]["variableCode"][0]["value"]]
            nodata = float(t["variable"]["noDataValue"])
            for block in t["values"]:
                rows = [(v["dateTime"], float(v["value"]), v["qualifiers"][0][0] if v.get("qualifiers") else "")
                        for v in block["value"]]
                parts[col].append(pd.DataFrame(rows, columns=["t", "value", "q"]).query("value != @nodata and q in ['A', 'P']"))
    out = {}
    for c, ps in parts.items():
        d = pd.concat(ps) if ps else pd.DataFrame(columns=["t", "value", "q"])
        d = d.drop_duplicates("t")   # overlapping series (several methods) count a timestamp once
        d["day"] = pd.to_datetime(d.t.str[:10])
        d["year"] = d.day.dt.year
        d["prov"] = d.q == "P"
        out[c] = d
    return out


def expected_per_day(d):
    """Expected readings per day for each year: 1440 / median interval (minutes) of that year's timestamps."""
    exp = {}
    for y, g in d.groupby("year"):
        ts = pd.to_datetime(g.t.str[:19]).sort_values()
        dif = ts.diff().dt.total_seconds().div(60).dropna()
        dif = dif[dif > 0]
        exp[y] = max(1.0, 1440 / max(1.0, round(float(dif.median())))) if len(dif) else 96.0
    return exp


def daily(d, thr, exp):
    """Daily mean for days with >= thr * expected readings. Returns DataFrame(value, n, prov) indexed by day."""
    if d.empty:
        return pd.DataFrame(columns=["value", "n", "prov"])
    g = d.groupby("day").agg(value=("value", "mean"), n=("value", "size"), prov=("prov", "max"), year=("year", "first"))
    need = g.year.map(lambda y: thr * exp.get(y, 96.0))
    return g[g.n >= need - 1e-9][["value", "n", "prov"]]


def f1(pres_dv, pres_iv):
    tp, fp, fn = (pres_dv & pres_iv).sum(), (~pres_dv & pres_iv).sum(), (pres_dv & ~pres_iv).sum()
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def main():
    fetch_all()
    v1 = pd.read_csv(V1, dtype={"station_id": str})
    v1["datetime"] = pd.to_datetime(v1.datetime)
    idx = pd.date_range(PANEL_START, PANEL_END, freq="D")
    iv = {s: read_iv(s) for s in SITES}
    exp = {s: {c: expected_per_day(iv[s][c]) for c in PARAMS.values() if not iv[s][c].empty} for s in SITES}
    print("[CAHABA v2] Expected readings per day (1440 / median interval, by year) so a coverage share means the same for 15-min and hourly sensors:")
    for s in SITES:
        print(f"  {s}: " + "; ".join(f"{c} " + ",".join(f"{y}:{v:.0f}" for y, v in sorted(e.items())) for c, e in exp[s].items()))
    # ---- calibration against USGS dv at the 4 dv stations
    rows = []
    for thr in THRESHOLDS:
        agg = {}
        for var in ("do", "temp"):
            diffs, n_match, f1s, npres_iv, npres_dv = [], 0, [], 0, 0
            pd_all, pi_all = [], []
            for s in DV_SITES:
                ref = v1[v1.station_id == s.lstrip("0")].set_index("datetime")[var].reindex(idx)
                dvd = daily(iv[s][var], thr, exp[s].get(var, {}))["value"].reindex(idx)
                pd_all.append(ref.notna().to_numpy())
                pi_all.append(dvd.notna().to_numpy())
                both = ref.notna() & dvd.notna()
                diffs.append((dvd[both] - ref[both]).abs().to_numpy())
                n_match += int(both.sum())
            diffs = np.concatenate(diffs)
            agg[var] = dict(mae=diffs.mean(), n=n_match, f1=f1(np.concatenate(pd_all), np.concatenate(pi_all)),
                            n_dv=int(np.concatenate(pd_all).sum()), n_iv=int(np.concatenate(pi_all).sum()))
        rows.append(dict(thr=thr, f1_do=agg["do"]["f1"], f1_temp=agg["temp"]["f1"], f1_mean=(agg["do"]["f1"] + agg["temp"]["f1"]) / 2,
                         mae_do=agg["do"]["mae"], mae_temp=agg["temp"]["mae"], n_do=agg["do"]["n"], n_temp=agg["temp"]["n"],
                         days_iv_do=agg["do"]["n_iv"], days_dv_do=agg["do"]["n_dv"]))
    cal = pd.DataFrame(rows)
    best = cal.assign(f=cal.f1_mean.round(3)).sort_values(["f", "mae_do"], ascending=[False, True]).iloc[0]
    thr = float(best.thr)
    print("\n[CAHABA v2] Calibration of the valid-day rule at the 4 stations that have both USGS daily values (dv) and IV.")
    print("[CAHABA v2] threshold = minimum share of the day's expected readings; MAE = |IV daily mean - USGS dv| over days present in both;")
    print("[CAHABA v2] F1 = agreement of 'day has a value' between IV rule and dv (DO and temperature separately, then mean).")
    print(cal.round({"f1_do": 3, "f1_temp": 3, "f1_mean": 3, "mae_do": 4, "mae_temp": 4}).to_string(index=False))
    print(f"[CAHABA v2] Chosen threshold: {thr} (best mean F1 {best.f1_mean:.3f}; DO MAE {best.mae_do:.4f} mg/L over {int(best.n_do)} matched days; "
          f"temperature MAE {best.mae_temp:.4f} degC over {int(best.n_temp)} days). USGS dv has {int(best.days_dv_do)} DO days at these 4 stations; the rule gives {int(best.days_iv_do)}.")
    cal.to_csv(REFDIR / "calibration_table.csv", index=False)
    # ---- build panel
    meta = pd.read_csv(io.StringIO("\n".join(l for l in (REFDIR / "site_info.rdb").read_text().splitlines() if not l.startswith("#"))),
                       sep="\t", dtype=str).iloc[1:].set_index("site_no")
    frames, notes = [], []
    for s in NEW_SITES:
        cols = {}
        for var in PARAMS.values():
            dd = daily(iv[s][var], thr, exp[s].get(var, {}))
            cols[var] = dd["value"].reindex(idx)
            if var == "do":
                prov = dd["prov"].reindex(idx).fillna(False).astype(bool)
        f = pd.DataFrame(cols, index=idx)
        m = meta.loc[s]
        f = f.assign(datetime=idx, station_id=s.lstrip("0"), EC=np.nan, PH=np.nan, lat=float(m.dec_lat_va), lon=float(m.dec_long_va),
                     drain_area_sqmi=pd.to_numeric(m.drain_area_va, errors="coerce"), do_provisional=prov)
        f["discharge_m3s"] = f.discharge_cfs * 0.0283168
        f = f[f[["do", "temp", "discharge_cfs"]].notna().any(axis=1)][COLS]
        frames.append(f)
        n_any = {t: daily(iv[s][c], 0.0, exp[s].get(c, {})).shape[0] for t, c in (("do", "do"),)}
        d = f.dropna(subset=["do"])
        # days gained: days with DO under the chosen rule vs the old v1 rule (>= 48 readings) which needs 15-min data
        old = daily(iv[s]["do"], 48 / 96, {y: 96.0 for y in range(2017, 2027)}).reindex(idx)["value"].notna().sum() if not iv[s]["do"].empty else 0
        notes.append(f"| {s} | {m.station_nm} | IV daily mean, share >= {thr} | {len(d)} | {d.datetime.min().date()} | {d.datetime.max().date()} | {int(d.do_provisional.sum())} | {int(f.temp.notna().sum())} | {old} |")
        print(f"[CAHABA v2] {s} {m.station_nm}: {len(d)} DO days ({d.datetime.min().date()} .. {d.datetime.max().date()}), {int(f.temp.notna().sum())} temperature days, "
              f"{int(f.discharge_cfs.notna().sum())} discharge days. v1 rule (>= 48 readings/day, assumes 15-min sensors) would give {old} DO days: +{len(d) - old} days gained.")
    new = pd.concat(frames, ignore_index=True)[COLS]
    OUT.mkdir(parents=True, exist_ok=True)
    v1_lines = V1.read_text().splitlines()
    assert v1_lines[0] == ",".join(COLS)
    # v1 rows are copied as raw text lines (re-serialising floats would change digits); new rows are appended
    (OUT / "Cahaba_wq_v3.csv").write_text("\n".join(v1_lines) + "\n" + new.to_csv(index=False, header=False), encoding="utf-8")
    panel = pd.read_csv(OUT / "Cahaba_wq_v3.csv", dtype={"station_id": str})
    # verify the copied v1 rows are byte-identical after sorting
    a = pd.read_csv(V1, dtype=str).sort_values(["station_id", "datetime"]).reset_index(drop=True)
    b = pd.read_csv(OUT / "Cahaba_wq_v3.csv", dtype=str)
    b = b[b.station_id.isin(a.station_id.unique())].sort_values(["station_id", "datetime"]).reset_index(drop=True)
    same = a.equals(b)
    la = sorted((V1.read_text().splitlines())[1:])
    lb = sorted(l for l in (OUT / "Cahaba_wq_v3.csv").read_text().splitlines()[1:] if l.split(",")[1] in set(a.station_id))
    print(f"[CAHABA v2] Verification: the {len(a)} v1 rows of the 4 dv stations in v2 are {'identical' if same and la == lb else 'DIFFERENT'} "
          f"(as parsed strings and as raw text lines, after sorting). v2 total rows {len(panel)}.")
    (OUT / "SOURCE.md").write_text(f"""# Cahaba River daily panel v2

Built {date.today()} by `data_build/build_cahaba_v2.py`. data/cahaba_v1 is untouched.

- Stations 02423130, 02423160, 02423380, 02423496: rows copied unchanged from data/cahaba_v1/Cahaba_wq_v3.csv (USGS daily values; checked identical after sorting).
- Stations 02423555 (Helena) and 02423647 (West Blocton): USGS publishes no daily values for DO or temperature, only instantaneous values. Daily means of IV DO (00300), temperature (00010) and discharge (00060), A and P qualifiers only, local calendar day as stamped, kept for days with at least {thr} of that day's expected readings (expected = 1440 / median reading interval of the site, parameter and year). EC and PH are NaN. do_provisional = any provisional DO reading that day. Same day grid as v1 ({PANEL_START} .. {PANEL_END}); rows kept if DO, temperature or discharge exists.
- Raw IV responses (gzipped JSON, per site and year, fetched {date.today()}), query list and site info: data_build/reference/cahaba_v2_2026-12-03/ (query.txt, iv_<site>_<year>.json.gz, site_info.rdb).

## Valid-day rule calibration (against USGS dv at the 4 dv stations; calibration_table.csv in the reference folder)
Threshold = minimum share of the day's expected readings. MAE over days present in both; F1 = agreement of day presence.

```
{cal.round({"f1_do": 3, "f1_temp": 3, "f1_mean": 3, "mae_do": 4, "mae_temp": 4}).to_string(index=False)}
```
Chosen: {thr} (best mean F1 {best.f1_mean:.3f}, ties to lower DO MAE). DO MAE {best.mae_do:.4f} mg/L over {int(best.n_do)} days, temperature MAE {best.mae_temp:.4f} degC over {int(best.n_temp)} days.

## New stations
| site | name | source | DO days | first | last | provisional DO days | temp days | DO days under the v1 rule (48 readings) |
|---|---|---|---|---|---|---|---|---|
""" + "\n".join(notes) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
