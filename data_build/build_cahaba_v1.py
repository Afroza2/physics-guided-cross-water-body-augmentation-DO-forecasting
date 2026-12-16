"""Cahaba River daily panel from USGS NWIS, Ohio_wq_v3 column layout.
Usage (repo root): python data_build/build_cahaba_v1.py
Writes data/cahaba_v1/Cahaba_wq_v3.csv and SOURCE.md. Daily means: USGS daily values where
published, otherwise the mean of instantaneous values for days with at least 48 readings.
Station ids have no leading zero, as in the Ohio panel."""
import json
import time
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "cahaba_v1"
START, END = "2017-01-01", "2026-11-04"
# main stem, upstream to downstream. Helena 02423555 and West Blocton 02423647 left out: DO only May-Aug 2019 online.
SITES = ["02423130", "02423160", "02423380", "02423496"]
PARAMS = {"00300": "do", "00010": "temp", "00060": "discharge_cfs", "00095": "EC", "00400": "PH"}
BASE = "https://waterservices.usgs.gov/nwis"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "do-forecasting-data-build"})
    for attempt in range(4):
        try:
            return urllib.request.urlopen(req, timeout=180).read()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(5)


def series(payload, stat=None):
    """{column: DataFrame(time, value, provisional)}; the first method with data per parameter."""
    out = {}
    for t in json.loads(payload)["value"]["timeSeries"]:
        col = PARAMS[t["variable"]["variableCode"][0]["value"]]
        nodata = t["variable"]["noDataValue"]
        code = t["variable"]["options"]["option"][0].get("optionCode")
        if stat and code != stat:
            continue
        for block in t["values"]:
            rows = [(v["dateTime"], float(v["value"]), "P" in v.get("qualifiers", [])) for v in block["value"]
                    if float(v["value"]) != nodata]
            if rows and col not in out:
                out[col] = pd.DataFrame(rows, columns=["time", "value", "prov"])
    return out


def daily_values(site):
    p = ",".join(PARAMS)
    s = series(get(f"{BASE}/dv/?format=json&sites={site}&parameterCd={p}&startDT={START}&endDT={END}&siteStatus=all"), "00003")
    return {c: d.assign(day=pd.to_datetime(d.time.str[:10])).set_index("day") for c, d in s.items()}


def instantaneous(site):
    parts = {}
    for y in range(int(START[:4]), int(END[:4]) + 1):
        e = min(f"{y}-12-31", END)
        p = ",".join(PARAMS)
        for c, d in series(get(f"{BASE}/iv/?format=json&sites={site}&parameterCd={p}&startDT={y}-01-01&endDT={e}&siteStatus=all")).items():
            parts.setdefault(c, []).append(d)
    res = {}
    for c, ds in parts.items():
        d = pd.concat(ds)
        d["day"] = pd.to_datetime(d.time.str[:10])
        g = d.groupby("day").agg(value=("value", "mean"), n=("value", "size"), prov=("prov", "max"))
        res[c] = g[g.n >= 48]
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    info = get(f"{BASE}/site/?format=rdb&sites={','.join(SITES)}&siteOutput=expanded&siteStatus=all").decode()
    lines = [l for l in info.splitlines() if not l.startswith("#")]
    meta = pd.DataFrame([l.split("\t") for l in lines[2:]], columns=lines[0].split("\t")).set_index("site_no")
    frames, notes = [], []
    for site in SITES:
        dv = daily_values(site)
        src = "dv"
        if "do" not in dv:
            iv = instantaneous(site)
            dv = {**iv, **{k: v for k, v in dv.items() if k == "discharge_cfs"}}
            src = "iv mean + dv discharge"
        idx = pd.date_range(START, END, freq="D")
        f = pd.DataFrame({c: dv[c].value.groupby(level=0).first().reindex(idx) for c in dv}, index=idx)
        for c in PARAMS.values():
            if c not in f:
                f[c] = float("nan")
        prov = dv["do"].prov.groupby(level=0).max().reindex(idx).fillna(False).astype(bool) if "do" in dv else False
        m = meta.loc[site]
        f = f.assign(datetime=idx, station_id=site.lstrip("0"), lat=float(m.dec_lat_va), lon=float(m.dec_long_va),
                     drain_area_sqmi=pd.to_numeric(m.drain_area_va, errors="coerce"), do_provisional=prov)
        f["discharge_m3s"] = f.discharge_cfs * 0.0283168
        f = f[f[["do", "temp", "discharge_cfs", "EC", "PH"]].notna().any(axis=1)]
        frames.append(f[["datetime", "station_id", "do", "temp", "discharge_cfs", "EC", "PH", "lat", "lon",
                         "drain_area_sqmi", "discharge_m3s", "do_provisional"]])
        d = f.dropna(subset=["do"])
        notes.append(f"| {site} | {m.station_nm} | {src} | {len(d)} | {d.datetime.min().date()} | {d.datetime.max().date()} | {int(d.do_provisional.sum())} |")
        print(notes[-1], flush=True)
    pd.concat(frames).to_csv(OUT / "Cahaba_wq_v3.csv", index=False)
    (OUT / "SOURCE.md").write_text(
        f"# Cahaba River daily panel\n\nBuilt {date.today()} by `data_build/build_cahaba_v1.py` from USGS NWIS ({BASE}).\n"
        f"Period {START} to {END}. Parameters: DO 00300, temperature 00010, discharge 00060, conductance 00095, pH 00400.\n\n"
        "| site | name | source | DO days | first | last | provisional DO days |\n|---|---|---|---|---|---|---|\n"
        + "\n".join(notes) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
