"""
build_diel_features_v1.py  (2026-11-20, Step 2 decision 2)
-----------------------------------------------------------
Within-day DO / temperature features for the opt-in --diel-features input channels:
    do_max, do_min, do_range, temp_max, temp_min, temp_range   (per site, per LOCAL STANDARD TIME day)
Only days that pass the completeness rule carry values; every other day is absent (-> NaN, mask 0).

Pool sites (24): from the diel tables of scripts/lab_cpu_2026-11-20.py diel (rule: expected readings/day =
  median observed readings/day of that series in the same calendar month YYYY-MM; keep days >= 80 %),
  data_build/reference/diel_rule_test_2026-11-20/monthly_median_rule/<site>_daily.csv.
Targets: from each target's own raw sub-daily readings. Rule for targets (nothing fit on test):
  expected readings/day = median observed readings/day over TRAIN-period days of the same month-of-year
  (fallback: all train days); keep days >= 80 % of it. Train period = days before the earliest input day
  of the first protocol-v1 test window (run.test_period_bounds with the BASE settings).
  GA: PGSTNN figshare 15-min xlsx (read-only), US/Eastern wall clock -> UTC-5.
  Ohio, Cahaba: NWIS IV (data_build/reference/nwis_iv_ohio_cahaba_2026-11-19), tz_cd -> EST / CST.
  Mendota: LakeBeD HF parquet (read-only, Mac only), depth 1.0 m (the ME_HF builder's depth), UTC -> UTC-6.
  Tolo: no sub-daily data -> no file (channels stay NaN).
Each feature at day t is computed from day t's readings only.
Output: data/diel_features_v1/<key>.csv with columns date, station, <6 features>; key = pool site id or
target name. Memory: one file / site at a time.
"""
import gc
import glob
import gzip
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ONEDRIVE = Path(".")
POOL_DIEL = ONEDRIVE / "data_build/reference/diel_rule_test_2026-11-20/monthly_median_rule"
GA_XLSX = Path("./raw/PGSTNNcode&data/River monitoring data/original data")
NWIS_IV = ONEDRIVE / "data_build/reference/nwis_iv_ohio_cahaba_2026-11-19"
LAKEBED_HF = Path("./raw/codebase/knb-lter-ntl.435.1/LakeBeD-US 2024-12-02/HighFrequency")
OUT = REPO / "data" / "diel_features_v1"
FEATS = ["do_max", "do_min", "do_range", "temp_max", "temp_min", "temp_range"]
OHIO = ["03098600", "03099500", "03145483", "03219500", "03220510", "03228039", "03230427", "04183500",
        "04188496", "04193500", "04199000", "04199500", "04208000", "04212100"]
CAHABA = ["02423130", "02423160", "02423380", "02423496"]


def norm(s):
    return str(s).strip().lstrip("0")


def target_daily(t_lst, v, train_end):
    """t_lst: LST timestamps, v: values -> DataFrame(date, max, min, range) for passing days."""
    s = pd.DataFrame({"t": pd.DatetimeIndex(t_lst), "v": np.asarray(v, float)}).dropna()
    s = s[s.v >= 0].drop_duplicates("t")
    s["date"] = s.t.dt.floor("D")
    g = s.groupby("date").v
    d = pd.DataFrame({"n": g.size(), "max": g.max(), "min": g.min()})
    tr = d[d.index < train_end]
    if tr.empty:   # no train-period readings -> expected count undefined without test data -> no features
        return d.iloc[0:0].assign(range=np.nan)
    by_m = tr.groupby(tr.index.month).n.median()
    exp = np.array([by_m.get(m, tr.n.median()) for m in d.index.month], float)
    d = d[d.n >= 0.8 * exp]
    d["range"] = d["max"] - d["min"]
    return d


def write(key, frames):
    f = pd.concat(frames, ignore_index=True).sort_values(["station", "date"])
    f["date"] = pd.to_datetime(f["date"]).dt.strftime("%Y-%m-%d")
    f[["date", "station"] + FEATS].to_csv(OUT / f"{key}.csv", index=False)
    print(f"{key}: {len(f)} station-days with any feature, stations={f.station.nunique()}, "
          f"{f.date.min()}..{f.date.max()}", flush=True)


def combine(st, do_d, te_d):
    a = do_d.rename(columns={"max": "do_max", "min": "do_min", "range": "do_range"})[["do_max", "do_min", "do_range"]]
    b = te_d.rename(columns={"max": "temp_max", "min": "temp_min", "range": "temp_range"})[["temp_max", "temp_min", "temp_range"]]
    f = a.join(b, how="outer").reset_index().rename(columns={"index": "date"})
    f["station"] = st
    return f


def pool():
    for p in sorted(POOL_DIEL.glob("*_daily.csv")):
        key = p.name[:-len("_daily.csv")]
        d = pd.read_csv(p, parse_dates=["date"])
        d = d[d.pass80]
        parts = {v: d[d["var"] == v].set_index("date")[["max", "min", "range"]] for v in ("do", "temp")}
        write(key, [combine("SITE0", parts["do"], parts["temp"])])


def train_ends():
    sys.path.insert(0, str(REPO / "model_v3"))
    import data as D
    import run as R

    class A:  # BASE settings that shape windows
        impute, missing, window, target_mode, horizons_list = "linear", "d9", "days", "point", [1, 3, 5, 7, 14]
    out = {}
    for name, start in (("GA", None), ("Ohio", None), ("Cahaba", None), ("Mendota", "2016-01-01")):
        df, scol, _ = R.TARGET_LOADERS[name](REPO / "data" / "all_wq_v3")
        if start:
            df = df[df["datetime"] >= pd.Timestamp(start, tz=df["datetime"].dt.tz)].reset_index(drop=True)
        first, _ = R.test_period_bounds(df, scol, A, 365)
        out[name] = (pd.Timestamp(first).tz_localize(None) if pd.Timestamp(first).tz else pd.Timestamp(first)) \
            - pd.Timedelta(days=D.LOOKBACK - 1)
        print(f"{name}: train period = days before {out[name].date()}", flush=True)
    return out


def ga(end):
    frames = []
    for f in sorted(GA_XLSX.glob("2*.xlsx")):
        d = pd.read_excel(f, usecols=["datetime", "DO", "TEMP"])
        t = pd.to_datetime(d["datetime"]).dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT")
        t = t.dt.tz_convert("Etc/GMT+5").dt.tz_localize(None)
        m = t.notna()
        frames.append(combine(norm(f.stem), target_daily(t[m], d.DO[m], end), target_daily(t[m], d.TEMP[m], end)))
        del d
        gc.collect()
    write("GA", frames)


def nwis(key, sites, end):
    frames = []
    for s in sites:
        parts = []
        for f in sorted(NWIS_IV.glob(f"iv_{s}_*.rdb.gz")):
            d = pd.read_csv(io.StringIO(gzip.open(f, "rt").read()), sep="\t", comment="#", low_memory=False)
            if len(d) < 2 or "tz_cd" not in d.columns:   # empty year / no-data response
                continue
            d = d.iloc[1:]
            col = lambda code: next((c for c in d.columns if c.endswith(code)), None)
            parts.append(pd.DataFrame({"dt": pd.to_datetime(d.datetime), "tzc": d["tz_cd"],
                                       "do": pd.to_numeric(d[col("_00300")], errors="coerce") if col("_00300") else np.nan,
                                       "temp": pd.to_numeric(d[col("_00010")], errors="coerce") if col("_00010") else np.nan}))
        if not parts:
            continue
        x = pd.concat(parts).drop_duplicates(["dt", "tzc"])
        t = x["dt"] - pd.to_timedelta(x["tzc"].str.endswith("DT").astype(int), unit="h")
        frames.append(combine(norm(s), target_daily(t, x["do"], end), target_daily(t, x["temp"], end)))
    write(key, frames)


def mendota(end):
    import pyarrow.parquet as pq
    keep = {"do": [], "temp": []}
    for f in sorted(LAKEBED_HF.glob("Mendota_*.parquet")):
        for b in pq.ParquetFile(f).iter_batches(batch_size=500_000, columns=["datetime", "depth", "variable", "observation"]):
            x = b.to_pandas(strings_to_categorical=True)
            x = x[x.variable.isin(["do", "temp"])]
            x = x[pd.to_numeric(x.depth.astype(str), errors="coerce") == 1.0]
            for v in ("do", "temp"):
                y = x[x.variable == v]
                if len(y):
                    keep[v].append(pd.DataFrame({"t": pd.to_datetime(y.datetime, utc=True).dt.tz_localize(None)
                                                 - pd.Timedelta(hours=6), "v": y.observation.values}))
        gc.collect()
    dd = {v: pd.concat(p) for v, p in keep.items()}
    dd = {v: d[(d.v > -99) & (d.v < (40 if v == "do" else 45))] for v, d in dd.items()}  # builder sentinel/bounds
    write("Mendota", [combine("SITE0", target_daily(dd["do"].t, dd["do"].v, end), target_daily(dd["temp"].t, dd["temp"].v, end))])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    only = sys.argv[1:]
    if not only:
        pool()
    ends = train_ends()
    if not only:
        ga(ends["GA"])
    if only and "GA" in only:
        ga(ends["GA"])
    if not only or "Ohio" in only:
        nwis("Ohio", OHIO, ends["Ohio"])
    if not only or "Cahaba" in only:
        nwis("Cahaba", CAHABA, ends["Cahaba"])
    if not only or "Mendota" in only:
        mendota(ends["Mendota"])
