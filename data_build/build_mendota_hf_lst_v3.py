"""
build_mendota_hf_lst_v3.py  (2026-11-20, Step A of the LST day-boundary sensitivity)
------------------------------------------------------------------------------------
Rebuild Mendota's HF daily panel with the SAME rule as build_all_wq_v3.build_hf_files
(unit remap, sentinel/bounds filter, most-observed depth per variable, daily median),
changing only the day boundary:

    --day utc   date = UTC calendar date          (current rule, build_all_wq_v3.py:308-309)
    --day lst   date = local standard time date   (UTC-6, Madison, no DST)

Memory-safe: streams each Mendota parquet in batches (122M raw rows total); pass 1
counts observations per (variable, depth) to pick the depth, pass 2 keeps only rows at
that depth. `--day utc` must reproduce data/all_wq_v3/ME_HF_wq_v3.csv; that check is
the proof that only the day boundary differs in the lst file.

Outputs (never overwrites the reference panel):
    --day lst -> data/all_wq_v3/ME_HF_wq_v3_lst.csv
    --day utc -> <scratch path given by --out> (validation only)
Source (read-only): ./raw/codebase/knb-lter-ntl.435.1/
"""
import argparse
import gc
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_all_wq_v3 as B  # module-level code only reads Lake_Info.csv / mkdirs data/all_wq_v3

LAKE = "ME"
LST_OFFSET_H = 6  # America/Chicago standard time = UTC-6
COLS = ["datetime", "lake_id", "depth", "variable", "unit", "observation"]


def batches():
    for f in B.hf_files_for(LAKE):
        if not f.exists():
            continue
        for b in pq.ParquetFile(f).iter_batches(batch_size=500_000, columns=COLS):
            x = b.to_pandas()
            x = x[x["lake_id"] == LAKE]
            if len(x):
                yield x


def clean(x):
    x = B.apply_unit_remap(x, LAKE, "HF")
    x = B.apply_sentinel_bounds_filter(x, LAKE, "HF")
    x["depth"] = pd.to_numeric(x["depth"], errors="coerce")
    return x[(x["depth"] >= 0) & x["observation"].notna()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", choices=["utc", "lst"], required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    out = Path(a.out) if a.out else B.V3_DIR / "ME_HF_wq_v3_lst.csv"
    if a.day == "utc" and not a.out:
        sys.exit("--day utc is validation only: pass --out <scratch path>")
    if out.resolve() == (B.V3_DIR / "ME_HF_wq_v3.csv").resolve():
        sys.exit("refusing to overwrite the reference panel")

    # pass 1: per-variable depth counts (same as builder: count of non-null obs at depth >= 0)
    counts, units = Counter(), {}
    for x in batches():
        x = clean(x)
        for (v, d), n in x.groupby(["variable", "depth"]).size().items():
            counts[(v, d)] += int(n)
        for v, u in x.groupby("variable")["unit"].unique().items():
            units.setdefault(v, set()).update(map(str, u))
        del x; gc.collect()
    for v, u in units.items():  # builder asserts one unit per non-chla variable over ALL rows
        if not v.startswith("chla") and len(u) > 1:
            raise ValueError(f"multiple units for {v}: {u}")
    best = {}
    for v in sorted({v for v, _ in counts}):
        dc = pd.Series({d: n for (vv, d), n in counts.items() if vv == v}).sort_index()
        best[v] = dc.idxmax()  # first max over sorted depths, as groupby(...).count().idxmax()
    print("best depth per variable:", best, flush=True)

    # pass 2: rows at the best depth only -> (date, variable, observation)
    keep = []
    for x in batches():
        x = clean(x)
        x = x[x["depth"] == x["variable"].map(best)]
        t = pd.to_datetime(x["datetime"], utc=True).dt.tz_convert(None)
        if a.day == "lst":
            t = t - pd.Timedelta(hours=LST_OFFSET_H)
        keep.append(pd.DataFrame({"date": t.dt.floor("D").values, "variable": pd.Categorical(x["variable"].values, categories=sorted(best)),
                                  "observation": x["observation"].values}))
        del x, t; gc.collect()
    s = pd.concat(keep, ignore_index=True); del keep; gc.collect()

    daily = s.groupby(["date", "variable"], observed=True)["observation"].median().unstack("variable").reset_index()
    daily.columns = [str(c) for c in daily.columns]
    daily.columns.name = None
    daily["datetime"] = pd.to_datetime(daily["date"].dt.date)
    daily["lake_id"] = LAKE
    daily = daily.drop(columns=["date"]).sort_values("datetime").reset_index(drop=True)
    daily = B.add_meta(daily, LAKE)
    daily.to_csv(out, index=False)
    print(f"saved {out} {daily.shape}", flush=True)


if __name__ == "__main__":
    main()
