"""
extract_lakebed_pool_subdaily.py  (2026-11-20, Mac only: needs the read-only LakeBeD parquet)
---------------------------------------------------------------------------------------------
Sub-daily DO and temperature for the 6 LakeBeD pool lakes (BARC, SUGG, CRAM, PRLA, GL4, SP), so the
lab PC can run the diel extraction (scripts/lab_cpu_2026-11-20.py) without the 20 GB LakeBeD tree.

Rows kept: lake, variable in {do, temp}, depth == the most-observed depth for that variable
(data_build/reference/step0a_sampling_2026-11-19/step0a_lakebed_native_step.csv, same rule as
build_lakebed_wq_v1.py:183-193), sentinel and physical-bounds filter as build_all_wq_v3.py.
Raw observed readings only; nothing is aggregated or filled. Timestamps stay UTC.
Streams each parquet file in batches (memory). Output:
  results/lab_pc_2026-11-20/inputs/lakebed_pool_subdaily/<LAKE>_<var>.csv.gz  (datetime_utc, value)
Source (read-only): ./raw/codebase/knb-lter-ntl.435.1/LakeBeD-US 2024-12-02/HighFrequency
"""
import gc
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "data_build"))
import build_all_wq_v3 as B  # SENTINELS / BOUNDS_LO / BOUNDS_HI

LAKES = ["BARC", "SUGG", "CRAM", "PRLA", "GL4", "SP"]
BEST = pd.read_csv(REPO / "data_build/reference/step0a_sampling_2026-11-19/step0a_lakebed_native_step.csv")
BEST = BEST.drop_duplicates(["lake_id", "variable"]).set_index(["lake_id", "variable"]).depth_m
OUT = REPO / "results/lab_pc_2026-11-20/inputs/lakebed_pool_subdaily"
OUT.mkdir(parents=True, exist_ok=True)
FILES = sorted(f for f in B.HF_DIR.glob("*.parquet") if "Mendota" not in f.name)

for lake in LAKES:
    parts = {"do": [], "temp": []}
    for f in FILES:
        for b in pq.ParquetFile(f).iter_batches(batch_size=500_000,
                                                columns=["datetime", "lake_id", "depth", "variable", "observation"]):
            x = b.to_pandas(strings_to_categorical=True)
            x = x[(x.lake_id == lake) & x.variable.isin(["do", "temp"])]
            if x.empty:
                continue
            x = x.assign(depth=pd.to_numeric(x.depth.astype(str), errors="coerce"),
                         variable=x.variable.astype(str))
            for v in ("do", "temp"):
                y = x[(x.variable == v) & (x.depth == BEST[(lake, v)])].dropna(subset=["observation"])
                y = y[~y.observation.isin(B.SENTINELS) & (y.observation >= B.BOUNDS_LO[v]) & (y.observation <= B.BOUNDS_HI[v])]
                if len(y):
                    parts[v].append(pd.DataFrame({"datetime_utc": pd.to_datetime(y.datetime, utc=True).dt.tz_localize(None),
                                                  "value": y.observation.values}))
            del x
        gc.collect()
    for v, p in parts.items():
        d = pd.concat(p).drop_duplicates("datetime_utc").sort_values("datetime_utc")
        d.to_csv(OUT / f"{lake}_{v}.csv.gz", index=False)
        print(lake, v, f"depth={BEST[(lake, v)]}", len(d), d.datetime_utc.min(), d.datetime_utc.max(), flush=True)
    del parts
    gc.collect()
