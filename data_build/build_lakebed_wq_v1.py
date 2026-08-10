"""
build_lakebed_wq_v1.py
----------------------
For each of the 21 LakeBeD lakes:
  - Build LF wide-format CSV (raw sampling dates, all LF variables)
  - Build HF daily wide-format CSV (daily aggregated, surface depth per variable)
  - Add lake metadata columns: lat, lon, elevation_m, area_ha, mean_depth_m, max_depth_m
  - NO ERA5 columns

Output folder: lakebed_wq_v1/
  {lake_id}_LF_wq_v1.csv   — low-frequency data
  {lake_id}_HF_wq_v1.csv   — high-frequency daily data (where HF exists)
"""

import pyarrow.parquet as pq
import pandas as pd
import numpy as np
import os, gc
from pathlib import Path

BASE    = Path("./raw/codebase")
LAKEBED = BASE / "knb-lter-ntl.435.1" / "LakeBeD-US 2024-12-02"
LF_DIR  = LAKEBED / "LowFrequency"
HF_DIR  = LAKEBED / "HighFrequency"
OUT_DIR = BASE / "lakebed_wq_v1"
OUT_DIR.mkdir(exist_ok=True)

# ── Lake metadata ─────────────────────────────────────────────
META_COLS = ["lake_id","lake_name","institution","latitude","longitude",
             "elevation_m","area_ha","mean_depth_m","max_depth_m"]
lake_info = pd.read_csv(BASE / "knb-lter-ntl.435.1" / "Lake_Info.csv")[META_COLS].set_index("lake_id")

ALL_LAKES = list(lake_info.index)
NO_HF_LAKES = {"AL","BM","CR","FI","MO","WI"}

# ── LF source map ─────────────────────────────────────────────
LF_SOURCE = {
    "NTL":  (LF_DIR/"NTL.parquet",     {"AL","BM","CB","CR","FI","ME","MO","SP","TB","TR","WI"}),
    "NEON": (LF_DIR/"NEON_LF.parquet", {"BARC","CRAM","LIRO","PRLA","PRPO","SUGG","TOOK"}),
    "WVWA": (LF_DIR/"WVWA_LF.parquet", {"BVR","FCR"}),
    "NWT":  (LF_DIR/"NWT_LF.parquet",  {"GL4"}),
}

# ── HF file groups ────────────────────────────────────────────
def hf_files_for(lake):
    """Return list of HF parquet paths that contain data for this lake."""
    files = []
    if lake in {"CB","TB","ME"}:
        files.append(HF_DIR / "NTL_HF.parquet")
    if lake == "CB":
        files.append(HF_DIR / "Crystal_Bog.parquet")
    if lake == "ME":
        for f in sorted(HF_DIR.glob("Mendota_*.parquet")):
            files.append(f)
    if lake == "SP":
        for f in sorted(HF_DIR.glob("Sparkling*.parquet")):
            files.append(f)
    if lake == "TR":
        for f in sorted(HF_DIR.glob("Trout.parquet")):    files.append(f)
        for f in sorted(HF_DIR.glob("Trout_B.parquet")):  files.append(f)
        for f in sorted(HF_DIR.glob("Trout_C.parquet")):  files.append(f)
    if lake == "TB":
        files.append(HF_DIR / "Trout_Bog.parquet")
    if lake in {"BVR","FCR"}:
        files.append(HF_DIR / "WVWA_HF.parquet")
    if lake == "GL4":
        files.append(HF_DIR / "NWT_HF.parquet")
    if lake in {"BARC","CRAM","LIRO","PRLA","PRPO","SUGG","TOOK"}:
        for f in sorted(HF_DIR.glob("NEON_A_*.parquet")): files.append(f)
        for f in sorted(HF_DIR.glob("NEON_B_*.parquet")): files.append(f)
        for f in sorted(HF_DIR.glob("NEON_C_*.parquet")): files.append(f)
    return files

# ── Helpers ───────────────────────────────────────────────────

def add_meta(df, lake_id):
    meta = lake_info.loc[lake_id]
    for col in ["lake_name","institution","latitude","longitude",
                "elevation_m","area_ha","mean_depth_m","max_depth_m"]:
        df[col] = meta[col]
    return df

def missing_report(df, lake_id, tag):
    wq = [c for c in df.columns if c not in
          {"lake_id","datetime","date","lake_name","institution",
           "latitude","longitude","elevation_m","area_ha","mean_depth_m","max_depth_m"}]
    n = len(df)
    print(f"    Missing ({tag}):")
    for col in wq:
        nm = df[col].isna().sum()
        if nm > 0:
            print(f"      {col:<15} {nm:>7,} / {n:,}  ({100*nm/n:.1f}%)")
    if not any(df[c].isna().any() for c in wq):
        print(f"      (no missing values in any WQ column)")

def pivot_long_to_wide(df_long):
    """Long → wide: group by date + lake_id + variable, median observation."""
    df_long = df_long.copy()
    df_long["datetime"] = pd.to_datetime(df_long["datetime"], utc=True).dt.tz_convert(None)
    df_long["date"] = df_long["datetime"].dt.date
    wide = (
        df_long.groupby(["date","lake_id","variable"])["observation"]
        .median()
        .unstack("variable")
        .reset_index()
    )
    wide.columns.name = None
    wide["datetime"] = pd.to_datetime(wide["date"])
    wide = wide.drop(columns=["date"]).sort_values(["lake_id","datetime"]).reset_index(drop=True)
    return wide

# ── LF processing ─────────────────────────────────────────────
print("=" * 70)
print("  BUILDING LF FILES")
print("=" * 70)

# Cache LF parquets in memory (they're manageable size)
lf_cache = {}
for src, (fpath, lakes_set) in LF_SOURCE.items():
    print(f"\n  Loading {fpath.name} ...")
    df = pd.read_parquet(fpath)
    lf_cache[src] = df
    print(f"    {len(df):,} rows, lakes={sorted(df['lake_id'].unique())}")

for lake in ALL_LAKES:
    # Find which LF source has this lake
    src_name = next((s for s, (_, ls) in LF_SOURCE.items() if lake in ls), None)
    if src_name is None:
        print(f"\n  {lake}: no LF source found — skipping LF")
        continue

    print(f"\n  {lake} — LF [{src_name}]")
    sub = lf_cache[src_name][lf_cache[src_name]["lake_id"] == lake].copy()
    print(f"    {len(sub):,} rows, vars={sorted(sub['variable'].unique())}")

    wide = pivot_long_to_wide(sub)
    wide = add_meta(wide, lake)
    missing_report(wide, lake, "LF")

    out = OUT_DIR / f"{lake}_LF_wq_v1.csv"
    wide.to_csv(out, index=False)
    print(f"    Saved: {out.name}  {wide.shape}")

# Free LF cache
del lf_cache; gc.collect()

# ── HF processing ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("  BUILDING HF FILES")
print("=" * 70)

HF_LAKES = sorted(set(ALL_LAKES) - NO_HF_LAKES)

for lake in HF_LAKES:
    files = hf_files_for(lake)
    if not files:
        print(f"\n  {lake}: no HF files mapped — skipping")
        continue

    print(f"\n  {lake} — HF ({len(files)} file(s))")
    daily_pieces = []

    for fpath in files:
        if not fpath.exists():
            continue
        try:
            t = pq.read_table(fpath,
                               columns=["datetime","lake_id","depth","variable","observation"],
                               filters=[("lake_id","=",lake)])
            chunk = t.to_pandas()
        except Exception:
            # If filter fails (old pyarrow), read and filter manually
            t = pq.read_table(fpath, columns=["datetime","lake_id","depth","variable","observation"])
            chunk = t.to_pandas()
            chunk = chunk[chunk["lake_id"] == lake]

        if chunk.empty:
            continue

        chunk["datetime"] = pd.to_datetime(chunk["datetime"], utc=True).dt.tz_convert(None)
        chunk["date"] = chunk["datetime"].dt.date

        # Per variable: depth with the most observations (best sensor coverage)
        pieces = []
        for var, vdf in chunk.groupby("variable"):
            vdf = vdf.copy()
            vdf["depth"] = pd.to_numeric(vdf["depth"], errors="coerce")
            pos = vdf[vdf["depth"] >= 0].dropna(subset=["observation"])
            if pos.empty:
                continue
            # Pick the depth with the most non-null observations
            best_depth = pos.groupby("depth")["observation"].count().idxmax()
            surface = pos[pos["depth"] == best_depth][["date","variable","observation"]]
            pieces.append(surface)

        if not pieces:
            continue

        surface_all = pd.concat(pieces, ignore_index=True)

        # Daily median per variable
        daily = (
            surface_all.groupby(["date","variable"])["observation"]
            .median()
            .unstack("variable")
            .reset_index()
        )
        daily.columns.name = None
        daily_pieces.append(daily)
        del chunk, surface_all, daily; gc.collect()

    if not daily_pieces:
        print(f"    No surface HF data found for {lake}")
        continue

    # Combine pieces from all files: re-aggregate by date
    combined = pd.concat(daily_pieces, ignore_index=True)
    # Re-aggregate: if same date appears from multiple files, take median
    combined = (
        combined.groupby("date")
        .median(numeric_only=True)
        .reset_index()
    )
    combined["datetime"] = pd.to_datetime(combined["date"])
    combined["lake_id"] = lake
    combined = combined.drop(columns=["date"]).sort_values("datetime").reset_index(drop=True)

    combined = add_meta(combined, lake)
    missing_report(combined, lake, "HF")

    out = OUT_DIR / f"{lake}_HF_wq_v1.csv"
    combined.to_csv(out, index=False)
    print(f"    Saved: {out.name}  {combined.shape}")
    del combined, daily_pieces; gc.collect()

# ── Final summary ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("  DONE — Files in lakebed_wq_v1/")
print("=" * 70)
files = sorted(OUT_DIR.iterdir())
for f in files:
    sz = f.stat().st_size / 1024
    df_tmp = pd.read_csv(f, nrows=0)
    print(f"  {f.name:<35}  {sz:>9.1f} KB  cols={len(df_tmp.columns)}")
print(f"\n  Total: {len(files)} files")
print("  Columns in each file: WQ vars + lake_id, lake_name, institution,")
print("    latitude, longitude, elevation_m, area_ha, mean_depth_m, max_depth_m")
print("  NO ERA5 columns. Source files untouched.")
