"""
build_all_wq_v2.py
==================
Copy all_wq_v1 files → all_wq_v2, then MERGE ERA5 weather columns back in.

v1 had ERA5 stripped; v2 restores them for model performance.

ERA5 columns added: temperature_2m_max, temperature_2m_min, temperature_2m_mean,
                    precipitation_sum, shortwave_radiation_sum, surface_pressure_mean
"""

import shutil, os
import pandas as pd
import numpy as np
from pathlib import Path

SRC_V1  = Path("all_wq_v1")
DST_V2  = Path("all_wq_v2")
BASE    = Path(".")

ERA5_COLS = ["temperature_2m_max","temperature_2m_min","temperature_2m_mean",
             "precipitation_sum","shortwave_radiation_sum","surface_pressure_mean"]

# ── ERA5 source files for each lake ──────────────────────────────────────────
# Pretraining lakes: ERA5_Pretrain_{LAKE}.csv
PRETRAIN_LAKES = ["AL","BARC","BM","BVR","CB","CR","CRAM","FCR","FI",
                  "GL4","LIRO","MO","PRLA","PRPO","SP","SUGG","TB","TR","TOOK","WI"]

def find_era5_pretrain(lake: str):
    """Find the ERA5 file for a pretraining lake."""
    candidates = [
        BASE / f"ERA5_Pretrain_{lake}.csv",
        BASE / "Processed_Lakes_Batch" / f"ERA5_Pretrain_{lake}.csv",
        BASE / "data" / f"ERA5_Pretrain_{lake}.csv",
        # Some lakes have _Clean suffix
        BASE / f"ERA5_Pretrain_{lake}_Clean.csv",
        BASE / "Processed_Lakes_Batch" / f"ERA5_Pretrain_{lake}_Clean.csv",
        BASE / "data" / f"ERA5_Pretrain_{lake}_Clean.csv",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None

def parse_dt(df):
    for c in ["datetime","Dates","date"]:
        if c in df.columns:
            df = df.rename(columns={c: "datetime"}) if c != "datetime" else df
            break
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce", utc=True)
    return df

def merge_era5(v1_df: pd.DataFrame, era5_df: pd.DataFrame) -> pd.DataFrame:
    """Merge ERA5 columns into v1 dataframe by date."""
    v1_df  = parse_dt(v1_df.copy())
    era5_df = parse_dt(era5_df.copy())

    # Normalize to date for merge (ERA5 is daily)
    v1_df["_date"]  = v1_df["datetime"].dt.date
    era5_df["_date"] = era5_df["datetime"].dt.date

    # Only keep ERA5 columns + date for merge
    era5_keep = ["_date"] + [c for c in ERA5_COLS if c in era5_df.columns]
    era5_slim = era5_df[era5_keep].drop_duplicates(subset=["_date"])

    merged = v1_df.merge(era5_slim, on="_date", how="left")
    merged = merged.drop(columns=["_date"])

    # Fill temperature_2m_mean from max/min if missing
    if "temperature_2m_mean" not in merged.columns or merged["temperature_2m_mean"].isna().all():
        if "temperature_2m_max" in merged.columns and "temperature_2m_min" in merged.columns:
            merged["temperature_2m_mean"] = (merged["temperature_2m_max"] + merged["temperature_2m_min"]) / 2

    return merged

# ═══════════════════════════════════════════════════════════════════════════════

def main():
    # Step 1: Copy all v1 files to v2
    if DST_V2.exists():
        shutil.rmtree(DST_V2)
    shutil.copytree(SRC_V1, DST_V2)
    print(f"Copied {SRC_V1} → {DST_V2}")

    # Step 2: Merge ERA5 into LakeBeD pretraining files
    for lake in PRETRAIN_LAKES:
        era5_path = find_era5_pretrain(lake)
        if era5_path is None:
            print(f"  {lake}: no ERA5 file found — skip")
            continue

        era5_df = pd.read_csv(era5_path, low_memory=False)

        # Find matching v1 files (LF and HF)
        for v2_file in sorted(DST_V2.glob(f"{lake}_*_wq_v1.csv")):
            v1_df = pd.read_csv(v2_file, low_memory=False)
            merged = merge_era5(v1_df, era5_df)
            n_era5 = sum(1 for c in ERA5_COLS if c in merged.columns and merged[c].notna().any())
            merged.to_csv(v2_file, index=False)
            print(f"  {v2_file.name}: +{n_era5} ERA5 cols, {len(merged)} rows")

    # Step 3: Mendota — use ERA5_Transfer_Mendota.csv
    me_era5 = BASE / "ERA5_Transfer_Mendota.csv"
    if me_era5.exists():
        era5_df = pd.read_csv(me_era5, low_memory=False)
        for v2_file in sorted(DST_V2.glob("ME_*_wq_v1.csv")):
            v1_df = pd.read_csv(v2_file, low_memory=False)
            merged = merge_era5(v1_df, era5_df)
            n_era5 = sum(1 for c in ERA5_COLS if c in merged.columns and merged[c].notna().any())
            merged.to_csv(v2_file, index=False)
            print(f"  {v2_file.name}: +{n_era5} ERA5 cols, {len(merged)} rows")
    else:
        print("  Mendota: no ERA5 file found")

    # Step 4: Ohio — use ERA5_Transfer_Ohio.csv
    ohio_era5 = BASE / "ERA5_Transfer_Ohio.csv"
    ohio_v2   = DST_V2 / "Ohio_wq_v1.csv"
    if ohio_era5.exists() and ohio_v2.exists():
        era5_df = pd.read_csv(ohio_era5, low_memory=False)
        v1_df   = pd.read_csv(ohio_v2, low_memory=False)
        merged  = merge_era5(v1_df, era5_df)
        n_era5  = sum(1 for c in ERA5_COLS if c in merged.columns and merged[c].notna().any())
        merged.to_csv(ohio_v2, index=False)
        print(f"  Ohio_wq_v1.csv: +{n_era5} ERA5 cols, {len(merged)} rows")
    else:
        print("  Ohio: no ERA5 file found")

    # Step 5: GA — use GA_Daily_WithERA5.csv (has ERA5 per station per day)
    ga_era5 = BASE / "GA_Daily_WithERA5.csv"
    if not ga_era5.exists():
        ga_era5 = BASE / "GA_Merged_with_ERA5_New.csv"
    ga_v2 = DST_V2 / "GA_stations_daily_wq_v1.csv"
    if ga_era5.exists() and ga_v2.exists():
        era5_df = pd.read_csv(ga_era5, low_memory=False)
        v1_df   = pd.read_csv(ga_v2, low_memory=False)

        # GA merge needs site_no + date
        era5_df = parse_dt(era5_df)
        v1_df   = parse_dt(v1_df)
        era5_df["_date"] = era5_df["datetime"].dt.date
        v1_df["_date"]   = v1_df["datetime"].dt.date

        # Check if ERA5 file has site_no
        site_col = "site_no" if "site_no" in era5_df.columns else None
        era5_keep = ["_date"] + [c for c in ERA5_COLS if c in era5_df.columns]
        if site_col:
            era5_keep.append(site_col)
            era5_slim = era5_df[era5_keep].drop_duplicates(subset=[site_col, "_date"])
            merged = v1_df.merge(era5_slim, on=[site_col, "_date"], how="left")
        else:
            era5_slim = era5_df[era5_keep].drop_duplicates(subset=["_date"])
            merged = v1_df.merge(era5_slim, on="_date", how="left")

        merged = merged.drop(columns=["_date"])
        if "temperature_2m_mean" not in merged.columns or merged["temperature_2m_mean"].isna().all():
            if "temperature_2m_max" in merged.columns and "temperature_2m_min" in merged.columns:
                merged["temperature_2m_mean"] = (merged["temperature_2m_max"] + merged["temperature_2m_min"]) / 2

        n_era5 = sum(1 for c in ERA5_COLS if c in merged.columns and merged[c].notna().any())
        merged.to_csv(ga_v2, index=False)
        print(f"  GA_stations_daily_wq_v1.csv: +{n_era5} ERA5 cols, {len(merged)} rows")
    else:
        print(f"  GA: no ERA5 file found ({ga_era5})")

    # Step 6: Tolo — use Tolo_Merged_with_ERA5_1997_2004.csv
    tolo_era5 = BASE / "Tolo_Merged_with_ERA5_1997_2004.csv"
    tolo_v2   = DST_V2 / "Tolo_1997_2004_wq_v1.csv"
    if tolo_era5.exists() and tolo_v2.exists():
        era5_df = pd.read_csv(tolo_era5, low_memory=False)
        v1_df   = pd.read_csv(tolo_v2, low_memory=False)
        merged  = merge_era5(v1_df, era5_df)
        n_era5  = sum(1 for c in ERA5_COLS if c in merged.columns and merged[c].notna().any())
        merged.to_csv(tolo_v2, index=False)
        print(f"  Tolo_1997_2004_wq_v1.csv: +{n_era5} ERA5 cols, {len(merged)} rows")
    else:
        print("  Tolo 1997: no ERA5 file found")

    # Summary
    print(f"\n{'='*60}")
    print(f"  all_wq_v2 ready: {len(list(DST_V2.glob('*.csv')))} files")
    print(f"  ERA5 columns: {ERA5_COLS}")
    print(f"{'='*60}")

    # Step 7: Create zip
    zip_path = BASE / "all_wq_v2.zip"
    import zipfile
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(DST_V2.glob("*.csv")):
            zf.write(f, f"all_wq_v2/{f.name}")
    print(f"\nZip created: {zip_path}  ({zip_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
