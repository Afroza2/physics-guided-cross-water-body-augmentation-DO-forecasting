"""
build_ga_stations_daily_v1.py
------------------------------
Read 24 GA station xlsx files from dataset/extracted/dataset/.
Aggregate sub-daily (15-min) → daily median per station.
Keep only original WQ columns (no ERA5/NASA additions).
Add lat, lon from GA_Station_Coords_Final.csv.
Output: lakebed_wq_v1/GA_stations_daily_wq_v1.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path

BASE      = Path("./raw/codebase")
EXTRACTED = BASE / "dataset" / "extracted" / "dataset"
OUT_DIR   = BASE / "lakebed_wq_v1"
OUT_DIR.mkdir(exist_ok=True)

# Load station coordinates
coords = pd.read_csv(BASE / "GA_Station_Coords_Final.csv")
coords["site_no"] = coords["site_no"].astype(int)
coords = coords.set_index("site_no")

# Columns to drop (admin/metadata, not WQ)
DROP_COLS = {"agency_cd"}

files = sorted(f for f in EXTRACTED.glob("*.xlsx") if not f.name.startswith("~$"))
print(f"Processing {len(files)} station files ...\n")

all_daily = []

for fpath in files:
    site_no = int(fpath.stem)
    print(f"  {site_no} ...", end=" ")

    df = pd.read_excel(fpath)

    # Drop admin cols
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    # Parse datetime, extract date
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["date"] = df["datetime"].dt.date

    # WQ columns = everything except site_no, datetime, date
    wq_cols = [c for c in df.columns if c not in {"site_no", "datetime", "date"}]

    # Daily median of numeric WQ columns
    daily = (
        df.groupby("date")[wq_cols]
        .median(numeric_only=True)
        .reset_index()
    )
    daily.insert(0, "site_no", site_no)
    daily["date"] = pd.to_datetime(daily["date"])

    # Add lat/lon
    if site_no in coords.index:
        daily["lat"] = coords.loc[site_no, "lat"]
        daily["lon"] = coords.loc[site_no, "lon"]
    else:
        daily["lat"] = np.nan
        daily["lon"] = np.nan

    all_daily.append(daily)
    print(f"{len(daily)} days, cols={list(wq_cols)}")

# Combine all stations — columns differ per station, use outer join (NaN where absent)
combined = pd.concat(all_daily, ignore_index=True, sort=False)

# Sort by site_no then date
combined = combined.sort_values(["site_no", "date"]).reset_index(drop=True)
combined = combined.rename(columns={"date": "datetime"})

print(f"\nCombined shape: {combined.shape}")
print(f"Stations: {combined['site_no'].nunique()}")
print(f"Date range: {combined['datetime'].min().date()} → {combined['datetime'].max().date()}")

# Column summary
wq_all = [c for c in combined.columns if c not in {"site_no", "datetime", "lat", "lon"}]
print(f"\nAll WQ columns present across stations: {wq_all}")
print(f"\nMissing values per column:")
n = len(combined)
for col in wq_all:
    nm = combined[col].isna().sum()
    pct = 100 * nm / n
    print(f"  {col:<12} {nm:>7,} / {n:,}  ({pct:.1f}%)")

out = OUT_DIR / "GA_stations_daily_wq_v1.csv"
combined.to_csv(out, index=False)
sz = out.stat().st_size / 1024
print(f"\nSaved: {out.name}  {combined.shape}  {sz:.1f} KB")
print("Columns: site_no, datetime, [WQ vars per station], lat, lon")
print("NO ERA5 / NASA columns.")
