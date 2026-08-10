"""
build_ga_ohio_tolo_wq_v1.py
----------------------------
Strip ERA5 columns from GA, Ohio, and Tolo datasets.
Add lat/lon where needed. Retain Depth for Tolo.
Output to lakebed_wq_v1/ folder.

GA   : GA_Daily_WithERA5.csv → GA_wq_v1.csv
Ohio : ERA5_Transfer_Ohio.csv + Ohio_Station_PhoneBook.csv → Ohio_wq_v1.csv
Tolo 1997-2004 : tolo_TM3_TM6_TM8_1997_2004_v2b_depth_levels.csv → Tolo_1997_2004_wq_v1.csv
Tolo 2016-2022 : tolo_2016_2022_daily.csv → Tolo_2016_2022_wq_v1.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path

BASE     = Path("./raw/codebase")
TOLO_DIR = BASE / "PISTNN-tolo"
OUT_DIR  = BASE / "lakebed_wq_v1"
OUT_DIR.mkdir(exist_ok=True)

ERA5_COLS = {
    "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
    "precipitation_sum", "shortwave_radiation_sum", "surface_pressure_mean",
    # met cols from tolo files
    "AirTemp_mean", "Rainfall", "WindSpeed", "SolarRad",
}

def strip_era5(df):
    drop = [c for c in df.columns if c in ERA5_COLS]
    return df.drop(columns=drop)

# ── GA ────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("  GA")
print("=" * 60)

ga = pd.read_csv(BASE / "GA_Daily_WithERA5.csv")
print(f"  Loaded: {ga.shape}  cols={list(ga.columns)}")

ga_wq = strip_era5(ga)
print(f"  After stripping ERA5: {ga_wq.shape}")
print(f"  Columns: {list(ga_wq.columns)}")

# Missing value report per WQ column
wq_cols = [c for c in ga_wq.columns if c not in {"datetime","site_no","station","lat","lon"}]
n = len(ga_wq)
print(f"\n  Available WQ columns and their missingness ({n:,} rows):")
for col in wq_cols:
    nm = ga_wq[col].isna().sum()
    pct = 100 * nm / n
    print(f"    {col:<20} {nm:>7,} / {n:,}  ({pct:.1f}% missing)")

out = OUT_DIR / "GA_wq_v1.csv"
ga_wq.to_csv(out, index=False)
print(f"\n  Saved: {out.name}  {ga_wq.shape}")

# ── Ohio ──────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  Ohio")
print("=" * 60)

ohio = pd.read_csv(BASE / "ERA5_Transfer_Ohio.csv")
print(f"  Loaded ERA5_Transfer_Ohio: {ohio.shape}  cols={list(ohio.columns)}")

# Strip ERA5
ohio_wq = strip_era5(ohio)

# Add lat/lon from phonebook
phonebook = pd.read_csv(BASE / "Ohio_Station_PhoneBook.csv")
# phonebook has Station, lat, lon — may have duplicates (multiple entries per station)
coords = phonebook.drop_duplicates("Station")[["Station","lat","lon"]]
coords = coords.rename(columns={"Station":"station_id"})

ohio_wq = ohio_wq.merge(coords, on="station_id", how="left")
print(f"  After strip ERA5 + add lat/lon: {ohio_wq.shape}")
print(f"  Columns: {list(ohio_wq.columns)}")

wq_cols_ohio = [c for c in ohio_wq.columns if c not in {"datetime","station_id","lat","lon"}]
n = len(ohio_wq)
print(f"\n  Available WQ columns and their missingness ({n:,} rows):")
for col in wq_cols_ohio:
    nm = ohio_wq[col].isna().sum()
    pct = 100 * nm / n
    print(f"    {col:<20} {nm:>7,} / {n:,}  ({pct:.1f}% missing)")

missing_coords = ohio_wq["lat"].isna().sum()
if missing_coords:
    print(f"  WARNING: {missing_coords} rows have no lat/lon (station not in phonebook)")

out = OUT_DIR / "Ohio_wq_v1.csv"
ohio_wq.to_csv(out, index=False)
print(f"\n  Saved: {out.name}  {ohio_wq.shape}")

# ── Tolo 1997-2004 ────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  Tolo 1997-2004 (depth levels)")
print("=" * 60)

tolo_97 = pd.read_csv(TOLO_DIR / "tolo_TM3_TM6_TM8_1997_2004_v2b_depth_levels.csv")
print(f"  Loaded: {tolo_97.shape}")
print(f"  Columns: {list(tolo_97.columns)}")

tolo_97_wq = strip_era5(tolo_97)
print(f"  After strip ERA5: {tolo_97_wq.shape}")

wq_cols_t97 = [c for c in tolo_97_wq.columns if c not in {"Station","Dates","Depth"}]
n = len(tolo_97_wq)
print(f"\n  Available WQ columns and their missingness ({n:,} rows):")
for col in wq_cols_t97:
    nm = tolo_97_wq[col].isna().sum()
    pct = 100 * nm / n
    print(f"    {col:<52} {nm:>5,} / {n:,}  ({pct:.1f}% missing)")

out = OUT_DIR / "Tolo_1997_2004_wq_v1.csv"
tolo_97_wq.to_csv(out, index=False)
print(f"\n  Saved: {out.name}  {tolo_97_wq.shape}")

# ── Tolo 2016-2022 ────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  Tolo 2016-2022 (with depth)")
print("=" * 60)

tolo_22 = pd.read_csv(TOLO_DIR / "tolo_2016_2022_daily.csv")
print(f"  Loaded: {tolo_22.shape}")
print(f"  Columns: {list(tolo_22.columns)}")

tolo_22_wq = strip_era5(tolo_22)
# Drop Water_Control_Zone and Sample_No if present
tolo_22_wq = tolo_22_wq.drop(columns=["Water_Control_Zone","Sample_No"], errors="ignore")
print(f"  After strip ERA5 + drop admin cols: {tolo_22_wq.shape}")

wq_cols_t22 = [c for c in tolo_22_wq.columns if c not in {"Station","Dates","Depth","Depth_num"}]
n = len(tolo_22_wq)
print(f"\n  Available WQ columns and their missingness ({n:,} rows):")
for col in wq_cols_t22:
    nm = tolo_22_wq[col].isna().sum()
    pct = 100 * nm / n
    print(f"    {col:<52} {nm:>5,} / {n:,}  ({pct:.1f}% missing)")

out = OUT_DIR / "Tolo_2016_2022_wq_v1.csv"
tolo_22_wq.to_csv(out, index=False)
print(f"\n  Saved: {out.name}  {tolo_22_wq.shape}")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  DONE — new files in lakebed_wq_v1/")
print("=" * 60)
for f in sorted(OUT_DIR.glob("*.csv")):
    if f.stem in {"GA_wq_v1","Ohio_wq_v1","Tolo_1997_2004_wq_v1","Tolo_2016_2022_wq_v1"}:
        sz = f.stat().st_size / 1024
        df_tmp = pd.read_csv(f, nrows=0)
        print(f"  {f.name:<38}  {sz:>8.1f} KB  cols={len(df_tmp.columns)}")
