"""
dataset_audit_v1.py
-------------------
1. Identifies / creates the 4 key merged datasets.
2. Reports missing-value counts for ERA5 columns in each.
3. Computes pairwise station-distance matrices (GA, Ohio, Tolo)
   and flags which station-pairs are "close" (< 50 km).

Datasets
--------
GA    : GA_Daily_WithERA5.csv  + GA_Station_Coords_Final.csv
Mendota: ERA5_Transfer_Mendota.csv
Tolo  : tolo_merged_1997_2004.csv  +  ERA5_Pretrain_Tolo_1997_2004.csv
          → creates  tolo_with_ERA5_1997_2004_v1.csv  (nearest-date join)
Ohio  : Ohio_17_Recent_3Years_WithERA5.csv
"""

import math
import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path("./raw/codebase")

ERA5_COLS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "precipitation_sum",
    "shortwave_radiation_sum",
    "surface_pressure_mean",
]

CLOSE_KM = 50.0   # threshold for "connected" station pairs

# ─────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def missing_report(df: pd.DataFrame, label: str):
    present_era5 = [c for c in ERA5_COLS if c in df.columns]
    missing_era5 = [c for c in ERA5_COLS if c not in df.columns]

    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    print(f"  Shape : {df.shape}")

    if missing_era5:
        print(f"  ERA5 columns NOT present in dataset: {missing_era5}")

    if not present_era5:
        print("  No ERA5 columns found — skipping missing-value report.")
        return

    total = len(df)
    print(f"\n  Missing values in ERA5 columns (total rows = {total}):")
    print(f"  {'Column':<35} {'Missing':>8} {'%':>7}")
    print(f"  {'-'*52}")
    for col in present_era5:
        n_miss = df[col].isna().sum()
        pct    = 100 * n_miss / total
        print(f"  {col:<35} {n_miss:>8,}  {pct:>6.2f}%")

    # non-ERA5 columns
    other_missing = {c: df[c].isna().sum() for c in df.columns
                     if c not in present_era5 and df[c].isna().sum() > 0}
    if other_missing:
        print(f"\n  Other columns with missing values:")
        print(f"  {'Column':<35} {'Missing':>8} {'%':>7}")
        print(f"  {'-'*52}")
        for col, n_miss in sorted(other_missing.items(), key=lambda x: -x[1]):
            pct = 100 * n_miss / total
            print(f"  {col:<35} {n_miss:>8,}  {pct:>6.2f}%")


def station_connections(coords_df: pd.DataFrame,
                        station_col: str,
                        lat_col: str,
                        lon_col: str,
                        label: str,
                        threshold_km: float = CLOSE_KM):
    """Print pairwise distance table and list pairs below threshold."""
    stations = coords_df[[station_col, lat_col, lon_col]].drop_duplicates(station_col).reset_index(drop=True)
    n = len(stations)

    print(f"\n{'='*60}")
    print(f"  Station Connections — {label}  (threshold = {threshold_km} km)")
    print(f"{'='*60}")
    print(f"  {n} stations total")

    rows = []
    for i in range(n):
        for j in range(i + 1, n):
            s1 = stations.iloc[i]
            s2 = stations.iloc[j]
            d  = haversine_km(s1[lat_col], s1[lon_col], s2[lat_col], s2[lon_col])
            rows.append({
                "station_A": s1[station_col],
                "station_B": s2[station_col],
                "distance_km": round(d, 2),
            })

    dist_df = pd.DataFrame(rows).sort_values("distance_km")

    close = dist_df[dist_df["distance_km"] <= threshold_km]
    print(f"\n  Pairs within {threshold_km} km: {len(close)} / {len(dist_df)}")
    if len(close) > 0:
        print(close.to_string(index=False))

    print(f"\n  Full pairwise distance summary (min/median/max):")
    print(f"    min    = {dist_df['distance_km'].min():.2f} km")
    print(f"    median = {dist_df['distance_km'].median():.2f} km")
    print(f"    max    = {dist_df['distance_km'].max():.2f} km")

    return dist_df


# ─────────────────────────────────────────────
# 1. GA dataset
# ─────────────────────────────────────────────
print("\n>>> Loading GA datasets ...")
ga = pd.read_csv(BASE / "GA_Daily_WithERA5.csv")
ga_coords = pd.read_csv(BASE / "GA_Station_Coords_Final.csv")

print(f"  GA_Daily_WithERA5 : {ga.shape}  |  stations = {ga['site_no'].nunique()}")
print(f"  Date range : {ga['datetime'].min()} → {ga['datetime'].max()}")
print(f"  GA_Station_Coords_Final : {ga_coords.shape}")

missing_report(ga, "GA — GA_Daily_WithERA5.csv")

# Build coords lookup aligned to GA (site_no is float in file)
ga_coords_merge = ga_coords.copy()
ga_coords_merge["site_no"] = ga_coords_merge["site_no"].astype(str)
ga_for_conn = ga[["site_no", "lat", "lon"]].drop_duplicates("site_no").copy()
ga_for_conn["site_no"] = ga_for_conn["site_no"].astype(str)

ga_conn = station_connections(ga_for_conn, "site_no", "lat", "lon", "GA (24 stations)")


# ─────────────────────────────────────────────
# 2. Mendota dataset
# ─────────────────────────────────────────────
print("\n>>> Loading Mendota dataset ...")
mendota = pd.read_csv(BASE / "ERA5_Transfer_Mendota.csv")
print(f"  ERA5_Transfer_Mendota : {mendota.shape}")
print(f"  Date range : {mendota['datetime'].min()} → {mendota['datetime'].max()}")

missing_report(mendota, "Mendota — ERA5_Transfer_Mendota.csv")
# Single lake — no station-connection analysis


# ─────────────────────────────────────────────
# 3. Tolo 1997–2004 — merge WQ + ERA5
# ─────────────────────────────────────────────
print("\n>>> Loading Tolo 1997–2004 datasets and merging ...")
tolo_wq  = pd.read_csv(BASE / "PISTNN-tolo/tolo_merged_1997_2004.csv")
tolo_era5 = pd.read_csv(BASE / "ERA5_Pretrain_Tolo_1997_2004.csv")

# parse dates
tolo_wq["Dates"]          = pd.to_datetime(tolo_wq["Dates"])
tolo_era5["datetime"]     = pd.to_datetime(tolo_era5["datetime"])

# nearest-date merge (ERA5 is daily; WQ is ~bi-monthly sampling)
tolo_era5_sorted = tolo_era5.sort_values("datetime").reset_index(drop=True)
tolo_wq_sorted   = tolo_wq.sort_values("Dates").reset_index(drop=True)

merged_rows = []
for _, row in tolo_wq_sorted.iterrows():
    idx  = (tolo_era5_sorted["datetime"] - row["Dates"]).abs().idxmin()
    era5_row = tolo_era5_sorted.loc[idx, [c for c in ERA5_COLS if c in tolo_era5_sorted.columns]]
    merged_rows.append(pd.concat([row, era5_row]))

tolo_merged = pd.DataFrame(merged_rows).reset_index(drop=True)

out_path = BASE / "tolo_with_ERA5_1997_2004_v1.csv"
tolo_merged.to_csv(out_path, index=False)
print(f"  Created: {out_path.name}  shape = {tolo_merged.shape}")
print(f"  Stations : {sorted(tolo_merged['Station'].unique())}")
print(f"  Date range : {tolo_merged['Dates'].min().date()} → {tolo_merged['Dates'].max().date()}")

missing_report(tolo_merged, "Tolo 1997–2004 — tolo_with_ERA5_1997_2004_v1.csv")

# Tolo station connections — no lat/lon in source files
print("\n  NOTE: Tolo station coordinates (TM3, TM6, TM8) are not available in")
print("  any local file. Station connection analysis cannot be computed.")
print("  Please provide coordinates to enable distance-based connection analysis.")

# Row counts per station
print("\n  Rows per station:")
print(tolo_merged.groupby("Station").size().to_string())


# ─────────────────────────────────────────────
# 4. Ohio 17-station dataset
# ─────────────────────────────────────────────
print("\n>>> Loading Ohio 17-station dataset ...")
ohio = pd.read_csv(BASE / "Ohio_17_Recent_3Years_WithERA5.csv")
print(f"  Ohio_17_Recent_3Years_WithERA5 : {ohio.shape}")
print(f"  Stations : {ohio['station_id'].nunique()}")
print(f"  Date range : {ohio['datetime'].min()} → {ohio['datetime'].max()}")

missing_report(ohio, "Ohio — Ohio_17_Recent_3Years_WithERA5.csv")

ohio_conn = station_connections(ohio, "station_id", "lat", "lon", "Ohio (17 stations)", threshold_km=200.0)

# ─────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────
print("\n")
print("="*60)
print("  SUMMARY")
print("="*60)
print(f"""
  Dataset                     Rows    Stations  Date Range
  ─────────────────────────────────────────────────────────
  GA_Daily_WithERA5           {len(ga):>6,}      {ga['site_no'].nunique():>2}    2020–2022
  ERA5_Transfer_Mendota       {len(mendota):>6,}       1    2006–2023
  tolo_with_ERA5_1997_2004    {len(tolo_merged):>6,}       3    1997–2004
  Ohio_17_Recent_3Years       {len(ohio):>6,}      17    2021–2024
""")
print("  Tolo ERA5-merged file saved as: tolo_with_ERA5_1997_2004_v1.csv")
print("  All source files preserved (versioned output only).")
