"""
fix_units_v1.py
---------------
1. GA_stations_daily_wq_v1.csv:
   - precipitation_mm : re-aggregate as SUM (not median), then × 25.4 (inches → mm)
   - discharge_m3s    : median × 0.028317 (cfs → m³/s)
   - water_level_m    : median × 0.3048  (feet → m)

2. Ohio_wq_v1.csv:
   - Drop chla (all zeros, bad data)

3. Tolo_1997_2004_wq_v1.csv + Tolo_2016_2022_wq_v1.csv:
   - Nutrient columns in mg/L → µg/L (× 1000) to match LakeBeD canonical units

Canonical units across all datasets:
  temp          → °C
  do            → mg/L
  chla          → µg/L
  tn, tp        → µg/L
  nh4, no3, no2 → µg/L
  doc, dic, poc → mg/L
  secchi        → m
  turbidity     → NTU
  ec            → µS/cm
  water_level_m → m
  discharge_m3s → m³/s
  precipitation_mm → mm/day
"""

import pandas as pd
import numpy as np
from pathlib import Path

BASE      = Path("./raw/codebase")
EXTRACTED = BASE / "dataset" / "extracted" / "dataset"
OUT_DIR   = BASE / "all_wq_v1"

# ── 1. Rebuild GA with correct aggregation + unit conversions ─────────────────
print("=" * 60)
print("  GA — fixing aggregation + unit conversions")
print("=" * 60)

coords = pd.read_csv(BASE / "GA_Station_Coords_Final.csv")
coords["site_no"] = coords["site_no"].astype(int)
coords = coords.set_index("site_no")

files = sorted(f for f in EXTRACTED.glob("*.xlsx") if not f.name.startswith("~$"))

all_daily = []
for fpath in files:
    site_no = int(fpath.stem)
    df = pd.read_excel(fpath)
    df = df.drop(columns=["agency_cd"], errors="ignore")
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["date"] = df["datetime"].dt.date

    # Columns to SUM vs MEDIAN
    sum_cols    = [c for c in df.columns if c in {"jiangshui"}]
    median_cols = [c for c in df.columns if c not in {"site_no","datetime","date"} and c not in sum_cols]

    daily_med = df.groupby("date")[median_cols].median(numeric_only=True).reset_index()
    if sum_cols:
        daily_sum = df.groupby("date")[sum_cols].sum(numeric_only=True).reset_index()
        daily = daily_med.merge(daily_sum, on="date", how="left")
    else:
        daily = daily_med

    daily.insert(0, "site_no", site_no)
    daily["date"] = pd.to_datetime(daily["date"])

    # Unit conversions
    if "shuiwei" in daily.columns:
        daily["shuiwei"] = daily["shuiwei"] * 0.3048         # ft → m
    if "paifang" in daily.columns:
        daily["paifang"] = pd.to_numeric(daily["paifang"], errors="coerce") * 0.028317  # cfs → m³/s
    if "jiangshui" in daily.columns:
        daily["jiangshui"] = daily["jiangshui"] * 25.4       # inches → mm

    # Rename
    daily = daily.rename(columns={
        "shuiwei":   "water_level_m",
        "jiangshui": "precipitation_mm",
        "paifang":   "discharge_m3s",
    })

    # Add lat/lon
    if site_no in coords.index:
        daily["lat"] = coords.loc[site_no, "lat"]
        daily["lon"] = coords.loc[site_no, "lon"]
    else:
        daily["lat"] = np.nan
        daily["lon"] = np.nan

    all_daily.append(daily)
    print(f"  {site_no}: {len(daily)} days")

combined = pd.concat(all_daily, ignore_index=True, sort=False)
combined = combined.sort_values(["site_no", "date"]).reset_index(drop=True)
combined = combined.rename(columns={"date": "datetime"})

out = OUT_DIR / "GA_stations_daily_wq_v1.csv"
combined.to_csv(out, index=False)
print(f"\nSaved: {out.name}  {combined.shape}")

# Verify conversions
print("\nVerification — value ranges after conversion:")
for col, unit in [("water_level_m","m"), ("discharge_m3s","m³/s"), ("precipitation_mm","mm/day")]:
    if col in combined.columns:
        print(f"  {col:<20} min={combined[col].min():.3f}  max={combined[col].max():.1f}  mean={combined[col].mean():.3f}  [{unit}]")

# ── 2. Ohio — drop all-zero chla ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("  Ohio — dropping all-zero chla")
print("=" * 60)

ohio = pd.read_csv(OUT_DIR / "Ohio_wq_v1.csv")
print(f"  Before: {ohio.shape}  cols={list(ohio.columns)}")
ohio = ohio.drop(columns=["chla"])
ohio.to_csv(OUT_DIR / "Ohio_wq_v1.csv", index=False)
print(f"  After:  {ohio.shape}  cols={list(ohio.columns)}")

# ── 3. Tolo — convert nutrients mg/L → µg/L ──────────────────────────────────
print("\n" + "=" * 60)
print("  Tolo — nutrient conversion mg/L → µg/L (×1000)")
print("=" * 60)

# Mapping: Tolo column name → canonical name (to verify)
# These are in mg/L and need ×1000 to become µg/L
TOLO_NUTRIENT_MGPL = {
    # 1997-2004 style (with spaces)
    "Total Phosphorus (mg/L)":            "Total Phosphorus (µg/L)",
    "Total Nitrogen (mg/L)":              "Total Nitrogen (µg/L)",
    "Total Inorganic Nitrogen (mg/L)":    "Total Inorganic Nitrogen (µg/L)",
    "Total Kjeldahl Nitrogen (mg/L)":     "Total Kjeldahl Nitrogen (µg/L)",
    "Ammonia Nitrogen (mg/L)":            "Ammonia Nitrogen (µg/L)",
    "Nitrate Nitrogen (mg/L)":            "Nitrate Nitrogen (µg/L)",
    "Nitrite Nitrogen (mg/L)":            "Nitrite Nitrogen (µg/L)",
    "Orthophosphate Phosphorus (mg/L)":   "Orthophosphate Phosphorus (µg/L)",
    "Unionised Ammonia (mg/L)":           "Unionised Ammonia (µg/L)",
    "5-day Biochemical Oxygen Demand (mg/L)": "5-day Biochemical Oxygen Demand (mg/L)",  # keep as mg/L (BOD is mg/L)
    # 2016-2022 style (underscores)
    "Total_Phosphorus_(mg/L)":            "Total_Phosphorus_(µg/L)",
    "Total_Nitrogen_(mg/L)":              "Total_Nitrogen_(µg/L)",
    "Total_Inorganic_Nitrogen_(mg/L)":    "Total_Inorganic_Nitrogen_(µg/L)",
    "Total_Kjeldahl_Nitrogen_(mg/L)":     "Total_Kjeldahl_Nitrogen_(µg/L)",
    "Ammonia_Nitrogen_(mg/L)":            "Ammonia_Nitrogen_(µg/L)",
    "Nitrate_Nitrogen_(mg/L)":            "Nitrate_Nitrogen_(µg/L)",
    "Nitrite_Nitrogen_(mg/L)":            "Nitrite_Nitrogen_(µg/L)",
    "Orthophosphate_Phosphorus_(mg/L)":   "Orthophosphate_Phosphorus_(µg/L)",
    "Unionised_Ammonia_(mg/L)":           "Unionised_Ammonia_(µg/L)",
}
# BOD stays mg/L — exclude from conversion
CONVERT_COLS = {k: v for k, v in TOLO_NUTRIENT_MGPL.items()
                if "Biochemical" not in k}

for fname in ["Tolo_1997_2004_wq_v1.csv", "Tolo_2016_2022_wq_v1.csv"]:
    fpath = OUT_DIR / fname
    df = pd.read_csv(fpath)
    print(f"\n  {fname}:")
    for old_col, new_col in CONVERT_COLS.items():
        if old_col in df.columns:
            df[old_col] = df[old_col] * 1000
            df = df.rename(columns={old_col: new_col})
            print(f"    {old_col[:45]} → {new_col[:45]}  [×1000]")
    df.to_csv(fpath, index=False)
    print(f"  Saved: {fname}  {df.shape}")

print("\n" + "=" * 60)
print("  DONE — unit corrections applied")
print("=" * 60)
print("""
  Canonical units:
    temp             °C
    do               mg/L
    chla             µg/L
    tn, tp, nh4      µg/L   (LakeBeD native; Tolo converted ×1000)
    no3, no2, drp    µg/L
    doc, dic, poc    mg/L
    bod              mg/L
    secchi           m
    turbidity        NTU
    ec               µS/cm
    water_level_m    m      (GA fixed: ft → m)
    discharge_m3s    m³/s   (GA fixed: cfs → m³/s)
    precipitation_mm mm/day (GA fixed: sum of 15-min inches × 25.4)
""")
