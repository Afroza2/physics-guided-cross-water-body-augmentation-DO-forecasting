"""
lakebed_mapping_v1.py
---------------------
Maps the 20 BUCKETS lake IDs against the LakeBeD-US dataset (McAfee et al., 2025).

For each lake reports:
  - Lake metadata (lat, lon, elevation, area, depth) from Lake_Info.csv
  - LakeBeD source program (NTL-LTER, NEON, WVWA, NWT-LTER)
  - LakeBeD HF variables (high-frequency sensor buoy data)
  - LakeBeD LF variables (low-frequency manual sampling data)
  - LakeBeD HF date range / LF date range
  - Local ERA5_Pretrain file: WQ variables present, ERA5 schema, date range, row count
  - Missing WQ variables (in LakeBeD but absent from local file)
  - Spatial context: lat/lon available in local file?

Output: lakebed_mapping_v1.csv  (one row per lake)
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path

BASE      = Path("./raw/codebase")
LAKEBED   = BASE / "knb-lter-ntl.435.1" / "LakeBeD-US 2024-12-02"
LF_DIR    = LAKEBED / "LowFrequency"
HF_DIR    = LAKEBED / "HighFrequency"
LAKE_INFO = BASE / "knb-lter-ntl.435.1" / "Lake_Info.csv"

BUCKETS_LAKES = [
    "BM", "CR", "SP", "CB", "WI", "FI", "AL", "LIRO", "CRAM", "MO",
    "PRPO", "PRLA", "BVR", "FCR", "GL4", "TOOK", "SUGG", "BARC", "TR", "TB",
]

ERA5_COLS_A = ["temperature_2m_max", "temperature_2m_min",
               "precipitation_sum", "shortwave_radiation_sum", "surface_pressure_mean"]
ERA5_COLS_B = ["temperature_2m_mean",
               "precipitation_sum", "shortwave_radiation_sum", "surface_pressure_mean"]

# ─────────────────────────────────────────────────────────────
# 1. Load lake metadata
# ─────────────────────────────────────────────────────────────
print("Loading Lake_Info.csv ...")
lake_info = pd.read_csv(LAKE_INFO).set_index("lake_id")
print(f"  {len(lake_info)} lakes in Lake_Info.csv")

# ─────────────────────────────────────────────────────────────
# 2. Build LakeBeD source maps: HF and LF variables + date ranges
# ─────────────────────────────────────────────────────────────
print("\nBuilding LakeBeD source maps ...")

# -- LF parquets --
lf_files = {
    "NTL":  LF_DIR / "NTL.parquet",
    "NEON": LF_DIR / "NEON_LF.parquet",
    "WVWA": LF_DIR / "WVWA_LF.parquet",
    "NWT":  LF_DIR / "NWT_LF.parquet",
}

lf_map = {}   # lake_id -> {vars, date_min, date_max, n_obs, source}
for src, fpath in lf_files.items():
    df = pd.read_parquet(fpath)
    for lid in df["lake_id"].unique():
        sub = df[df["lake_id"] == lid]
        lf_map[lid] = {
            "lf_source":   src,
            "lf_vars":     sorted(sub["variable"].unique()),
            "lf_date_min": sub["datetime"].min().date(),
            "lf_date_max": sub["datetime"].max().date(),
            "lf_n_obs":    len(sub),
        }

print(f"  LF map covers {len(lf_map)} lakes: {sorted(lf_map.keys())}")

# -- HF parquets: read first chunk of each base to map lake_id -> vars --
HF_BASES = {
    "Crystal_Bog":  "Crystal_Bog.parquet",
    "Mendota_A":    "Mendota_A_0.parquet",
    "NTL_HF":       "NTL_HF_0.parquet",
    "NWT_HF":       "NWT_HF_0.parquet",
    "Sparkling":    "Sparkling_0.parquet",
    "Trout":        "Trout_0.parquet",
    "Trout_Bog":    "Trout_Bog_0.parquet",
    "WVWA_HF":      "WVWA_HF_0.parquet",
    "NEON_A":       "NEON_A_0.parquet",   # NEON lakes, no3 + par
    "NEON_B":       "NEON_B_0.parquet",   # NEON BARC temp
    "NEON_C":       "NEON_C_0.parquet",   # NEON BARC par
}

hf_map = {}   # lake_id -> {vars_set, date_min, date_max}

def _merge_hf(lid, vars_new, dmin, dmax):
    if lid not in hf_map:
        hf_map[lid] = {"hf_vars": set(), "hf_date_min": dmin, "hf_date_max": dmax}
    hf_map[lid]["hf_vars"]     |= set(vars_new)
    hf_map[lid]["hf_date_min"]  = min(hf_map[lid]["hf_date_min"], dmin)
    hf_map[lid]["hf_date_max"]  = max(hf_map[lid]["hf_date_max"], dmax)

for base, fname in HF_BASES.items():
    fpath = HF_DIR / fname
    if not fpath.exists():
        # try without _0 suffix for Crystal_Bog
        fpath = HF_DIR / (base.replace("_0", "") + ".parquet")
        if not fpath.exists():
            print(f"  WARNING: {fname} not found")
            continue
    df = pd.read_parquet(fpath)
    for lid in df["lake_id"].unique():
        sub = df[df["lake_id"] == lid]
        _merge_hf(lid,
                  sub["variable"].unique(),
                  sub["datetime"].min().date(),
                  sub["datetime"].max().date())

# Convert sets to sorted lists
for lid in hf_map:
    hf_map[lid]["hf_vars"] = sorted(hf_map[lid]["hf_vars"])

print(f"  HF map covers {len(hf_map)} lakes: {sorted(hf_map.keys())}")

# ─────────────────────────────────────────────────────────────
# 3. Audit local ERA5_Pretrain files
# ─────────────────────────────────────────────────────────────
print("\nAuditing ERA5_Pretrain files ...")

ERA5_ALL = set(ERA5_COLS_A + ERA5_COLS_B + ["temperature_2m_mean",
               "temperature_2m_max", "temperature_2m_min"])

def audit_pretrain(lake_id):
    fpath = BASE / f"ERA5_Pretrain_{lake_id}.csv"
    if not fpath.exists():
        return {"local_exists": False}

    df = pd.read_csv(fpath)
    cols = set(df.columns)

    is_long = ("variable" in cols and "observation" in cols)

    if is_long:
        wq_vars    = sorted(df["variable"].unique())
        era5_schema = "NONE (raw long format)"
        date_col   = "datetime"
        rows       = len(df)
        date_min   = df[date_col].min()[:10] if df[date_col].dtype == object else str(df[date_col].min())[:10]
        date_max   = df[date_col].max()[:10] if df[date_col].dtype == object else str(df[date_col].max())[:10]
        has_lat    = False
    else:
        meta_cols  = {"source", "datetime", "lake_id"} | ERA5_ALL
        wq_vars    = sorted(c for c in cols if c not in meta_cols)
        has_mean   = "temperature_2m_mean" in cols
        has_max    = "temperature_2m_max" in cols
        era5_schema = "B (mean, no max/min)" if has_mean and not has_max else \
                      "A (max/min, no mean)" if has_max and not has_mean else \
                      "A+B (both)" if has_mean and has_max else "NONE"
        date_col   = "datetime"
        rows       = len(df)
        try:
            date_min = str(pd.to_datetime(df[date_col]).min().date())
            date_max = str(pd.to_datetime(df[date_col]).max().date())
        except Exception:
            date_min = date_max = "?"
        has_lat = "lat" in cols or "latitude" in cols

    return {
        "local_exists":  True,
        "local_rows":    rows,
        "local_wq_vars": wq_vars,
        "local_era5":    era5_schema,
        "local_date_min": date_min,
        "local_date_max": date_max,
        "local_has_lat": has_lat,
        "local_is_long": is_long,
    }

# ─────────────────────────────────────────────────────────────
# 4. Build mapping table
# ─────────────────────────────────────────────────────────────
print("\nBuilding mapping table ...")

rows_out = []
for lid in BUCKETS_LAKES:
    info   = lake_info.loc[lid] if lid in lake_info.index else pd.Series(dtype=object)
    lf     = lf_map.get(lid, {})
    hf     = hf_map.get(lid, {})
    local  = audit_pretrain(lid)

    # What LakeBeD HF + LF variables are available?
    lf_vars_str = ", ".join(lf.get("lf_vars", []))
    hf_vars_str = ", ".join(hf.get("hf_vars", []))
    all_lakebed_vars = set(lf.get("lf_vars", [])) | set(hf.get("hf_vars", []))

    # What WQ vars are in the local pretrain file?
    local_wq = set(local.get("local_wq_vars", []))

    # Identify the 'temp' in the 16k-row ERA5-only files is ERA5 air temp
    is_era5_only = local.get("local_rows", 0) == 16072 and local_wq == {"temp"}

    # Missing from local (in LakeBeD but not in local pretrain)
    missing_vars = sorted(all_lakebed_vars - local_wq) if not local.get("local_is_long") else []

    row = {
        # Lake metadata
        "lake_id":        lid,
        "lake_name":      info.get("lake_name", "?"),
        "institution":    info.get("institution", "?"),
        "latitude":       info.get("latitude", np.nan),
        "longitude":      info.get("longitude", np.nan),
        "elevation_m":    info.get("elevation_m", np.nan),
        "area_ha":        round(info.get("area_ha", np.nan), 1) if pd.notna(info.get("area_ha")) else np.nan,
        "mean_depth_m":   round(info.get("mean_depth_m", np.nan), 1) if pd.notna(info.get("mean_depth_m")) else np.nan,
        "max_depth_m":    info.get("max_depth_m", np.nan),

        # LakeBeD HF
        "lakebed_hf_vars":     hf_vars_str if hf_vars_str else "NONE",
        "lakebed_hf_date_min": str(hf.get("hf_date_min", "N/A")),
        "lakebed_hf_date_max": str(hf.get("hf_date_max", "N/A")),

        # LakeBeD LF
        "lakebed_lf_source":   lf.get("lf_source", "N/A"),
        "lakebed_lf_vars":     lf_vars_str if lf_vars_str else "NONE",
        "lakebed_lf_date_min": str(lf.get("lf_date_min", "N/A")),
        "lakebed_lf_date_max": str(lf.get("lf_date_max", "N/A")),
        "lakebed_lf_n_obs":    lf.get("lf_n_obs", 0),

        # Local ERA5_Pretrain
        "local_file_exists":   local.get("local_exists", False),
        "local_rows":          local.get("local_rows", 0),
        "local_wq_vars":       ", ".join(sorted(local_wq)) if local_wq else "NONE",
        "local_era5_schema":   local.get("local_era5", "N/A"),
        "local_date_min":      local.get("local_date_min", "N/A"),
        "local_date_max":      local.get("local_date_max", "N/A"),
        "local_has_lat_lon":   local.get("local_has_lat", False),
        "local_is_long_format": local.get("local_is_long", False),
        "local_is_era5_air_only": is_era5_only,

        # Gap analysis
        "missing_wq_vars":     ", ".join(missing_vars) if missing_vars else "NONE",
        "needs_processing":    "YES – raw long format, no ERA5" if local.get("local_is_long") else
                               "YES – ERA5 air temp only, no lake WQ data" if is_era5_only else
                               "NO",
    }
    rows_out.append(row)

mapping_df = pd.DataFrame(rows_out)

# ─────────────────────────────────────────────────────────────
# 5. Print report
# ─────────────────────────────────────────────────────────────
print()
print("=" * 90)
print("  LAKEBED-US ↔ LOCAL ERA5_PRETRAIN MAPPING REPORT")
print("=" * 90)

for _, r in mapping_df.iterrows():
    print(f"\n{'─'*70}")
    print(f"  Lake: {r['lake_id']}  |  {r['lake_name']}  [{r['institution']}]")
    print(f"  Coords: lat={r['latitude']}, lon={r['longitude']}")
    print(f"  Size:   area={r['area_ha']} ha, mean_depth={r['mean_depth_m']} m, max_depth={r['max_depth_m']} m")

    print(f"\n  LakeBeD HF: {r['lakebed_hf_vars']}")
    if r['lakebed_hf_date_min'] != 'N/A':
        print(f"             {r['lakebed_hf_date_min']} → {r['lakebed_hf_date_max']}")

    print(f"  LakeBeD LF [{r['lakebed_lf_source']}]: {r['lakebed_lf_vars']}")
    print(f"             {r['lakebed_lf_date_min']} → {r['lakebed_lf_date_max']}  ({r['lakebed_lf_n_obs']:,} obs)")

    print(f"\n  Local file: ERA5_Pretrain_{r['lake_id']}.csv")
    print(f"    Rows: {r['local_rows']:,}  |  ERA5 schema: {r['local_era5_schema']}")
    print(f"    WQ vars present: {r['local_wq_vars']}")
    print(f"    Date range: {r['local_date_min']} → {r['local_date_max']}")
    print(f"    lat/lon in file: {r['local_has_lat_lon']}")
    if r['local_is_era5_air_only']:
        print(f"    ⚠  WARNING: 'temp' is ERA5 air temperature (mean of max/min), NOT lake water temp")
    if r['local_is_long_format']:
        print(f"    ⚠  WARNING: File is raw LakeBeD long format — not yet processed to wide+ERA5")

    print(f"\n  Missing WQ vars (LakeBeD has but local doesn't): {r['missing_wq_vars']}")
    print(f"  Needs processing: {r['needs_processing']}")

# ─────────────────────────────────────────────────────────────
# 6. Summary table
# ─────────────────────────────────────────────────────────────
print()
print("=" * 90)
print("  SUMMARY TABLE")
print("=" * 90)
summary_cols = ["lake_id", "lake_name", "institution",
                "local_rows", "local_era5_schema", "local_date_min", "local_date_max",
                "local_wq_vars", "needs_processing"]
print(mapping_df[summary_cols].to_string(index=False))

# ─────────────────────────────────────────────────────────────
# 7. Issues summary
# ─────────────────────────────────────────────────────────────
print()
print("=" * 90)
print("  ISSUES REQUIRING ACTION")
print("=" * 90)

era5_only = mapping_df[mapping_df["local_is_era5_air_only"]]
raw_long  = mapping_df[mapping_df["local_is_long_format"]]
with_gap  = mapping_df[(mapping_df["missing_wq_vars"] != "NONE") & ~mapping_df["local_is_era5_air_only"] & ~mapping_df["local_is_long_format"]]

print(f"\n  [A] {len(era5_only)} lakes with ERA5 air-temp-only files (no lake WQ data):")
for lid in era5_only["lake_id"]:
    r = era5_only[era5_only["lake_id"] == lid].iloc[0]
    print(f"       {lid} ({r['lake_name']})  —  LF available: {r['lakebed_lf_vars'][:60]}...")

print(f"\n  [B] {len(raw_long)} lakes with raw long-format files (need wide pivot + ERA5 merge):")
for lid in raw_long["lake_id"]:
    r = raw_long[raw_long["lake_id"] == lid].iloc[0]
    print(f"       {lid} ({r['lake_name']})  —  HF vars available: {r['lakebed_hf_vars']}")

if len(with_gap) > 0:
    print(f"\n  [C] {len(with_gap)} lakes with partial WQ coverage (missing variables):")
    for _, r in with_gap.iterrows():
        print(f"       {r['lake_id']} ({r['lake_name']})  —  missing: {r['missing_wq_vars']}")
else:
    print(f"\n  [C] No partial-WQ-coverage issues among the non-ERA5-only, non-long-format lakes.")

no_lat = mapping_df[~mapping_df["local_has_lat_lon"]]
print(f"\n  [D] {len(no_lat)}/{len(mapping_df)} lake files have NO lat/lon spatial context.")
print(      "       → lat/lon available in Lake_Info.csv for all 20 lakes.")

# ─────────────────────────────────────────────────────────────
# 8. Save
# ─────────────────────────────────────────────────────────────
out_csv = BASE / "lakebed_mapping_v1.csv"
mapping_df.to_csv(out_csv, index=False)
print(f"\n  Saved: {out_csv.name}  ({mapping_df.shape})")
print("  Source files untouched. Versioned output only.")
