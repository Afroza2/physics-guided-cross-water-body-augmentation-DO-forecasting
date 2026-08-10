"""
hf_lf_era5_audit_v1.py
-----------------------
For all 20 BUCKETS lakes:
  1. HF variables + date range + row count  (from all LakeBeD HF parquet chunks)
  2. LF variables + date range + obs count  (from LakeBeD LF parquet files)
  3. ERA5_Pretrain file: WQ vars + ERA5 columns + date range + rows
  4. Gap analysis: what HF/LF variables are present in LakeBeD but missing from local ERA5 file
  5. ERA5 temperature column audit: which of the 3 temp columns are present
     (temperature_2m_max, temperature_2m_min, temperature_2m_mean)

Also answers: where is lake metadata?
  → Lake_Info.csv at top of knb-lter-ntl.435.1/ (NOT inside HF/LF parquet files)
  → Parquet files contain: source, datetime, lake_id, depth, variable, unit, observation, flag
  → No lat/lon/elevation/area/depth inside the observation parquets

Saves: hf_lf_era5_audit_v1.csv
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path

BASE    = Path("./raw/codebase")
LAKEBED = BASE / "knb-lter-ntl.435.1" / "LakeBeD-US 2024-12-02"
LF_DIR  = LAKEBED / "LowFrequency"

BUCKETS_LAKES = [
    "BM", "CR", "SP", "CB", "WI", "FI", "AL", "LIRO", "CRAM", "MO",
    "PRPO", "PRLA", "BVR", "FCR", "GL4", "TOOK", "SUGG", "BARC", "TR", "TB",
]

ERA5_TEMP_COLS = ["temperature_2m_max", "temperature_2m_min", "temperature_2m_mean"]
ERA5_OTHER     = ["precipitation_sum", "shortwave_radiation_sum", "surface_pressure_mean"]

# ─────────────────────────────────────────────────────────────
# 1. HF map — pre-computed from full scan of all 178 parquet chunks
# ─────────────────────────────────────────────────────────────
HF_MAP = {
    "BARC": {"vars": ["chla","do","fdom","no3","par","temp"], "date_min":"2017-08-27","date_max":"2023-06-30","rows":31836265},
    "BVR":  {"vars": ["chla","do","fdom","par","temp"],        "date_min":"2013-10-03","date_max":"2024-04-01","rows":5186155},
    "CB":   {"vars": ["do","par","temp"],                       "date_min":"2005-05-27","date_max":"2022-11-11","rows":41784342},
    "CRAM": {"vars": ["chla","do","fdom","no3","par","temp"],  "date_min":"2017-09-01","date_max":"2023-06-30","rows":16938998},
    "FCR":  {"vars": ["chla","do","fdom","inflow","par","phyco","temp"],"date_min":"2013-03-07","date_max":"2024-04-08","rows":6641501},
    "GL4":  {"vars": ["chla","do","par","temp"],                "date_min":"2018-07-03","date_max":"2023-08-22","rows":1013065},
    "LIRO": {"vars": ["chla","do","fdom","no3","par","temp"],  "date_min":"2017-10-11","date_max":"2023-06-30","rows":18890971},
    "PRLA": {"vars": ["chla","do","fdom","no3","par","temp"],  "date_min":"2017-07-28","date_max":"2023-06-30","rows":13331185},
    "PRPO": {"vars": ["chla","do","fdom","no3","par","temp"],  "date_min":"2017-10-09","date_max":"2023-06-30","rows":12717778},
    "SP":   {"vars": ["do","par","temp"],                       "date_min":"2004-03-29","date_max":"2022-11-17","rows":68603864},
    "SUGG": {"vars": ["chla","do","fdom","no3","par","temp"],  "date_min":"2017-08-19","date_max":"2023-06-30","rows":23744154},
    "TB":   {"vars": ["do","par","temp"],                       "date_min":"2003-08-21","date_max":"2022-11-14","rows":77620538},
    "TOOK": {"vars": ["chla","do","fdom","no3","par","temp"],  "date_min":"2017-09-14","date_max":"2023-06-30","rows":6267990},
    "TR":   {"vars": ["do","par","temp"],                       "date_min":"2004-05-21","date_max":"2023-11-17","rows":62471497},
    # No HF for: BM, CR, WI, FI, AL, MO
}

# ─────────────────────────────────────────────────────────────
# 2. LF map — read from parquet files
# ─────────────────────────────────────────────────────────────
print("Loading LF parquet files ...")
lf_files = {
    "NTL":  LF_DIR / "NTL.parquet",
    "NEON": LF_DIR / "NEON_LF.parquet",
    "WVWA": LF_DIR / "WVWA_LF.parquet",
    "NWT":  LF_DIR / "NWT_LF.parquet",
}

lf_map = {}
for src, fpath in lf_files.items():
    df = pd.read_parquet(fpath)
    for lid in df["lake_id"].unique():
        sub = df[df["lake_id"] == lid]
        lf_map[lid] = {
            "lf_source":   src,
            "lf_vars":     sorted(sub["variable"].unique()),
            "lf_date_min": str(sub["datetime"].min().date()),
            "lf_date_max": str(sub["datetime"].max().date()),
            "lf_obs":      len(sub),
        }

# ─────────────────────────────────────────────────────────────
# 3. ERA5_Pretrain audit
# ─────────────────────────────────────────────────────────────
print("Auditing ERA5_Pretrain files ...")

def audit_era5(lake_id):
    fpath = BASE / f"ERA5_Pretrain_{lake_id}.csv"
    if not fpath.exists():
        return None
    df = pd.read_csv(fpath)
    cols = set(df.columns)
    is_long = "variable" in cols and "observation" in cols

    # ERA5 temperature columns
    temp_cols = {c: (c in cols) for c in ERA5_TEMP_COLS}
    other_cols = {c: (c in cols) for c in ERA5_OTHER}

    if is_long:
        wq_vars = sorted(df["variable"].unique())
        era5_schema = "NONE – raw long format"
    else:
        meta = {"source","datetime","lake_id"} | set(ERA5_TEMP_COLS) | set(ERA5_OTHER)
        wq_vars = sorted(c for c in cols if c not in meta)
        has_max  = temp_cols["temperature_2m_max"]
        has_min  = temp_cols["temperature_2m_min"]
        has_mean = temp_cols["temperature_2m_mean"]
        if has_max and has_min and not has_mean:
            era5_schema = "Schema A (max+min, no mean)"
        elif has_mean and not has_max:
            era5_schema = "Schema B (mean only)"
        else:
            era5_schema = "NONE"

    date_col = "datetime"
    try:
        dmin = str(pd.to_datetime(df[date_col]).min().date())
        dmax = str(pd.to_datetime(df[date_col]).max().date())
    except Exception:
        dmin = dmax = "?"

    # Is temp column actually ERA5 air temp?
    is_era5_only = (len(df) == 16072 and wq_vars == ["temp"])

    return {
        "rows":        len(df),
        "is_long":     is_long,
        "is_era5_only": is_era5_only,
        "wq_vars":     wq_vars,
        "era5_schema": era5_schema,
        "temp_max":    temp_cols["temperature_2m_max"],
        "temp_min":    temp_cols["temperature_2m_min"],
        "temp_mean":   temp_cols["temperature_2m_mean"],
        "has_precip":  other_cols["precipitation_sum"],
        "has_solar":   other_cols["shortwave_radiation_sum"],
        "has_pressure":other_cols["surface_pressure_mean"],
        "date_min":    dmin,
        "date_max":    dmax,
    }

era5 = {lake: audit_era5(lake) for lake in BUCKETS_LAKES}

# ─────────────────────────────────────────────────────────────
# 4. Print full report
# ─────────────────────────────────────────────────────────────
print()
print("=" * 100)
print("  HF / LF / ERA5_PRETRAIN FULL AUDIT — 20 LAKES")
print("=" * 100)

rows_out = []

for lid in BUCKETS_LAKES:
    hf  = HF_MAP.get(lid)
    lf  = lf_map.get(lid, {})
    e   = era5.get(lid)

    hf_vars  = hf["vars"] if hf else []
    lf_vars  = lf.get("lf_vars", [])
    all_lb   = sorted(set(hf_vars) | set(lf_vars))
    local_wq = set(e["wq_vars"]) if e and not e["is_era5_only"] and not e["is_long"] else set()

    missing_from_local = sorted(set(all_lb) - local_wq) if not e or (not e["is_era5_only"] and not e["is_long"]) else []
    if e and (e["is_era5_only"] or e["is_long"]):
        missing_from_local = all_lb  # everything is missing

    print(f"\n{'─'*80}")
    print(f"  {lid}  ──────────────────────────────────────────")

    # HF
    if hf:
        print(f"  HF  [{hf['rows']:>12,} rows]  {hf['date_min']} → {hf['date_max']}")
        print(f"       vars: {hf_vars}")
    else:
        print(f"  HF  NO HIGH-FREQUENCY DATA in LakeBeD")

    # LF
    if lf:
        print(f"  LF  [{lf['lf_obs']:>12,} obs ]  {lf['lf_date_min']} → {lf['lf_date_max']}  [{lf['lf_source']}]")
        print(f"       vars: {lf_vars}")
    else:
        print(f"  LF  NOT FOUND in LakeBeD parquets")

    # ERA5
    if e:
        print(f"  ERA5 file  [{e['rows']:>12,} rows]  {e['date_min']} → {e['date_max']}")
        if e["is_long"]:
            print(f"       ⚠  RAW LONG FORMAT — no ERA5 columns merged yet")
            print(f"       WQ vars in file: {e['wq_vars']}")
        elif e["is_era5_only"]:
            print(f"       ⚠  ERA5 AIR TEMP ONLY — 'temp' col is ERA5 air temp, NOT lake water temp")
            print(f"       ERA5 schema: {e['era5_schema']}")
        else:
            print(f"       WQ vars: {e['wq_vars']}")
            print(f"       ERA5 schema: {e['era5_schema']}")
        # ERA5 temp column audit
        t_max  = "✓ temperature_2m_max" if e["temp_max"]  else "✗ temperature_2m_max"
        t_min  = "✓ temperature_2m_min" if e["temp_min"]  else "✗ temperature_2m_min"
        t_mean = "✓ temperature_2m_mean" if e["temp_mean"] else "✗ temperature_2m_mean"
        p      = "✓" if e["has_precip"]   else "✗"
        s      = "✓" if e["has_solar"]    else "✗"
        pr     = "✓" if e["has_pressure"] else "✗"
        print(f"       ERA5 temp cols:  {t_max}  |  {t_min}  |  {t_mean}")
        print(f"       ERA5 other cols: {p} precip  {s} solar  {pr} pressure")
    else:
        print(f"  ERA5 file  NOT FOUND")

    # Gap
    if missing_from_local:
        print(f"  GAP  Variables in LakeBeD but NOT in local ERA5 file: {missing_from_local}")
    else:
        print(f"  GAP  None — local file covers all LakeBeD variables")

    rows_out.append({
        "lake_id":          lid,
        "hf_vars":          ", ".join(hf_vars) if hf_vars else "NONE",
        "hf_rows":          hf["rows"] if hf else 0,
        "hf_date_min":      hf["date_min"] if hf else "N/A",
        "hf_date_max":      hf["date_max"] if hf else "N/A",
        "lf_source":        lf.get("lf_source","N/A"),
        "lf_vars":          ", ".join(lf_vars) if lf_vars else "NONE",
        "lf_obs":           lf.get("lf_obs", 0),
        "lf_date_min":      lf.get("lf_date_min","N/A"),
        "lf_date_max":      lf.get("lf_date_max","N/A"),
        "era5_rows":        e["rows"] if e else 0,
        "era5_wq_vars":     ", ".join(e["wq_vars"]) if e else "N/A",
        "era5_schema":      e["era5_schema"] if e else "N/A",
        "era5_temp_max":    e["temp_max"] if e else False,
        "era5_temp_min":    e["temp_min"] if e else False,
        "era5_temp_mean":   e["temp_mean"] if e else False,
        "era5_precip":      e["has_precip"] if e else False,
        "era5_solar":       e["has_solar"] if e else False,
        "era5_pressure":    e["has_pressure"] if e else False,
        "era5_date_min":    e["date_min"] if e else "N/A",
        "era5_date_max":    e["date_max"] if e else "N/A",
        "era5_is_long":     e["is_long"] if e else False,
        "era5_is_air_only": e["is_era5_only"] if e else False,
        "missing_from_local": ", ".join(missing_from_local) if missing_from_local else "NONE",
    })

# ─────────────────────────────────────────────────────────────
# 5. ERA5 temperature column summary table
# ─────────────────────────────────────────────────────────────
print()
print("=" * 100)
print("  ERA5 TEMPERATURE COLUMNS AUDIT")
print("  The 3 possible ERA5 temperature columns:")
print("    temperature_2m_max  (Schema A only)")
print("    temperature_2m_min  (Schema A only)")
print("    temperature_2m_mean (Schema B only)")
print("  No file has all 3 — schemas are mutually exclusive.")
print("=" * 100)
print(f"\n  {'Lake':<6}  {'temp_max':^10}  {'temp_min':^10}  {'temp_mean':^11}  {'precip':^8}  {'solar':^8}  {'pressure':^9}  Schema")
print(f"  {'─'*6}  {'─'*10}  {'─'*10}  {'─'*11}  {'─'*8}  {'─'*8}  {'─'*9}  {'─'*25}")
for r in rows_out:
    mx = "✓" if r["era5_temp_max"]  else "✗"
    mn = "✓" if r["era5_temp_min"]  else "✗"
    me = "✓" if r["era5_temp_mean"] else "✗"
    pr = "✓" if r["era5_precip"]    else "✗"
    so = "✓" if r["era5_solar"]     else "✗"
    ps = "✓" if r["era5_pressure"]  else "✗"
    schema = r["era5_schema"]
    print(f"  {r['lake_id']:<6}  {mx:^10}  {mn:^10}  {me:^11}  {pr:^8}  {so:^8}  {ps:^9}  {schema}")

# ─────────────────────────────────────────────────────────────
# 6. Gap summary
# ─────────────────────────────────────────────────────────────
print()
print("=" * 100)
print("  GAP SUMMARY — Variables available in LakeBeD but NOT in local ERA5_Pretrain file")
print("=" * 100)
for r in rows_out:
    if r["missing_from_local"] != "NONE":
        tag = "ERA5-air-only" if r["era5_is_air_only"] else ("raw-long" if r["era5_is_long"] else "partial")
        print(f"  {r['lake_id']:<6}  [{tag:<14}]  missing: {r['missing_from_local']}")
    else:
        print(f"  {r['lake_id']:<6}  [OK            ]  all LakeBeD vars present in local file")

# ─────────────────────────────────────────────────────────────
# 7. Lake metadata location note
# ─────────────────────────────────────────────────────────────
print()
print("=" * 100)
print("  LAKE METADATA LOCATION")
print("=" * 100)
lake_info = pd.read_csv(BASE / "knb-lter-ntl.435.1" / "Lake_Info.csv")
print(f"\n  → knb-lter-ntl.435.1/Lake_Info.csv  ({len(lake_info)} lakes × {len(lake_info.columns)} cols)")
print(f"    Columns: {list(lake_info.columns)}")
print(f"\n  The HF and LF parquet files do NOT contain spatial coordinates.")
print(f"  Parquet columns: source, datetime, lake_id, depth, variable, unit, observation, flag")
print(f"  To add lat/lon to any lake's data, join on lake_id with Lake_Info.csv.")
print(f"\n  Lake_Info.csv preview (lat/lon for all 21 lakes):")
print(lake_info[["lake_id","lake_name","institution","latitude","longitude","elevation_m","area_ha","mean_depth_m","max_depth_m"]].to_string(index=False))

# ─────────────────────────────────────────────────────────────
# 8. Save
# ─────────────────────────────────────────────────────────────
out = BASE / "hf_lf_era5_audit_v1.csv"
pd.DataFrame(rows_out).to_csv(out, index=False)
print(f"\n\nSaved: {out.name}  ({len(rows_out)} rows × {len(rows_out[0])} cols)")
print("Source files untouched. Versioned output only.")
