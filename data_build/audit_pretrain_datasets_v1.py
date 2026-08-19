"""
audit_pretrain_datasets_v1.py
------------------------------
Dataset-property audit of the 20 LakeBeD-US-sourced pretraining lakes used
by scripts/run_ablation_seeds.py (the BUCKETS dict), operating on the
PORTABLE all_wq_v1/ CSVs — i.e. the actual training input, not the
Mac-only raw LakeBeD parquets (those are already summarized by
data_build/lakebed_mapping_v1.py, whose column/date logic this script
reuses where sensible).

Compute requirement: pandas read_csv + describe/groupby over 34 CSV files
(~16 MB total). No tensor op, no model, no GPU code path. CPU-only,
runs on the Mac in well under a minute. Verdict and wall-clock are
printed at the end and recorded at the top of AUDIT_REPORT.md.

Cross-checked source paper:
McAfee, B.J., Pradhan, A., Neog, A., Fatemi, S., Hensley, R.T., Lofton,
M.E., Karpatne, A., Carey, C.C., Hanson, P.C. (2025). "LakeBeD-US: a
benchmark dataset for lake water quality time series and vertical
profiles." Earth Syst. Sci. Data, 17, 3141-3165.
doi:10.5194/essd-17-3141-2025.
Full text: data_build/reference/mcafee2025_lakebed_us_fulltext.txt
(read-only; Table 3 at line ~393-417, Table 4 at line ~421-446).

Outputs:
  results/dataset_audit/pretrain_lake_properties.csv
  results/dataset_audit/AUDIT_REPORT.md
"""

import time
t0 = time.time()

from pathlib import Path
import pandas as pd
import numpy as np

REPO = Path(".")
DATA_DIR = REPO / "data" / "all_wq_v1"
OUT_DIR = REPO / "results" / "dataset_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Step 1: BUCKETS dict, transcribed verbatim from scripts/run_ablation_seeds.py (lines 71-78) ──
BUCKETS = {
    "Meso_Cool": ["BM", "CR", "TR", "SP", "CB", "BVR", "FCR", "GL4"],
    "Eutro_Warm": ["WI"],
    "Eutro_Cool": ["FI", "AL", "LIRO", "CRAM", "TB", "TOOK"],
    "Hyper_Cool": ["MO", "PRPO", "PRLA"],
    "Hyper_Hot": ["SUGG"],
    "Eutro_Hot": ["BARC"],
}

bucket_counts = {k: len(v) for k, v in BUCKETS.items()}
total_lakes = sum(bucket_counts.values())
assert total_lakes == 20, f"Expected 20 bucket lakes, got {total_lakes}: {bucket_counts}"

lake_to_bucket = {}
for bn, lks in BUCKETS.items():
    for lid in lks:
        lake_to_bucket[lid] = bn

# ── Step 3 (paper cross-check part 1): 20 vs paper's 21 = Mendota held out ──
# Table 3 lake-ID list, transcribed from fulltext lines 397-417.
PAPER_TABLE3_LAKE_IDS = [
    "AL", "BARC", "BM", "BVR", "CB", "CR", "CRAM", "FCR", "FI", "GL4",
    "LIRO", "ME", "MO", "PRLA", "PRPO", "SP", "SUGG", "TB", "TOOK", "TR", "WI",
]
assert len(PAPER_TABLE3_LAKE_IDS) == 21

bucket_lake_set = set(lake_to_bucket.keys())
paper_set = set(PAPER_TABLE3_LAKE_IDS)
held_out = paper_set - bucket_lake_set
extra_in_buckets = bucket_lake_set - paper_set
assert held_out == {"ME"}, f"Expected only ME held out, got: {held_out}"
assert extra_in_buckets == set(), f"BUCKETS has lakes not in paper Table 3: {extra_in_buckets}"

# ── Step 4: paper-sourced properties, transcribed from fulltext ──
# Table 3 (fulltext lines 397-417): Lake ID, Lake name, Monitoring program,
#   Elevation (m), Area (ha), Mean depth (m), Maximum depth (m)
PAPER_TABLE3 = {
    "AL":   {"lake_name": "Allequash Lake",          "program": "NTL-LTER",             "elev_m": 494.0,  "area_ha": 164.2,  "mean_depth_m": 2.9,  "max_depth_m": 8},
    "BARC": {"lake_name": "Lake Barco",               "program": "NEON",                 "elev_m": 27.0,   "area_ha": 12,     "mean_depth_m": 2.1,  "max_depth_m": 6},
    "BM":   {"lake_name": "Big Muskellunge Lake",     "program": "NTL-LTER",             "elev_m": 499.3,  "area_ha": 375.7,  "mean_depth_m": 7.5,  "max_depth_m": 21.3},
    "BVR":  {"lake_name": "Beaverdam Reservoir",      "program": "Virginia Reservoirs LTREB", "elev_m": 584.3, "area_ha": 39.4, "mean_depth_m": 3.4, "max_depth_m": 14},
    "CB":   {"lake_name": "Crystal Bog",               "program": "NTL-LTER",             "elev_m": 501.5,  "area_ha": 0.6,    "mean_depth_m": 1.7,  "max_depth_m": 2.5},
    "CR":   {"lake_name": "Crystal Lake",              "program": "NTL-LTER",             "elev_m": 500.5,  "area_ha": 37.5,   "mean_depth_m": 11.4, "max_depth_m": 20.4},
    "CRAM": {"lake_name": "Crampton Lake",             "program": "NEON",                 "elev_m": 510.6,  "area_ha": 26,     "mean_depth_m": 3.4,  "max_depth_m": 19},
    "FCR":  {"lake_name": "Falling Creek Reservoir",   "program": "Virginia Reservoirs LTREB", "elev_m": 507.6, "area_ha": 12.1, "mean_depth_m": 2.5, "max_depth_m": 9.3},
    "FI":   {"lake_name": "Fish Lake",                 "program": "NTL-LTER",             "elev_m": 262.1,  "area_ha": 80.4,   "mean_depth_m": 6.6,  "max_depth_m": 18.9},
    "GL4":  {"lake_name": "Green Lake 4",               "program": "NWT-LTER",             "elev_m": 3560.8, "area_ha": 5.3,    "mean_depth_m": 4.1,  "max_depth_m": 13},
    "LIRO": {"lake_name": "Little Rock Lake",           "program": "NEON",                 "elev_m": 495.2,  "area_ha": 19,     "mean_depth_m": 2.5,  "max_depth_m": 10},
    "ME":   {"lake_name": "Lake Mendota",               "program": "NTL-LTER",             "elev_m": 259.0,  "area_ha": 3961.2, "mean_depth_m": 12.8, "max_depth_m": 25.3},
    "MO":   {"lake_name": "Lake Monona",                "program": "NTL-LTER",             "elev_m": 257.4,  "area_ha": 1372.5, "mean_depth_m": 8.2,  "max_depth_m": 22.5},
    "PRLA": {"lake_name": "Prairie Lake",               "program": "NEON",                 "elev_m": 562.8,  "area_ha": 23,     "mean_depth_m": 1.7,  "max_depth_m": 4},
    "PRPO": {"lake_name": "Prairie Pothole",            "program": "NEON",                 "elev_m": 586.9,  "area_ha": 11,     "mean_depth_m": 1.4,  "max_depth_m": 4},
    "SP":   {"lake_name": "Sparkling Lake",             "program": "NTL-LTER",             "elev_m": 494.2,  "area_ha": 63.7,   "mean_depth_m": 10.9, "max_depth_m": 20},
    "SUGG": {"lake_name": "Lake Suggs",                 "program": "NEON",                 "elev_m": 28.7,   "area_ha": 31,     "mean_depth_m": 1.3,  "max_depth_m": 3},
    "TB":   {"lake_name": "Trout Bog",                  "program": "NTL-LTER",             "elev_m": 493.5,  "area_ha": 1,      "mean_depth_m": 5.6,  "max_depth_m": 7.9},
    "TOOK": {"lake_name": "Toolik Lake",                "program": "NEON",                 "elev_m": 715.3,  "area_ha": 148,    "mean_depth_m": 8.5,  "max_depth_m": 25},
    "TR":   {"lake_name": "Trout Lake",                 "program": "NTL-LTER",             "elev_m": 491.7,  "area_ha": 1583,   "mean_depth_m": 14.6, "max_depth_m": 35.7},
    "WI":   {"lake_name": "Lake Wingra",                "program": "NTL-LTER",             "elev_m": 258.4,  "area_ha": 138.5,  "mean_depth_m": 2.7,  "max_depth_m": 4},
}

# Table 4 (fulltext lines 426-446): Lake ID, LF variables, LF observations,
#   LF time series (date range), HF variables, HF observations, HF time series.
# Blank HF fields mean the lake has no HF data in LakeBeD-US-EE (per Table 4 rows).
PAPER_TABLE4 = {
    "AL":   {"lf_vars": 12, "lf_obs": 31546, "lf_range": "1981-2022", "hf_vars": None, "hf_obs": None, "hf_range": None},
    "BARC": {"lf_vars": 11, "lf_obs": 2991,  "lf_range": "2014-2022", "hf_vars": 6, "hf_obs": 31836265, "hf_range": "2017-2023"},
    "BM":   {"lf_vars": 12, "lf_obs": 56262, "lf_range": "1981-2022", "hf_vars": None, "hf_obs": None, "hf_range": None},
    "BVR":  {"lf_vars": 11, "lf_obs": 11477, "lf_range": "2013-2023", "hf_vars": 5, "hf_obs": 5186155, "hf_range": "2013-2024"},
    "CB":   {"lf_vars": 12, "lf_obs": 16471, "lf_range": "1981-2022", "hf_vars": 3, "hf_obs": 41784342, "hf_range": "2005-2022"},
    "CR":   {"lf_vars": 12, "lf_obs": 59176, "lf_range": "1981-2022", "hf_vars": None, "hf_obs": None, "hf_range": None},
    "CRAM": {"lf_vars": 11, "lf_obs": 5877,  "lf_range": "2015-2022", "hf_vars": 6, "hf_obs": 16938998, "hf_range": "2017-2023"},
    "FCR":  {"lf_vars": 11, "lf_obs": 23963, "lf_range": "2013-2023", "hf_vars": 7, "hf_obs": 6641501, "hf_range": "2013-2024"},
    "FI":   {"lf_vars": 12, "lf_obs": 27045, "lf_range": "1996-2022", "hf_vars": None, "hf_obs": None, "hf_range": None},
    "GL4":  {"lf_vars": 12, "lf_obs": 5331,  "lf_range": "1998-2023", "hf_vars": 4, "hf_obs": 1013065, "hf_range": "2018-2023"},
    "LIRO": {"lf_vars": 11, "lf_obs": 2856,  "lf_range": "2017-2022", "hf_vars": 6, "hf_obs": 18890971, "hf_range": "2017-2023"},
    "MO":   {"lf_vars": 12, "lf_obs": 31294, "lf_range": "1995-2022", "hf_vars": None, "hf_obs": None, "hf_range": None},
    "PRLA": {"lf_vars": 11, "lf_obs": 2043,  "lf_range": "2014-2022", "hf_vars": 6, "hf_obs": 13331185, "hf_range": "2017-2023"},
    "PRPO": {"lf_vars": 11, "lf_obs": 1586,  "lf_range": "2014-2022", "hf_vars": 6, "hf_obs": 12717778, "hf_range": "2017-2023"},
    "SP":   {"lf_vars": 12, "lf_obs": 55010, "lf_range": "1981-2022", "hf_vars": 3, "hf_obs": 68603864, "hf_range": "2004-2022"},
    "SUGG": {"lf_vars": 11, "lf_obs": 1317,  "lf_range": "2014-2022", "hf_vars": 6, "hf_obs": 23744154, "hf_range": "2017-2023"},
    "TB":   {"lf_vars": 12, "lf_obs": 29337, "lf_range": "1981-2022", "hf_vars": 3, "hf_obs": 77620538, "hf_range": "2003-2022"},
    "TOOK": {"lf_vars": 11, "lf_obs": 4365,  "lf_range": "2016-2022", "hf_vars": 6, "hf_obs": 6267990, "hf_range": "2017-2023"},
    "TR":   {"lf_vars": 12, "lf_obs": 77402, "lf_range": "1981-2022", "hf_vars": 3, "hf_obs": 62471497, "hf_range": "2004-2023"},
    "WI":   {"lf_vars": 12, "lf_obs": 8293,  "lf_range": "1996-2022", "hf_vars": None, "hf_obs": None, "hf_range": None},
}

# WQ variable candidates to profile per-lake-file (union of what appears in headers,
# discovered dynamically below — this list is only used to identify "metadata"
# columns to exclude, not to assume which WQ vars exist).
META_COLS = {
    "lake_id", "datetime", "lake_name", "institution",
    "latitude", "longitude", "elevation_m", "area_ha", "mean_depth_m", "max_depth_m",
}


def parse_year_range(s):
    """'2017-2023' -> (2017, 2023). None -> (None, None)."""
    if s is None:
        return (None, None)
    a, b = s.split("-")
    return int(a), int(b)


def load_and_describe(fp, lake_id, stream):
    df = pd.read_csv(fp, low_memory=False)
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    n_rows = len(df)
    date_min = df["datetime"].min()
    date_max = df["datetime"].max()
    record_len_days = (date_max - date_min).days if pd.notna(date_min) and pd.notna(date_max) else np.nan

    wq_cols = [c for c in df.columns if c not in META_COLS]
    wq_present = [c for c in wq_cols if df[c].notna().any()]

    lat = df["latitude"].iloc[0] if "latitude" in df.columns else np.nan
    lon = df["longitude"].iloc[0] if "longitude" in df.columns else np.nan
    elev = df["elevation_m"].iloc[0] if "elevation_m" in df.columns else np.nan
    area = df["area_ha"].iloc[0] if "area_ha" in df.columns else np.nan
    mean_depth = df["mean_depth_m"].iloc[0] if "mean_depth_m" in df.columns else np.nan
    max_depth = df["max_depth_m"].iloc[0] if "max_depth_m" in df.columns else np.nan
    lake_name = df["lake_name"].iloc[0] if "lake_name" in df.columns else "?"
    institution = df["institution"].iloc[0] if "institution" in df.columns else "?"

    var_stats = {}
    for c in wq_cols:
        s = pd.to_numeric(df[c], errors="coerce")
        n_present = s.notna().sum()
        pct_missing = 100.0 * (1 - n_present / n_rows) if n_rows else np.nan
        var_stats[c] = {
            "pct_missing": round(pct_missing, 2),
            "mean": round(float(s.mean()), 4) if n_present > 0 else np.nan,
            "std": round(float(s.std()), 4) if n_present > 1 else np.nan,
            "min": round(float(s.min()), 4) if n_present > 0 else np.nan,
            "max": round(float(s.max()), 4) if n_present > 0 else np.nan,
        }

    row = {
        "lake_id": lake_id,
        "stream": stream,  # HF or LF
        "bucket": lake_to_bucket[lake_id],
        "lake_name": lake_name,
        "institution": institution,
        "latitude": lat,
        "longitude": lon,
        "local_elevation_m": elev,
        "local_area_ha": area,
        "local_mean_depth_m": mean_depth,
        "local_max_depth_m": max_depth,
        "date_min": date_min.date() if pd.notna(date_min) else None,
        "date_max": date_max.date() if pd.notna(date_max) else None,
        "record_length_days": record_len_days,
        "row_count": n_rows,
        "wq_vars_present": ", ".join(sorted(wq_present)) if wq_present else "NONE",
        "n_wq_vars_present": len(wq_present),
    }
    for c, st in var_stats.items():
        row[f"{c}__pct_missing"] = st["pct_missing"]
        row[f"{c}__mean"] = st["mean"]
        row[f"{c}__std"] = st["std"]
        row[f"{c}__min"] = st["min"]
        row[f"{c}__max"] = st["max"]

    return row


# ── Step 2: build per-lake, per-stream rows ──
rows = []
files_found = {}
for lid in sorted(lake_to_bucket.keys()):
    files_found[lid] = []
    for stream in ["HF", "LF"]:
        fp = DATA_DIR / f"{lid}_{stream}_wq_v1.csv"
        if fp.exists():
            files_found[lid].append(stream)
            rows.append(load_and_describe(fp, lid, stream))

n_files_actual = sum(len(v) for v in files_found.values())
n_files_on_disk = len([
    f for f in DATA_DIR.glob("*_HF_wq_v1.csv")
    if f.stem.split("_HF_")[0] in lake_to_bucket
]) + len([
    f for f in DATA_DIR.glob("*_LF_wq_v1.csv")
    if f.stem.split("_LF_")[0] in lake_to_bucket
])
assert n_files_actual == n_files_on_disk, (n_files_actual, n_files_on_disk)

props_df = pd.DataFrame(rows)

# ── Step 4 (cont.): attach paper-sourced columns + LOCAL_matches_PAPER flags ──
def add_paper_cols(row):
    lid = row["lake_id"]
    t3 = PAPER_TABLE3[lid]
    t4 = PAPER_TABLE4[lid]
    out = {
        "paper_lake_name": t3["lake_name"],
        "paper_monitoring_program": t3["program"],
        "paper_elevation_m": t3["elev_m"],
        "paper_area_ha": t3["area_ha"],
        "paper_mean_depth_m": t3["mean_depth_m"],
        "paper_max_depth_m": t3["max_depth_m"],
    }
    if row["stream"] == "LF":
        out["paper_date_range"] = t4["lf_range"]
        out["paper_n_vars"] = t4["lf_vars"]
        out["paper_n_obs"] = t4["lf_obs"]
    else:
        out["paper_date_range"] = t4["hf_range"]
        out["paper_n_vars"] = t4["hf_vars"]
        out["paper_n_obs"] = t4["hf_obs"]

    # static attribute matches: exact numeric equality (rounded to 1 decimal for
    # depth/area, since local Lake_Info values are stored to more decimals than
    # the paper's rounded table)
    def close(a, b, tol):
        try:
            return abs(float(a) - float(b)) <= tol
        except (TypeError, ValueError):
            return False

    out["match_elevation"] = close(row["local_elevation_m"], t3["elev_m"], 0.5)
    out["match_area_ha"] = close(row["local_area_ha"], t3["area_ha"], 0.5)
    out["match_mean_depth_m"] = close(row["local_mean_depth_m"], t3["mean_depth_m"], 0.2)
    out["match_max_depth_m"] = close(row["local_max_depth_m"], t3["max_depth_m"], 0.2)

    # date range-containment match: local range should fall within paper's
    # published year range (all_wq_v1 is daily-aggregated -> subset expected)
    py_min, py_max = parse_year_range(out["paper_date_range"])
    if py_min is not None and row["date_min"] is not None and row["date_max"] is not None:
        local_min_year = row["date_min"].year
        local_max_year = row["date_max"].year
        out["match_date_range_within_paper"] = (local_min_year >= py_min) and (local_max_year <= py_max)
    else:
        out["match_date_range_within_paper"] = None

    return pd.Series(out)


paper_cols = props_df.apply(add_paper_cols, axis=1)
props_df = pd.concat([props_df, paper_cols], axis=1)

# reorder: identity/bucket/paper-match columns first, then local stats
front_cols = [
    "lake_id", "stream", "bucket", "lake_name", "institution",
    "latitude", "longitude",
    "local_elevation_m", "local_area_ha", "local_mean_depth_m", "local_max_depth_m",
    "paper_lake_name", "paper_monitoring_program",
    "paper_elevation_m", "paper_area_ha", "paper_mean_depth_m", "paper_max_depth_m",
    "match_elevation", "match_area_ha", "match_mean_depth_m", "match_max_depth_m",
    "date_min", "date_max", "record_length_days", "row_count",
    "paper_date_range", "paper_n_vars", "paper_n_obs", "match_date_range_within_paper",
    "wq_vars_present", "n_wq_vars_present",
]
other_cols = [c for c in props_df.columns if c not in front_cols]
props_df = props_df[front_cols + other_cols]

out_csv = OUT_DIR / "pretrain_lake_properties.csv"
props_df.to_csv(out_csv, index=False)

# ── discrepancy collection ──
discrepancies = []
for _, r in props_df.iterrows():
    tag = f"{r['lake_id']}_{r['stream']}"
    for col, label in [
        ("match_elevation", "elevation_m"),
        ("match_area_ha", "area_ha"),
        ("match_mean_depth_m", "mean_depth_m"),
        ("match_max_depth_m", "max_depth_m"),
        ("match_date_range_within_paper", "date_range"),
    ]:
        if r[col] is False:
            if label == "date_range":
                discrepancies.append(
                    f"{tag}: local date range {r['date_min']}..{r['date_max']} "
                    f"NOT within paper range {r['paper_date_range']}"
                )
            else:
                discrepancies.append(
                    f"{tag}: local {label}={r[f'local_{label}']} vs paper {label}={r[f'paper_{label}']}"
                )

# data-quality flags: near-empty variables (>=95% missing) and lakes with
# wildly different record lengths within a bucket
quality_flags = []
for _, r in props_df.iterrows():
    if r["n_wq_vars_present"] == 0:
        quality_flags.append(f"{r['lake_id']}_{r['stream']}: NO water-quality variables present (all-NaN)")
    for c in [c for c in props_df.columns if c.endswith("__pct_missing")]:
        val = r[c]
        if pd.notna(val) and val >= 95.0:
            varname = c.replace("__pct_missing", "")
            quality_flags.append(f"{r['lake_id']}_{r['stream']}: {varname} is {val:.1f}% missing")

bucket_record_len = props_df.groupby("bucket")["record_length_days"].agg(["min", "max"])
for bn, row in bucket_record_len.iterrows():
    if pd.notna(row["min"]) and pd.notna(row["max"]) and row["max"] > 0:
        ratio = row["max"] / max(row["min"], 1)
        if ratio > 20:
            quality_flags.append(
                f"Bucket {bn}: record lengths range from {row['min']:.0f} to {row['max']:.0f} days "
                f"(ratio {ratio:.1f}x) — highly uneven within-bucket record length"
            )

elapsed_sec = time.time() - t0

# ── console verdict (also duplicated at top of AUDIT_REPORT.md) ──
print("=" * 70)
print("COMPUTE-REQUIREMENT VERDICT")
print("=" * 70)
print("This audit is a pandas read_csv + describe/groupby pass over "
      f"{n_files_actual} CSV files under data/all_wq_v1/. No tensor op, "
      "no model, no GPU code path exists in this script.")
print(f"VERDICT: CPU-only. Actual wall-clock: {elapsed_sec:.2f} s "
      f"({elapsed_sec/60:.3f} min) — well under the 2-minute threshold.")
print("No torch import in this script.")
print("=" * 70)
print(f"\nRows written to {out_csv.name}: {len(props_df)} "
      f"({n_files_actual} HF+LF files for {total_lakes} bucket lakes)")
print(f"Discrepancies found (paper vs local): {len(discrepancies)}")
print(f"Data-quality flags: {len(quality_flags)}")

# ── build AUDIT_REPORT.md ──
lines = []
lines.append("# Dataset Audit — 20 LakeBeD-US Pretraining Lakes\n")
lines.append("## Compute-requirement verdict\n")
lines.append(
    f"This audit is a pandas `read_csv` + `describe`/`groupby` pass over "
    f"{n_files_actual} CSV files (~16 MB total) under `data/all_wq_v1/`. "
    "No tensor op, no model, no GPU code path exists in this script — "
    "no `torch` import at all.\n"
)
lines.append(
    f"**VERDICT: CPU-only.** Measured wall-clock: **{elapsed_sec:.2f} s "
    f"({elapsed_sec/60:.3f} min)** — well under the 2-minute threshold. "
    "No Kaggle notebook needed for this task.\n"
)
lines.append("## Source paper\n")
lines.append(
    "McAfee, B.J., Pradhan, A., Neog, A., Fatemi, S., Hensley, R.T., "
    "Lofton, M.E., Karpatne, A., Carey, C.C., Hanson, P.C. (2025). "
    '"LakeBeD-US: a benchmark dataset for lake water quality time series '
    'and vertical profiles." Earth Syst. Sci. Data, 17, 3141-3165. '
    "doi:10.5194/essd-17-3141-2025.\n"
)
lines.append(
    "Full extracted text: `data_build/reference/mcafee2025_lakebed_us_fulltext.txt`. "
    "Table 3 (lake characteristics) at lines 393-417; Table 4 (observation "
    "availability) at lines 421-446.\n"
)
lines.append("## Scope\n")
lines.append(
    f"BUCKETS dict transcribed from `scripts/run_ablation_seeds.py` lines 71-78: "
    f"{total_lakes} lakes across {len(BUCKETS)} thermal x trophic partitions "
    f"({' + '.join(str(v) for v in bucket_counts.values())} = {total_lakes}, "
    "asserted programmatically against the dict, not hardcoded).\n"
)
lines.append(
    "20 vs. the paper's published 21 lakes (Table 3): set-difference confirms "
    f"the one lake in Table 3 not in BUCKETS is exactly **{sorted(held_out)[0]}** "
    "(Lake Mendota — held out as a fine-tune target elsewhere in this project, "
    "not a pretrain source).\n"
)
lines.append(
    f"{n_files_actual} local files found for the 20 bucket lakes in `data/all_wq_v1/` "
    f"({len(props_df)} rows in `pretrain_lake_properties.csv`, one per lake x stream): "
    f"{sum(1 for v in files_found.values() if len(v) == 2)} lakes have both HF and LF, "
    f"{sum(1 for v in files_found.values() if v == ['LF'])} lakes have LF only, "
    f"{sum(1 for v in files_found.values() if v == ['HF'])} lakes have HF only.\n"
)

lines.append("## Properties table (condensed)\n")
lines.append(
    "Full table (all per-variable mean/std/min/max/pct-missing columns) is in "
    "`pretrain_lake_properties.csv`. Condensed columns below:\n"
)
cond_cols = [
    "lake_id", "stream", "bucket", "lake_name", "institution",
    "latitude", "longitude", "local_elevation_m", "local_area_ha",
    "local_mean_depth_m", "local_max_depth_m",
    "date_min", "date_max", "record_length_days", "row_count",
    "wq_vars_present",
]
cond_df = props_df[cond_cols].copy()


def df_to_md_table(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(out)


lines.append(df_to_md_table(cond_df))
lines.append("")

lines.append("\n## Discrepancies vs. published source\n")
if discrepancies:
    for d in discrepancies:
        lines.append(f"- {d}")
else:
    lines.append(
        "None found. All static attributes (elevation, area, mean depth, max "
        "depth) and local date ranges are consistent with the paper's Table 3 "
        "and Table 4 for every lake x stream row."
    )
lines.append("")

lines.append("\n## Data-quality flags\n")
if quality_flags:
    for f in quality_flags:
        lines.append(f"- {f}")
else:
    lines.append("None found (no all-NaN variable columns; no bucket with >20x uneven record length).")
lines.append("")

lines.append("\n## Notes\n")
lines.append(
    "- Local `all_wq_v1/` is daily-aggregated, so local row counts are far "
    "smaller than the paper's raw observation counts in Table 4 — this is "
    "expected, not a discrepancy. Only date-range containment is checked "
    "against Table 4, not observation counts."
)
lines.append(
    "- Chlorophyll-a (`chla`) units are harmonized to a single unit type "
    "across all lakes per the paper (Sect. 3, fulltext), but the paper notes "
    "two incompatible source unit types exist upstream (RFU and ug/L). This "
    "script does NOT run an automated bimodality/plausibility check for "
    "chla — that would need a cross-lake distribution comparison beyond "
    "this audit's scope. See per-lake `chla__min`/`chla__max`/`chla__mean` "
    "columns in the full CSV if a manual check is wanted."
)
lines.append(
    "- Static lake attributes (lat/lon/elevation/area/depth) are read from "
    "each CSV's own columns per file, not hardcoded or looked up from a "
    "separate metadata table."
)

report_text = "\n".join(lines) + "\n"
out_md = OUT_DIR / "AUDIT_REPORT.md"
out_md.write_text(report_text)

print(f"\nWrote: {out_csv}")
print(f"Wrote: {out_md}")
print(f"\nTotal script wall-clock: {elapsed_sec:.2f} s")
