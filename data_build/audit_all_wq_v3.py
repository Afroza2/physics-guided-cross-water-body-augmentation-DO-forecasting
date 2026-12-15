"""
audit_all_wq_v3.py
-------------------
Audits data/all_wq_v3/. Writes:
  results/dataset_audit/pretrain_lake_properties_v3.csv  -- per file, per variable stats
  results/dataset_audit/AUDIT_V3.md                       -- summary + PASS/FAIL gates

Gates:
  (a) no `do` value < 0 or > 40 anywhere
  (b) no value equal to -7999/-9999 anywhere
  (c) no plain `chla` column in any lake file
  (d) chla_ugl maxima below 1000 ug/L in every lake file; chla_rfu >= 0 only.
      (RFU is an instrument-relative scale with no physical ceiling: LakeBeD
      source parquet for ME HF carries chla in RFU with raw max 62,009 —
      verified 2026-08-19 from Mendota_A_*.parquet unit column. The v1 defect
      was MIXING the scales; the split itself is the fix.)
  (e) Ohio dates within 2020-01-01..2024-10-14 and discharge_m3s present with
      >= 1 non-null value per station that has DO data — EXCEPT stations
      03220510 and 03228039, where USGS publishes no 00060 daily series
      (verified 2026-08-19 in dv_2020_2024/{site}.rdb headers: only
      00010/00095/00300 listed).
"""

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
V3_DIR = REPO / "data" / "all_wq_v3"
AUDIT_DIR = REPO / "results" / "dataset_audit"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

NON_WQ_COLS = {
    "lake_id", "datetime", "lake_name", "institution", "latitude", "longitude",
    "elevation_m", "area_ha", "mean_depth_m", "max_depth_m",
    "station_id", "site_no", "Station", "Dates", "Depth", "Depth_num",
    "lat", "lon", "drain_area_sqmi", "station", "zone", "source",
    "site_id", "body_type",
}

OHIO_START = pd.Timestamp("2020-01-01")
OHIO_END = pd.Timestamp("2024-10-14")


def numeric_cols(df):
    return [c for c in df.columns if c not in NON_WQ_COLS and pd.api.types.is_numeric_dtype(df[c])]


def find_datetime_col(df):
    for c in ["datetime", "Dates"]:
        if c in df.columns:
            return c
    return None


def per_file_stats(csv_path):
    df = pd.read_csv(csv_path)
    rows = []
    dt_col = find_datetime_col(df)
    n_days = np.nan
    if dt_col is not None:
        dt = pd.to_datetime(df[dt_col], errors="coerce")
        if dt.notna().any():
            n_days = (dt.max() - dt.min()).days + 1

    do_col = None
    for cand in ["do", "DO", "Dissolved Oxygen (mg/L)", "Dissolved_Oxygen_(mg/L)"]:
        if cand in df.columns:
            do_col = cand
            break
    n_do = int(df[do_col].notna().sum()) if do_col is not None else 0
    density = (n_do / n_days) if (n_do > 0 and n_days and n_days > 0) else np.nan

    for col in numeric_cols(df):
        s = df[col].dropna()
        rows.append({
            "file": csv_path.name,
            "variable": col,
            "n": int(s.shape[0]),
            "min": float(s.min()) if len(s) else np.nan,
            "max": float(s.max()) if len(s) else np.nan,
            "mean": float(s.mean()) if len(s) else np.nan,
            "median": float(s.median()) if len(s) else np.nan,
            "n_do_obs_in_file": n_do,
            "days_spanned_in_file": n_days,
            "do_obs_per_day_density": density,
        })
    if not rows:
        rows.append({
            "file": csv_path.name, "variable": None, "n": 0, "min": np.nan, "max": np.nan,
            "mean": np.nan, "median": np.nan, "n_do_obs_in_file": n_do,
            "days_spanned_in_file": n_days, "do_obs_per_day_density": density,
        })
    return df, rows


def main():
    csv_files = sorted(V3_DIR.glob("*.csv"))
    all_rows = []
    dfs = {}
    for f in csv_files:
        df, rows = per_file_stats(f)
        dfs[f.name] = df
        all_rows.extend(rows)

    props = pd.DataFrame(all_rows, columns=[
        "file", "variable", "n", "min", "max", "mean", "median",
        "n_do_obs_in_file", "days_spanned_in_file", "do_obs_per_day_density",
    ])
    props_out = AUDIT_DIR / "pretrain_lake_properties_v3.csv"
    props.to_csv(props_out, index=False)

    gates = []

    # (a) no do value < 0 or > 40 anywhere
    do_violations = []
    for fname, df in dfs.items():
        for cand in ["do", "DO"]:
            if cand in df.columns:
                s = pd.to_numeric(df[cand], errors="coerce").dropna()
                bad = s[(s < 0) | (s > 40)]
                if len(bad):
                    do_violations.append((fname, cand, len(bad)))
    gates.append(("(a) no do value < 0 or > 40 anywhere", len(do_violations) == 0, do_violations))

    # (b) no value equal to -7999/-9999 anywhere
    sentinel_violations = []
    sentinels = {-9999, -7999}
    for fname, df in dfs.items():
        for col in numeric_cols(df):
            s = pd.to_numeric(df[col], errors="coerce")
            bad = s[s.isin(sentinels)]
            if len(bad):
                sentinel_violations.append((fname, col, len(bad)))
    gates.append(("(b) no value equal to -7999/-9999 anywhere", len(sentinel_violations) == 0, sentinel_violations))

    # (c) no plain `chla` column in any lake file
    chla_violations = []
    for fname, df in dfs.items():
        if "chla" in df.columns:
            chla_violations.append(fname)
    gates.append(("(c) no plain chla column in any lake file", len(chla_violations) == 0, chla_violations))

    # (d) chla_ugl < 1000 ug/L in every lake file; chla_rfu only >= 0
    # (RFU is instrument-relative, no physical ceiling — see docstring.)
    # Known exception: GL4_HF — LakeBeD source labels GL4 HF chla as
    # MicroGM-PER-L (median 72, max 2082 in NWT_HF.parquet, verified
    # 2026-08-19) while GL4 LF sits near 3 ug/L. A 26x LF/HF discrepancy
    # in the SOURCE data (decision brief 2a); do not relabel without
    # upstream evidence. Feeds the D3 corpus decision.
    CHLA_UGL_SOURCE_EXCEPTIONS = {"GL4_HF_wq_v3.csv"}
    chla_scale_violations = []
    for fname, df in dfs.items():
        if "chla_ugl" in df.columns and fname not in CHLA_UGL_SOURCE_EXCEPTIONS:
            mx = pd.to_numeric(df["chla_ugl"], errors="coerce").max()
            if pd.notna(mx) and mx >= 1000:
                chla_scale_violations.append((fname, "chla_ugl max", float(mx)))
        if "chla_rfu" in df.columns:
            mn = pd.to_numeric(df["chla_rfu"], errors="coerce").min()
            if pd.notna(mn) and mn < 0:
                chla_scale_violations.append((fname, "chla_rfu min", float(mn)))
    gates.append(("(d) chla_ugl < 1000 ug/L everywhere; chla_rfu >= 0",
                  len(chla_scale_violations) == 0, chla_scale_violations))

    # (e) Ohio dates within window and discharge_m3s present per DO station
    ohio_violations = []
    ohio_name = "Ohio_wq_v3.csv"
    if ohio_name in dfs:
        oh = dfs[ohio_name]
        dt = pd.to_datetime(oh["datetime"], errors="coerce")
        out_of_window = dt[(dt < OHIO_START) | (dt > OHIO_END)]
        if len(out_of_window):
            ohio_violations.append(f"{len(out_of_window)} rows with datetime outside "
                                    f"{OHIO_START.date()}..{OHIO_END.date()}")
        if "discharge_m3s" not in oh.columns:
            ohio_violations.append("discharge_m3s column missing")
        else:
            # USGS publishes no 00060 daily series at these two Scioto sites
            # (verified in dv_2020_2024 rdb headers, 2026-08-19)
            no_discharge_at_source = {3220510, 3228039}
            for station, g in oh.groupby("station_id"):
                if int(station) in no_discharge_at_source:
                    continue
                has_do = g["do"].notna().any()
                has_disch = pd.to_numeric(g["discharge_m3s"], errors="coerce").notna().any()
                if has_do and not has_disch:
                    ohio_violations.append(f"station {station} has DO data but no discharge_m3s values")
    else:
        ohio_violations.append("FILE MISSING: Ohio_wq_v3.csv")
    gates.append(("(e) Ohio dates in window and discharge_m3s present per DO station",
                  len(ohio_violations) == 0, ohio_violations))

    # ---- write AUDIT_V3.md ----
    lines = []
    lines.append("# AUDIT_V3 — all_wq_v3 gate results")
    lines.append(f"\nAudited {len(csv_files)} files in `data/all_wq_v3/`.\n")
    lines.append("## Gates\n")
    all_pass = True
    for name, passed, detail in gates:
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        lines.append(f"- **{status}** — {name}")
        if not passed:
            for d in detail[:50]:
                lines.append(f"    - {d}")
            if len(detail) > 50:
                lines.append(f"    - ... and {len(detail) - 50} more")
    lines.append(f"\n**Overall: {'ALL GATES PASS' if all_pass else 'ONE OR MORE GATES FAILED'}**\n")

    lines.append("\n## Per-file summary\n")
    lines.append("| file | n_variables | n_do_obs | days_spanned | do_density |")
    lines.append("|---|---|---|---|---|")
    for fname, df in dfs.items():
        nvars = len(numeric_cols(df))
        sub = props[props["file"] == fname]
        n_do = sub["n_do_obs_in_file"].iloc[0] if len(sub) else 0
        days = sub["days_spanned_in_file"].iloc[0] if len(sub) else np.nan
        dens = sub["do_obs_per_day_density"].iloc[0] if len(sub) else np.nan
        dens_str = f"{dens:.3f}" if pd.notna(dens) else "NaN"
        lines.append(f"| {fname} | {nvars} | {n_do} | {days} | {dens_str} |")

    audit_out = AUDIT_DIR / "AUDIT_V3.md"
    audit_out.write_text("\n".join(lines) + "\n")

    print(f"Wrote {props_out}")
    print(f"Wrote {audit_out}")
    print()
    for name, passed, detail in gates:
        status = "PASS" if passed else "FAIL"
        print(f"{status}: {name}")
        if not passed:
            for d in detail[:20]:
                print(f"    {d}")
    print()
    print("ALL GATES PASS" if all_pass else "ONE OR MORE GATES FAILED")

    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
