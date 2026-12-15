"""
build_all_wq_v3.py
-------------------
Build the corrected dataset all_wq_v3, per project-memory/REDESIGN_PLAN_2026-08-19.md
(decisions D2, D3, D6, D8) and the Phase-A handoff plan (2026-08-19).

Fixes over all_wq_v1 (data_build/build_lakebed_wq_v1.py):
  1. Unit-aware chlorophyll: "chla" is split into chla_rfu / chla_ugl before
     pivoting, instead of being silently merged across units. Every other
     variable is asserted to have exactly one unit per (lake, frequency).
  2. Sentinel + physical-bounds filtering of `observation` before aggregation,
     with drop counts written to qc_report_v3.md.
  3. Ohio rebuilt from USGS daily values, 2020-01-01..2024-10-14, with
     discharge (00060) added.
  4. Tolo station coordinates corrected (see tolo_station_coords_v3.csv).
  5. Per-site conditioning descriptors (site_descriptors_v3.csv).

Read-only source data:
  ./raw/codebase/knb-lter-ntl.435.1/  (LakeBeD parquet + Lake_Info.csv)
Reference (read-only, not modified):
  data_build/build_lakebed_wq_v1.py            -- lake list / LF_SOURCE / hf_files_for() reused
  data_build/reference/usgs_ohio/ohio_station_metadata_usgs_2026-08-19.csv

All outputs go under this repo's data/all_wq_v3/ and data_build/reference/usgs_ohio/dv_2020_2024/.
Nothing under ./raw/ is written.
"""

import sys
import time
import urllib.request
import urllib.error
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SRC_BASE = Path("./raw/codebase")
LAKEBED  = SRC_BASE / "knb-lter-ntl.435.1" / "LakeBeD-US 2024-12-02"
LF_DIR   = LAKEBED / "LowFrequency"
HF_DIR   = LAKEBED / "HighFrequency"
LAKE_INFO_CSV = SRC_BASE / "knb-lter-ntl.435.1" / "Lake_Info.csv"

REPO = Path(__file__).resolve().parents[1]
V1_DIR = REPO / "data" / "all_wq_v1"
V3_DIR = REPO / "data" / "all_wq_v3"
V3_DIR.mkdir(parents=True, exist_ok=True)

OHIO_META_CSV = REPO / "data_build" / "reference" / "usgs_ohio" / "ohio_station_metadata_usgs_2026-08-19.csv"
OHIO_RAW_DIR = REPO / "data_build" / "reference" / "usgs_ohio" / "dv_2020_2024"
OHIO_RAW_DIR.mkdir(parents=True, exist_ok=True)

FETCH_DATE = "2026-08-19"
OHIO_START = "2020-01-01"
OHIO_END   = "2024-10-14"

# ---------------------------------------------------------------------------
# Lake metadata / source maps (reused from build_lakebed_wq_v1.py)
# ---------------------------------------------------------------------------
META_COLS = ["lake_id", "lake_name", "institution", "latitude", "longitude",
             "elevation_m", "area_ha", "mean_depth_m", "max_depth_m"]
lake_info = pd.read_csv(LAKE_INFO_CSV)[META_COLS].set_index("lake_id")
ALL_LAKES = list(lake_info.index)
NO_HF_LAKES = {"AL", "BM", "CR", "FI", "MO", "WI"}

LF_SOURCE = {
    "NTL":  (LF_DIR / "NTL.parquet",     {"AL", "BM", "CB", "CR", "FI", "ME", "MO", "SP", "TB", "TR", "WI"}),
    "NEON": (LF_DIR / "NEON_LF.parquet", {"BARC", "CRAM", "LIRO", "PRLA", "PRPO", "SUGG", "TOOK"}),
    "WVWA": (LF_DIR / "WVWA_LF.parquet", {"BVR", "FCR"}),
    "NWT":  (LF_DIR / "NWT_LF.parquet",  {"GL4"}),
}


def hf_files_for(lake):
    files = []
    if lake in {"CB", "TB", "ME"}:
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
        for f in sorted(HF_DIR.glob("Trout.parquet")):   files.append(f)
        for f in sorted(HF_DIR.glob("Trout_B.parquet")): files.append(f)
        for f in sorted(HF_DIR.glob("Trout_C.parquet")): files.append(f)
    if lake == "TB":
        files.append(HF_DIR / "Trout_Bog.parquet")
    if lake in {"BVR", "FCR"}:
        files.append(HF_DIR / "WVWA_HF.parquet")
    if lake == "GL4":
        files.append(HF_DIR / "NWT_HF.parquet")
    if lake in {"BARC", "CRAM", "LIRO", "PRLA", "PRPO", "SUGG", "TOOK"}:
        for f in sorted(HF_DIR.glob("NEON_A_*.parquet")): files.append(f)
        for f in sorted(HF_DIR.glob("NEON_B_*.parquet")): files.append(f)
        for f in sorted(HF_DIR.glob("NEON_C_*.parquet")): files.append(f)
    return files


# ---------------------------------------------------------------------------
# QC accumulators
# ---------------------------------------------------------------------------
qc_drop_counts = []      # rows: lake, freq, variable, sentinel_dropped, bounds_dropped
qc_unit_log = []         # rows: lake, freq, variable(s), unit(s) chosen  (chla only)
qc_ohio_ts_choice = []   # rows: site, param, chosen ts col, n_candidates
qc_ohio_coverage = []    # rows: site, first_do_date, last_do_date, n_do_obs, pct_coverage
qc_descriptor_missing = []  # site_id, reason


# ---------------------------------------------------------------------------
# Step 1 helpers: unit remap + sentinel/bounds filter
# ---------------------------------------------------------------------------
SENTINELS = {-9999, -7999, -999, -99}

BOUNDS_LO = defaultdict(lambda: 0.0)
BOUNDS_HI = defaultdict(lambda: np.inf)
BOUNDS_HI["do"] = 40.0
BOUNDS_LO["temp"] = -2.0
BOUNDS_HI["temp"] = 45.0
BOUNDS_HI["ph"] = 14.0


def remap_chla_unit(unit, lake, freq):
    s = "" if pd.isna(unit) else str(unit)
    sl = s.lower()
    if "rfu" in sl:
        return "chla_rfu"
    if "microgm-per-l" in sl or "ug" in sl or "µg" in s or "μg" in s:
        return "chla_ugl"
    raise ValueError(f"Unrecognized chla unit for lake={lake} freq={freq}: {unit!r}")


def apply_unit_remap(df_long, lake, freq):
    """Split chla into chla_rfu/chla_ugl by unit; assert single unit per
    (lake, freq, variable) for every other variable."""
    df_long = df_long.copy()
    is_chla = df_long["variable"].astype(str).str.lower() == "chla"
    if is_chla.any():
        chosen = df_long.loc[is_chla, "unit"].apply(lambda u: remap_chla_unit(u, lake, freq))
        df_long.loc[is_chla, "variable"] = chosen
        for newvar, unit in zip(chosen.unique(),
                                 [df_long.loc[is_chla & (df_long["variable"] == v), "unit"].iloc[0]
                                  for v in chosen.unique()]):
            qc_unit_log.append((lake, freq, newvar, str(unit)))

    other = df_long.loc[~is_chla]
    if not other.empty:
        grp = other.groupby("variable")["unit"].nunique(dropna=False)
        bad = grp[grp > 1]
        if len(bad):
            details = []
            for var in bad.index:
                units = sorted(other.loc[other["variable"] == var, "unit"].dropna().unique().tolist())
                details.append(f"{var}: {units}")
            raise ValueError(
                f"Multiple units for lake={lake} freq={freq}: " + "; ".join(details)
            )
    return df_long


def apply_sentinel_bounds_filter(df_long, lake, freq):
    """Drop sentinel values and out-of-physical-bounds values from
    `observation`, per variable. Records counts into qc_drop_counts."""
    df_long = df_long.copy()
    valid = df_long["observation"].notna()

    is_sentinel = valid & df_long["observation"].isin(SENTINELS)

    lo = df_long["variable"].map(lambda v: BOUNDS_LO[v])
    hi = df_long["variable"].map(lambda v: BOUNDS_HI[v])
    out_of_bounds = valid & (~is_sentinel) & ((df_long["observation"] < lo) | (df_long["observation"] > hi))

    drop_mask = is_sentinel | out_of_bounds

    if drop_mask.any():
        sent_counts = df_long.loc[is_sentinel].groupby("variable").size()
        bnd_counts = df_long.loc[out_of_bounds].groupby("variable").size()
        all_vars = sorted(set(sent_counts.index) | set(bnd_counts.index))
        for var in all_vars:
            qc_drop_counts.append((
                lake, freq, var,
                int(sent_counts.get(var, 0)),
                int(bnd_counts.get(var, 0)),
            ))

    return df_long.loc[~drop_mask].copy()


def add_meta(df, lake_id):
    meta = lake_info.loc[lake_id]
    for col in ["lake_name", "institution", "latitude", "longitude",
                "elevation_m", "area_ha", "mean_depth_m", "max_depth_m"]:
        df[col] = meta[col]
    return df


def pivot_long_to_wide(df_long):
    df_long = df_long.copy()
    df_long["datetime"] = pd.to_datetime(df_long["datetime"], utc=True).dt.tz_convert(None)
    df_long["date"] = df_long["datetime"].dt.date
    wide = (
        df_long.groupby(["date", "lake_id", "variable"])["observation"]
        .median()
        .unstack("variable")
        .reset_index()
    )
    wide.columns.name = None
    wide["datetime"] = pd.to_datetime(wide["date"])
    wide = wide.drop(columns=["date"]).sort_values(["lake_id", "datetime"]).reset_index(drop=True)
    return wide


# ---------------------------------------------------------------------------
# Step 1: LF files
# ---------------------------------------------------------------------------
def build_lf_files():
    print("=" * 70)
    print("  STEP 1a — BUILDING LF FILES")
    print("=" * 70)

    lf_cache = {}
    for src, (fpath, lakes_set) in LF_SOURCE.items():
        print(f"\n  Loading {fpath.name} ...")
        df = pd.read_parquet(fpath)
        lf_cache[src] = df
        print(f"    {len(df):,} rows, lakes={sorted(df['lake_id'].unique())}")

    for lake in ALL_LAKES:
        src_name = next((s for s, (_, ls) in LF_SOURCE.items() if lake in ls), None)
        if src_name is None:
            print(f"\n  {lake}: no LF source found — skipping LF")
            continue

        print(f"\n  {lake} — LF [{src_name}]")
        sub = lf_cache[src_name][lf_cache[src_name]["lake_id"] == lake].copy()
        print(f"    {len(sub):,} rows, vars={sorted(sub['variable'].unique())}")

        sub = apply_unit_remap(sub, lake, "LF")
        n_before = len(sub)
        sub = apply_sentinel_bounds_filter(sub, lake, "LF")
        print(f"    after unit-remap + sentinel/bounds filter: {len(sub):,} / {n_before:,} rows kept")

        wide = pivot_long_to_wide(sub)
        wide = add_meta(wide, lake)
        assert "chla" not in wide.columns, f"plain 'chla' column leaked into {lake} LF v3 output"

        out = V3_DIR / f"{lake}_LF_wq_v3.csv"
        wide.to_csv(out, index=False)
        print(f"    Saved: {out.name}  {wide.shape}")

    del lf_cache


# ---------------------------------------------------------------------------
# Step 1: HF files
# ---------------------------------------------------------------------------
def build_hf_files():
    print("\n" + "=" * 70)
    print("  STEP 1b — BUILDING HF FILES")
    print("=" * 70)

    hf_lakes = sorted(set(ALL_LAKES) - NO_HF_LAKES)

    for lake in hf_lakes:
        files = hf_files_for(lake)
        if not files:
            print(f"\n  {lake}: no HF files mapped — skipping")
            continue

        print(f"\n  {lake} — HF ({len(files)} file(s))")
        raw_pieces = []
        for fpath in files:
            if not fpath.exists():
                continue
            try:
                t = pq.read_table(fpath,
                                   columns=["datetime", "lake_id", "depth", "variable", "unit", "observation"],
                                   filters=[("lake_id", "=", lake)])
                chunk = t.to_pandas()
            except Exception:
                t = pq.read_table(fpath, columns=["datetime", "lake_id", "depth", "variable", "unit", "observation"])
                chunk = t.to_pandas()
                chunk = chunk[chunk["lake_id"] == lake]
            if chunk.empty:
                continue
            raw_pieces.append(chunk)

        if not raw_pieces:
            print(f"    No surface HF data found for {lake}")
            continue

        raw_all = pd.concat(raw_pieces, ignore_index=True)
        print(f"    {len(raw_all):,} raw rows across {len(raw_pieces)} file(s)")

        raw_all = apply_unit_remap(raw_all, lake, "HF")
        n_before = len(raw_all)
        raw_all = apply_sentinel_bounds_filter(raw_all, lake, "HF")
        print(f"    after unit-remap + sentinel/bounds filter: {len(raw_all):,} / {n_before:,} rows kept")

        raw_all["datetime"] = pd.to_datetime(raw_all["datetime"], utc=True).dt.tz_convert(None)
        raw_all["date"] = raw_all["datetime"].dt.date
        raw_all["depth"] = pd.to_numeric(raw_all["depth"], errors="coerce")

        pieces = []
        for var, vdf in raw_all.groupby("variable"):
            pos = vdf[vdf["depth"] >= 0].dropna(subset=["observation"])
            if pos.empty:
                continue
            best_depth = pos.groupby("depth")["observation"].count().idxmax()
            surface = pos[pos["depth"] == best_depth][["date", "variable", "observation"]]
            pieces.append(surface)

        if not pieces:
            print(f"    No surface HF data found for {lake} after filtering")
            continue

        surface_all = pd.concat(pieces, ignore_index=True)
        daily = (
            surface_all.groupby(["date", "variable"])["observation"]
            .median()
            .unstack("variable")
            .reset_index()
        )
        daily.columns.name = None
        daily["datetime"] = pd.to_datetime(daily["date"])
        daily["lake_id"] = lake
        daily = daily.drop(columns=["date"]).sort_values("datetime").reset_index(drop=True)
        daily = add_meta(daily, lake)
        assert "chla" not in daily.columns, f"plain 'chla' column leaked into {lake} HF v3 output"

        out = V3_DIR / f"{lake}_HF_wq_v3.csv"
        daily.to_csv(out, index=False)
        print(f"    Saved: {out.name}  {daily.shape}")


# ---------------------------------------------------------------------------
# Step 2: Ohio rebuild from USGS
# ---------------------------------------------------------------------------
OHIO_PARAMS = {
    "00300": "do",
    "00010": "temp",
    "00060": "discharge_cfs",
    "00095": "EC",
    "00400": "PH",
}
OHIO_QUAL_OK = {"A", "P", "A e"}


def fetch_ohio_site(site_no):
    url = (
        "https://waterservices.usgs.gov/nwis/dv/?format=rdb"
        f"&sites={site_no}&startDT={OHIO_START}&endDT={OHIO_END}"
        "&parameterCd=00300,00010,00060,00095,00400&statCd=00003"
    )
    raw_path = OHIO_RAW_DIR / f"{site_no}.rdb"
    req = urllib.request.Request(url, headers={"User-Agent": "PISTNN-v3-build/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    raw_path.write_text(raw)
    return raw


def parse_ohio_rdb(raw, site_no):
    lines = raw.splitlines()
    data_lines = [ln for ln in lines if not ln.startswith("#")]
    if not data_lines:
        return pd.DataFrame()
    header = data_lines[0].split("\t")
    # second non-# line is the format-spec line (e.g. "5s 15s 20d ..."), skip it
    rows = [ln.split("\t") for ln in data_lines[2:] if ln.strip()]
    if not rows:
        return pd.DataFrame(columns=header)
    df = pd.DataFrame(rows, columns=header)
    return df


def select_best_ts_column(df, param_code, site_no):
    """Given the parsed rdb dataframe, find value columns matching
    *_{param_code}_00003 (excluding _cd columns), pick the one with the
    most valid (qualification-code-OK, numeric) values in-window."""
    value_cols = [c for c in df.columns
                  if c.endswith(f"_{param_code}_00003") and not c.endswith("_cd")]
    if not value_cols:
        return None, None

    best_col, best_cd_col, best_n = None, None, -1
    for vc in value_cols:
        cd_col = vc + "_cd"
        vals = pd.to_numeric(df[vc], errors="coerce")
        if cd_col in df.columns:
            ok = df[cd_col].isin(OHIO_QUAL_OK)
            vals = vals.where(ok)
        n_valid = vals.notna().sum()
        if n_valid > best_n:
            best_n = n_valid
            best_col = vc
            best_cd_col = cd_col if cd_col in df.columns else None

    qc_ohio_ts_choice.append((site_no, param_code, best_col, len(value_cols), int(best_n)))
    return best_col, best_cd_col


def build_ohio_site_frame(df, site_no):
    out = pd.DataFrame()
    out["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")

    for param_code, out_name in OHIO_PARAMS.items():
        vc, cd_col = select_best_ts_column(df, param_code, site_no)
        if vc is None:
            out[out_name] = np.nan
            continue
        vals = pd.to_numeric(df[vc], errors="coerce")
        if cd_col is not None and cd_col in df.columns:
            ok = df[cd_col].isin(OHIO_QUAL_OK)
            vals = vals.where(ok)
        out[out_name] = vals.values

    out["station_id"] = site_no
    return out


def build_ohio():
    print("\n" + "=" * 70)
    print("  STEP 2 — OHIO REBUILD FROM USGS")
    print("=" * 70)

    meta = pd.read_csv(OHIO_META_CSV, dtype={"site_no": str})
    meta["site_no"] = meta["site_no"].str.zfill(8)

    frames = []
    for _, row in meta.iterrows():
        site_no = row["site_no"]
        print(f"\n  Fetching {site_no} ({row['station_nm']}) ...")
        try:
            raw = fetch_ohio_site(site_no)
        except urllib.error.URLError as e:
            print(f"    FETCH FAILED: {e}")
            raise
        time.sleep(0.5)  # be polite to the USGS service

        df = parse_ohio_rdb(raw, site_no)
        if df.empty:
            print(f"    No data rows returned for {site_no}")
            continue

        site_frame = build_ohio_site_frame(df, site_no)
        site_frame["lat"] = row["dec_lat_va"]
        site_frame["lon"] = row["dec_long_va"]
        site_frame["drain_area_sqmi"] = row["drain_area_sqmi"]
        frames.append(site_frame)
        print(f"    {len(site_frame):,} daily rows parsed")

    ohio = pd.concat(frames, ignore_index=True)

    # strictly within window
    start = pd.Timestamp(OHIO_START)
    end = pd.Timestamp(OHIO_END)
    ohio = ohio[(ohio["datetime"] >= start) & (ohio["datetime"] <= end)].copy()

    # bounds filter (same rules as Step 1) applied to do/temp; discharge >= 0
    do_bad = ohio["do"].notna() & ((ohio["do"] < 0) | (ohio["do"] > 40))
    temp_bad = ohio["temp"].notna() & ((ohio["temp"] < -2) | (ohio["temp"] > 45))
    disch_bad = ohio["discharge_cfs"].notna() & (ohio["discharge_cfs"] < 0)
    n_do_bad, n_temp_bad, n_disch_bad = int(do_bad.sum()), int(temp_bad.sum()), int(disch_bad.sum())
    ohio.loc[do_bad, "do"] = np.nan
    ohio.loc[temp_bad, "temp"] = np.nan
    ohio.loc[disch_bad, "discharge_cfs"] = np.nan
    print(f"\n  Bounds filter: do dropped={n_do_bad}, temp dropped={n_temp_bad}, discharge<0 dropped={n_disch_bad}")

    ohio["discharge_m3s"] = ohio["discharge_cfs"] * 0.0283168

    ohio = ohio[["datetime", "station_id", "do", "temp", "discharge_cfs", "EC", "PH",
                 "lat", "lon", "drain_area_sqmi", "discharge_m3s"]]
    ohio = ohio.sort_values(["station_id", "datetime"]).reset_index(drop=True)

    out = V3_DIR / "Ohio_wq_v3.csv"
    ohio.to_csv(out, index=False)
    print(f"\n  Saved: {out.name}  {ohio.shape}")

    # coverage table
    window_days = (end - start).days + 1
    for site_no, g in ohio.groupby("station_id"):
        do_obs = g.dropna(subset=["do"])
        if do_obs.empty:
            qc_ohio_coverage.append((site_no, None, None, 0, 0.0))
            continue
        first_d = do_obs["datetime"].min().date()
        last_d = do_obs["datetime"].max().date()
        n_do = len(do_obs)
        pct = 100.0 * n_do / window_days
        qc_ohio_coverage.append((site_no, str(first_d), str(last_d), n_do, pct))

    return window_days


# ---------------------------------------------------------------------------
# Step 3: Tolo coords sidecar + byte-copies of GA/Tolo v1 files
# ---------------------------------------------------------------------------
def build_tolo_and_copies():
    print("\n" + "=" * 70)
    print("  STEP 3 — TOLO COORDS + GA/TOLO BYTE-COPIES")
    print("=" * 70)

    coords_csv = V3_DIR / "tolo_station_coords_v3.csv"
    coords_txt = (
        'station,lat,lon,zone,source\n'
        'TM3,22.447500,114.202778,harbour (inner),"Deng, Duan & Keramat (2022), '
        'Eng. Appl. Comp. Fluid Mech. 16(1):694-712, Sect. 2.1; HK EPD"\n'
        'TM6,22.443889,114.241667,buffer,"same"\n'
        'TM8,22.473333,114.300000,channel (outer),"same"\n'
    )
    coords_csv.write_text(coords_txt)
    print(f"  Wrote {coords_csv.name}")

    copy_map = {
        "GA_stations_daily_wq_v1.csv": "GA_stations_daily_wq_v3.csv",
        "Tolo_1997_2004_wq_v1.csv": "Tolo_1997_2004_wq_v3.csv",
        "Tolo_2016_2022_wq_v1.csv": "Tolo_2016_2022_wq_v3.csv",
    }
    for src_name, dst_name in copy_map.items():
        src = V1_DIR / src_name
        dst = V3_DIR / dst_name
        dst.write_bytes(src.read_bytes())
        print(f"  Byte-copied {src_name} -> {dst_name}")


# ---------------------------------------------------------------------------
# Step 4: site descriptors
# ---------------------------------------------------------------------------
def monthly_seasonal_amp(dates, temps):
    df = pd.DataFrame({"date": pd.to_datetime(dates), "temp": pd.to_numeric(temps, errors="coerce")})
    df = df.dropna(subset=["temp"])
    if df.empty:
        return np.nan
    df["month"] = df["date"].dt.month
    monthly_mean = df.groupby("month")["temp"].mean()
    if monthly_mean.shape[0] < 8:
        return np.nan
    return float(monthly_mean.max() - monthly_mean.min())


def build_site_descriptors():
    print("\n" + "=" * 70)
    print("  STEP 4 — SITE DESCRIPTORS")
    print("=" * 70)

    rows = []

    # --- LakeBeD lakes: pool LF + HF v3 files per lake ---
    for lake in ALL_LAKES:
        lf_path = V3_DIR / f"{lake}_LF_wq_v3.csv"
        hf_path = V3_DIR / f"{lake}_HF_wq_v3.csv"
        frames = []
        for p in (lf_path, hf_path):
            if p.exists():
                frames.append(pd.read_csv(p))
        if not frames:
            qc_descriptor_missing.append((lake, "no LF or HF v3 file found"))
            continue
        pooled = pd.concat(frames, ignore_index=True, sort=False)

        temp_col = pooled["temp"] if "temp" in pooled.columns else pd.Series(dtype=float)
        n_temp = int(temp_col.notna().sum())
        temp_mean = float(temp_col.mean()) if n_temp > 0 else np.nan
        amp = monthly_seasonal_amp(pooled["datetime"], temp_col) if "datetime" in pooled.columns and n_temp > 0 else np.nan

        chla_col = pooled["chla_ugl"] if "chla_ugl" in pooled.columns else pd.Series(dtype=float)
        chla_n = int(chla_col.notna().sum())
        chla_median = float(chla_col.median()) if chla_n > 0 else np.nan

        lat = pooled["latitude"].iloc[0] if "latitude" in pooled.columns else np.nan
        lon = pooled["longitude"].iloc[0] if "longitude" in pooled.columns else np.nan

        rows.append({
            "site_id": lake, "body_type": "lake",
            "n_temp_obs": n_temp, "temp_mean": temp_mean, "temp_seasonal_amp": amp,
            "chla_ugl_median": chla_median, "chla_ugl_n": chla_n,
            "lat": lat, "lon": lon,
        })
        if n_temp == 0:
            qc_descriptor_missing.append((lake, "no temp observations"))
        if chla_n == 0:
            qc_descriptor_missing.append((lake, "no chla_ugl observations"))

    # --- GA stations ---
    ga_path = V3_DIR / "GA_stations_daily_wq_v3.csv"
    ga = pd.read_csv(ga_path)
    for site_no, g in ga.groupby("site_no"):
        n_temp = int(g["TEMP"].notna().sum()) if "TEMP" in g.columns else 0
        temp_mean = float(g["TEMP"].mean()) if n_temp > 0 else np.nan
        amp = monthly_seasonal_amp(g["datetime"], g["TEMP"]) if "TEMP" in g.columns and n_temp > 0 else np.nan
        rows.append({
            "site_id": f"GA_{site_no}", "body_type": "river",
            "n_temp_obs": n_temp, "temp_mean": temp_mean, "temp_seasonal_amp": amp,
            "chla_ugl_median": np.nan, "chla_ugl_n": 0,
            "lat": g["lat"].iloc[0] if "lat" in g.columns else np.nan,
            "lon": g["lon"].iloc[0] if "lon" in g.columns else np.nan,
        })
        qc_descriptor_missing.append((f"GA_{site_no}", "no chlorophyll column in GA source"))

    # --- Ohio stations ---
    ohio_path = V3_DIR / "Ohio_wq_v3.csv"
    ohio = pd.read_csv(ohio_path)
    for station_id, g in ohio.groupby("station_id"):
        n_temp = int(g["temp"].notna().sum())
        temp_mean = float(g["temp"].mean()) if n_temp > 0 else np.nan
        amp = monthly_seasonal_amp(g["datetime"], g["temp"]) if n_temp > 0 else np.nan
        rows.append({
            "site_id": f"OH_{station_id}", "body_type": "river",
            "n_temp_obs": n_temp, "temp_mean": temp_mean, "temp_seasonal_amp": amp,
            "chla_ugl_median": np.nan, "chla_ugl_n": 0,
            "lat": g["lat"].iloc[0], "lon": g["lon"].iloc[0],
        })
        qc_descriptor_missing.append((f"OH_{station_id}", "no chlorophyll data in USGS DO/temp/discharge pull"))

    # --- Tolo TM3/TM6/TM8 (pool 1997-2004 surface rows + 2016-2022) ---
    coords = pd.read_csv(V3_DIR / "tolo_station_coords_v3.csv").set_index("station")
    tolo97 = pd.read_csv(V3_DIR / "Tolo_1997_2004_wq_v3.csv")
    tolo16 = pd.read_csv(V3_DIR / "Tolo_2016_2022_wq_v3.csv")
    tolo97_surf = tolo97[tolo97["Depth"] == "Surface Water"]

    for st in ["TM3", "TM6", "TM8"]:
        g97 = tolo97_surf[tolo97_surf["Station"] == st]
        g16 = tolo16[tolo16["Station"] == st]

        temp_vals = pd.concat([
            g97["Temperature (°C)"] if "Temperature (°C)" in g97.columns else pd.Series(dtype=float),
            g16["Temperature_(°C)"] if "Temperature_(°C)" in g16.columns else pd.Series(dtype=float),
        ], ignore_index=True)
        date_vals = pd.concat([
            g97["Dates"] if "Dates" in g97.columns else pd.Series(dtype=object),
            g16["Dates"] if "Dates" in g16.columns else pd.Series(dtype=object),
        ], ignore_index=True)
        n_temp = int(temp_vals.notna().sum())
        temp_mean = float(temp_vals.mean()) if n_temp > 0 else np.nan
        amp = monthly_seasonal_amp(date_vals, temp_vals) if n_temp > 0 else np.nan

        chla_vals = pd.concat([
            g97["Chlorophyll-a (μg/L)"] if "Chlorophyll-a (μg/L)" in g97.columns else pd.Series(dtype=float),
            g16["Chlorophyll-a_(μg/L)"] if "Chlorophyll-a_(μg/L)" in g16.columns else pd.Series(dtype=float),
        ], ignore_index=True)
        chla_n = int(chla_vals.notna().sum())
        chla_median = float(chla_vals.median()) if chla_n > 0 else np.nan

        rows.append({
            "site_id": f"Tolo_{st}", "body_type": "estuary",
            "n_temp_obs": n_temp, "temp_mean": temp_mean, "temp_seasonal_amp": amp,
            "chla_ugl_median": chla_median, "chla_ugl_n": chla_n,
            "lat": coords.loc[st, "lat"], "lon": coords.loc[st, "lon"],
        })

    desc = pd.DataFrame(rows, columns=[
        "site_id", "body_type", "n_temp_obs", "temp_mean", "temp_seasonal_amp",
        "chla_ugl_median", "chla_ugl_n", "lat", "lon",
    ])
    out = V3_DIR / "site_descriptors_v3.csv"
    desc.to_csv(out, index=False)
    print(f"  Saved: {out.name}  {desc.shape}")


# ---------------------------------------------------------------------------
# Step 5: PROVENANCE.md + qc_report_v3.md
# ---------------------------------------------------------------------------
def write_provenance():
    text = f"""# PROVENANCE — all_wq_v3

Built by: `data_build/build_all_wq_v3.py`
Build date: {FETCH_DATE}
Decision doc: `project-memory/REDESIGN_PLAN_2026-08-19.md` (decisions D2, D3, D6, D8)

## Sources

- LakeBeD-US parquet (read-only): `./raw/codebase/knb-lter-ntl.435.1/LakeBeD-US 2024-12-02/`
  (`LowFrequency/*.parquet`, `HighFrequency/*.parquet`)
- Lake metadata (read-only): `./raw/codebase/knb-lter-ntl.435.1/Lake_Info.csv`
- USGS NWIS daily-values REST service (fetched {FETCH_DATE}):
  `https://waterservices.usgs.gov/nwis/dv/?format=rdb&sites={{site}}&startDT={OHIO_START}&endDT={OHIO_END}&parameterCd=00300,00010,00060,00095,00400&statCd=00003`
  Raw responses archived verbatim in `data_build/reference/usgs_ohio/dv_2020_2024/{{site}}.rdb`.
  Site list and lat/lon/drainage-area metadata:
  `data_build/reference/usgs_ohio/ohio_station_metadata_usgs_2026-08-19.csv`.
- GA/Tolo source data: unchanged from `data/all_wq_v1/` (see byte-copies below).

## Files in data/all_wq_v3/

| File | Produced by | Notes |
|---|---|---|
| `{{lake}}_LF_wq_v3.csv`, `{{lake}}_HF_wq_v3.csv` | `build_all_wq_v3.py` Step 1 | Same lakes/LF-source-map/HF-file-map as v1 (`build_lakebed_wq_v1.py`). Adds unit-split chla (`chla_rfu`/`chla_ugl`), sentinel + physical-bounds filtering before aggregation. |
| `Ohio_wq_v3.csv` | `build_all_wq_v3.py` Step 2 | Rebuilt from USGS NWIS dv service, {OHIO_START}..{OHIO_END}, all 14 stations on one common range (D6). Adds `discharge_cfs`/`discharge_m3s` (param 00060). |
| `GA_stations_daily_wq_v3.csv` | `build_all_wq_v3.py` Step 3 | Byte-identical copy of `data/all_wq_v1/GA_stations_daily_wq_v1.csv` — GA data unchanged in v3. |
| `Tolo_1997_2004_wq_v3.csv` | `build_all_wq_v3.py` Step 3 | Byte-identical copy of `data/all_wq_v1/Tolo_1997_2004_wq_v1.csv` — Tolo WQ data unchanged in v3. |
| `Tolo_2016_2022_wq_v3.csv` | `build_all_wq_v3.py` Step 3 | Byte-identical copy of `data/all_wq_v1/Tolo_2016_2022_wq_v1.csv` — Tolo WQ data unchanged in v3. |
| `tolo_station_coords_v3.csv` | `build_all_wq_v3.py` Step 3 | Corrected TM3/TM6/TM8 coordinates, converted from DMS (see file for the source citation). |
| `site_descriptors_v3.csv` | `build_all_wq_v3.py` Step 4 | Per-site conditioning descriptors computed from the v3 outputs above. |
| `qc_report_v3.md` | `build_all_wq_v3.py` | Sentinel/bounds drop counts, Ohio TS-column selections and coverage, descriptor gaps. |

## Byte-copy verification

`Tolo_1997_2004_wq_v3.csv`, `Tolo_2016_2022_wq_v3.csv`, `GA_stations_daily_wq_v3.csv`
are `dst.write_bytes(src.read_bytes())` copies of the corresponding `all_wq_v1` files —
no transformation applied. Verify with:
```
cmp data/all_wq_v1/Tolo_1997_2004_wq_v1.csv data/all_wq_v3/Tolo_1997_2004_wq_v3.csv
cmp data/all_wq_v1/Tolo_2016_2022_wq_v1.csv data/all_wq_v3/Tolo_2016_2022_wq_v3.csv
cmp data/all_wq_v1/GA_stations_daily_wq_v1.csv data/all_wq_v3/GA_stations_daily_wq_v3.csv
```

## Not touched

- `data/all_wq_v1/` and `all_wq_v1.zip` — untouched.
- `data_build/build_lakebed_wq_v1.py` and all other existing scripts — not edited.
- Everything under `./raw/` — read-only source, nothing written there.
"""
    (V3_DIR / "PROVENANCE.md").write_text(text)
    print(f"\n  Wrote {V3_DIR / 'PROVENANCE.md'}")


def write_qc_report(ohio_window_days):
    lines = []
    lines.append("# QC report — all_wq_v3")
    lines.append(f"\nBuild date: {FETCH_DATE}\n")

    lines.append("## 1. Chlorophyll unit split (chla -> chla_rfu / chla_ugl)\n")
    lines.append("| lake | freq | variable | unit |")
    lines.append("|---|---|---|---|")
    for lake, freq, var, unit in qc_unit_log:
        lines.append(f"| {lake} | {freq} | {var} | {unit} |")

    lines.append("\n## 2. Sentinel + physical-bounds drop counts (per lake, frequency, variable)\n")
    lines.append("Sentinel values dropped: -9999, -7999, -999, -99. "
                  "Bounds: do [0,40] mg/L, temp [-2,45] C, ph [0,14], "
                  "chla_rfu/chla_ugl/other [0, +inf).\n")
    lines.append("| lake | freq | variable | sentinel_dropped | bounds_dropped |")
    lines.append("|---|---|---|---|---|")
    total_sent, total_bnd = 0, 0
    for lake, freq, var, sent_n, bnd_n in sorted(qc_drop_counts):
        lines.append(f"| {lake} | {freq} | {var} | {sent_n} | {bnd_n} |")
        total_sent += sent_n
        total_bnd += bnd_n
    lines.append(f"\n**Totals**: sentinel_dropped={total_sent}, bounds_dropped={total_bnd}\n")

    lines.append("\n## 3. Ohio — USGS time-series column selection per (site, parameter)\n")
    lines.append("Where a parameter had multiple sensor/TS_ID columns, the column with the "
                  "most valid (qualification-code A / \"A e\" / P) non-null values in-window was kept.\n")
    lines.append("| site | param | chosen_column | n_candidate_columns | n_valid_values |")
    lines.append("|---|---|---|---|---|")
    for site, param, col, n_cand, n_valid in qc_ohio_ts_choice:
        lines.append(f"| {site} | {param} | {col} | {n_cand} | {n_valid} |")

    lines.append(f"\n## 4. Ohio — per-station DO coverage of the {ohio_window_days}-day window "
                  f"({OHIO_START}..{OHIO_END})\n")
    lines.append("NOTE: 03230427 (Clover Groff), 03145483 (Raccoon), and 04193500 "
                  "(Maumee-Waterville) have DO records beginning after 2020-01-01 per "
                  "USGS metadata — expected; reported as actual coverage, not a failure.\n")
    lines.append("| station | first_do_date | last_do_date | n_do_obs | pct_coverage |")
    lines.append("|---|---|---|---|---|")
    for site, first_d, last_d, n_do, pct in sorted(qc_ohio_coverage):
        lines.append(f"| {site} | {first_d} | {last_d} | {n_do} | {pct:.1f}% |")

    lines.append("\n## 5. Sites lacking a descriptor value (site_descriptors_v3.csv)\n")
    lines.append("| site_id | reason |")
    lines.append("|---|---|")
    for site_id, reason in qc_descriptor_missing:
        lines.append(f"| {site_id} | {reason} |")

    (V3_DIR / "qc_report_v3.md").write_text("\n".join(lines) + "\n")
    print(f"  Wrote {V3_DIR / 'qc_report_v3.md'}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    build_lf_files()
    build_hf_files()
    ohio_window_days = build_ohio()
    build_tolo_and_copies()
    build_site_descriptors()
    write_provenance()
    write_qc_report(ohio_window_days)

    print("\n" + "=" * 70)
    print("  DONE — all_wq_v3 build complete")
    print("=" * 70)
    files = sorted(V3_DIR.iterdir())
    for f in files:
        sz = f.stat().st_size / 1024
        print(f"  {f.name:<40}  {sz:>9.1f} KB")
    print(f"\n  Total: {len(files)} files in {V3_DIR}")


if __name__ == "__main__":
    main()
