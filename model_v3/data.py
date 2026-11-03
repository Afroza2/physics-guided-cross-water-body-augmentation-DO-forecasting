"""
model_v3/data.py
==================
v3 data loading + D9 missingness-aware window builder for PISTNN-ST v3.

Adapted from model_v2/data.py (read-only reference; model_v2 itself is
untouched). Divergences from v2, each tagged with its design-decision
number, are documented in DESIGN_DELTA.md -- read that file for the
rationale. Summary of what changed here:
  - D9: no interpolate_daily / impute_missing / ffill-bfill calendar
    padding anywhere. Panels carry explicit NaN. Windows are emitted only
    where a real (non-imputed) target observation exists at t+H for at
    least one horizon H.
  - D9: per-channel [x, mask, delta_t] triple is exposed per dynamic
    channel, plus a train-split-only site/channel climatology aligned to
    every window step (used by model.py's GRU-D-lite decay input).
  - chla_ugl only (chla_rfu excluded) -- see plan section "data.py -- v3
    loading + D9 missingness".
  - Ohio: discharge_m3s added as a dynamic channel; drain_area_sqmi added
    as a static per-station covariate (log10 + z-score).
  - GA: roster is all 24 stations (including 23362095 -- coordinator
    correction 2026-08-19, see GA_EXCLUDE_STATIONS comment below; do not
    exclude it).
  - Tolo: coordinates come from tolo_station_coords_v3.csv, never
    hardcoded.
  - D8: static conditioning vector per site from site_descriptors_v3.csv,
    z-scored against the 20 source lakes' stats, with per-component
    missing bits; extended with the Ohio-only drain_area_sqmi static
    covariate (0 + missing-bit for every non-Ohio target).
  - GA/Ohio/Tolo edge-feature loaders per plan; GA attempts the xlsx
    assets in the read-only Mac folder and falls back to haversine with a
    loud warning if station-id alignment is not exact.
"""
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.feature_selection import mutual_info_regression

# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------
LOOKBACK = 14
HORIZONS = [7, 14]
# --anchor-max-age K (run.py): persist-skip anchor = most recent REAL DO within the
# last K+1 days of the window (0 = window's last day only, the original behaviour).
ANCHOR_MAX_AGE = 0
# --blank-channels (run.py): these DYN_COLS are forced to all-missing for every site.
BLANK_CHANNELS = ()


def last_real_anchor(Xw, Mw, do_i, max_age):
    """Most recent real DO in the last max_age+1 window steps.
    Xw/Mw [B,S,L,C] -> (obs [B,S] float32, NaN->0; mask [B,S] float32; age [B,S] int, -1 = none)."""
    L = Xw.shape[2]
    k = min(max(int(max_age), 0) + 1, L)
    m = Mw[:, :, L - k:, do_i] > 0                       # [B,S,k], last step at index k-1
    rev = m[:, :, ::-1]
    has = rev.any(axis=-1)
    age = np.where(has, rev.argmax(axis=-1), -1)
    pos = (L - 1) - np.clip(age, 0, None)
    obs = np.take_along_axis(Xw[:, :, :, do_i], pos[..., None], axis=-1)[..., 0]
    obs = np.where(has, np.nan_to_num(obs, nan=0.0), 0.0).astype(np.float32)
    return obs, has.astype(np.float32), age

# --do-target vs_saturation/vs_saturation_seasonal (numpy, D9 data-side):
# Benson-Krause (1984) DOsat -- a numpy twin of losses.do_sat_torch, kept
# manually in sync (same coefficients; see losses.py module docstring for
# the derivation). Used ONLY here, to build the leak-free seasonal-
# departure climatology below -- never for the physics loss, which stays
# exclusively in losses.py/torch.
_BK_C0 = -139.34411
_BK_C1 = 1.575701e5
_BK_C2 = -6.642308e7
_BK_C3 = 1.243800e10
_BK_C4 = -8.621949e11
_BK_S1 = 0.017674
_BK_S2 = -10.754
_BK_S3 = 2140.7


def do_sat_np(T_raw, S_raw=0.0):
    """DOsat(T, S) numpy twin of losses.do_sat_torch -- see that function's
    docstring. T_raw in raw deg C, S_raw in raw psu (default 0 = freshwater)."""
    T_raw = np.asarray(T_raw, dtype=np.float64)
    S_raw = np.asarray(S_raw, dtype=np.float64)
    Tk = T_raw + 273.15
    lnC = (_BK_C0 + _BK_C1 / Tk + _BK_C2 / Tk ** 2 + _BK_C3 / Tk ** 3 + _BK_C4 / Tk ** 4
           - S_raw * (_BK_S1 + _BK_S2 / Tk + _BK_S3 / Tk ** 2))
    return np.exp(lnC)

# Dynamic per-timestep channels. discharge_m3s is present for BOTH river
# targets -- verified against the v3 panel 2026-08-24: GA mask_frac 0.875
# (17,572 real obs), Ohio 0.751 (18,336). It is all-NaN (mask 0) for the
# source lakes and for Tolo/Mendota, which carry no discharge -- that is the
# intended "graceful degradation" behavior under D9, not a bug. (Corrects an
# earlier comment that wrongly said "all-NaN except Ohio".)
# B3 (2026-08-21): par/phyco/fdom/chla_rfu added as INPUTS ONLY -- never
# targets (target_channels stays ("do","chla_ugl"), so chla_rfu's
# instrument-relative scale never contaminates a label). Rationale: Mendota's
# HF file carries chla_rfu/do/fdom/par/phyco/temp but the model was reading
# only do+temp there, while the McAfee benchmark uses five (chla_rfu, par,
# phyco, do, temp). `par` (light) is the direct driver of photosynthetic O2
# production and appears in 22/36 lake files, so this is a corpus-wide fix,
# not a Mendota-only one. Absent columns become NaN with mask 0 in
# build_station_panel_v3 -- graceful degradation, same as discharge_m3s.
# Lake-file coverage: par 22/36, fdom 10/36, phyco 2/36, chla_rfu 2/36.
# B3 fix A2 REVERTED 2026-08-21 (kept here as a documented negative result).
# Extending this list to 19 channels (adding ec, ph, turbidity, water_level_m,
# precipitation_mm, secchi, nh4, no3, suspended_solids) HURT every target
# except Tolo: Mendota DO 14d R2 0.614 -> 0.116 (RMSE 1.042 -> 1.578), GA 7d
# 0.544 -> 0.449, Ohio 7d 0.479 -> 0.357. Cause: dilution. Ohio populates only
# 4 of 19 slots and GA only 8, so the encoder input went from 32 to 59 numbers
# per station-day, most of them permanently-masked padding. The aliases for
# those columns are retained in COLUMN_ALIASES so a per-site channel selector
# can revisit this properly; the global list stays at the 10 that worked.
DYN_COLS = ["do", "chla_ugl", "temp", "tn", "tp", "discharge_m3s",
            "par", "phyco", "fdom", "chla_rfu"]
N_DYN = len(DYN_COLS)

# Static conditioning vector (D8, arm c / global_cond): 3 site-descriptor
# z-scores + 3 missing bits + Ohio's drain_area_sqmi z-score + its missing
# bit = 8 dims total. See DESIGN_DELTA.md "Conditioning vector layout".
COND_DESC_COLS = ["temp_mean", "temp_seasonal_amp", "chla_ugl_log"]
COND_DIM = 2 * len(COND_DESC_COLS) + 2  # 3 desc z + 3 miss + drain_area z + drain_area miss = 8

# --cond archetype (additive, does not change COND_DIM/global_cond): the
# global_cond 8-dim vector PLUS a 3-way body_type archetype one-hot PLUS
# z-score+missing-flag pairs for 4 morphology fields. See
# cond_vector_for_site_archetype / fit_archetype_cond_stats below and
# data/pretrain_pool_v1/build_site_descriptors_arch.py (the enrichment
# step that adds the morphology columns to a copy of the pool descriptor
# CSV; the original site_descriptors_pool_v1.csv is untouched).
ARCHETYPE_CLASSES = ["lentic", "lotic", "estuarine"]
MORPH_COLS = ["mean_depth_m", "max_depth_m", "area_ha", "elevation_m"]
ARCHETYPE_COND_DIM = COND_DIM + len(ARCHETYPE_CLASSES) + 2 * len(MORPH_COLS)  # 8 + 3 + 8 = 19


def body_type_to_archetype(bt):
    """Map a raw body_type string to one of ARCHETYPE_CLASSES, or None if
    unknown/missing (lake/reservoir -> lentic, river -> lotic,
    estuary -> estuarine)."""
    if bt is None or (isinstance(bt, float) and pd.isna(bt)):
        return None
    b = str(bt).strip().lower()
    if b in ("lake", "reservoir"):
        return "lentic"
    if b == "river":
        return "lotic"
    if b == "estuary":
        return "estuarine"
    return None


BUCKETS = {
    "Meso_Cool": ["BM", "CR", "TR", "SP", "CB", "BVR", "FCR", "GL4"],
    "Eutro_Warm": ["WI"],
    "Eutro_Cool": ["FI", "AL", "LIRO", "CRAM", "TB", "TOOK"],
    "Hyper_Cool": ["MO", "PRPO", "PRLA"],
    "Hyper_Hot": ["SUGG"],
    "Eutro_Hot": ["BARC"],
}
SOURCE_LAKES = sorted({lk for lks in BUCKETS.values() for lk in lks})

# CORRECTION 2026-08-19 (coordinator, mid-build): do NOT exclude 23362095.
# Verified: the GA v3 file has exactly 24 stations including it, matching
# the authors' 24-station count; 23362095 has 100% DO/TEMP/discharge
# coverage (837/837 rows) and is a valid 9-digit USGS site number
# (023362095, leading zero stripped -- like the 7-digit ids are 8-digit
# sites with a stripped leading zero). GA roster = all 24 stations in the
# CSV; nothing excluded.
GA_EXCLUDE_STATIONS = set()

# B3 fix B1: the DIRECTED river graph for the 24 GA stations. From the PGSTNN
# authors' code files; the station location info was extracted by this project's
# team (see model_v3/assets/PROVENANCE.md). 24x24, only 29 finite cells (the real
# channel links), each present in ONE direction only -- that one-way pattern
# is the upstream/downstream signal. Values are along-channel metres.
# Used in build_edge_features_ga; if unreadable, GA falls back to the old
# path and warns loudly that its direction channel is dead.
#
# OS-INDEPENDENCE (2026-08-24): resolved per-target and repo-relative, so a river
# target supplies its own directed graph as assets/{name}_link_mtx_phy.xlsx and
# the code is portable Mac<->Windows/lab-PC. No absolute platform paths.
ASSETS_DIR = Path(__file__).resolve().parent / "assets"


def link_mtx_path(name):
    """Per-target directed link-matrix asset path (repo-relative, portable)."""
    return ASSETS_DIR / f"{name}_link_mtx_phy.xlsx"

OHIO_CHAINS = [
    {"03098600", "03099500"},                      # Mahoning
    {"03219500", "03220510", "03228039"},           # Scioto
    {"04183500", "04193500"},                       # Maumee
]

# ---------------------------------------------------------------------
# Column normalization -- exact-alias map, built from directly inspecting
# every all_wq_v3 CSV's header (see handoff-plan-B1.md verification notes;
# columns were read from the actual files, not assumed).
# ---------------------------------------------------------------------
COLUMN_ALIASES = {
    "do": ["do", "DO", "Dissolved Oxygen (mg/L)", "Dissolved_Oxygen_(mg/L)"],
    "chla_ugl": ["chla_ugl", "Chlorophyll-a (μg/L)", "Chlorophyll-a_(μg/L)"],
    "temp": ["temp", "TEMP", "Temperature (°C)", "Temperature_(°C)"],
    "tn": ["tn", "Total Nitrogen (µg/L)", "Total_Nitrogen_(µg/L)"],
    "tp": ["tp", "Total Phosphorus (µg/L)", "Total_Phosphorus_(µg/L)"],
    "discharge_m3s": ["discharge_m3s"],
    "datetime": ["datetime", "Dates", "date", "Date"],
    # B2 round-2 fix 2 (B2_ROUND1_FINDINGS.md root cause 2): salinity, when
    # present (Tolo's surface-row "Salinity (psu)" column). Absent for
    # every other target/source lake -- handled as S=0 downstream, never a
    # fabricated value (see build_station_panel_v3 / make_windows_v3).
    "salinity": ["salinity", "Salinity (psu)", "Salinity_(psu)", "Salinity"],
    # B3 fix A2 (2026-08-21): feature parity. The Mendota fix (2 -> 6 input
    # variables) took its DO RMSE 1.482 -> 1.042 mg/L, beating the LakeBeD-US
    # benchmark of 1.40; the same starvation existed on every other target.
    # These are INPUTS ONLY -- target_channels stays ("do","chla_ugl").
    "ec": ["ec", "EC", "Conductivity", "Specific Conductance"],
    "ph": ["ph", "PH", "pH"],
    "turbidity": ["turbidity", "TU", "Turbidity (NTU)", "Turbidity_(NTU)"],
    "water_level_m": ["water_level_m", "Water Level (m)"],
    "precipitation_mm": ["precipitation_mm", "Precipitation (mm)"],
    "secchi": ["secchi", "Secchi Disc Depth (M)", "Secchi_Disc_Depth_(M)"],
    "nh4": ["nh4", "Ammonia Nitrogen (µg/L)", "Ammonia_Nitrogen_(µg/L)"],
    "no3": ["no3", "no3no2", "Nitrate Nitrogen (µg/L)", "Nitrate_Nitrogen_(µg/L)"],
    "suspended_solids": ["suspended_solids", "Suspended Solids (mg/L)",
                          "Suspended_Solids_(mg/L)"],
}
# chla_rfu is deliberately NEVER an alias target for chla_ugl (D9/plan item 1).


def robust_map_v3(df):
    """Exact-alias column rename to canonical names. Unlisted columns are
    left untouched. First matching alias wins; no column is renamed twice.
    """
    df = df.copy()
    df.columns = df.columns.astype(str)
    rename = {}
    used_targets = set()
    for canon, aliases in COLUMN_ALIASES.items():
        if canon in used_targets:
            continue
        for c in df.columns:
            if c in aliases and canon not in used_targets:
                rename[c] = canon
                used_targets.add(canon)
                break
    df = df.rename(columns=rename)
    return df.loc[:, ~df.columns.duplicated()].copy()


def parse_datetime(df):
    df = robust_map_v3(df)
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce", utc=True)
    return df.dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)


def feature_engineer(df):
    """day_sin/day_cos only -- no dt/ffill engineering (D9: no forward-fill
    anywhere). dt is computed per-channel as delta_t in the panel builder.
    """
    df = df.copy()
    doy = df["datetime"].dt.dayofyear.fillna(0)
    df["day_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["day_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return df


def get_phys_dict(df):
    def med(c, fb):
        return float(df[c].dropna().median()) if c in df.columns and df[c].notna().any() else fb
    return {"Kn": max(med("tn", 0.1) * 0.5, 1e-3), "Kp": max(med("tp", 0.01) * 0.5, 1e-3),
            "a": 10.0, "Tref": med("temp", 20.0)}


def load_lake_v3(dd, lid):
    """Load {lid}_LF_wq_v3.csv / {lid}_HF_wq_v3.csv, concatenate, dedupe by
    calendar day (keep the row with fewer NaNs), same discipline as v2's
    load_lake but on v3 files/column names and with chla_rfu-only files
    contributing no chla_ugl column (so chla stays NaN there -- mask 0, no
    fabricated labels, per plan item 1).
    """
    dd = Path(dd)
    frames = []
    for s in ["LF", "HF"]:
        f = dd / f"{lid}_{s}_wq_v3.csv"
        if f.exists():
            frames.append(parse_datetime(pd.read_csv(f, low_memory=False)))
    if not frames:
        return None
    if len(frames) == 1:
        return frames[0]
    for c in DYN_COLS:
        for fr in frames:
            if c not in fr.columns:
                fr[c] = np.nan
    m = pd.concat(frames, ignore_index=True, sort=False).sort_values("datetime").reset_index(drop=True)
    m["_d"] = m["datetime"].dt.date
    m["_n"] = m[[c for c in DYN_COLS if c in m.columns]].isna().sum(axis=1)
    m = m.sort_values(["_d", "_n"]).drop_duplicates(subset=["_d"], keep="first")
    return m.drop(columns=["_d", "_n"]).sort_values("datetime").reset_index(drop=True)


def load_pool_site_v3(pool_dir, site_id):
    """Load a single pretrain-pool site harmonized/{site_id}.csv (see
    data/pretrain_pool_v1/harmonize.py). Mirrors load_lake_v3 but there is
    only one file per site (no LF/HF concat). Returns None if missing.
    """
    f = Path(pool_dir) / "harmonized" / f"{site_id}.csv"
    if not f.exists():
        return None
    return parse_datetime(pd.read_csv(f, low_memory=False))


def load_pool_roster(pool_dir):
    """Read data/pretrain_pool_v1/harmonized/_descriptors.csv and return
    (site_ids, partition_map) where partition_map[site_id] is the
    "partition" column value (body_type|thermal).
    """
    f = Path(pool_dir) / "harmonized" / "_descriptors.csv"
    df = pd.read_csv(f)
    site_ids = df["site_id"].tolist()
    partition_map = dict(zip(df["site_id"], df["partition"]))
    return site_ids, partition_map


def get_bucket(df):
    t90 = df["temp"].quantile(0.9) if "temp" in df.columns and df["temp"].notna().any() else 20.0
    th = "Hot" if t90 >= 27 else ("Warm" if t90 >= 25 else "Cool")
    if "tp" in df.columns and df["tp"].notna().sum() > 5:
        tp = df["tp"].mean(); tr = "Hyper" if tp >= 100 else ("Eutro" if tp >= 30 else "Meso")
    elif "do" in df.columns and df["do"].notna().sum() > 5:
        do_val = df["do"].mean(); tr = "Meso" if do_val >= 8 else ("Eutro" if do_val >= 5 else "Hyper")
    else:
        tr = "Eutro"
    b = f"{tr}_{th}"
    if b in BUCKETS and BUCKETS[b]:
        return b
    for fb in [f"{tr}_Cool", f"{tr}_Warm", f"{tr}_Hot", "Eutro_Cool", "Meso_Cool"]:
        if fb in BUCKETS and BUCKETS[fb]:
            return fb
    return "Meso_Cool"


# ---------------------------------------------------------------------
# D9: station panel builder -- explicit NaN, no fill, per-channel
# presence mask, train-split-only climatology.
# ---------------------------------------------------------------------
def build_station_panel_v3(df_raw, station_col=None, train_frac=0.9, dyn_cols=DYN_COLS,
                            impute="none", gap_cap=None, retrieval_archive=None, impute_k=3):
    """df_raw: parsed (parse_datetime'd) long dataframe, optionally with a
    station_col identifying multiple stations stacked in one frame.

    Returns dict of [S, T, ...] arrays:
      X        [S, T, C]  raw values, NaN kept where missing (C=len(dyn_cols)) --
                           or, when impute != "none", the RAW values with
                           gaps filled per `impute` (see below). M and dt
                           always describe the RAW (pre-fill) observation
                           calendar regardless of `impute`.
      M        [S, T, C]  presence mask, 1.0 = real observation
      dt       [S, T, C]  days since the last real observation of that
                           channel, per site; unbounded (capping to LOOKBACK
                           happens at window time, D9 spec: "capped at
                           LOOKBACK, scaled /LOOKBACK")
      clim     [S, T, C]  per-site per-channel day-of-year MONTH
                           climatology mean, fit on train_frac of that
                           site's own timeline only (no test leakage --
                           tests_smoke.py test_no_leakage checks this)
      day_sin, day_cos [S, T]
      stations, dates
      impute_log: list of retrieved-candidate dicts (impute="retrieval"
                  only, see impute_panel_retrieval), else None.
    train_frac: the chronological fraction of each site's own timeline used
      to fit its climatology (default 0.9, matching the paper's 90/10
      chronological split).
    impute: "none" (default, byte-identical to pre-impute behaviour),
      "ffill", "linear", "climatology", or "retrieval" (--impute flag,
      see impute_panel / impute_panel_retrieval). Applied AFTER M/dt/clim
      are computed from the raw panel -- those three always reflect the
      raw calendar, never the filled one, and the target channels (do,
      chla_ugl) are only ever read at real (M==1) positions downstream
      (make_windows_v3's m_do/m_chla masks), so a filled value at a
      previously-missing target position never reaches the loss.
    gap_cap: passed through to impute_panel / impute_panel_retrieval
      (None = each site/channel's own median inter-observation gap).
    retrieval_archive: required when impute="retrieval" -- the candidate
      bank built by build_retrieval_archive/extend_retrieval_archive.
    impute_k: top-k for impute="retrieval".
    """
    df = df_raw.copy()
    if station_col is None or station_col not in df.columns:
        df["_station"] = "SITE0"
        station_col = "_station"
    df[station_col] = df[station_col].astype(str)
    stations = sorted(df[station_col].unique())

    for c in dyn_cols:
        if c not in df.columns or c in BLANK_CHANNELS:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")

    all_dates = pd.date_range(df["datetime"].min().normalize(), df["datetime"].max().normalize(),
                               freq="D", tz="UTC")
    date_idx = {d0: i for i, d0 in enumerate(all_dates)}
    T = len(all_dates); S = len(stations); C = len(dyn_cols)

    X = np.full((S, T, C), np.nan, dtype=np.float32)
    day_sin = np.zeros((S, T), dtype=np.float32)
    day_cos = np.zeros((S, T), dtype=np.float32)

    for si, s in enumerate(stations):
        sdf = df[df[station_col] == s].sort_values("datetime").copy()
        if len(sdf) == 0:
            continue
        idx = sdf["datetime"].dt.normalize().map(date_idx)
        keep = idx.notna().values
        sdf = sdf[keep]; idx = idx[keep].astype(int).values
        if len(sdf) == 0:
            continue
        _, first_pos = np.unique(idx, return_index=True)
        sdf = sdf.iloc[first_pos]; idx = idx[first_pos]
        X[si, idx, :] = sdf[dyn_cols].values.astype(np.float32)
        doy = sdf["datetime"].dt.dayofyear.values
        day_sin[si, idx] = np.sin(2 * np.pi * doy / 365.25).astype(np.float32)
        day_cos[si, idx] = np.cos(2 * np.pi * doy / 365.25).astype(np.float32)

    M = (~np.isnan(X)).astype(np.float32)
    dt = _compute_delta_t(M)
    clim = _compute_climatology(X, M, all_dates, train_frac)

    # --impute (additive): M/dt/clim above are already fixed from the RAW
    # X -- only X itself is (optionally) replaced by a gap-filled copy
    # below, for whichever downstream consumers want richer encoder input
    # (make_windows_v3's sliding-window Xw AND its do/chla target lookup,
    # which is why "none" must leave X untouched: the target lookup relies
    # on impute="none" being a true no-op, and at every OTHER impute mode
    # the target read at a filled position is masked out by m_do/m_chla
    # anyway since fills only ever happen where M==0).
    impute_log = None
    if impute != "none":
        if impute == "retrieval":
            if retrieval_archive is None:
                raise ValueError("build_station_panel_v3(impute='retrieval') requires retrieval_archive")
            X, impute_log = impute_panel_retrieval(X, M, all_dates, retrieval_archive, dyn_cols,
                                                     k=impute_k, gap_cap=gap_cap)
        else:
            X = impute_panel(X, M, all_dates, dyn_cols, impute, train_frac, gap_cap=gap_cap, clim=clim)

    # B2 round-2 fix 2 (root cause 2): per-site salinity series, only when
    # the source file actually has a salinity column (Tolo). X_sal/M_sal
    # always exist (all-zero/all-0-mask when absent) so downstream code
    # (make_windows_v3) never needs an "is salinity present" branch --
    # matches the existing discharge_m3s "graceful degradation" pattern.
    X_sal = np.full((S, T), np.nan, dtype=np.float32)
    if "salinity" in df.columns:
        df["salinity"] = pd.to_numeric(df["salinity"], errors="coerce")
        for si, s in enumerate(stations):
            sdf = df[df[station_col] == s].sort_values("datetime").copy()
            if len(sdf) == 0:
                continue
            idx = sdf["datetime"].dt.normalize().map(date_idx)
            keep = idx.notna().values
            sdf = sdf[keep]; idx = idx[keep].astype(int).values
            if len(sdf) == 0:
                continue
            _, first_pos = np.unique(idx, return_index=True)
            sdf = sdf.iloc[first_pos]; idx = idx[first_pos]
            X_sal[si, idx] = sdf["salinity"].values.astype(np.float32)
    M_sal = (~np.isnan(X_sal)).astype(np.float32)
    cut = int(round(T * train_frac))
    sal_median = np.zeros(S, dtype=np.float32)
    for si in range(S):
        train_vals = X_sal[si, :cut]
        train_valid = train_vals[~np.isnan(train_vals)]
        sal_median[si] = float(np.median(train_valid)) if len(train_valid) else 0.0
    X_sal = np.nan_to_num(X_sal, nan=0.0)

    return {"stations": stations, "dates": all_dates, "X": X, "M": M, "dt": dt, "clim": clim,
            "day_sin": day_sin, "day_cos": day_cos,
            "X_sal": X_sal, "M_sal": M_sal, "sal_median": sal_median,
            "impute_log": impute_log}


def _compute_delta_t(M):
    """dt[s,t,c] = number of days since the last M==1 at (s,:,c); if none
    seen yet, dt = t (days since site's own record start), i.e. as if the
    "last obs" were day -1 -- large but finite. Unbounded here; the model
    caps/scales it (per D9 spec, at window-consumption time).
    """
    S, T, C = M.shape
    dt = np.zeros((S, T, C), dtype=np.float32)
    for s in range(S):
        last_seen = -np.ones(C, dtype=np.int64)
        for t in range(T):
            for c in range(C):
                if last_seen[c] < 0:
                    dt[s, t, c] = t + 1
                else:
                    dt[s, t, c] = t - last_seen[c]
            hit = M[s, t, :] > 0
            last_seen[hit] = t
    return dt


def _compute_climatology(X, M, all_dates, train_frac):
    """Per site per channel, month-of-year climatology mean, fit ONLY on
    the first train_frac (chronological) portion of that site's own
    timeline (D9: "computed from that site's TRAIN split only"). Applied
    to every day (train and test) of that site's calendar -- the split
    boundary only gates which rows CONTRIBUTE to the mean, not which rows
    RECEIVE a climatology value.
    """
    S, T, C = X.shape
    months = pd.DatetimeIndex(all_dates).month.values  # [T]
    clim = np.zeros((S, T, C), dtype=np.float32)
    cut = int(round(T * train_frac))
    for s in range(S):
        for c in range(C):
            train_mask = np.zeros(T, dtype=bool)
            train_mask[:cut] = True
            valid = (M[s, :, c] > 0) & train_mask
            monthly_mean = {}
            for mo in range(1, 13):
                sel = valid & (months == mo)
                if sel.any():
                    monthly_mean[mo] = float(np.nanmean(X[s, sel, c]))
            overall = float(np.nanmean(X[s, valid, c])) if valid.any() else 0.0
            for t in range(T):
                clim[s, t, c] = monthly_mean.get(months[t], overall)
    return clim


# ---------------------------------------------------------------------
# --impute {ffill, linear, climatology, retrieval}: optional gap-filling
# front-end on the daily panel, BEFORE windowing (handoff-plan.md
# "retrieval-augmented gap-filling + classical interpolation comparison").
# Reviewer objection was to NAIVE interpolation inventing smooth values and
# leaking across splits -- these modes stay leakage-safe: M/dt/clim (above)
# are always computed from the RAW panel before any of this runs, fills are
# gap-capped (default = that site/channel's own median inter-observation
# gap -- data-derived, not a tunable constant) so long gaps stay NaN for
# DecayInput's mask+decay machinery to handle, and climatology/retrieval
# both fit/retrieve from TRAIN-split-only material.
# ---------------------------------------------------------------------
def _compute_median_gap(M):
    """Default gap_cap: per (site, channel) median gap (in days) between
    consecutive real observations (M==1). Sites/channels with fewer than 2
    real observations get gap_cap = T (no effective cap -- there is at
    most one obs to bridge from anyway, so ffill/linear/climatology cannot
    over-fill them)."""
    S, T, C = M.shape
    gap_cap = np.full((S, C), float(T), dtype=np.float32)
    for s in range(S):
        for c in range(C):
            obs_t = np.where(M[s, :, c] > 0)[0]
            if len(obs_t) >= 2:
                gap_cap[s, c] = float(np.median(np.diff(obs_t)))
    return gap_cap


def _resolve_gap_cap(M, gap_cap):
    if gap_cap is None:
        return _compute_median_gap(M)
    if np.isscalar(gap_cap):
        return np.full((M.shape[0], M.shape[2]), float(gap_cap), dtype=np.float32)
    return gap_cap


def _nan_runs(mask_1d):
    """Yield (start, end) exclusive index pairs of consecutive False runs
    in a 1-D boolean "is real observation" mask."""
    T = len(mask_1d)
    t = 0
    while t < T:
        if not mask_1d[t]:
            t0 = t
            while t < T and not mask_1d[t]:
                t += 1
            yield t0, t
        else:
            t += 1


def _impute_ffill(X, M, gap_cap):
    """Causal: fill each NaN run (length <= gap_cap[s,c]) with the last
    real value strictly before the run. Leading runs (no preceding real
    value) are left unfilled -- nothing to carry forward."""
    S, T, C = X.shape
    Xo = X.copy()
    for s in range(S):
        for c in range(C):
            mask = M[s, :, c] > 0
            for t0, t1 in _nan_runs(mask):
                if t0 == 0 or (t1 - t0) > gap_cap[s, c]:
                    continue
                Xo[s, t0:t1, c] = X[s, t0 - 1, c]
    return Xo


def _impute_linear(X, M, gap_cap):
    """Linear interpolation between the two REAL observations that bracket
    a NaN run (length <= gap_cap[s,c]). Runs open at either end of the
    site's own timeline (no bracketing obs on one side) are left
    unfilled."""
    S, T, C = X.shape
    Xo = X.copy()
    for s in range(S):
        for c in range(C):
            mask = M[s, :, c] > 0
            for t0, t1 in _nan_runs(mask):
                if t0 == 0 or t1 == T or (t1 - t0) > gap_cap[s, c]:
                    continue
                v0, v1 = X[s, t0 - 1, c], X[s, t1, c]
                n = t1 - t0
                frac = np.arange(1, n + 1, dtype=np.float32) / (n + 1)
                Xo[s, t0:t1, c] = v0 + frac * (v1 - v0)
    return Xo


def _impute_climatology(X, M, clim, gap_cap):
    """Fill each NaN run (length <= gap_cap[s,c]) with the (already
    train-split-only-fit) per-site per-channel month-of-year climatology
    mean -- reuses _compute_climatology's own output exactly, no separate
    fit."""
    S, T, C = X.shape
    Xo = X.copy()
    for s in range(S):
        for c in range(C):
            mask = M[s, :, c] > 0
            for t0, t1 in _nan_runs(mask):
                if (t1 - t0) > gap_cap[s, c]:
                    continue
                Xo[s, t0:t1, c] = clim[s, t0:t1, c]
    return Xo


def impute_panel(X, M, all_dates, dyn_cols, method, train_frac, gap_cap=None, clim=None):
    """Dispatch for the classical --impute modes ("ffill", "linear",
    "climatology"). Must be called AFTER M/dt/clim are computed from the
    raw panel -- returns a NEW array; the caller's X (and M/dt/clim) are
    left untouched. method="none" is a defensive no-op (build_station_panel_v3
    never actually calls this for "none", to keep that path byte-identical
    with zero extra work).
    """
    if method == "none":
        return X.copy()
    gap_cap = _resolve_gap_cap(M, gap_cap)
    if method == "ffill":
        return _impute_ffill(X, M, gap_cap)
    if method == "linear":
        return _impute_linear(X, M, gap_cap)
    if method == "climatology":
        if clim is None:
            clim = _compute_climatology(X, M, all_dates, train_frac)
        return _impute_climatology(X, M, clim, gap_cap)
    raise ValueError(f"impute_panel: unknown method {method!r}")


# ---------------------------------------------------------------------
# --impute retrieval: MI-scored episode retrieval across the pool + the
# target's own train split (Piece 2, adapted from WaterRAF's Strategy-A
# retriever -- github.com/rahuul2992000/WaterRAF, cell 12: MI scoring via
# mutual_info_regression(candidate_hist_matrix.T, query_hist), >=70%
# same-site overlap dedup. Our adaptation: multivariate (score per channel,
# average across channels both query and candidate have real values for --
# masked-MI, same spirit as the hybridgraph module's masked-cosine), and
# cross-water-body: a Tolo query CAN retrieve from a NERRS estuary or a
# GLOS river candidate -- that cross-site borrowing IS the spatial-
# transfer claim (handoff-plan.md "Piece 2").
# ---------------------------------------------------------------------
def _panel_segments(site_key, panel, dyn_cols, lb, stride=None, min_frac=0.3):
    """Slice one panel's X/M into fixed-length lb segments per station,
    used as retrieval candidates. Keeps only segments with at least
    min_frac real coverage (a segment with almost nothing real is useless
    to retrieve FROM)."""
    stride = stride or max(1, lb // 2)
    X = panel["X"]; M = panel["M"]
    S, T, C = X.shape
    stations = panel.get("stations", list(range(S)))
    segs = []
    for si in range(S):
        for t0 in range(0, max(T - lb + 1, 0), stride):
            t1 = t0 + lb
            Xs = X[si, t0:t1, :]; Ms = M[si, t0:t1, :]
            if Ms.mean() < min_frac:
                continue
            segs.append({"site": site_key, "station": stations[si], "t0": t0, "t1": t1,
                         "X": Xs.copy(), "M": Ms.copy()})
    return segs


def build_retrieval_archive(pool_panels, target_panel_train, dyn_cols, lb=LOOKBACK):
    """Build the candidate bank for --impute retrieval: fixed-length lb
    segments of REAL values from every pool site's own (raw, impute="none")
    panel, optionally extended with the target's TRAIN-split-only panel.
    Leakage rule: `target_panel_train` must already be truncated to the
    target's train split by the caller (run.py) -- this function does not
    look at dates/train_frac itself, so a caller that passes the full
    (train+test) target panel here would leak; run.py passes a
    train-truncated panel only, at finetune time via extend_retrieval_archive.

    pool_panels: {site_id: panel dict} (build_station_panel_v3 output with
    impute="none" -- the archive's own values are always real observations,
    never someone else's fill).
    Returns {"segments": [...]}; each segment has site/station/t0/t1 and
    X[lb,C]/M[lb,C] (a copy, independent of the source panel's arrays).
    """
    archive = {"segments": []}
    for site_id, panel in (pool_panels or {}).items():
        archive["segments"].extend(_panel_segments(site_id, panel, dyn_cols, lb))
    if target_panel_train is not None:
        archive["segments"].extend(_panel_segments("__target_train__", target_panel_train, dyn_cols, lb))
    return archive


def extend_retrieval_archive(archive, site_key, panel, dyn_cols, lb=LOOKBACK):
    """Append one more panel's segments into an existing archive IN PLACE
    (run.py uses this at finetune time to add the target's own train-split
    panel under site_key, after the archive was already built once from
    the pool at pretrain time)."""
    archive["segments"].extend(_panel_segments(site_key, panel, dyn_cols, lb))
    return archive


def attach_raf_context(windows_dict, archive, dyn_cols, k=1, mode="channels", min_shared=4, chunk=512):
    """--raf: attach to every window dict a retrieved cross-site context.

    windows_dict: {site_key: window dict} (make_windows_v3 output; X/M are
    [N,S,L,C]). For each (window, station) the top-1 archive segment is the
    argmax of the same score as _cosine_score (cosine of z-scored shared-valid
    values pooled over channels; exact vectorized equivalent, computed with
    matmuls). Scoring z-scores each channel with the archive's own per-channel
    mean/std first so channel scales are comparable. Candidates from the
    window's OWN site (segment["site"] == its key) are never eligible
    (cross-site retrieval). Needs >= min_shared shared-valid values and a
    score > 0; otherwise the window gets zeros.

    Sets, in place, on each window dict:
      "raf_context" [N,S,L,C] float32 -- retrieved segment's X (NaN -> 0),
                    aligned by timestep with X (same array for all three modes;
                    the model decides how to consume it)
      "raf_mask"    [N,S,L,C] float32 -- 1 where the retrieved value is real
    Returns {site_key: (n_station_windows, n_retrieved)}.
    """
    if mode not in ("channels", "prepend", "dual"):
        raise ValueError(f"attach_raf_context: unknown mode {mode!r}")
    if k != 1:
        raise NotImplementedError("attach_raf_context: only top-1 (k=1) is implemented")
    segs = archive.get("segments", []) if archive else []
    C = len(dyn_cols)
    stats = {}
    if not segs:
        for key, w in windows_dict.items():
            w["raf_context"] = np.zeros(w["X"].shape, dtype=np.float32)
            w["raf_mask"] = np.zeros(w["X"].shape, dtype=np.float32)
            stats[key] = (int(np.prod(w["X"].shape[:2])), 0)
        return stats
    cX = np.nan_to_num(np.stack([sg["X"] for sg in segs]).astype(np.float32), nan=0.0)   # [K,L,C]
    cM = np.stack([sg["M"] for sg in segs]).astype(np.float32)
    K, Lc, _ = cX.shape
    site_codes = {}
    cand_site = np.array([site_codes.setdefault(sg["site"], len(site_codes)) for sg in segs])
    cnt = cM.sum(axis=(0, 1))
    mu = (cX * cM).sum(axis=(0, 1)) / np.maximum(cnt, 1.0)
    var = (((cX - mu) ** 2) * cM).sum(axis=(0, 1)) / np.maximum(cnt, 1.0)
    sd = np.maximum(np.sqrt(var), 1e-6).astype(np.float32)
    cZ = ((cX - mu) / sd * cM).reshape(K, -1)
    cMf = cM.reshape(K, -1)
    cZ2 = cZ * cZ
    for key, w in windows_dict.items():
        X = w["X"]; M = w["M"]
        N, S, L, _ = X.shape
        if L != Lc:
            raise ValueError(f"attach_raf_context: window length {L} != archive segment length {Lc}")
        qM = M.reshape(N * S, -1).astype(np.float32)
        qZ = ((np.nan_to_num(X, nan=0.0) - mu) / sd * M).reshape(N * S, -1).astype(np.float32)
        own = site_codes.get(key, -1)
        best = np.full(N * S, -1, dtype=np.int64)
        for a in range(0, N * S, chunk):
            qm = qM[a:a + chunk]; qz = qZ[a:a + chunk]
            n = qm @ cMf.T
            nn_ = np.maximum(n, 1.0)
            mq = (qz @ cMf.T) / nn_
            mc = (qm @ cZ.T) / nn_
            sq = np.sqrt(np.maximum((qz * qz) @ cMf.T / nn_ - mq * mq, 0.0))
            sc = np.sqrt(np.maximum(qm @ cZ2.T / nn_ - mc * mc, 0.0))
            cos = ((qz @ cZ.T) / nn_ - mq * mc) / (np.maximum(sq, 1e-8) * np.maximum(sc, 1e-8))
            cos = np.where(n >= min_shared, cos, -np.inf)
            if own >= 0:
                cos[:, cand_site == own] = -np.inf
            j = cos.argmax(axis=1)
            top = cos[np.arange(len(j)), j]
            best[a:a + chunk] = np.where(top > 0, j, -1)
        ok = best >= 0
        ctx = np.zeros((N * S, Lc, C), dtype=np.float32)
        msk = np.zeros((N * S, Lc, C), dtype=np.float32)
        ctx[ok] = cX[best[ok]]
        msk[ok] = cM[best[ok]]
        w["raf_context"] = (ctx * msk).reshape(N, S, Lc, C)
        w["raf_mask"] = msk.reshape(N, S, Lc, C)
        stats[key] = (N * S, int(ok.sum()))
    return stats


def _mi_score(query_seg, cand_seg, dyn_cols, min_shared=4):
    """Per-channel MI between a query segment and a candidate segment,
    computed only at time-steps where BOTH have a real value (masked-MI).
    Returns the mean over channels with >=min_shared shared real steps, or
    None if no channel qualifies. min_shared=4 (not 3): sklearn's
    mutual_info_regression needs n_samples > n_neighbors, and n_neighbors
    is capped at 3 below -- 3 shared points alone raises ValueError."""
    Xq, Mq = query_seg["X"], query_seg["M"]
    Xc, Mc = cand_seg["X"], cand_seg["M"]
    scores = []
    for c in range(len(dyn_cols)):
        shared = (Mq[:, c] > 0) & (Mc[:, c] > 0)
        n_shared = int(shared.sum())
        if n_shared < min_shared:
            continue
        n_neighbors = min(3, n_shared - 1)
        try:
            s = mutual_info_regression(Xc[shared, c].reshape(-1, 1), Xq[shared, c],
                                        n_neighbors=n_neighbors, random_state=0)[0]
        except Exception:
            continue
        scores.append(float(s))
    if not scores:
        return None
    return float(np.mean(scores))


def _cosine_score(query_seg, cand_seg, dyn_cols, min_shared=4):
    """Cosine similarity between a query and candidate segment, computed on
    shared-valid positions across all channels. ~37,000x faster than _mi_score
    (one dot product vs per-channel sklearn kNN). Returns float in [-1,1] or
    None if <min_shared shared values exist across all channels combined."""
    Xq, Mq = query_seg["X"], query_seg["M"]
    Xc, Mc = cand_seg["X"], cand_seg["M"]
    shared_vals_q = []
    shared_vals_c = []
    for c in range(len(dyn_cols)):
        shared = (Mq[:, c] > 0) & (Mc[:, c] > 0)
        if shared.sum() > 0:
            shared_vals_q.append(Xq[shared, c])
            shared_vals_c.append(Xc[shared, c])
    if not shared_vals_q:
        return None
    vq = np.concatenate(shared_vals_q)
    vc = np.concatenate(shared_vals_c)
    if len(vq) < min_shared:
        return None
    # z-score each before cosine so channels on different scales are comparable
    mq, sq = vq.mean(), max(vq.std(), 1e-8)
    mc, sc = vc.mean(), max(vc.std(), 1e-8)
    vq = (vq - mq) / sq
    vc = (vc - mc) / sc
    dot = float(np.dot(vq, vc))
    nq = float(np.linalg.norm(vq))
    nc = float(np.linalg.norm(vc))
    if nq < 1e-8 or nc < 1e-8:
        return 0.0
    return dot / (nq * nc)


def _dedup_overlap(ranked, overlap_thresh=0.70):
    """>=70% temporal-overlap dedup (WaterRAF Strategy A): among candidates
    from the SAME site, if two overlap (intersection-over-union of their
    [t0,t1) ranges) by >=overlap_thresh, keep only the higher-scoring one.
    `ranked` must already be score-descending [(score, seg), ...]."""
    kept = []
    for score, seg in ranked:
        dup = False
        for score2, seg2 in kept:
            if seg["site"] != seg2["site"]:
                continue
            a0, a1 = seg["t0"], seg["t1"]; b0, b1 = seg2["t0"], seg2["t1"]
            inter = max(0, min(a1, b1) - max(a0, b0))
            union = max(a1, b1) - min(a0, b0)
            if union > 0 and inter / union >= overlap_thresh:
                dup = True
                break
        if not dup:
            kept.append((score, seg))
    return kept


def impute_panel_retrieval(X, M, all_dates, archive, dyn_cols, k=3, gap_cap=None, lb=LOOKBACK,
                            exclude_site=None, scorer="cosine"):
    """--impute retrieval: for every lb-aligned window of the query panel
    that has a fillable gap, score it (cosine or MI) against every archive candidate,
    take the top-k after same-site overlap dedup, and fill NaN positions
    (gap_cap-limited, same rule as the classical modes) from the
    position-matched REAL values of the single best-scoring retrieved
    candidate (top-1 of the deduped top-k -- keeps a traceable
    "this value came from this site" provenance log; WaterRAF also
    supports top-k averaging).

    Returns (X_imputed, log): log is a list of {"station", "t0", "t1",
    "source_site", "score"} dicts, one per query window actually filled --
    run.py aggregates source_site counts for the cross-water-body spatial-
    transfer evidence.

    exclude_site: site_key to drop from the archive before scoring (so a
    target panel being imputed never retrieves a stale copy of itself,
    e.g. if it happens to already be present in the archive under its own
    site_key from an earlier extend_retrieval_archive call).
    """
    gap_cap = _resolve_gap_cap(M, gap_cap)
    Xo = X.copy()
    S, T, C = X.shape
    stride = max(1, lb // 2)
    log = []
    cands = [seg for seg in archive.get("segments", []) if seg["site"] != exclude_site]
    if not cands or T < lb:
        return Xo, log
    for si in range(S):
        for t0 in range(0, T - lb + 1, stride):
            t1 = t0 + lb
            Mwin = M[si, t0:t1, :]
            if Mwin.sum() == 0:
                continue  # nothing real in this window to match candidates on
            need_fill = False
            for c in range(C):
                mask_c = Mwin[:, c] > 0
                for r0, r1 in _nan_runs(mask_c):
                    if (r1 - r0) <= gap_cap[si, c]:
                        need_fill = True
                        break
                if need_fill:
                    break
            if not need_fill:
                continue
            query_seg = {"X": X[si, t0:t1, :], "M": Mwin}
            scored = []
            for cand in cands:
                if scorer == "mi":
                    s = _mi_score(query_seg, cand, dyn_cols)
                else:
                    s = _cosine_score(query_seg, cand, dyn_cols)
                if s is not None:
                    scored.append((s, cand))
            if not scored:
                continue
            scored.sort(key=lambda p: p[0], reverse=True)
            deduped = _dedup_overlap(scored[:max(k * 4, k)])[:k]
            if not deduped:
                continue
            best_score, best = deduped[0]
            filled_any = False
            for c in range(C):
                mask_c = Mwin[:, c] > 0
                for r0, r1 in _nan_runs(mask_c):
                    if (r1 - r0) > gap_cap[si, c]:
                        continue
                    fill_mask = best["M"][r0:r1, c] > 0
                    if not fill_mask.any():
                        continue
                    seg = Xo[si, t0 + r0:t0 + r1, c]
                    seg[fill_mask] = best["X"][r0:r1, c][fill_mask]
                    filled_any = True
            if filled_any:
                log.append({"station": int(si), "t0": int(t0), "t1": int(t1),
                            "source_site": best["site"], "score": best_score})
    return Xo, log


# ---------------------------------------------------------------------
# D9: windows anchored on real observations only
# ---------------------------------------------------------------------
def panel_to_ffill_compat(panel, real_M=None):
    """`--missing ffill` ablation shim (D9 spec: "keep a --missing ffill
    compatibility mode ONLY as an ablation flag that reproduces v2
    behavior; default is d9"). NOT a byte-identical replica of v2's
    weight-graded (1.0 real / 0.3 physics-imputed / 0.0 no-data) scheme --
    that scheme depended on v2's do_sat_np/chla_monod_np physics-imputation
    functions, which D9 retires entirely. This shim instead:
      - forward/back-fills X per site/channel over the whole calendar
        (matches v2's ffill().bfill() discipline),
      - sets M=1 (mask) wherever a fill exists (real or filled) and M=0
        only for a channel with ZERO real observations anywhere in that
        site's timeline (nothing to fill from -- stays 0.0, same as v2's
        fillna(0.0) tail case),
      - sets dt=0 everywhere fill succeeded (so DecayInput's decay math
        degenerates to x_in=x, i.e. the model does not distinguish real
        from filled under this flag -- the point of the ablation: does
        the D9 masking/decay machinery matter at all, compared to just
        pretending everything is real like v2 did).
    Returns a panel dict with the same keys/shapes as build_station_panel_v3
    output, so make_windows_v3 (with target_channels validity relaxed --
    see run.py) can consume it directly via calendar-enumerated windows
    (every position ends up "valid" once ffill removes the NaN gaps).
    """
    X = panel["X"].copy()
    S, T, C = X.shape
    real_M = panel["M"] if real_M is None else real_M
    M_out = np.zeros((S, T, C), dtype=np.float32)
    for s in range(S):
        for c in range(C):
            series = pd.Series(X[s, :, c])
            filled = series.ffill().bfill()
            X[s, :, c] = filled.values
            M_out[s, :, c] = np.where(filled.notna().values, 1.0, 0.0)
    X = np.nan_to_num(X, nan=0.0)
    dt_out = np.zeros((S, T, C), dtype=np.float32)  # degenerate: fill treated as "just observed"
    out = {"stations": panel["stations"], "dates": panel["dates"], "X": X, "M": M_out,
           "dt": dt_out, "clim": panel["clim"], "day_sin": panel["day_sin"], "day_cos": panel["day_cos"]}
    # Salinity (B2 round-2 fix 2) is untouched by the ffill ablation -- it
    # is not one of dyn_cols/DYN_COLS, just pass it through unchanged.
    for k in ("X_sal", "M_sal", "sal_median"):
        if k in panel:
            out[k] = panel[k]
    return out


def _site_salinity_at(panel, s, tc, want_valid):
    """phys_S lookup helper (B2 round-2 fix 2): real salinity at (s, tc) if
    present, else that site's train-split median salinity, else 0.0 (the
    panel dict guarantees X_sal/M_sal/sal_median exist -- all-zero when the
    source file had no salinity column at all)."""
    if not want_valid:
        return float(panel["sal_median"][s])
    if panel["M_sal"][s, tc] > 0:
        return float(panel["X_sal"][s, tc])
    return float(panel["sal_median"][s])


def _compute_seasonal_departure_climatology(panel, dyn_cols, train_frac):
    """--do-target vs_saturation_seasonal (V2): per-site month-of-year mean
    of (DO_obs - DOsat(seasonal_temp, median_salinity)), fit on that site's
    TRAIN split only -- same chronological cut as _compute_climatology /
    build_station_panel_v3's own clim fit (train_frac). seasonal_temp here
    IS the site's own month climatology temp (panel['clim'][..., temp_i]),
    matching the baseline definition used downstream in make_windows_v3/
    run.py (do_saturation_baseline = do_sat(seasonal_temp_at_horizon,
    median_salinity_at_horizon)) -- so a train-split day's departure is
    DO_obs(that day) - DOsat(clim_temp at that day, site median salinity).
    Where a site has no real DO observation for a given month in its train
    split, departure = 0.0 (no fabrication, per plan).
    Returns [S, 12] float32 array, month index 0=Jan .. 11=Dec.
    """
    S = panel["X"].shape[0]
    if "do" not in dyn_cols or "temp" not in dyn_cols:
        return np.zeros((S, 12), dtype=np.float32)
    do_i = dyn_cols.index("do"); temp_i = dyn_cols.index("temp")
    X, M, clim = panel["X"], panel["M"], panel["clim"]
    T = X.shape[1]
    months = pd.DatetimeIndex(panel["dates"]).month.values
    cut = int(round(T * train_frac))
    sal_median = panel["sal_median"]
    out = np.zeros((S, 12), dtype=np.float32)
    for s in range(S):
        valid = (M[s, :, do_i] > 0).copy()
        valid[cut:] = False
        for mo in range(1, 13):
            sel = valid & (months == mo)
            if sel.any():
                seasonal_temp = clim[s, sel, temp_i]
                baseline = do_sat_np(seasonal_temp, float(sal_median[s]))
                dep = X[s, sel, do_i] - baseline
                out[s, mo - 1] = float(np.mean(dep))
            else:
                out[s, mo - 1] = 0.0
    return out


def _fit_harmonic_chla_climatology(panel, dyn_cols, train_frac, K=3):
    """--chla-target vs_seasonal_harmonic: per-site smooth (Fourier) Chl-a
    climatology, fit on that site's TRAIN split only -- same chronological
    cut (train_frac) as _compute_climatology / _compute_seasonal_departure_
    climatology above, and the same "no fabrication" discipline: a site
    with no real train-split chla_ugl observations gets an all-zero 366-day
    lookup (never a fitted curve from nothing).

    Model: chla(doy) ~= a0 + sum_{k=1..K}[a_k*cos(2*pi*k*doy/365.25) +
    b_k*sin(2*pi*k*doy/365.25)], least-squares over (doy, chla_ugl) pairs
    from the site's TRAIN split where chla_ugl is a real (M==1) observation.
    K=3 is a standard small harmonic order (annual + semi-annual + a third
    harmonic), a fixed constant -- not a tunable hyperparameter.

    Returns a [S, 366] float32 lookup, index 0 = day-of-year 1 (Jan 1) ..
    index 365 = day-of-year 366 (leap-year Dec 31), evaluated from the fit
    at every calendar doy 1..366 (so leap and non-leap target dates both
    resolve to a value without a separate branch).
    """
    S = panel["X"].shape[0]
    lookup = np.zeros((S, 366), dtype=np.float32)
    if "chla_ugl" not in dyn_cols:
        return lookup
    chla_i = dyn_cols.index("chla_ugl")
    X, M = panel["X"], panel["M"]
    T = X.shape[1]
    doy_all = pd.DatetimeIndex(panel["dates"]).dayofyear.values  # [T], 1..366
    cut = int(round(T * train_frac))
    doy_grid = np.arange(1, 367, dtype=np.float64)
    for s in range(S):
        valid = (M[s, :, chla_i] > 0).copy()
        valid[cut:] = False
        n_valid = int(valid.sum())
        if n_valid < 2:
            continue
        doy = doy_all[valid].astype(np.float64)
        y = X[s, valid, chla_i].astype(np.float64)
        cols = [np.ones_like(doy)]
        for k in range(1, K + 1):
            cols.append(np.cos(2 * np.pi * k * doy / 365.25))
            cols.append(np.sin(2 * np.pi * k * doy / 365.25))
        design = np.stack(cols, axis=1)  # [n_valid, 2K+1]
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        grid_cols = [np.ones_like(doy_grid)]
        for k in range(1, K + 1):
            grid_cols.append(np.cos(2 * np.pi * k * doy_grid / 365.25))
            grid_cols.append(np.sin(2 * np.pi * k * doy_grid / 365.25))
        grid_design = np.stack(grid_cols, axis=1)  # [366, 2K+1]
        lookup[s, :] = (grid_design @ coef).astype(np.float32)
    return lookup


_MONOD_TEMP_COEF = 0.0633  # MUST match losses.MONOD_TEMP_COEF exactly (numpy-side reuse; data.py
_MONOD_EPS = 1e-6          # has no torch/losses.py dependency, so the formula is duplicated here).


def _monod_limitation_np(T_raw, TN_raw, TP_raw, Kn, Kp, Tref):
    """Numpy mirror of losses.monod_limitation (same formula, same
    constants) -- used only to fit monod_site_scale (--chla-target
    vs_monod_scaled) on raw numpy train-split arrays, where importing the
    torch-based losses.py would be unnecessary churn for a scalar fit."""
    return (TN_raw / (TN_raw + Kn + _MONOD_EPS)) * (TP_raw / (TP_raw + Kp + _MONOD_EPS)) \
        * np.exp(_MONOD_TEMP_COEF * (T_raw - Tref))


def _fit_monod_site_scale(panel, dyn_cols, train_frac, phys_params):
    """--chla-target vs_monod_scaled: per-site least-squares-through-origin
    scale s minimizing ||chla_real - s*rawmonod||^2 over that site's TRAIN
    split, where rawmonod = a*monod_limitation(temp,tn,tp,Kn,Kp,Tref)*12 is
    evaluated at the site's ACTUAL (not climatological) train-split temp/
    tn/tp -- i.e. s = sum(chla*rm) / sum(rm**2 + eps), using only rows
    where chla AND temp/tn/tp are all real (M==1) observations on that
    site's train split. This is a per-site SCALE CALIBRATION fit, distinct
    from (and computed independently of) the LEAK-FREE climatological
    baseline used at inference time in run.py's compute_chla_baseline
    (which evaluates the scaled Monod curve at seasonal_temp/tn/tp_at_
    horizon, never at the true future value).

    Falls back to s=1.0 (logged) if a site has <2 valid points or its
    rawmonod values are all ~0 (a division-by-~0 guard, not a tunable
    knob -- eps=1e-6 in the denominator already prevents inf/nan; this is
    the "no signal to calibrate against" case).

    Returns a [S] float32 array of per-site scales.
    """
    S = panel["X"].shape[0]
    scales = np.ones(S, dtype=np.float32)
    need = ("chla_ugl", "temp", "tn", "tp")
    if not all(c in dyn_cols for c in need):
        return scales
    chla_i, temp_i, tn_i, tp_i = (dyn_cols.index(c) for c in need)
    X, M = panel["X"], panel["M"]
    T = X.shape[1]
    cut = int(round(T * train_frac))
    a = phys_params["a"]; Kn = phys_params["Kn"]; Kp = phys_params["Kp"]; Tref = phys_params["Tref"]
    for s in range(S):
        valid = (M[s, :cut, chla_i] > 0) & (M[s, :cut, temp_i] > 0) \
            & (M[s, :cut, tn_i] > 0) & (M[s, :cut, tp_i] > 0)
        n_valid = int(valid.sum())
        if n_valid < 2:
            print(f"  [chla-target vs_monod_scaled] site idx {s}: {n_valid} valid train points "
                  f"(<2), monod_site_scale fallback=1.0")
            continue
        chla = X[s, :cut, chla_i][valid].astype(np.float64)
        temp = X[s, :cut, temp_i][valid].astype(np.float64)
        tn = X[s, :cut, tn_i][valid].astype(np.float64)
        tp = X[s, :cut, tp_i][valid].astype(np.float64)
        rm = a * _monod_limitation_np(temp, tn, tp, Kn, Kp, Tref) * 12.0
        denom = float(np.sum(rm ** 2) + 1e-6)
        if np.sum(rm ** 2) < 1e-9:
            print(f"  [chla-target vs_monod_scaled] site idx {s}: rawmonod all ~0, "
                  f"monod_site_scale fallback=1.0")
            continue
        scales[s] = float(np.sum(chla * rm) / denom)
    return scales


def make_windows_v3(panel, lb=LOOKBACK, horizons=HORIZONS, target_channels=("do", "chla_ugl"),
                     dyn_cols=DYN_COLS, window_mode="days", tol_daily=2, tol_sparse=5,
                     sparse_threshold_days=7, train_frac=0.9, phys_params=None,
                     target_mode='point'):
    """Roll the panel into [B, S, L, C] windows.

    window_mode="days" (default, UNCHANGED from round 1 -- byte-identical
    behavior, see B2_ROUND1_FINDINGS.md / handoff-plan-B2fix.md fix 3): a
    window at lookback-end index i is emitted only if, for at least one
    horizon H, at least one of `target_channels` has a REAL (M==1, not
    imputed/filled) observation at t = i + H (D9). No calendar-day
    enumeration otherwise -- this replaces v2's make_windows_st, which
    emitted a window for every T-lb-Hmax+1 calendar position regardless of
    data presence.

    window_mode="obs" (B2 round-2 fix 3, root cause 3 / user-flagged Tolo
    sparsity): the lookback window is the last `lb` REAL observation days
    of the panel (calendar days where >=1 station has a real
    `target_channels` observation), not `lb` consecutive calendar days --
    see _make_windows_v3_obs for the full docstring.

    window_mode="hybrid" (F2, B2_ROUND2_FINDINGS.md follow-up): anchor and
    target selection are IDENTICAL to window_mode="days" (this function's
    "days" branch runs unchanged internally -- Tolo keeps its 234
    windows/33-36 test points). Only the ENCODER INPUT changes: per
    station, the last `lb` REAL observation ROWS of THAT STATION strictly
    before/including the anchor (instead of the last `lb` CALENDAR days),
    left-padded with climatology+mask=0 rows if fewer than `lb` such rows
    exist -- see _make_windows_v3_hybrid for the full docstring.

    Returns None if there are fewer than 10 valid windows (mirrors v2's
    guard), else a dict with X, M, dt, clim (all [B,S,L,C]), day_sin/cos
    [B,S,L], do_last_obs [B,S] (raw do value/NaN->0 at window's last input
    day, for the FD DO budget), y_do/y_chla/m_do/m_chla [B,S,H] (m = 1 iff
    that (station,horizon) target is a real observation), phys_T/TN/TP/S
    [B,S,H] (physics covariates at t+H, salinity added B2 round 2 fix 2),
    dates [B], stations, target_channels used.
    """
    if window_mode == "obs":
        return _make_windows_v3_obs(panel, lb, horizons, target_channels, dyn_cols,
                                     tol_daily, tol_sparse, sparse_threshold_days, target_mode=target_mode)
    if window_mode == "hybrid":
        return _make_windows_v3_hybrid(panel, lb, horizons, target_channels, dyn_cols, target_mode=target_mode)
    assert window_mode == "days", f"unknown window_mode {window_mode!r}"
    S, T, C = panel["X"].shape
    Hmax = max(horizons)
    n_positions = T - lb - Hmax + 1
    if n_positions < 1:
        return None

    tgt_idx = [dyn_cols.index(c) for c in target_channels if c in dyn_cols]
    M = panel["M"]
    valid_center = np.zeros(n_positions, dtype=bool)
    for i in range(n_positions):
        center = lb - 1 + i
        ok = False
        for H in horizons:
            t = center + H
            if t >= T:
                continue
            if any(M[s, t, ci] > 0 for s in range(S) for ci in tgt_idx):
                ok = True
                break
        valid_center[i] = ok
    keep = np.where(valid_center)[0]
    if len(keep) < 10:
        return None

    Xw_full = sliding_window_view(panel["X"], window_shape=lb, axis=1)   # [S, n_pos, C, lb]
    Mw_full = sliding_window_view(panel["M"], window_shape=lb, axis=1)
    Dw_full = sliding_window_view(panel["dt"], window_shape=lb, axis=1)
    Cw_full = sliding_window_view(panel["clim"], window_shape=lb, axis=1)
    Sw_full = sliding_window_view(panel["day_sin"], window_shape=lb, axis=1)  # [S, n_pos, lb]
    Cs_full = sliding_window_view(panel["day_cos"], window_shape=lb, axis=1)

    Xw = np.transpose(Xw_full, (1, 0, 3, 2))[keep]  # [B, S, L, C]
    Mw = np.transpose(Mw_full, (1, 0, 3, 2))[keep]
    Dw = np.transpose(Dw_full, (1, 0, 3, 2))[keep]
    Clw = np.transpose(Cw_full, (1, 0, 3, 2))[keep]
    Sinw = np.transpose(Sw_full, (1, 0, 2))[keep]  # [B, S, L]
    Cosw = np.transpose(Cs_full, (1, 0, 2))[keep]

    do_i = dyn_cols.index("do")
    do_today_obs = np.nan_to_num(Xw[:, :, -1, do_i], nan=0.0).astype(np.float32)
    do_today_mask = Mw[:, :, -1, do_i].astype(np.float32)
    do_last_obs, do_last_mask, do_anchor_age = last_real_anchor(Xw, Mw, do_i, ANCHOR_MAX_AGE)

    B = len(keep); H = len(horizons)
    chla_i = dyn_cols.index("chla_ugl") if "chla_ugl" in dyn_cols else None
    temp_i = dyn_cols.index("temp") if "temp" in dyn_cols else None
    tn_i = dyn_cols.index("tn") if "tn" in dyn_cols else None
    tp_i = dyn_cols.index("tp") if "tp" in dyn_cols else None

    y_do = np.zeros((B, S, H), dtype=np.float32)
    m_do = np.zeros((B, S, H), dtype=np.float32)
    y_chla = np.zeros((B, S, H), dtype=np.float32)
    m_chla = np.zeros((B, S, H), dtype=np.float32)
    phys_T = np.zeros((B, S, H), dtype=np.float32)
    phys_TN = np.zeros((B, S, H), dtype=np.float32)
    phys_TP = np.zeros((B, S, H), dtype=np.float32)
    # phys_S: salinity at t+H (B2 round-2 fix 2), NOT gated by a presence
    # mask like T/TN/TP -- missing salinity falls back to the site's
    # train-split median (see _site_salinity_at), so the FD budget's
    # DOsat(T,S) always gets a value, freshwater (0) where there truly is
    # no salinity column anywhere.
    phys_S = np.zeros((B, S, H), dtype=np.float32)
    # Presence masks for the physics anchoring quantities themselves --
    # per the coordinator's fPINNs-motivated clarification (Pang, Lu &
    # Karniadakis, arXiv:1811.08967 sect. 1), the FD/saturation physics
    # terms must be evaluated ONLY where T (and, for the G term, TN/TP/
    # chla) are REAL observations, never at decay-imputed/climatology
    # values -- these masks let run.py enforce that at loss time (masking
    # rule inside the existing loss computation, not a new module).
    m_T = np.zeros((B, S, H), dtype=np.float32)
    m_TN = np.zeros((B, S, H), dtype=np.float32)
    m_TP = np.zeros((B, S, H), dtype=np.float32)

    for hi, Hh in enumerate(horizons):
        tgt = keep + (lb - 1 + Hh)
        valid_t = tgt < T
        tgt_c = np.clip(tgt, 0, T - 1)
        y_do[:, :, hi] = np.nan_to_num(panel["X"][:, tgt_c, do_i].T, nan=0.0)
        m_do[:, :, hi] = (panel["M"][:, tgt_c, do_i].T) * valid_t[:, None]
        if chla_i is not None:
            y_chla[:, :, hi] = np.nan_to_num(panel["X"][:, tgt_c, chla_i].T, nan=0.0)
            m_chla[:, :, hi] = (panel["M"][:, tgt_c, chla_i].T) * valid_t[:, None]
        if temp_i is not None:
            phys_T[:, :, hi] = np.nan_to_num(panel["X"][:, tgt_c, temp_i].T, nan=20.0)
            m_T[:, :, hi] = (panel["M"][:, tgt_c, temp_i].T) * valid_t[:, None]
        else:
            phys_T[:, :, hi] = 20.0
        if tn_i is not None:
            phys_TN[:, :, hi] = np.nan_to_num(panel["X"][:, tgt_c, tn_i].T, nan=0.0)
            m_TN[:, :, hi] = (panel["M"][:, tgt_c, tn_i].T) * valid_t[:, None]
        if tp_i is not None:
            phys_TP[:, :, hi] = np.nan_to_num(panel["X"][:, tgt_c, tp_i].T, nan=0.0)
            m_TP[:, :, hi] = (panel["M"][:, tgt_c, tp_i].T) * valid_t[:, None]
        for bi in range(B):
            tc = int(tgt_c[bi]); vt = bool(valid_t[bi])
            for si in range(S):
                phys_S[bi, si, hi] = _site_salinity_at(panel, si, tc, vt)

    station_mask = Mw.any(axis=(2, 3))  # [B, S] -- station had >=1 real channel obs in this window

    # --do-target vs_saturation/vs_saturation_seasonal (V1/V2, additive --
    # only consumed by run.py when args.do_target != "absolute"): leak-free
    # baseline covariates at t+H. seasonal_temp_at_horizon/median_salinity_
    # at_horizon use ONLY climatological temp (panel['clim'], never phys_T's
    # true future value) + per-site TRAIN-split median salinity -- see the
    # LEAK RULE in run.py. seasonal_departure_climatology is V2's
    # per-site month-mean(DO_obs - DOsat(seasonal_temp, median_sal)),
    # train-split only (_compute_seasonal_departure_climatology above).
    seasonal_temp_at_horizon = np.zeros((B, S, H), dtype=np.float32)
    median_salinity_at_horizon = np.zeros((B, S, H), dtype=np.float32)
    seasonal_departure_climatology = np.zeros((B, S, H), dtype=np.float32)
    if temp_i is not None:
        departure_month = _compute_seasonal_departure_climatology(panel, dyn_cols, train_frac)
        months_all = pd.DatetimeIndex(panel["dates"]).month.values
        for hi, Hh in enumerate(horizons):
            tgt = keep + (lb - 1 + Hh)
            tgt_c = np.clip(tgt, 0, T - 1)
            seasonal_temp_at_horizon[:, :, hi] = panel["clim"][:, tgt_c, temp_i].T
            mo_at_tgt = months_all[tgt_c]  # [B], 1..12
            for si in range(S):
                median_salinity_at_horizon[:, si, hi] = panel["sal_median"][si]
                seasonal_departure_climatology[:, si, hi] = departure_month[si, mo_at_tgt - 1]

    # --chla-target vs_seasonal/vs_monod (additive, mirrors the --do-target
    # covariates above): leak-free climatological covariates at t+H, used
    # ONLY by run.py when args.chla_target != "absolute". seasonal_chla/
    # seasonal_tn/seasonal_tp_at_horizon come from panel["clim"] (site
    # month-of-year climatology, TRAIN-split only per build_station_panel_v3's
    # own clim fit) -- NEVER the true future value (phys_TN/phys_TP or the
    # raw y_chla beyond the target itself). Where the underlying channel is
    # absent, emit 0 (no fabrication), same convention as phys_T's else
    # branch above.
    seasonal_chla_at_horizon = np.zeros((B, S, H), dtype=np.float32)
    seasonal_tn_at_horizon = np.zeros((B, S, H), dtype=np.float32)
    seasonal_tp_at_horizon = np.zeros((B, S, H), dtype=np.float32)
    for hi, Hh in enumerate(horizons):
        tgt = keep + (lb - 1 + Hh)
        tgt_c = np.clip(tgt, 0, T - 1)
        if chla_i is not None:
            seasonal_chla_at_horizon[:, :, hi] = panel["clim"][:, tgt_c, chla_i].T
        if tn_i is not None:
            seasonal_tn_at_horizon[:, :, hi] = panel["clim"][:, tgt_c, tn_i].T
        if tp_i is not None:
            seasonal_tp_at_horizon[:, :, hi] = panel["clim"][:, tgt_c, tp_i].T

    # --chla-target vs_seasonal_harmonic (additive, mirrors seasonal_chla_
    # at_horizon above but from a per-site harmonic/Fourier fit instead of
    # panel["clim"]'s noisy 12-raw-monthly-means climatology -- see
    # _fit_harmonic_chla_climatology). Leak-free: the harmonic lookup is
    # fit on the site's TRAIN split only; indexing it by the TARGET date's
    # day-of-year introduces no future information (the lookup itself
    # never sees test-split values). Where chla is entirely absent for a
    # site (all-zero lookup row), this emits 0 (no fabrication).
    harmonic_chla_baseline = np.zeros((B, S, H), dtype=np.float32)
    if chla_i is not None:
        harmonic_lookup = _fit_harmonic_chla_climatology(panel, dyn_cols, train_frac, K=3)  # [S, 366]
        dates_all = pd.DatetimeIndex(panel["dates"])
        doy_all = dates_all.dayofyear.values  # [T], 1..366
        for hi, Hh in enumerate(horizons):
            tgt = keep + (lb - 1 + Hh)
            tgt_c = np.clip(tgt, 0, T - 1)
            doy_tgt = doy_all[tgt_c]  # [B], 1..366
            harmonic_chla_baseline[:, :, hi] = harmonic_lookup[:, doy_tgt - 1].T

    # --chla-target vs_monod_scaled (additive): per-site scale calibrating
    # the manuscript's ChlMonod curve to that site's own train-split Chl-a
    # magnitude (see _fit_monod_site_scale). Only computed when the caller
    # passes phys_params (run.py, where Kn/Kp/Tref/a are already available
    # per lake/target); default None -> scale 1.0 everywhere (no-op,
    # matches every other call site's behavior unaffected by this build).
    monod_site_scale = np.ones((B, S, H), dtype=np.float32)
    if phys_params is not None and chla_i is not None:
        site_scales = _fit_monod_site_scale(panel, dyn_cols, train_frac, phys_params)  # [S]
        monod_site_scale[:, :, :] = site_scales[None, :, None]

    return {"X": Xw, "M": Mw, "dt": Dw, "clim": Clw, "day_sin": Sinw, "day_cos": Cosw,
            "station_mask": station_mask, "do_last_obs": do_last_obs, "do_last_mask": do_last_mask,
            "do_today_obs": do_today_obs, "do_today_mask": do_today_mask, "do_anchor_age": do_anchor_age,
            "y_do": y_do, "m_do": m_do, "y_chla": y_chla, "m_chla": m_chla,
            "phys_T": phys_T, "phys_TN": phys_TN, "phys_TP": phys_TP, "phys_S": phys_S,
            "m_T": m_T, "m_TN": m_TN, "m_TP": m_TP,
            "seasonal_chla_at_horizon": seasonal_chla_at_horizon,
            "seasonal_tn_at_horizon": seasonal_tn_at_horizon,
            "seasonal_tp_at_horizon": seasonal_tp_at_horizon,
            "harmonic_chla_baseline": harmonic_chla_baseline,
            "monod_site_scale": monod_site_scale,
            "seasonal_temp_at_horizon": seasonal_temp_at_horizon,
            "median_salinity_at_horizon": median_salinity_at_horizon,
            "seasonal_departure_climatology": seasonal_departure_climatology,
            "dates": panel["dates"][lb - 1 + keep], "stations": panel["stations"],
            "n_windows_all_positions": n_positions, "window_mode": "days"}


# ---------------------------------------------------------------------
# B2 round-2 fix 3 (root cause 3, user-flagged Tolo sparsity):
# observation-based windows. B2_ROUND1_FINDINGS.md addendum item 2 --
# Tolo is sampled ~monthly, so a 14-CALENDAR-day lookback window (window_
# mode="days") contains <=1 real observation; under D9 the encoder input
# for that window is almost entirely climatology/decay, not real data.
# window_mode="obs" instead builds each window from the last `lb` REAL
# observation DAYS of the panel (days where >=1 station has a real
# target_channels observation), regardless of calendar spacing -- for
# Tolo that is ~14 months of real sampling trips, not 14 empty days.
# ---------------------------------------------------------------------
def _make_windows_v3_obs(panel, lb, horizons, target_channels, dyn_cols,
                          tol_daily, tol_sparse, sparse_threshold_days, target_mode='point'):
    """window_mode="obs" implementation.

    Design (documented in DESIGN_DELTA.md, cites B2_ROUND1_FINDINGS.md):
      - The set of "real observation days" is PANEL-WIDE (a calendar day
        counts if ANY station in this panel has a real target_channels
        observation that day), not independently per-station. This keeps
        every window's S stations aligned on the SAME `lb` calendar-day
        slots (required by the existing [B,S,L,C] batched-tensor
        architecture and by StationAttentionGated, which attends across
        the S stations of one shared window) -- a fully independent
        per-station ragged history would need a different tensor layout,
        out of scope for this fix. For Tolo (S=3, believed co-sampled on
        shared collection trips per the panel's calendar) this coincides
        with the per-station real-obs history; for a station that happens
        to have no real reading on one of the panel's shared obs-days, its
        X/M at that lookback slot is legitimately 0/absent -- the same
        graceful-degradation pattern already used for discharge_m3s on
        non-Ohio targets.
      - Each window's lookback rows are gathered from panel["X"]/["M"]/
        ["dt"]/["clim"] at those `lb` (non-consecutive) day indices, so
        dt already carries the TRUE calendar gaps between real obs (dt is
        computed once per full panel by _compute_delta_t, unaffected by
        which days a window happens to sample) -- this is what "Δt
        channels carry the true gaps" means here; no separate encoding is
        introduced.
      - Anchor = the window's last (most recent) obs-day. Horizon targets
        (y_do/m_do/y_chla/m_chla) are looked up by NEAREST real
        observation within a tolerance window around anchor+H (calendar
        days) instead of requiring an exact match: tol=`tol_daily`=2 for
        a site whose median real-obs spacing is <= `sparse_threshold_
        days`=7, else tol=`tol_sparse`=5 for sparser (e.g. monthly) sites.
        This tolerance/spacing pair is returned in the output dict
        ("obs_tolerance_days", "obs_median_spacing_days") so run.py can
        record it in the results-CSV header per target, per the plan.
      - Physics covariates (phys_T/TN/TP/S) are UNCHANGED from days mode:
        read at the EXACT calendar day anchor+H (not tolerance-shifted),
        masked by real-observation presence there (m_T/m_TN/m_TP) -- the
        fPINNs-motivated masking rule (see make_windows_v3's docstring)
        governs physics-term evaluation independently of how the input
        window or the DATA target was assembled.
      - do_last_obs/do_last_mask: the DO channel value/mask at the
        window's last (anchor) row, same convention as days mode.

    Returns None if fewer than `lb` panel-wide real-obs days exist, or
    fewer than 10 valid windows result (same guard as days mode).
    """
    S, T, C = panel["X"].shape
    Xall = panel["X"]; Mall = panel["M"]; DTall = panel["dt"]; CLall = panel["clim"]
    SIN = panel["day_sin"]; COS = panel["day_cos"]

    tgt_idx = [dyn_cols.index(c) for c in target_channels if c in dyn_cols]
    any_obs_t = np.zeros(T, dtype=bool)
    for ci in tgt_idx:
        any_obs_t |= (Mall[:, :, ci] > 0).any(axis=0)
    obs_days = np.where(any_obs_t)[0]
    if len(obs_days) < lb:
        return None
    spacing = float(np.median(np.diff(obs_days))) if len(obs_days) > 1 else 0.0
    tol = tol_sparse if spacing > sparse_threshold_days else tol_daily

    do_i = dyn_cols.index("do")
    chla_i = dyn_cols.index("chla_ugl") if "chla_ugl" in dyn_cols else None
    temp_i = dyn_cols.index("temp") if "temp" in dyn_cols else None
    tn_i = dyn_cols.index("tn") if "tn" in dyn_cols else None
    tp_i = dyn_cols.index("tp") if "tp" in dyn_cols else None

    def nearest_real(s, ch_idx, want):
        if ch_idx is None or want < 0 or want >= T:
            return None
        lo, hi = max(0, want - tol), min(T - 1, want + tol)
        best_t, best_d = None, None
        for t in range(lo, hi + 1):
            if Mall[s, t, ch_idx] > 0:
                d = abs(t - want)
                if best_d is None or d < best_d:
                    best_d, best_t = d, t
        return best_t

    # Same structural cutoff as days mode's n_positions (= T - lb - Hmax + 1):
    # only enumerate anchors that leave room for the LARGEST horizon within
    # the panel, i.e. anchor <= T - Hmax - 1. This is what makes the
    # fully-dense-panel equivalence test (test_window_obs_equivalence) come
    # out identical to window_mode="days" rather than merely similar.
    Hmax = max(horizons)
    anchor_cap = T - Hmax - 1
    keep_windows = []
    for j in range(lb - 1, len(obs_days)):
        window_days = obs_days[j - lb + 1: j + 1]
        anchor = int(window_days[-1])
        if anchor > anchor_cap:
            continue
        ok = False
        for H in horizons:
            want = anchor + H
            if want >= T:
                continue
            for s in range(S):
                if nearest_real(s, do_i, want) is not None:
                    ok = True; break
                if chla_i is not None and nearest_real(s, chla_i, want) is not None:
                    ok = True; break
            if ok:
                break
        if ok:
            keep_windows.append(window_days)

    if len(keep_windows) < 10:
        return None

    B = len(keep_windows); H = len(horizons)
    Xw = np.zeros((B, S, lb, C), dtype=np.float32)
    Mw = np.zeros((B, S, lb, C), dtype=np.float32)
    Dw = np.zeros((B, S, lb, C), dtype=np.float32)
    Clw = np.zeros((B, S, lb, C), dtype=np.float32)
    Sinw = np.zeros((B, S, lb), dtype=np.float32)
    Cosw = np.zeros((B, S, lb), dtype=np.float32)
    anchors = np.zeros(B, dtype=np.int64)

    for b, wdays in enumerate(keep_windows):
        anchors[b] = wdays[-1]
        Xw[b] = Xall[:, wdays, :]
        Mw[b] = Mall[:, wdays, :]
        Dw[b] = DTall[:, wdays, :]
        Clw[b] = CLall[:, wdays, :]
        Sinw[b] = SIN[:, wdays]
        Cosw[b] = COS[:, wdays]

    do_last_obs = np.nan_to_num(Xw[:, :, -1, do_i], nan=0.0).astype(np.float32)
    do_last_mask = Mw[:, :, -1, do_i].astype(np.float32)

    y_do = np.zeros((B, S, H), dtype=np.float32)
    m_do = np.zeros((B, S, H), dtype=np.float32)
    y_chla = np.zeros((B, S, H), dtype=np.float32)
    m_chla = np.zeros((B, S, H), dtype=np.float32)
    phys_T = np.zeros((B, S, H), dtype=np.float32)
    phys_TN = np.zeros((B, S, H), dtype=np.float32)
    phys_TP = np.zeros((B, S, H), dtype=np.float32)
    phys_S = np.zeros((B, S, H), dtype=np.float32)
    m_T = np.zeros((B, S, H), dtype=np.float32)
    m_TN = np.zeros((B, S, H), dtype=np.float32)
    m_TP = np.zeros((B, S, H), dtype=np.float32)

    for b in range(B):
        anchor = int(anchors[b])
        for hi, Hh in enumerate(horizons):
            want = anchor + Hh
            want_valid = want < T
            tc = min(max(want, 0), T - 1)
            for s in range(S):
                if target_mode == "window_mean":
                    vals_do = [Xall[s, tt, do_i] for tt in range(anchor + 1, min(anchor + Hh + 1, T))
                               if Mall[s, tt, do_i] > 0]
                    if vals_do:
                        y_do[b, s, hi] = float(np.mean(vals_do)); m_do[b, s, hi] = 1.0
                else:
                    t_do = nearest_real(s, do_i, want)
                    if t_do is not None:
                        y_do[b, s, hi] = Xall[s, t_do, do_i]; m_do[b, s, hi] = 1.0
                if chla_i is not None:
                    if target_mode == "window_mean":
                        vals_ch = [Xall[s, tt, chla_i] for tt in range(anchor + 1, min(anchor + Hh + 1, T))
                                   if Mall[s, tt, chla_i] > 0]
                        if vals_ch:
                            y_chla[b, s, hi] = float(np.mean(vals_ch)); m_chla[b, s, hi] = 1.0
                    else:
                        t_ch = nearest_real(s, chla_i, want)
                        if t_ch is not None:
                            y_chla[b, s, hi] = Xall[s, t_ch, chla_i]; m_chla[b, s, hi] = 1.0
                if temp_i is not None:
                    v = Xall[s, tc, temp_i]
                    phys_T[b, s, hi] = 20.0 if np.isnan(v) else v
                    m_T[b, s, hi] = Mall[s, tc, temp_i] if want_valid else 0.0
                else:
                    phys_T[b, s, hi] = 20.0
                if tn_i is not None:
                    v = Xall[s, tc, tn_i]
                    phys_TN[b, s, hi] = 0.0 if np.isnan(v) else v
                    m_TN[b, s, hi] = Mall[s, tc, tn_i] if want_valid else 0.0
                if tp_i is not None:
                    v = Xall[s, tc, tp_i]
                    phys_TP[b, s, hi] = 0.0 if np.isnan(v) else v
                    m_TP[b, s, hi] = Mall[s, tc, tp_i] if want_valid else 0.0
                phys_S[b, s, hi] = _site_salinity_at(panel, s, tc, want_valid)

    station_mask = Mw.any(axis=(2, 3))

    return {"X": Xw, "M": Mw, "dt": Dw, "clim": Clw, "day_sin": Sinw, "day_cos": Cosw,
            "station_mask": station_mask, "do_last_obs": do_last_obs, "do_last_mask": do_last_mask,
            "y_do": y_do, "m_do": m_do, "y_chla": y_chla, "m_chla": m_chla,
            "phys_T": phys_T, "phys_TN": phys_TN, "phys_TP": phys_TP, "phys_S": phys_S,
            "m_T": m_T, "m_TN": m_TN, "m_TP": m_TP,
            "dates": panel["dates"][anchors], "stations": panel["stations"],
            "n_windows_all_positions": len(obs_days) - lb + 1, "window_mode": "obs",
            "obs_tolerance_days": tol, "obs_median_spacing_days": spacing}


# ---------------------------------------------------------------------
# F2 (B2_ROUND2_FINDINGS.md follow-up): hybrid input window -- days-mode
# anchors/targets, last-K-real-obs encoder input.
# ---------------------------------------------------------------------
def _make_windows_v3_hybrid(panel, lb, horizons, target_channels, dyn_cols, target_mode='point'):
    """window_mode="hybrid" implementation.

    Anchor/target selection is IDENTICAL to window_mode="days": this calls
    make_windows_v3(..., window_mode="days") itself and keeps every
    target/physics field (y_do, m_do, y_chla, m_chla, phys_T/TN/TP/S,
    m_T/m_TN/m_TP, dates, stations) from that result completely unchanged
    -- Tolo's 234 windows / 33-36 test points are untouched by this fix,
    per the explicit instruction not to touch anchor/target selection.

    Only the ENCODER INPUT (X, M, dt, clim, day_sin, day_cos) is rebuilt,
    per (window, station) independently: instead of the `lb` CALENDAR days
    ending at the window's anchor (days mode's convention -- the same
    calendar slot for every station in the window), each station gets its
    own last `lb` REAL OBSERVATION rows (a day where ANY dyn_cols channel
    was observed for that station) strictly before/including the anchor
    day, oldest-first, most-recent-last (so Xw[..., -1, :] is always that
    station's own most recent real row at-or-before the anchor, exactly
    like days/obs mode's "last row = most recent" convention). If a
    station has fewer than `lb` such rows by the anchor, the window is
    LEFT-PADDED with climatology rows (X=clim, mask=0) taken at the
    anchor's own calendar day -- the "graceful degradation" pattern
    already used elsewhere (e.g. discharge_m3s on non-Ohio targets) for
    "nothing real is available here."

    Delta-t: gathered from the panel's existing per-channel dt array
    (_compute_delta_t's "days since last real obs of this channel" --
    unchanged, channel-specific, computed once per panel regardless of
    window_mode), but CAPPED at 365 days here (real rows) or set to 365
    outright (pad rows) -- unlike days/obs mode, which leave dt unbounded.
    A non-contiguous hybrid window can span far more calendar days than a
    contiguous days-mode window ever could (e.g. Tolo's ~23-day median
    obs spacing times lb=14 rows is comparable to a full year), so an
    explicit outer cap keeps the stored array bounded; this does not
    change model.py's DecayInput, which applies its own separate, smaller
    LOOKBACK=14 cap internally regardless of what is passed in (model.py
    is untouched by F2, per scope).

    On a FULLY DENSE panel (every day a real obs day for every station,
    for every dyn_cols channel used by target_channels' presence test),
    "last lb real-obs days <= anchor" degenerates to exactly "the lb
    consecutive calendar days ending at the anchor" -- IDENTICAL to
    window_mode="days" (tests_smoke.py test_window_hybrid_equivalence
    checks this at 1e-6 atol, mirroring test_window_obs_equivalence's
    existing pattern for obs mode).
    """
    days_w = make_windows_v3(panel, lb, horizons, target_channels, dyn_cols, window_mode="days")
    if days_w is None:
        return None

    S, T, C = panel["X"].shape
    Xall = panel["X"]; Mall = panel["M"]; DTall = panel["dt"]; CLall = panel["clim"]
    SIN = panel["day_sin"]; COS = panel["day_cos"]
    any_obs = Mall.any(axis=2)  # [S, T] -- station has >=1 real dyn_cols channel obs that day

    base_date = panel["dates"][0]
    centers_idx = np.array([(d - base_date).days for d in days_w["dates"]], dtype=np.int64)

    B = len(centers_idx)
    Xw = np.full((B, S, lb, C), np.nan, dtype=np.float32)
    Mw = np.zeros((B, S, lb, C), dtype=np.float32)
    Dw = np.full((B, S, lb, C), 365.0, dtype=np.float32)
    Clw = np.zeros((B, S, lb, C), dtype=np.float32)
    Sinw = np.zeros((B, S, lb), dtype=np.float32)
    Cosw = np.zeros((B, S, lb), dtype=np.float32)

    obs_days_per_station = [np.where(any_obs[s])[0] for s in range(S)]

    for b, center in enumerate(centers_idx):
        for s in range(S):
            od = obs_days_per_station[s]
            od = od[od <= center]
            sel = od[-lb:] if len(od) >= lb else od
            n_pad = lb - len(sel)
            for li in range(n_pad):
                Xw[b, s, li, :] = CLall[s, center, :]
                Mw[b, s, li, :] = 0.0
                Dw[b, s, li, :] = 365.0
                Sinw[b, s, li] = 0.0
                Cosw[b, s, li] = 0.0
                Clw[b, s, li, :] = CLall[s, center, :]
            for k, t in enumerate(sel):
                li = n_pad + k
                Xw[b, s, li, :] = Xall[s, t, :]
                Mw[b, s, li, :] = Mall[s, t, :]
                Dw[b, s, li, :] = np.clip(DTall[s, t, :], 0.0, 365.0)
                Sinw[b, s, li] = SIN[s, t]
                Cosw[b, s, li] = COS[s, t]
                Clw[b, s, li, :] = CLall[s, t, :]

    do_i = dyn_cols.index("do")
    do_last_obs = np.nan_to_num(Xw[:, :, -1, do_i], nan=0.0).astype(np.float32)
    do_last_mask = Mw[:, :, -1, do_i].astype(np.float32)
    station_mask = Mw.any(axis=(2, 3))

    out = dict(days_w)  # keep y_do/m_do/y_chla/m_chla/phys_*/dates/stations verbatim (days-mode)
    out.update({"X": Xw, "M": Mw, "dt": Dw, "clim": Clw, "day_sin": Sinw, "day_cos": Cosw,
                "station_mask": station_mask, "do_last_obs": do_last_obs, "do_last_mask": do_last_mask,
                "window_mode": "hybrid"})
    return out


# ---------------------------------------------------------------------
# D8: static conditioning vector
# ---------------------------------------------------------------------
def load_site_descriptors(desc_csv):
    df = pd.read_csv(desc_csv)
    df["chla_ugl_log"] = np.log10(df["chla_ugl_median"].astype(float) + 1.0)
    return df.set_index("site_id")


def fit_cond_stats(desc_df, source_site_ids):
    """z-score stats fit on the 20 source lakes only (D8: 'z-scored with
    stats from the 20 source lakes')."""
    stats = {}
    sub = desc_df.loc[desc_df.index.intersection(source_site_ids)]
    for c in COND_DESC_COLS:
        vals = sub[c].dropna().values.astype(float)
        mean = float(vals.mean()) if len(vals) else 0.0
        std = float(vals.std()) if len(vals) > 1 else 1.0
        if std < 1e-6:
            std = 1.0
        stats[c] = (mean, std)
    return stats


def fit_drain_area_stats(ohio_df):
    """log10 + z-score stats for drain_area_sqmi, fit across Ohio stations
    (the only target with this covariate). Returns (mean, std) of
    log10(drain_area_sqmi)."""
    vals = ohio_df.groupby("station_id")["drain_area_sqmi"].first().dropna().astype(float)
    logv = np.log10(vals.values)
    mean = float(logv.mean()) if len(logv) else 0.0
    std = float(logv.std()) if len(logv) > 1 else 1.0
    if std < 1e-6:
        std = 1.0
    return mean, std


def cond_vector_for_site(desc_df, site_id, cond_stats, drain_area_sqmi=None, drain_area_stats=None):
    """Returns a COND_DIM-length float32 vector: [z1,z2,z3, miss1,miss2,miss3,
    drain_area_z, drain_area_miss]. Extrapolation beyond the 20-lake fit
    range is allowed and expected (D8)."""
    out = np.zeros(COND_DIM, dtype=np.float32)
    row = desc_df.loc[site_id] if site_id in desc_df.index else None
    for i, c in enumerate(COND_DESC_COLS):
        mean, std = cond_stats[c]
        val = row[c] if row is not None else np.nan
        if row is None or pd.isna(val):
            out[i] = 0.0
            out[len(COND_DESC_COLS) + i] = 1.0
        else:
            out[i] = (float(val) - mean) / std
            out[len(COND_DESC_COLS) + i] = 0.0
    da_idx = 2 * len(COND_DESC_COLS)
    if drain_area_sqmi is not None and drain_area_stats is not None and np.isfinite(drain_area_sqmi):
        mean, std = drain_area_stats
        out[da_idx] = (np.log10(float(drain_area_sqmi)) - mean) / std
        out[da_idx + 1] = 0.0
    else:
        out[da_idx] = 0.0
        out[da_idx + 1] = 1.0
    return out


def fit_archetype_cond_stats(desc_df, source_site_ids):
    """z-score stats for MORPH_COLS, fit on source sites only (same pattern
    as fit_cond_stats/fit_drain_area_stats). Returns {col: (mean, std)}."""
    stats = {}
    sub = desc_df.loc[desc_df.index.intersection(source_site_ids)]
    for c in MORPH_COLS:
        if c not in sub.columns:
            stats[c] = (0.0, 1.0)
            continue
        vals = sub[c].dropna().values.astype(float)
        mean = float(vals.mean()) if len(vals) else 0.0
        std = float(vals.std()) if len(vals) > 1 else 1.0
        if std < 1e-6:
            std = 1.0
        stats[c] = (mean, std)
    return stats


def cond_vector_for_site_archetype(desc_df, site_id, cond_stats, morph_stats,
                                    drain_area_sqmi=None, drain_area_stats=None):
    """Returns an ARCHETYPE_COND_DIM-length float32 vector:
    [cond_vector_for_site's COND_DIM dims] ++ [archetype one-hot, 3] ++
    [per MORPH_COL: z, miss]. Missing archetype (body_type absent/unknown)
    -> zeros(3). Missing morph field -> 0 + miss=1 (same graceful-degrade
    as drain_area)."""
    base = cond_vector_for_site(desc_df, site_id, cond_stats,
                                 drain_area_sqmi=drain_area_sqmi, drain_area_stats=drain_area_stats)
    out = np.zeros(ARCHETYPE_COND_DIM, dtype=np.float32)
    out[:COND_DIM] = base

    row = desc_df.loc[site_id] if site_id in desc_df.index else None
    arch_idx = COND_DIM
    bt = row["body_type"] if (row is not None and "body_type" in desc_df.columns) else None
    archetype = body_type_to_archetype(bt)
    if archetype in ARCHETYPE_CLASSES:
        out[arch_idx + ARCHETYPE_CLASSES.index(archetype)] = 1.0
    # else: leave zeros(3) -- unknown/missing archetype

    morph_idx = arch_idx + len(ARCHETYPE_CLASSES)
    for i, c in enumerate(MORPH_COLS):
        mean, std = morph_stats[c]
        val = row[c] if (row is not None and c in desc_df.columns) else np.nan
        z_slot = morph_idx + 2 * i
        miss_slot = z_slot + 1
        if row is None or c not in desc_df.columns or pd.isna(val):
            out[z_slot] = 0.0
            out[miss_slot] = 1.0
        else:
            out[z_slot] = (float(val) - mean) / std
            out[miss_slot] = 0.0
    return out


# ---------------------------------------------------------------------
# `--spatial hybridgraph` roster assembly (reviewer Point 3): node
# features, mixed adjacency (A_phys / A_sim), and window->node-index
# lookup for model.HybridGraphContext. See handoff-plan.md decisions 1-9
# and model.HybridGraphContext's docstring for the full design.
# ---------------------------------------------------------------------

# NODE_GEO_COLS: two DETERMINISTIC, DOCUMENTED proxies from lat/lon --
# neither is a real GIS coastline/climate-normal lookup (none of those
# datasets are on disk; WebFetch is banned per project rules). Used ONLY
# as node-feature inputs to the similarity graph (never as a scientific
# claim about a site's true coastal distance/climate zone).
#   coast_distance_km: min haversine distance to a small fixed set of
#     reference coastal/Great-Lakes-shore points (Atlantic FL, Atlantic
#     NJ, Pacific CA, Lake Michigan) -- a coarse ORDINAL signal (inland
#     lakes score far, GA/Ohio rivers score near their nearest reference).
#   climate_zone: int(abs(lat) // 10) -- a coarse latitude-band proxy for
#     "warmer vs cooler" (not a Koppen classification).
NODE_GEO_COLS = ["coast_distance_km", "climate_zone"]
_COAST_REF_POINTS_LATLON = [
    (25.0, -80.0),    # Atlantic/Gulf, FL
    (40.0, -74.0),    # Atlantic, NJ/NY
    (34.0, -118.5),   # Pacific, CA
    (43.0, -87.0),    # Lake Michigan shore (Great Lakes proxy "coast")
]


def coast_distance_km_proxy(lat, lon):
    """See NODE_GEO_COLS docstring above. Returns np.nan if lat/lon absent."""
    if lat is None or lon is None or not np.isfinite(lat) or not np.isfinite(lon):
        return np.nan
    return float(min(haversine_km(lat, lon, rlat, rlon) for rlat, rlon in _COAST_REF_POINTS_LATLON))


def climate_zone_proxy(lat):
    if lat is None or not np.isfinite(lat):
        return np.nan
    return float(int(abs(lat) // 10))


# NODE_HARMONIC_COLS: K=3 amplitude+phase per channel (temp, do, chla_ugl),
# fit on that SITE's TRAIN split only (same discipline as
# _fit_harmonic_chla_climatology, which this reuses/extends -- see
# _fit_harmonic_coeffs below). 3 channels * 3 harmonics * 2 (amp, phase) = 18.
_HARMONIC_K = 3
_HARMONIC_CHANNELS = ["temp", "do", "chla_ugl"]
NODE_HARMONIC_COLS = [f"{ch}_harm_{stat}{k}" for ch in _HARMONIC_CHANNELS
                      for k in range(1, _HARMONIC_K + 1) for stat in ("amp", "phase")]


def _fit_harmonic_coeffs(panel, dyn_cols, train_frac, channel, K=_HARMONIC_K):
    """Per-site (amp_k, phase_k) for k=1..K, extending
    _fit_harmonic_chla_climatology's fit (same least-squares-over-
    (doy, value) design, same TRAIN-split-only discipline) to an arbitrary
    dynamic channel instead of hardcoding chla_ugl, and returning the
    harmonic COEFFICIENTS (for the similarity-graph node features) rather
    than a 366-day lookup curve. A site with <2 real train-split
    observations of `channel` gets all-zero coefficients (no fabrication,
    same convention as _fit_harmonic_chla_climatology).

    Returns [S, 2K] float32: [amp_1, phase_1, amp_2, phase_2, ...].
    """
    S = panel["X"].shape[0]
    out = np.zeros((S, 2 * K), dtype=np.float32)
    if channel not in dyn_cols:
        return out
    ch_i = dyn_cols.index(channel)
    X, M = panel["X"], panel["M"]
    T = X.shape[1]
    doy_all = pd.DatetimeIndex(panel["dates"]).dayofyear.values
    cut = int(round(T * train_frac))
    for s in range(S):
        valid = (M[s, :, ch_i] > 0).copy()
        valid[cut:] = False
        n_valid = int(valid.sum())
        if n_valid < 2:
            continue
        doy = doy_all[valid].astype(np.float64)
        y = X[s, valid, ch_i].astype(np.float64)
        cols = [np.ones_like(doy)]
        for k in range(1, K + 1):
            cols.append(np.cos(2 * np.pi * k * doy / 365.25))
            cols.append(np.sin(2 * np.pi * k * doy / 365.25))
        design = np.stack(cols, axis=1)
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        for k in range(1, K + 1):
            a_k, b_k = coef[2 * k - 1], coef[2 * k]
            out[s, 2 * (k - 1)] = float(np.hypot(a_k, b_k))          # amplitude
            out[s, 2 * (k - 1) + 1] = float(np.arctan2(b_k, a_k))    # phase
    return out


def fit_node_harmonic_features(panel, dyn_cols, train_frac, stations_order):
    """[len(stations_order), len(NODE_HARMONIC_COLS)] harmonic node-feature
    block for one site's panel (S may be 1 for a pool site or >1 for a
    multi-station target panel; stations_order must match panel["stations"]
    order, i.e. pass panel["stations"] itself for the common case)."""
    blocks = [_fit_harmonic_coeffs(panel, dyn_cols, train_frac, ch) for ch in _HARMONIC_CHANNELS]
    return np.concatenate(blocks, axis=1).astype(np.float32)  # [S, 18]


def fit_roster_geo_harmonic_stats(geo_harm_rows, source_mask):
    """z-score stats (mean, std) for NODE_GEO_COLS + NODE_HARMONIC_COLS,
    fit on SOURCE (pool) rows only -- same "fit on source, apply to
    everyone" discipline as fit_cond_stats/fit_archetype_cond_stats.
    geo_harm_rows: [N, len(NODE_GEO_COLS)+len(NODE_HARMONIC_COLS)] raw
    (unscaled, NaN allowed) values; source_mask: [N] bool.
    Returns (mean[F], std[F])."""
    sub = geo_harm_rows[source_mask]
    mean = np.zeros(sub.shape[1], dtype=np.float64)
    std = np.ones(sub.shape[1], dtype=np.float64)
    for j in range(sub.shape[1]):
        vals = sub[:, j]
        vals = vals[np.isfinite(vals)]
        if len(vals):
            mean[j] = vals.mean()
            s = vals.std()
            std[j] = s if s > 1e-6 else 1.0
    return mean, std


NODE_FEATURE_DIM = ARCHETYPE_COND_DIM + len(NODE_GEO_COLS) + len(NODE_HARMONIC_COLS)


# ---------------------------------------------------------------------
# Round-2 fix (2026-09-09, HYBRIDGRAPH_CLAIM_VERDICT_2026-09-09.md
# addendum): the similarity graph must not compare nodes on WHETHER a
# field is missing (miss-flag columns) or on the archetype one-hot
# (that is the archetype-restricted CANDIDATE rule's job, not the
# cosine metric's). sim_feature_index() is the fixed column-index list
# into a NODE_FEATURE_DIM-wide node_feats row that the SIMILARITY
# metric is allowed to see: desc z (3) + drain z (1) + morphology z (4)
# + geo (2) + harmonic (18) = 28 dims, in that order -- the SAME order
# build_roster_valid_mask below uses for its columns.
# ---------------------------------------------------------------------
def sim_feature_index():
    """Column indices into a NODE_FEATURE_DIM-wide node_feats row used by
    the similarity metric in build_roster_adjacency. Derived from the same
    constants build_roster_node_features/cond_vector_for_site_archetype
    use, so it stays in sync with any future change to that layout instead
    of hardcoding offsets."""
    idx = list(range(len(COND_DESC_COLS)))                 # desc z: 0,1,2
    idx.append(2 * len(COND_DESC_COLS))                      # drain z: 6
    morph_z_start = COND_DIM + len(ARCHETYPE_CLASSES)        # 11
    idx += [morph_z_start + 2 * i for i in range(len(MORPH_COLS))]  # 11,13,15,17
    geo_start = ARCHETYPE_COND_DIM                            # 19
    idx += list(range(geo_start, geo_start + len(NODE_GEO_COLS)))        # 19,20
    harm_start = geo_start + len(NODE_GEO_COLS)                # 21
    idx += list(range(harm_start, harm_start + len(NODE_HARMONIC_COLS)))  # 21..38
    expect = len(COND_DESC_COLS) + 1 + len(MORPH_COLS) + len(NODE_GEO_COLS) + len(NODE_HARMONIC_COLS)
    assert len(idx) == expect, f"sim_feature_index length {len(idx)} != {expect}"
    return idx


def build_roster_valid_mask(desc_df, site_ids, cond_stats, morph_stats, geo_harm_raw,
                             drain_area_by_site=None, drain_area_stats=None):
    """[N, len(sim_feature_index())] bool -- True where the corresponding
    sim_feature_index() column is a REAL (non-missing) value for that node.

    Desc/drain/morphology validity is read off the SAME miss-flag columns
    cond_vector_for_site_archetype already computes (recomputed here per
    site -- cheap, N is a few dozen nodes). Geo/harmonic validity is
    np.isfinite on the RAW geo_harm_raw value, because
    build_roster_node_features z-scores geo/harmonic and substitutes 0.0
    for a missing entry -- by the time that 0.0 lands in node_feats it is
    indistinguishable from a genuine zero z-score, so missingness must be
    read here, before that substitution.

    Round-2 fix (HYBRIDGRAPH_CLAIM_VERDICT_2026-09-09.md addendum): without
    this, build_roster_adjacency's cosine similarity treated "both nodes
    are missing the same field" as agreement, which is what drove Mendota's
    similarity edges to a buoy + two estuaries instead of any lake.
    """
    N = len(site_ids)
    F_sim = len(sim_feature_index())
    out = np.zeros((N, F_sim), dtype=bool)
    n_desc = len(COND_DESC_COLS)
    n_morph = len(MORPH_COLS)
    n_geo = len(NODE_GEO_COLS)
    n_harm = len(NODE_HARMONIC_COLS)
    morph_idx = COND_DIM + len(ARCHETYPE_CLASSES)
    for i, sid in enumerate(site_ids):
        da = drain_area_by_site.get(sid) if drain_area_by_site else None
        base = cond_vector_for_site_archetype(desc_df, sid, cond_stats, morph_stats,
                                               drain_area_sqmi=da, drain_area_stats=drain_area_stats)
        col = 0
        for k in range(n_desc):
            out[i, col] = base[n_desc + k] == 0.0     # desc miss flags at [3,4,5]
            col += 1
        out[i, col] = base[2 * n_desc + 1] == 0.0      # drain miss flag at [7]
        col += 1
        for k in range(n_morph):
            out[i, col] = base[morph_idx + 2 * k + 1] == 0.0  # morph miss flags at [12,14,16,18]
            col += 1
        for k in range(n_geo):
            out[i, col] = bool(np.isfinite(geo_harm_raw[i, k]))
            col += 1
        for k in range(n_harm):
            out[i, col] = bool(np.isfinite(geo_harm_raw[i, n_geo + k]))
            col += 1
    assert col == F_sim
    return out


# ---------------------------------------------------------------------
# Round-2 fix (target morphology, plan item 4): a `--spatial hybridgraph`
# loader for data/pretrain_pool_v1/target_station_morphology.csv (built
# 2026-09-08 but never wired into the roster before this fix -- see
# TARGET_MORPHOLOGY_PROVENANCE.md's 2026-09-09 addendum). Used ONLY at the
# hybridgraph node-feature call sites in run.py's finetune_and_evaluate --
# never merged into the desc_df used for the FiLM cond_vec / resolve_body_type
# path, which stays byte-identical (plan: "FiLM descriptor path ... untouched").
# ---------------------------------------------------------------------
def load_target_morphology(csv_path):
    """Load target_station_morphology.csv, normalizing site_id to the
    RUNTIME id convention model_v3/run.py's TARGET_COND_ID dict produces
    (GA_<n>, OH_<n>, Tolo_<name>, ME). KNOWN FIX: the CSV's Ohio rows are
    stored as "Ohio_<station>" (built before this round) but
    TARGET_COND_ID["Ohio"] produces "OH_<station>" -- translated here
    (Ohio_ -> OH_) so the merge below actually finds them. The CSV file on
    disk is left byte-identical; only this in-memory copy is renamed (see
    TARGET_MORPHOLOGY_PROVENANCE.md's "KNOWN DEFECT" note).

    Returns a DataFrame indexed by the normalized site_id, columns =
    MORPH_COLS only, NaN where the source had no value (missing_flag=1
    rows stay NaN -- never fabricated).
    """
    df = pd.read_csv(csv_path)
    df["site_id"] = df["site_id"].astype(str).str.replace(r"^Ohio_", "OH_", regex=True)
    df = df.set_index("site_id")
    cols = [c for c in MORPH_COLS if c in df.columns]
    return df[cols]


def merge_target_morphology(desc_df, morph_df):
    """Return a COPY of desc_df with MORPH_COLS populated from morph_df
    (data.load_target_morphology's output) for matching site_ids. Adds new
    rows for ids present in morph_df but absent from desc_df -- every
    other column stays NaN on those new rows (so body_type/archetype
    resolution is UNCHANGED: "row present but body_type NaN" degrades
    exactly like "row is None" in cond_vector_for_site_archetype -- see
    that function's `row is None` branches). Never overwrites a non-null
    value already present in desc_df. desc_df itself is NOT mutated.
    """
    out = desc_df.copy()
    for col in MORPH_COLS:
        if col not in out.columns:
            out[col] = np.nan
    missing_ids = [sid for sid in morph_df.index if sid not in out.index]
    if missing_ids:
        add = pd.DataFrame(index=pd.Index(missing_ids, name=out.index.name),
                            columns=out.columns)
        out = pd.concat([out, add])
    for sid, row in morph_df.iterrows():
        for col in MORPH_COLS:
            if col not in row.index:
                continue
            val = row[col]
            if pd.isna(val):
                continue
            cur = out.at[sid, col] if col in out.columns else np.nan
            if pd.isna(cur):
                out.at[sid, col] = val
    return out


def build_roster_node_features(desc_df, site_ids, cond_stats, morph_stats,
                                geo_harm_raw, geo_harm_stats,
                                drain_area_by_site=None, drain_area_stats=None):
    """[N, NODE_FEATURE_DIM] roster node-feature matrix for HybridGraphContext.

    site_ids: ordered list of N node ids (roster order == graph node index).
    desc_df/cond_stats/morph_stats: as in cond_vector_for_site_archetype --
      reused verbatim for the descriptor+archetype+morphology block
      (ARCHETYPE_COND_DIM dims; z-scored/missing-flagged exactly as the
      FiLM descriptor path is, but this copy feeds the GRAPH node features
      only -- it is never added to ARCHETYPE_COND_DIM/the FiLM cond_vec).
    geo_harm_raw: [N, len(NODE_GEO_COLS)+len(NODE_HARMONIC_COLS)] raw values
      (coast_distance_km, climate_zone, then the 18 harmonic coefficients),
      one row per site_ids entry, NaN where unavailable.
    geo_harm_stats: (mean, std) from fit_roster_geo_harmonic_stats, fit on
      source rows only.
    drain_area_by_site/drain_area_stats: optional, passed straight through
      to cond_vector_for_site_archetype (Ohio's only extra static covariate).
    """
    N = len(site_ids)
    out = np.zeros((N, NODE_FEATURE_DIM), dtype=np.float32)
    mean, std = geo_harm_stats
    n_geo_harm = len(NODE_GEO_COLS) + len(NODE_HARMONIC_COLS)
    for i, sid in enumerate(site_ids):
        da = drain_area_by_site.get(sid) if drain_area_by_site else None
        base = cond_vector_for_site_archetype(desc_df, sid, cond_stats, morph_stats,
                                               drain_area_sqmi=da, drain_area_stats=drain_area_stats)
        out[i, :ARCHETYPE_COND_DIM] = base
        for j in range(n_geo_harm):
            v = geo_harm_raw[i, j]
            out[i, ARCHETYPE_COND_DIM + j] = 0.0 if not np.isfinite(v) else float((v - mean[j]) / std[j])
    return out


def build_roster_adjacency(node_feats, source_of_node, phys_edge_lookup=None, k=3,
                            archetype_of_node=None, sim_mask=None, valid_mask=None):
    """(A_phys, A_sim), both [N, N] float32.

    A_phys: physical adjacency, ONLY within one source (0 across two
      different sources/water bodies -- physical edges never span
      unrelated systems). `source_of_node[i]` groups nodes into sources;
      `phys_edge_lookup(source_id, node_ids_in_source) -> [n,n] or None`
      is an OPTIONAL caller-supplied callback that returns a within-source
      physical distance/connectivity matrix (e.g. GA's directed link
      matrix, Tolo's transect distance -- the existing edge builders in
      this module); when it returns None (or is not supplied) that
      source's nodes get an identity-only A_phys block (no physical edges
      known -- e.g. single-station pool sites, which are their own
      trivial "source" of size 1).

    A_sim: kNN similarity, k=3, SYMMETRIZED (edge kept if either endpoint
      has the other in its top-k) -- this is what guarantees every node
      has neighbours regardless of source, fixing the S=1-at-pretraining
      problem the other spatial arms could not escape (handoff-plan.md
      decision 3).

    ROUND-2 FIX (2026-09-09, HYBRIDGRAPH_CLAIM_VERDICT_2026-09-09.md
    addendum): two additive, OPTIONAL changes, each gated on its own new
    kwarg so a caller that passes NONE of them gets the exact prior
    behaviour byte-for-byte (unmasked cosine over every node_feats column,
    every other node a kNN candidate):

      1. MASKED cosine (sim_mask AND valid_mask both required together --
         if either is None, cosine falls back to ALL node_feats columns,
         unmasked, exactly as before this fix). `sim_mask`: iterable of
         column indices into node_feats (see sim_feature_index()) that
         participate in the similarity metric -- excludes every miss-flag
         column and the archetype one-hot, so two nodes that share ONLY
         "this field happens to be missing" no longer score as similar.
         `valid_mask`: [N, len(sim_mask)] bool (see
         build_roster_valid_mask), True where that node's value at that
         similarity column is a REAL observation. For a pair (i,j),
         cosine is computed over columns valid for BOTH; if fewer than 2
         columns are jointly valid, sim(i,j) = -inf (no comparison
         possible -- that pair can never be a kNN edge).
      2. CANDIDATE RESTRICTION (archetype_of_node: length-N iterable of
         data.ARCHETYPE_CLASSES entries or None per node, aligned to
         source_of_node -- None entries never match, including each
         other). When supplied, node i's kNN candidates are restricted to
         CROSS-SOURCE nodes (source_of_node[j] != source_of_node[i] --
         a multi-station target's own sibling stations are A_phys's job,
         never A_sim's, so this also kills the self-clique failure mode)
         that ALSO share i's archetype; if fewer than k such candidates
         exist, the candidate set widens to ALL cross-source nodes (any
         archetype) -- same-source nodes are NEVER candidates once
         archetype_of_node is supplied. When archetype_of_node is None,
         every other node (same-source included) is a candidate, matching
         the original implementation exactly.
    """
    N = node_feats.shape[0]
    A_phys = np.zeros((N, N), dtype=np.float32)
    by_source = {}
    for i, src in enumerate(source_of_node):
        by_source.setdefault(src, []).append(i)
    for src, idxs in by_source.items():
        block = phys_edge_lookup(src, idxs) if phys_edge_lookup is not None else None
        if block is not None:
            block = np.asarray(block, dtype=np.float32)
            for a, ia in enumerate(idxs):
                for b, ib in enumerate(idxs):
                    if ia != ib:
                        A_phys[ia, ib] = block[a, b]

    use_masked = sim_mask is not None and valid_mask is not None
    if use_masked:
        cols = np.asarray(list(sim_mask), dtype=np.int64)
        feats_sim = node_feats[:, cols].astype(np.float64)   # [N, F_sim]
        vmask = np.asarray(valid_mask, dtype=bool)             # [N, F_sim]
        sim = np.full((N, N), -np.inf, dtype=np.float64)
        for i in range(N):
            vi = vmask[i]
            for j in range(N):
                if j == i:
                    continue
                shared = vi & vmask[j]
                if int(shared.sum()) < 2:
                    continue
                a = feats_sim[i, shared]; b = feats_sim[j, shared]
                na = np.linalg.norm(a); nb = np.linalg.norm(b)
                if na < 1e-8 or nb < 1e-8:
                    continue
                sim[i, j] = float(np.dot(a, b) / (na * nb))
    else:
        # Unmasked cosine on z-scored features (features are already
        # z-scored by build_roster_node_features; norm again here
        # defensively so an all-zero row -- e.g. total-missing node --
        # does not divide by 0). Byte-identical to the pre-fix behaviour.
        norm = np.linalg.norm(node_feats, axis=1, keepdims=True)
        norm[norm < 1e-8] = 1.0
        unit = node_feats / norm
        sim = (unit @ unit.T).astype(np.float64)
        np.fill_diagonal(sim, -np.inf)

    A_sim = np.zeros((N, N), dtype=np.float32)
    source_arr = np.asarray(source_of_node)
    arch_arr = np.asarray(archetype_of_node, dtype=object) if archetype_of_node is not None else None
    all_idx = np.arange(N)
    for i in range(N):
        if N <= 1:
            continue
        if arch_arr is not None:
            cross = all_idx[(all_idx != i) & (source_arr != source_arr[i])]
            if len(cross) == 0:
                continue
            if arch_arr[i] is None:
                same_arch = np.array([], dtype=np.int64)  # unknown archetype matches nothing
            else:
                same_arch = cross[arch_arr[cross] == arch_arr[i]]
            candidates = same_arch if len(same_arch) >= k else cross
        else:
            candidates = all_idx[all_idx != i]
        if len(candidates) == 0:
            continue
        kk = min(k, len(candidates))
        cand_sim = sim[i, candidates]
        order = np.argsort(-cand_sim)[:kk]
        nn_idx = candidates[order]
        nn_idx = nn_idx[np.isfinite(cand_sim[order])]   # drop "no valid comparison" picks
        A_sim[i, nn_idx] = 1.0
    A_sim = np.maximum(A_sim, A_sim.T)        # symmetrize: keep if EITHER direction picked it
    return A_phys, A_sim


def windows_to_node_idx(lake_ids, roster_index, station_names=None):
    """Map a batch of windows to their roster node index.

    lake_ids: length-B list/array (S=1 pool windows: one site_id per
      window -- the same w["lake_id"] pattern run.py already uses to build
      cond_vecs). Returns int64 [B].

    For an S>1 multi-station fine-tune window (GA/Ohio/Tolo), pass
    station_names: [B, S] (or [S], broadcast) of per-station site ids
    instead of lake_ids, and this returns int64 [B, S] -- one roster node
    PER STATION, since e.g. GA's 24 stations are 24 distinct graph nodes,
    not one. (This generalizes the plan's `-> [B]` shorthand to S>1; at
    S=1 the two forms are numerically identical after model.py's own
    broadcast -- see HybridGraphContext's docstring.)

    roster_index: {site_id: node_index} dict.
    """
    if station_names is not None:
        arr = np.asarray(station_names)
        idx = np.vectorize(lambda s: roster_index[s])(arr)
        return idx.astype(np.int64)
    return np.array([roster_index[lid] for lid in lake_ids], dtype=np.int64)


# ---------------------------------------------------------------------
# Edge features
# ---------------------------------------------------------------------
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def build_edge_features_haversine(stations, coords=None):
    """[S, S, 2]: col0 = haversine_km/100, col1 = self-loop flag. Same as
    v2's build_edge_features -- the default / fallback for every target."""
    S = len(stations)
    dist = np.zeros((S, S), dtype=np.float32)
    if coords:
        lat = np.array([coords.get(s, (np.nan, np.nan))[0] for s in stations])
        lon = np.array([coords.get(s, (np.nan, np.nan))[1] for s in stations])
        for i in range(S):
            if not np.isfinite(lat[i]):
                continue
            for j in range(S):
                if not np.isfinite(lat[j]):
                    continue
                dist[i, j] = haversine_km(lat[i], lon[i], lat[j], lon[j])
    self_flag = np.eye(S, dtype=np.float32)
    return np.stack([dist / 100.0, self_flag], axis=-1).astype(np.float32)


def coords_from_columns(df, station_col, lat_col, lon_col):
    g = df.groupby(station_col)[[lat_col, lon_col]].first()
    return {str(k): (float(v[lat_col]), float(v[lon_col])) for k, v in g.iterrows()}


def build_edge_features_tolo(stations, coords_csv):
    """[S, S, 3]: haversine_km/100, self-loop flag, along-transect distance
    proxy (same as haversine here -- TM3-TM6-TM8 is effectively 1-D, per
    plan)."""
    df = pd.read_csv(coords_csv)
    coords = {str(r["station"]): (float(r["lat"]), float(r["lon"])) for _, r in df.iterrows()}
    base = build_edge_features_haversine(stations, coords)  # [S,S,2]
    return np.concatenate([base, base[:, :, 0:1]], axis=-1).astype(np.float32)


def build_edge_features_ohio(stations, coords, drain_area_by_station):
    """[S, S, 4]: haversine_km/100, same_chain flag, log10 drainage ratio,
    self-loop. stations, coords, drain_area_by_station keyed by the SAME
    station-id string form used in the panel (Ohio v3 uses zero-padded-less
    numeric strings, e.g. "3098600"; OHIO_CHAINS uses the zero-padded USGS
    form "03098600" -- normalized by stripping leading zeros before
    comparison below)."""
    S = len(stations)
    base = build_edge_features_haversine(stations, coords)  # [S,S,2]: dist, self-loop
    norm_chains = [{s.lstrip("0") for s in chain} for chain in OHIO_CHAINS]
    same_chain = np.zeros((S, S), dtype=np.float32)
    for i, si in enumerate(stations):
        for j, sj in enumerate(stations):
            for chain in norm_chains:
                if si.lstrip("0") in chain and sj.lstrip("0") in chain:
                    same_chain[i, j] = 1.0
                    break
    log_ratio = np.zeros((S, S), dtype=np.float32)
    for i, si in enumerate(stations):
        for j, sj in enumerate(stations):
            ai = drain_area_by_station.get(si); aj = drain_area_by_station.get(sj)
            if ai and aj and ai > 0 and aj > 0:
                log_ratio[i, j] = np.log10(ai / aj)
    return np.stack([base[:, :, 0], same_chain, log_ratio, base[:, :, 1]], axis=-1).astype(np.float32)


def build_edge_features_ga(stations, flowpath_xlsx, adjacency_xlsx, coords=None,
                            link_mtx_xlsx=None):
    """GA (and any river target with a directed link matrix). `stations` is the
    panel's full 24-station roster (23362095 included -- coordinator
    correction 2026-08-19, GA_EXCLUDE_STATIONS is empty).

    OS-INDEPENDENCE / CONTROL-FLOW DECOUPLE (2026-08-24):
    The directed link matrix (`link_mtx_xlsx`, default the repo-relative
    assets/GA_link_mtx_phy.xlsx) is the PRIMARY source of direction/connectivity
    and of on-link distance. It is now read INDEPENDENTLY of the flowpath/
    adjacency xlsx: those are optional and, when absent, no longer short-circuit
    to haversine before the link matrix is tried. When the link matrix loads and
    covers the roster, the flowpath/adjacency assets are not needed at all (they
    only ever fed the legacy fallback distance), so with just the link matrix the
    output is byte-identical to the old Mac "directed" result.

    Returns (edge_array [S,S,4]: distance_km/100 (link-matrix metres on real
    channel links, else haversine), connected flag (1 on a real link),
    direction (+1 downstream / -1 upstream / 0 unlinked), self-loop;
    status: "directed" | "full" | "partial" | False)
    """
    S = len(stations)
    station_set = set(stations)
    if link_mtx_xlsx is None:
        link_mtx_xlsx = link_mtx_path("GA")

    # Haversine base is ALWAYS seeded first (never a hard early-return before the
    # link matrix). dist_km starts from haversine km and is overwritten on links.
    base = build_edge_features_haversine(stations, coords)  # [S,S,2]: haversine/100, self-loop
    dist_km = base[:, :, 0].copy() * 100.0
    direction = np.zeros((S, S), dtype=np.float32)
    connected = np.zeros((S, S), dtype=np.float32)

    # OPTIONAL flowpath/adjacency read (legacy distance refinement only). On any
    # failure/absence set fp_idx=None and CONTINUE -- do not return early, so the
    # link-matrix read below is always reached.
    fp_idx = None
    covered = set()
    try:
        fp = pd.read_excel(flowpath_xlsx, sheet_name=0)
        adj = pd.read_excel(adjacency_xlsx, sheet_name=0)
        fp_ids = [str(x) for x in fp["site_no"]]
        adj_ids = [str(x) for x in adj["site_no"]]
        covered = set(fp_ids) & set(adj_ids) & station_set
        missing = station_set - covered
        status_fp = "full" if not missing else "partial"
        if missing:
            print("WARNING: GA edge-asset station-id alignment is NOT exact for all 24 stations "
                  "-- covered stations use flow-path distances, the rest fall back to haversine.")
            print(f"  station(s) in panel but NOT covered by both xlsx assets: {sorted(missing)}")
        fp_idx = fp.set_index("site_no")
        fp_idx.columns = [str(c) for c in fp_idx.columns]
        fp_idx.index = [str(i) for i in fp_idx.index]
    except Exception as e:
        # Not an error: flowpath/adjacency are optional and absent on this
        # machine. The link matrix (below) carries direction + on-link distance.
        status_fp = False
        warnings.warn(f"GA flowpath/adjacency optional assets unreadable ({e}); "
                      "using link matrix + haversine (this is expected off the Mac).")

    # ------------------------------------------------------------------
    # B3 fix B1 (2026-08-21): REAL flow direction.
    #
    # The old code derived direction by comparing adj[i,j] with adj[j,i],
    # but GA_adjacency_trueHydroseq_24km_joined.xlsx is SYMMETRIC BINARY
    # (0 asymmetric cells, 73.5 % ones) -- a "within 24 km of each other"
    # proximity mask, not a directed hydroseq. The comparison could never
    # fire, so `direction` was IDENTICALLY ZERO: GA carried no flow
    # information at all, and every spatial ablation ran on a dead channel.
    #
    # The PGSTNN authors' own link_mtx_phy.xlsx is the real directed river
    # graph. Verified 2026-08-21: 24x24 covering ALL 24 stations (ids match
    # the panel roster exactly), only 29 finite cells -- the 29 genuine
    # channel links -- and every one is one-way (where i->j has a value,
    # j->i is blank; `pairs finite BOTH ways: 0`). That one-way pattern IS
    # the direction signal, and the value is along-channel distance in
    # metres.
    #
    # Channels emitted: distance (km/100), connected (1 on a real channel
    # link), direction (+1 downstream / -1 upstream / 0 unlinked),
    # self-loop. This replaces the old layout whose channel 1 was a second
    # copy of distance and whose channel 2 was all zeros.
    # ------------------------------------------------------------------
    link_used = False
    try:
        link = pd.read_excel(link_mtx_xlsx, index_col=0)
        link.index = [str(i) for i in link.index]
        link.columns = [str(c) for c in link.columns]
        link_ids = set(link.index) & set(link.columns)
        if station_set <= link_ids:
            n_links = 0
            for i, si in enumerate(stations):
                for j, sj in enumerate(stations):
                    if i == j:
                        continue
                    v_ij = link.loc[si, sj] if sj in link.columns else np.nan
                    v_ji = link.loc[sj, si] if si in link.columns else np.nan
                    fwd, rev = np.isfinite(v_ij), np.isfinite(v_ji)
                    if fwd or rev:
                        connected[i, j] = 1.0
                        # metres -> km
                        dist_km[i, j] = float(v_ij if fwd else v_ji) / 1000.0
                        direction[i, j] = 1.0 if fwd else -1.0
                        n_links += 1
            link_used = True
            status = "directed"
            print(f"  [GA edges] link matrix {Path(link_mtx_xlsx).name}: {n_links} directed "
                  f"pair-entries over {len(stations)} stations (real channel links, one-way each)")
        else:
            warnings.warn(f"GA link matrix {Path(link_mtx_xlsx).name} does not cover the roster "
                          f"({sorted(station_set - link_ids)} missing); direction stays 0.")
    except Exception as e:
        warnings.warn(f"GA link matrix unusable ({e}); GA direction stays 0.")

    if not link_used:
        # Legacy / degraded path: no directed link matrix. Refine distances from
        # flowpath where BOTH stations covered (if that optional asset loaded);
        # otherwise distances stay haversine. direction/connected remain 0 -- the
        # dead-channel case. Warn loudly.
        if fp_idx is not None:
            for i, si in enumerate(stations):
                for j, sj in enumerate(stations):
                    if si in covered and sj in covered:
                        dist_km[i, j] = float(fp_idx.loc[si, sj])
            status = status_fp  # "full" / "partial" from the flowpath coverage
        else:
            status = False  # no link matrix AND no flowpath: haversine only
        warnings.warn("GA direction channel is ALL ZERO (no usable directed link matrix). "
                      "Spatial results on GA are not a fair test of flow routing.")

    edge = np.stack([dist_km / 100.0, connected, direction, base[:, :, 1]], axis=-1).astype(np.float32)
    return edge, status
