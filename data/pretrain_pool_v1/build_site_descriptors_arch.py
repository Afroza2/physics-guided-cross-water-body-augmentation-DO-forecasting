"""
data/pretrain_pool_v1/build_site_descriptors_arch.py
======================================================
Additive, non-destructive enrichment for the --cond archetype FiLM mode
(model_v3/run.py, model_v3/data.py). Reads the existing
site_descriptors_pool_v1.csv (unmodified, untouched) plus the raw LakeBed
HF files under data/pretrain_pool_v1/raw/lakebed/<CODE>_HF_wq_v1.csv (the
only pool sites that carry morphology columns), and writes a NEW file,
site_descriptors_pool_v1_arch.csv, alongside the original:

    site_id + all original site_descriptors_pool_v1.csv columns
    + mean_depth_m, max_depth_m, area_ha, elevation_m (NaN where absent)

Does not overwrite site_descriptors_pool_v1.csv. Run:

  ./raw/codebase/.venv/bin/python \
      data/pretrain_pool_v1/build_site_descriptors_arch.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC_CSV = HERE / "site_descriptors_pool_v1.csv"
LAKEBED_DIR = HERE / "raw" / "lakebed"
OUT_CSV = HERE / "site_descriptors_pool_v1_arch.csv"

MORPH_COLS = ["mean_depth_m", "max_depth_m", "area_ha", "elevation_m"]


def morph_for_lakebed_site(code):
    """Read the *_HF_wq_v1.csv for one LakeBed site code and return its
    (constant per-site) morphology values as a dict, or None if the file
    is missing or the columns aren't present."""
    f = LAKEBED_DIR / f"{code}_HF_wq_v1.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f, usecols=lambda c: c in MORPH_COLS, nrows=1000)
    if df.empty or not any(c in df.columns for c in MORPH_COLS):
        return None
    out = {}
    for c in MORPH_COLS:
        if c in df.columns and df[c].notna().any():
            out[c] = float(df[c].dropna().iloc[0])
        else:
            out[c] = np.nan
    return out


def main():
    desc = pd.read_csv(SRC_CSV)
    for c in MORPH_COLS:
        desc[c] = np.nan

    n_filled = 0
    for i, row in desc.iterrows():
        sid = str(row["site_id"])
        if not sid.startswith("lakebed_"):
            continue
        code = sid[len("lakebed_"):]
        vals = morph_for_lakebed_site(code)
        if vals is None:
            continue
        for c in MORPH_COLS:
            desc.at[i, c] = vals[c]
        n_filled += 1

    desc.to_csv(OUT_CSV, index=False)
    print(f"Wrote {OUT_CSV} ({len(desc)} sites, {n_filled} with morphology filled)")


if __name__ == "__main__":
    main()
