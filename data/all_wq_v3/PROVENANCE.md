# PROVENANCE — all_wq_v3

Built by: `data_build/build_all_wq_v3.py`
Build date: 2026-08-19
Decision doc: `project-memory/REDESIGN_PLAN_2026-08-19.md` (decisions D2, D3, D6, D8)

## Sources

- LakeBeD-US parquet (read-only): `./raw/codebase/knb-lter-ntl.435.1/LakeBeD-US 2024-12-02/`
  (`LowFrequency/*.parquet`, `HighFrequency/*.parquet`)
- Lake metadata (read-only): `./raw/codebase/knb-lter-ntl.435.1/Lake_Info.csv`
- USGS NWIS daily-values REST service (fetched 2026-08-19):
  `https://waterservices.usgs.gov/nwis/dv/?format=rdb&sites={site}&startDT=2020-01-01&endDT=2024-10-14&parameterCd=00300,00010,00060,00095,00400&statCd=00003`
  Raw responses archived verbatim in `data_build/reference/usgs_ohio/dv_2020_2024/{site}.rdb`.
  Site list and lat/lon/drainage-area metadata:
  `data_build/reference/usgs_ohio/ohio_station_metadata_usgs_2026-08-19.csv`.
- GA/Tolo source data: unchanged from `data/all_wq_v1/` (see byte-copies below).

## Files in data/all_wq_v3/

| File | Produced by | Notes |
|---|---|---|
| `{lake}_LF_wq_v3.csv`, `{lake}_HF_wq_v3.csv` | `build_all_wq_v3.py` Step 1 | Same lakes/LF-source-map/HF-file-map as v1 (`build_lakebed_wq_v1.py`). Adds unit-split chla (`chla_rfu`/`chla_ugl`), sentinel + physical-bounds filtering before aggregation. |
| `Ohio_wq_v3.csv` | `build_all_wq_v3.py` Step 2 | Rebuilt from USGS NWIS dv service, 2020-01-01..2024-10-14, all 14 stations on one common range (D6). Adds `discharge_cfs`/`discharge_m3s` (param 00060). |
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
