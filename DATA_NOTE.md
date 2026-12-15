# Data included in this repository

Only publicly available data are included (decision 2026-12-04). Everything else is rebuilt from its source with `data_build/`.

| Included | Source (public) |
|---|---|
| `data/all_wq_v3/` lake files (`*_HF_*`, `*_LF_*`), incl. Lake Mendota (`ME_*`) | LakeBeD-US (EDI, knb-lter-ntl.435) |
| `data/all_wq_v3/Ohio_wq_v3.csv` | USGS NWIS daily values |
| `data/cahaba_v2/` | USGS NWIS daily + instantaneous values (see `SOURCE.md`) |
| `data/pretrain_pool_v1/harmonized`, `data/pretrain_pool_v2_rivers/` | NOAA NERRS (CDMO), LakeBeD-US, GLOS ERDDAP, EDI Falling Creek Reservoir, USGS NWIS |
| `data/diel_features_v1/` (except GA) | derived from the sources above |
| `data/cahaba_fsgcn_hourly_v2/` | USGS NWIS instantaneous values, hourly DO + temperature (see `SOURCE.md`) |
| `data/neon_v1..v3/` | NEON aquatic data / EFI NEON Forecasting Challenge (see each folder's notes) |
| `data/pretrain_pool_v2_nolake/`, `data/pretrain_pool_v2_noriver/` | leave-one-type-out copies of `pretrain_pool_v2_rivers` (see `PROVENANCE.md`) |
| site descriptor tables | static site attributes and summary statistics |

| Not included | Why / how to obtain |
|---|---|
| GA river panel (`GA_stations_daily_wq_v3.csv`, `diel_features_v1/GA.csv`) and the GA river adjacency (`model_v3/assets/GA_link_mtx_phy.xlsx`) | obtained from the PGSTNN authors; the underlying stations are USGS sites (IDs in the descriptor table) and can be re-downloaded from USGS NWIS |
| Tolo Harbour files | not used in the reported results |
| raw FCR export (153 MB) | download from EDI; `data_build/` documents the processing |

Each data folder keeps its own `PROVENANCE.md` / `SOURCE.md` with URLs and fetch dates.
