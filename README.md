# PISTNN: physics-guided transfer learning for dissolved-oxygen forecasting

Code for the transfer-learning DO forecaster (pretrain on a multi-site pool, fine-tune on a target,
1-14 day horizons) with target-side HAR augmentation.

## Layout
| Path | What |
|---|---|
| `model_v3/` | model (`model.py`), data pipeline (`data.py`), losses incl. DO-saturation physics term (`losses.py`), HAR augmentation (`haraug.py`), entry point `run.py`, tests |
| `scripts/run_local_gpu.py` | every experiment arm (flags per arm), 5 seeds (1337, 42, 123, 7, 2024) |
| `scripts/results_tables.py` | builds all result tables from saved predictions (RMSE, R2 = NSE, KGE) |
| `scripts/compare_pgstnn_algo.py` | comparison with PGSTNN on the shared GA cells |
| `scripts/score_lakebed_match.py` | Mendota scored under the LakeBeD-US protocol |
| `scripts/stats_main.py` | paired moving-block bootstrap CIs and p-values |
| `data_build/` | scripts that build every dataset from public sources |

## Install
```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

## Data
Public data are included in `data/` (see `DATA_NOTE.md`); the rest can be built with `data_build/` from the public sources;
raw downloads are expected under `./raw`. Sources: USGS NWIS (rivers, Cahaba), LakeBeD-US (EDI, lakes),
GLOS ERDDAP, EDI Falling Creek Reservoir.

## Run
```
python scripts/run_local_gpu.py --batch algo      # current algorithm arms
python scripts/results_tables.py
python scripts/stats_main.py
```

Exported from the development repository at commit 043d13e.
License: Apache-2.0 (see LICENSE).
