# Physics-guided cross-water-body augmentation for dissolved-oxygen forecasting

This repository contains the code and public data for forecasting dissolved oxygen (DO) 1 to 14 days ahead
at sites with little training data. The model is first pretrained on a pool of rivers, lakes, reservoirs and
estuaries, then fine-tuned on a target site. The forecast target is DO relative to its saturation value
(computed from water temperature) and its seasonal baseline, and the loss includes a saturation-based physics
term. Synthetic training series are generated from the pretraining pool and from the target site itself with a
heterogeneous autoregressive (HAR) model, so that the model can be trained when the target record is short.

## Layout
| Path | Contents |
|---|---|
| `model_v3/` | model (`model.py`), data pipeline (`data.py`), losses including the DO-saturation term (`losses.py`), HAR augmentation (`haraug.py`), entry point `run.py`, tests |
| `scripts/run_local_gpu.py` | all experiment configurations, run with 5 seeds (1337, 42, 123, 7, 2024) |
| `scripts/results_tables.py`, `per_horizon_tables.py`, `supplement_tables.py` | result tables from the saved predictions (RMSE, R2 = NSE, KGE) |
| `scripts/stats_main.py`, `bootstrap_stats.py` | paired moving-block bootstrap confidence intervals and p-values |
| `scripts/make_figures.py` | figures |
| `scripts/compare_pgstnn.py`, `pgstnn_shared_task.py` | comparison with PGSTNN on the Georgia river stations |
| `scripts/score_lakebed_match.py` | Lake Mendota scored under the LakeBeD-US protocol |
| `scripts/fsgcn_hourly.py` | hourly Cahaba River task in the FSGCN setting |
| `scripts/neon_*.py` | NEON lakes and comparison with the NEON Forecasting Challenge |
| `data_build/` | scripts that build each dataset from its public source |

## Requirements
- Python 3.10 (the reported runs used Python 3.10.10 with torch 2.11.0, CUDA 12.8).
- A CUDA GPU. The experiment runner stops if CUDA is not available; the tests run on the CPU.

```
python3.10 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```
Install a CUDA build of PyTorch that matches your GPU if the default wheel does not.

## Data
Public data are included in `data/`; `DATA_NOTE.md` lists each folder and its source, and each folder has its own
`PROVENANCE.md` or `SOURCE.md`. Sources: LakeBeD-US (EDI), USGS NWIS (Ohio River, Cahaba River, pretraining rivers),
NOAA NERRS, GLOS ERDDAP, EDI Falling Creek Reservoir, and NEON.

The Georgia (GA) station data are not included because they cannot be redistributed; they are available from the
PGSTNN authors. Place them at `data/all_wq_v3/GA_stations_daily_wq_v3.csv` and `data/diel_features_v1/GA.csv`.
Without these files the Georgia target is skipped and the Ohio, Cahaba, Mendota and NEON experiments run as normal.
The Georgia results (including the comparison with PGSTNN) can therefore only be rebuilt with the GA data.
Each site is forecast independently; no river adjacency matrix is used.

## Tests
```
cd model_v3
python tests_haraug.py
python tests_msaug.py
python tests_coldstart.py
```

## Reproducing the results
Run from the repository root. Finished (configuration, seed) pairs are skipped when a batch is started again.
```
python scripts/run_local_gpu.py --batch rest0 --jobs 3     # main results and ablations (GA, Ohio, Mendota)
python scripts/run_local_gpu.py --batch cahaba0 --jobs 3   # Cahaba River, all six five-station sets
python scripts/run_local_gpu.py --batch lam0 --jobs 3      # physics-loss weight sensitivity
python scripts/run_local_gpu.py --batch fixneon --jobs 3   # Cahaba with target augmentation; NEON lakes
python scripts/run_local_gpu.py --batch neonyr --jobs 2    # NEON lakes, 2024 and 2025 test years
python scripts/run_local_gpu.py --batch neonlow --jobs 3   # NEON lakes with limited training data
python scripts/run_local_gpu.py --batch allt --jobs 3      # Cahaba with limited data; ablations on Cahaba and NEON
```
Set `--jobs` to the number of runs that fit in GPU memory.

Only the configurations in the batches above are used in the paper; `scripts/run_local_gpu.py` also defines
configurations from earlier development that are kept for completeness. Configurations named
`ta_*_cahaba_*_imp0` (without the `_bf` suffix) give the same Cahaba results as their `_bf` versions with this code.

All runs fix the random seeds (NumPy and PyTorch) but do not force deterministic cuDNN kernels. Re-running on the
same GPU and software versions reproduces the saved results exactly (checked on an NVIDIA RTX 5070 with the
versions in `requirements.txt`); on other hardware, results can differ in the last digits.

### Reproducing the Cahaba results
All Cahaba runs use the six-station daily panel `data/cahaba_v2/` (included). FSGCN does not name its five Cahaba
stations, so every five-station set is run: set A = 02423130, 02423160, 02423496, 02423555, 02423647; set1 to set5 =
the other five combinations of the six stations.
```
python scripts/run_local_gpu.py --batch cahaba0 --jobs 3   # all six sets, without augmentation; set A at 20 % data, without augmentation
python scripts/run_local_gpu.py --batch fixneon --jobs 3   # all six sets with augmentation; set A at 20 % data with augmentation (also runs the NEON lakes)
python scripts/run_local_gpu.py --batch allt --jobs 3      # set A at 5 % data and last 30 days, without / with augmentation (also runs the ablations)
```
| Paper result | Configurations (batch) |
|---|---|
| Table 8, Cahaba set A, our method | `ta_satcap_cahaba_setA_imp0_bf` (fixneon) |
| Table 11, Cahaba rows: all data and 20 % | `C_satcap_cahaba_setA_imp0`, `C_T20_cahaba_setA_imp0` (cahaba0); `ta_satcap_cahaba_setA_imp0_bf`, `ta_T20_cahaba_setA_imp0_bf` (fixneon) |
| Table 11, Cahaba rows: 5 % and last 30 days | `C_T05_cahaba_setA_imp0`, `C_hist30_cahaba_setA_imp0`, `ta_T05_cahaba_setA_imp0_bf`, `ta_hist30_cahaba_setA_imp0_bf` (allt) |
| Tables 12 and 13, Cahaba rows (bootstrap) | same runs as Table 11 (`scripts/bootstrap_stats.py`) |
| Table 14, Cahaba ablations | `*_allt` configurations (allt; `scripts/summarize_ablations_cahaba_neon.py`) |
| Station-set range (Results text) and `cahaba_sets_r2_h3.csv` | `C_satcap_cahaba_<set>_imp0` (cahaba0), `ta_satcap_cahaba_<set>_imp0_bf` (fixneon); `scripts/cahaba_sets_r2_h3.py` |
| Table 9, hourly Cahaba in the FSGCN setting | `python scripts/fsgcn_hourly.py` (data `data/cahaba_fsgcn_hourly_v2/`) |

### NEON Forecasting Challenge comparison
`scripts/neon_challenge_compare.py` and `scripts/neon_challenge_compare_multiyear.py` (Table 6) need the challenge
files under `data/external/`, which are not included:
- `data/external/neon_challenge_2023_zenodo11087208/`: challenge scores and targets from Zenodo record 11087208
  (https://zenodo.org/records/11087208).
- `data/external/neon_challenge_live_2026-12-11/scores_LIRO_PRPO.parquet`: 2024 and 2025 scores, downloaded by
  `python data_build/fetch_neon_scores_live.py` from the EFI bucket (https://sdsc.osn.xsede.org/bio230014-bucket01/challenges/scores/bundled-parquet/).
- `data/external/neon_challenge_live_2026-12-11/aquatics-targets.csv.gz`: current targets file,
  https://sdsc.osn.xsede.org/bio230014-bucket01/challenges/targets/project_id=neon4cast/duration=P1D/aquatics-targets.csv.gz

Scores are updated by the challenge over time, so a later download can differ slightly from the files used in the paper
(downloaded 2026-12-11).

Tables, statistics and figures:
```
python scripts/results_tables.py
python scripts/per_horizon_tables.py
python scripts/supplement_tables.py
python scripts/stats_main.py
python scripts/bootstrap_stats.py
python scripts/make_figures.py        # writes results/figures/
```

License: Apache-2.0 (see LICENSE).
