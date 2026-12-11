"""Run the protocol-v1 ablation arms on a local GPU (lab RTX 5070), N runs at a time.

Same flags and seeds as colab_experiments_2026-11-05/make_notebooks.py. Control runs
first; every other arm is compared only against the control from this same GPU.

    python scripts/run_local_gpu.py                       # control, then all arms, 3 at a time
    python scripts/run_local_gpu.py --arms A_control E2_physics_off --jobs 2
    python scripts/run_local_gpu.py --summary-only
    python scripts/run_local_gpu.py --batch 2026-11-20 --jobs 3   # lab PC: LST + cold-start, outputs to results/lab_pc_2026-11-20/gpu
    python scripts/run_local_gpu.py --batch lowdata --jobs 3   # aug_temporal at target-keep 0.05 / 0.2, vs C_T05 / C_T20
    python scripts/run_local_gpu.py --batch spatial --jobs 3   # spatial gated/flow/phys/hybridgraph on C_satcap
    python scripts/run_local_gpu.py --batch har --jobs 3       # HAR-aug / target-aug on pool v2, vs the *_pool2 arms
    python scripts/run_local_gpu.py --batch loto --jobs 3      # leave-one-type-out pools (no lake / no river), vs *_pool2
    python scripts/run_local_gpu.py --batch cahaba --jobs 3    # Cahaba daily panel v2, all 6 five-station sets
    python scripts/run_local_gpu.py --batch algo --jobs 2      # current algorithm: Cahaba 6 sets + LakeBeD-matched Mendota

Re-running skips finished (arm, seed) pairs. Outputs: results/v3_rerun/local_gpu/.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'results' / 'v3_rerun' / 'local_gpu'
SEEDS = [1337, 42, 123, 7, 2024]
# copied from colab_experiments_2026-11-05/make_notebooks.py; keep in sync
BASE = ('--pretrain-pool --cond archetype --balance smote --do-target vs_saturation_seasonal --chla off '
        '--max-epochs-p1 60 --max-epochs-p2 150 --impute linear --encoder transformer --hidden 256 '
        '--n-gru-layers 4 --persist-skip on --missing d9 --horizons 1,3,5,7,14 --scale-mode train_only '
        '--target-mode point --test-days 365 --target-start Mendota=2016-01-01 --anchor-max-age 0 '
        '--persist-gain ls --save-preds')
ARMS = {
    'A_control': '--spatial off --lambda adaptive',
    'A_control_gs': '--spatial off --lambda adaptive --gap-stress',   # control + gap stress, for E4
    'E2_physics_off': '--spatial off --lambda off',
    'E4_train_hide': '--spatial off --lambda adaptive --train-hide 0.2,0.6 --gap-stress',
    'E7_spatial_gated': '--spatial gated --lambda adaptive',
    'Cahaba_A': '--spatial off --lambda adaptive --extra-targets Cahaba',
    'E6_h1to14': '--spatial off --lambda adaptive --horizons 1,2,3,4,5,6,7,8,9,10,11,12,13,14',
    'E1_no_transfer': '--spatial off --lambda adaptive --no-transfer',
    # physics: does the saturation-based target help? (E2 only removed the physics loss terms)
    'P1_absolute_target': '--spatial off --lambda adaptive --do-target absolute',
    'P2_no_physics': '--spatial off --lambda off --do-target absolute',
    # thinning (Jia et al. 2019 design): keep a share of target DO before the test period, with / without pretraining
    'T60': '--spatial off --lambda adaptive --target-keep 0.6',
    'T60_no_transfer': '--spatial off --lambda adaptive --target-keep 0.6 --no-transfer',
    'T20': '--spatial off --lambda adaptive --target-keep 0.2',
    'T20_no_transfer': '--spatial off --lambda adaptive --target-keep 0.2 --no-transfer',
    'T05': '--spatial off --lambda adaptive --target-keep 0.05',
    'T05_no_transfer': '--spatial off --lambda adaptive --target-keep 0.05 --no-transfer',
    # Mendota fine-tune stops at epoch 1 with --lambda adaptive (lambda pinned at 1.0); balanced = mean/mean grad ratio
    'B_balanced': '--spatial off --lambda balanced',
    'B_balanced_no_transfer': '--spatial off --lambda balanced --no-transfer',
    'S_sat_only': '--spatial off --lambda sat_only',   # FD term off
    # Mendota is above DOsat on 52% of days; the penalty bound at 1.0 fights real supersaturation
    'C_satcap': '--spatial off --lambda adaptive --sat-cap 0.99',
    'S_fd_only': '--spatial off --lambda fd_only',     # saturation term off, FD on
    # pretraining tests rerun on the new control C_satcap (old ones had Mendota stuck at epoch 1)
    'C_no_transfer': '--spatial off --lambda adaptive --sat-cap 0.99 --no-transfer',
}
# 2026-11-20: Mendota on local-standard-time days (UTC-6), and cold-start baselines (no augmentation)
ARMS['C_satcap_lst'] = ARMS['C_satcap'] + ' --mendota-day lst'
ARMS['C_zero_shot'] = ARMS['C_satcap'] + ' --zero-shot'
ARMS['C_hist30'] = ARMS['C_satcap'] + ' --target-history-days 30'
ARMS['C_hist90'] = ARMS['C_satcap'] + ' --target-history-days 90'
# Step 2 (branch msaug-2026-11-20): augmentation / input arms, each vs C_satcap.
# --msaug-share 0.4: synthetic windows on top of the balanced real windows, at most 40 % of the total
# (Yangtze generative-DO paper found 40-60 % best; the share can be swept later).
AUG = '--msaug-share 0.4 --msaug-decomp mssa'
ARMS['aug_temporal'] = ARMS['C_satcap'] + f' --msaug temporal {AUG}'
ARMS['aug_spatial'] = ARMS['C_satcap'] + f' --msaug spatial {AUG}'
ARMS['aug_both'] = ARMS['C_satcap'] + f' --msaug both {AUG}'
ARMS['diel_features'] = ARMS['C_satcap'] + ' --diel-features'
ARMS['diel_features_aug_both'] = ARMS['aug_both'] + ' --diel-features'
ARMS['components_input'] = ARMS['C_satcap'] + ' --components-input'
for k, keep in (('60', '0.6'), ('20', '0.2'), ('05', '0.05')):
    ARMS[f'C_T{k}'] = f'--spatial off --lambda adaptive --sat-cap 0.99 --target-keep {keep}'
    ARMS[f'C_T{k}_no_transfer'] = ARMS[f'C_T{k}'] + ' --no-transfer'
# reference arm each arm is compared with; default A_control
REF = {**{a: 'C_satcap' for a in ('aug_temporal', 'aug_spatial', 'aug_both', 'diel_features', 'diel_features_aug_both',
                                  'components_input')},
       'C_satcap_lst': 'C_satcap', 'C_zero_shot': 'C_satcap', 'C_hist30': 'C_satcap', 'C_hist90': 'C_satcap',
       'C_no_transfer': 'C_satcap', 'C_T60': 'C_satcap', 'C_T20': 'C_satcap', 'C_T05': 'C_satcap', 'C_T60_no_transfer': 'C_T60', 'C_T20_no_transfer': 'C_T20',
       'C_T05_no_transfer': 'C_T05', 'B_balanced_no_transfer': 'B_balanced', 'T60_no_transfer': 'T60', 'T20_no_transfer': 'T20', 'T05_no_transfer': 'T05'}
# 2026-12-01 Step A.3 (project-memory/2026-12-01_msaug_null_diagnosis_and_plan.md): the best augmentation arm in
# the thinned-target regime. Compared with the same thinning without augmentation (C_T05 / C_T20, lab GPU 2026-11-10).
for k in ('05', '20'):
    ARMS[f'aug_temporal_T{k}'] = ARMS[f'C_T{k}'] + f' --msaug temporal {AUG}'
    REF[f'aug_temporal_T{k}'] = f'C_T{k}'
BATCH_LOWDATA = ['aug_temporal_T05', 'aug_temporal_T20']
# 2026-12-01 Step D.9 (reviewer point P3): spatial-module ablation on the C_satcap reference. 'off' is C_satcap itself.
SPATIAL_MODES = ('gated', 'flow', 'phys', 'hybridgraph')
for m in SPATIAL_MODES:
    ARMS[f'C_spatial_{m}'] = ARMS['C_satcap'].replace('--spatial off', f'--spatial {m}')
    REF[f'C_spatial_{m}'] = 'C_satcap'
BATCH_SPATIAL = [f'C_spatial_{m}' for m in SPATIAL_MODES]
SPATIAL_OUT = REPO / 'results' / 'v3_rerun' / 'spatial_csatcap_v1' / 'gpu'
# 2026-12-01 pool v2 (river-extended pretraining pool, data/pretrain_pool_v2_rivers): same arms on the extended pool,
# and temporal MSSA augmentation restricted to river donors with gaps <= 3 d filled.
POOL2 = ' --pool-dir data/pretrain_pool_v2_rivers'
RIV = ' --msaug-gap-fill 3 --msaug-cells river'
for k in ('05', '20'):
    ARMS[f'C_T{k}_pool2'] = ARMS[f'C_T{k}'] + POOL2
    ARMS[f'augriv_T{k}_pool2'] = ARMS[f'C_T{k}'] + POOL2 + f' --msaug temporal {AUG}' + RIV
    REF[f'C_T{k}_pool2'] = f'C_T{k}'
    REF[f'augriv_T{k}_pool2'] = f'C_T{k}_pool2'
ARMS['C_hist30_pool2'] = ARMS['C_hist30'] + POOL2
ARMS['augriv_hist30_pool2'] = ARMS['C_hist30'] + POOL2 + f' --msaug temporal {AUG}' + RIV
REF['C_hist30_pool2'] = 'C_hist30'
REF['augriv_hist30_pool2'] = 'C_hist30_pool2'
ARMS['C_satcap_pool2'] = ARMS['C_satcap'] + POOL2
REF['C_satcap_pool2'] = 'C_satcap'
BATCH_POOL2 = ['C_satcap_pool2', 'C_T20_pool2', 'augriv_T20_pool2', 'C_hist30_pool2', 'augriv_hist30_pool2',
               'C_T05_pool2', 'augriv_T05_pool2']
POOL2_OUT = REPO / 'results' / 'v3_rerun' / 'pool2_rivers_v1' / 'gpu'
# option b: balance every cell to v1's median (2927 windows, 1-epoch check 2026-12-01) so only river cells change
for a in list(BATCH_POOL2):
    ARMS[a + '_bt'] = ARMS[a] + ' --balance-target 2927'
    REF[a + '_bt'] = REF[a] + '_bt' if REF[a].endswith('_pool2') else REF[a]
BATCH_POOL2 += [a + '_bt' for a in list(BATCH_POOL2)]
# 2026-12-02 HAR-aug (project-memory/2026-12-02_haraug_design.md): hierarchical anomaly-AR augmentation of the pool
# (HAR), of the target's train period (TA), and both, on pool v2, each vs the same regime without augmentation.
# Option (a) balancing (no --balance-target), matching the C_*_pool2 reference rows.
HAR = ' --msaug temporal --msaug-share 0.4 --msaug-decomp har --msaug-copies 2'
TA = ' --target-aug 2'
BATCH_HAR = []
for r in ('T05', 'T20', 'hist30', 'satcap'):
    for tag, extra in (('har', HAR), ('ta', TA), ('harta', HAR + TA)):
        ARMS[f'{tag}_{r}_pool2'] = ARMS[f'C_{r}'] + POOL2 + extra
        REF[f'{tag}_{r}_pool2'] = f'C_{r}_pool2'
        BATCH_HAR.append(f'{tag}_{r}_pool2')
HAR_OUT = REPO / 'results' / 'v3_rerun' / 'haraug_v1' / 'gpu'
# 2026-12-03 leave-one-type-out (LOTO): pretrain without a water-body type, test a target of that type
# (plan: the project plan, Step 2). Pools built by data_build/build_pool_loto.py.
NOLAKE = ' --pool-dir data/pretrain_pool_v2_nolake'    # lakes + FCR reservoir removed (Mendota is the held-out type)
NORIVER = ' --pool-dir data/pretrain_pool_v2_noriver'  # all 16 rivers removed (GA and Ohio are the held-out type)
BATCH_LOTO = []
for tag, pool in (('nolake', NOLAKE), ('noriver', NORIVER)):
    ARMS[f'C_satcap_{tag}'] = ARMS['C_satcap'] + pool
    ARMS[f'C_T20_{tag}'] = ARMS['C_T20'] + pool
    ARMS[f'ta_T20_{tag}'] = ARMS['C_T20'] + pool + TA      # target augmentation only (C_T20 base + TA)
    REF[f'C_satcap_{tag}'] = 'C_satcap_pool2'
    REF[f'C_T20_{tag}'] = 'C_T20_pool2'
    REF[f'ta_T20_{tag}'] = f'C_T20_{tag}'   # ta vs C within the same LOTO pool
    BATCH_LOTO += [f'{r}_{tag}' for r in ('C_satcap', 'C_T20', 'ta_T20')]
LOTO_OUT = REPO / 'results' / 'v3_rerun' / 'loto_v1' / 'gpu'
# 2026-12-03 Cahaba daily panel v2 (data/cahaba_v2: 4 USGS daily-value stations + Helena + West Blocton from instantaneous
# values). FSGCN uses "five stations on the Cahaba River" without naming them; the 6 main-stem stations with hourly DO give
# C(6,5) = 6 sets. Set A = Trussville, Whites Chapel, Hoover, Helena, West Blocton (most likely), others set1..set5.
CAHABA_IDS = ['02423130', '02423160', '02423380', '02423496', '02423555', '02423647']
CAHABA_SETS = {'setA': ['02423130', '02423160', '02423496', '02423555', '02423647']}
for omit in CAHABA_IDS:
    ids = [i for i in CAHABA_IDS if i != omit]
    if ids != CAHABA_SETS['setA']:
        CAHABA_SETS[f'set{len(CAHABA_SETS)}'] = ids
BATCH_CAHABA = []
for sname, ids in CAHABA_SETS.items():
    CAH = f' --extra-targets Cahaba --cahaba-panel v2 --target-stations Cahaba={",".join(ids)}'
    ARMS[f'C_satcap_cahaba_{sname}'] = ARMS['C_satcap'] + POOL2 + CAH
    REF[f'C_satcap_cahaba_{sname}'] = 'C_satcap_pool2'
    BATCH_CAHABA.append(f'C_satcap_cahaba_{sname}')
    if sname == 'setA':
        ARMS['C_T20_cahaba_setA'] = ARMS['C_T20'] + POOL2 + CAH
        ARMS['ta_T20_cahaba_setA'] = ARMS['C_T20'] + POOL2 + TA + CAH
        REF['C_T20_cahaba_setA'] = 'C_satcap_cahaba_setA'
        REF['ta_T20_cahaba_setA'] = 'C_T20_cahaba_setA'
BATCH_CAHABA += ['C_T20_cahaba_setA', 'ta_T20_cahaba_setA']
CAHABA_OUT = REPO / 'results' / 'v3_rerun' / 'cahaba_v2' / 'gpu'
# 2026-12-04 current algorithm (target augmentation ON, K=2; project-memory/2026-12-03_target_aug_no_cherrypick.md):
# (1) Cahaba, all 6 five-station sets at full data, vs the same set without augmentation;
# (2) LakeBeD-US-matched Mendota (McAfee et al. 2025 ESSD Sec. 4.1; project-memory/2026-12-03_lakebed_depth_handling.md):
#     1 m buoy only (--mendota-source hf), from 2006-06-28, 21-day lookback, horizons 1..14, test anchors from
#     2022-03-14 (= LakeBeD Table 7 first test look-back end) via --test-days 624, validation = 10 % of all
#     (--val-frac 0.111 of the pre-test windows). Their 80/10/10 --split-ratio path is not used because --target-aug
#     is not implemented with it. Mendota only (--only-targets).
BATCH_ALGO = []
for sname in CAHABA_SETS:
    ARMS[f'ta_satcap_cahaba_{sname}'] = ARMS[f'C_satcap_cahaba_{sname}'] + TA
    REF[f'ta_satcap_cahaba_{sname}'] = f'C_satcap_cahaba_{sname}'
    BATCH_ALGO.append(f'ta_satcap_cahaba_{sname}')
LAKEBED = (' --lookback 21 --mendota-source hf --test-days 624 --val-frac 0.111 --target-start Mendota=2006-06-28'
           ' --horizons 1,2,3,4,5,6,7,8,9,10,11,12,13,14 --only-targets Mendota')
ARMS['C_satcap_lakebed'] = ARMS['C_satcap'] + POOL2 + LAKEBED
ARMS['ta_satcap_lakebed'] = ARMS['C_satcap'] + POOL2 + TA + LAKEBED
REF['ta_satcap_lakebed'] = 'C_satcap_lakebed'
BATCH_ALGO = ['C_satcap_lakebed', 'ta_satcap_lakebed'] + BATCH_ALGO
ALGO_OUT = REPO / 'results' / 'v3_rerun' / 'algo_v1' / 'gpu'
# 2026-12-04 imp0 check (project-memory/2026-12-04_impute_linear_status.md): does the Mendota limited-data result hold
# with --impute none? --impute linear shifts the input scaling of Mendota's sparse chla_ugl/tn/tp by 4-5.5 sd
# (results/dataset_audit/IMPUTE_SCALING_CHECK_2026-12-04.md). Same arms as Table I (pool2 / haraug), all targets,
# --impute none appended (argparse: last value wins). 5 % pair first.
BATCH_IMP0 = []
for _k in ('T05', 'satcap', 'T20', 'hist30'):
    for _a in (f'C_{_k}_pool2', f'ta_{_k}_pool2'):
        ARMS[f'{_a}_imp0'] = ARMS[_a] + ' --impute none'
        BATCH_IMP0.append(f'{_a}_imp0')
IMP0_OUT = REPO / 'results' / 'v3_rerun' / 'imp0_v1' / 'gpu'
# 2026-12-10 everything without interpolation (Overleaf_results_pack/RUNS_TO_DO.md). '--impute none' appended
# (argparse: last value wins). cahaba0 = RUNS_TO_DO rows 2 + 7 (all 6 sets, with and without target augmentation);
# rest0 = rows 1, 3-6, 8-14. Row 15 (lambda weight values) needs a new flag, not here.
IMP = ' --impute none'
BATCH_CAH0 = []
for _s in CAHABA_SETS:
    for _a in (f'C_satcap_cahaba_{_s}', f'ta_satcap_cahaba_{_s}'):
        BATCH_CAH0.append(_a + '_imp0')
for _a in ('C_T20_cahaba_setA', 'ta_T20_cahaba_setA'):
    BATCH_CAH0.append(_a + '_imp0')
for _a in BATCH_CAH0:
    ARMS[_a] = ARMS[_a[:-5]] + IMP
    REF[_a] = REF[_a[:-5]] + '_imp0'
REF['C_satcap_cahaba_setA_imp0'] = 'C_satcap_pool2_imp0'
for _s in list(CAHABA_SETS)[1:]:
    REF[f'C_satcap_cahaba_{_s}_imp0'] = 'C_satcap_pool2_imp0'
BATCH_REST0 = []
def _add(name, base, extra, ref):
    ARMS[name] = ARMS[base] + extra + IMP
    REF[name] = ref
    BATCH_REST0.append(name)
_add('C_satcap_lakebed_imp0', 'C_satcap_lakebed', '', 'C_satcap_lakebed')                      # row 1
_add('ta_satcap_lakebed_imp0', 'C_satcap_lakebed', TA, 'C_satcap_lakebed_imp0')
for _k in ('satcap', 'T20', 'T05'):                                                          # rows 3-4
    for _t in ('C', 'ta'):
        _add(f'{_t}_{_k}_pool2_notransfer_imp0', f'{_t}_{_k}_pool2', ' --no-transfer', f'{_t}_{_k}_pool2_imp0')
_add('C_satcap_pool2_zeroshot_imp0', 'C_satcap_pool2', ' --zero-shot', 'C_satcap_pool2_imp0')   # row 5
for _p in ('nolake', 'noriver'):                                                             # rows 6, 8
    for _r in ('C_satcap', 'C_T20', 'ta_T20'):
        _add(f'{_r}_{_p}_imp0', f'{_r}_{_p}', '', _r + '_pool2_imp0')
    _pool = NOLAKE if _p == 'nolake' else NORIVER
    ARMS[f'C_T05_{_p}'] = ARMS['C_T05'] + _pool
    ARMS[f'ta_T05_{_p}'] = ARMS['C_T05'] + _pool + TA
    _add(f'C_T05_{_p}_imp0', f'C_T05_{_p}', '', 'C_T05_pool2_imp0')
    _add(f'ta_T05_{_p}_imp0', f'ta_T05_{_p}', '', f'C_T05_{_p}_imp0')
for _k in ('satcap', 'T05'):                                                                 # rows 9, 11
    _add(f'ta_{_k}_pool2_physoff_imp0', f'ta_{_k}_pool2', ' --lambda off', f'ta_{_k}_pool2_imp0')
    _add(f'ta_{_k}_pool2_filmoff_imp0', f'ta_{_k}_pool2', ' --cond global', f'ta_{_k}_pool2_imp0')
for _m in ('sat_only', 'fd_only'):                                                           # row 10
    _add(f'ta_T05_pool2_{_m}_imp0', 'ta_T05_pool2', f' --lambda {_m}', 'ta_T05_pool2_imp0')
_add('C_T05_pool2_rawtarget_imp0', 'C_T05_pool2', ' --do-target absolute', 'C_T05_pool2_imp0')  # row 12
_add('ta_T05_pool2_smoteoff_imp0', 'ta_T05_pool2', ' --balance off', 'ta_T05_pool2_imp0')       # row 13
for _k in ('T05', 'T20'):                                                                    # row 14
    for _n in (1, 4):
        _add(f'ta_{_k}_pool2_K{_n}_imp0', f'ta_{_k}_pool2', f' --target-aug {_n}', f'ta_{_k}_pool2_imp0')
BATCH_LAM0 = []
for _w in ('0.1', '0.5', '2'):                                                          # row 15
    ARMS[f'ta_T05_pool2_lam{_w}_imp0'] = ARMS['ta_T05_pool2'] + f' --lambda-scale {_w}' + IMP
    REF[f'ta_T05_pool2_lam{_w}_imp0'] = 'ta_T05_pool2_imp0'
    BATCH_LAM0.append(f'ta_T05_pool2_lam{_w}_imp0')
FINAL_OUT = REPO / 'results' / 'v3_rerun' / 'final_imp0' / 'gpu'
# 2026-12-11 (project-memory/STATUS_2026-12-10.md): (1) bodyfix = rerun of the 35 Cahaba target-aug runs after the
# TARGET_BODY_FALLBACK fix (Cahaba had no descriptor row, so target-aug drew from the all-pool cell); --only-targets
# Cahaba to save time. chk_* = the no-aug Cahaba setA arm with --only-targets, must reproduce final_imp0 exactly
# (fine-tuning reseeds per target, run.py set_seed before each target model). (2) neon = third benchmark: NEON
# Forecasting Challenge lakes LIRO and PRPO (data/neon_v1, not in the pool), with / without target-aug, full data and 5 %.
BATCH_FIX = []
for _s in CAHABA_SETS:
    ARMS[f'ta_satcap_cahaba_{_s}_imp0_bf'] = ARMS[f'ta_satcap_cahaba_{_s}_imp0'] + ' --only-targets Cahaba'
    REF[f'ta_satcap_cahaba_{_s}_imp0_bf'] = f'C_satcap_cahaba_{_s}_imp0'
    BATCH_FIX.append(f'ta_satcap_cahaba_{_s}_imp0_bf')
ARMS['ta_T20_cahaba_setA_imp0_bf'] = ARMS['ta_T20_cahaba_setA_imp0'] + ' --only-targets Cahaba'
REF['ta_T20_cahaba_setA_imp0_bf'] = 'C_T20_cahaba_setA_imp0'
ARMS['chk_C_satcap_cahaba_setA_imp0_only'] = ARMS['C_satcap_cahaba_setA_imp0'] + ' --only-targets Cahaba'
REF['chk_C_satcap_cahaba_setA_imp0_only'] = 'C_satcap_cahaba_setA_imp0'
BATCH_FIX = ['chk_C_satcap_cahaba_setA_imp0_only'] + BATCH_FIX + ['ta_T20_cahaba_setA_imp0_bf']
NEON = ' --extra-targets LIRO,PRPO --only-targets LIRO,PRPO'
for _k in ('satcap', 'T05'):
    ARMS[f'C_{_k}_neon_imp0'] = ARMS[f'C_{_k}'] + POOL2 + NEON + IMP
    ARMS[f'ta_{_k}_neon_imp0'] = ARMS[f'C_{_k}'] + POOL2 + TA + NEON + IMP
    REF[f'ta_{_k}_neon_imp0'] = f'C_{_k}_neon_imp0'
    BATCH_FIX += [f'C_{_k}_neon_imp0', f'ta_{_k}_neon_imp0']
FIX_OUT = REPO / 'results' / 'v3_rerun' / 'fix_neon_v1' / 'gpu'
# 2026-12-11: NEON later test years (data/neon_v2 -> 2024, neon_v3 -> 2025; data_build/build_neon_v2v3.py), full data,
# no augmentation = the Table 12 arm C_satcap_neon_imp0, so the challenge comparison covers 2023-2025.
NEONY = ' --extra-targets LIRO24,PRPO24,LIRO25,PRPO25 --only-targets LIRO24,PRPO24,LIRO25,PRPO25'
ARMS['C_satcap_neonyr_imp0'] = ARMS['C_satcap'] + POOL2 + NEONY + IMP
BATCH_NEONY = ['C_satcap_neonyr_imp0']
NEONY_OUT = REPO / 'results' / 'v3_rerun' / 'neon_years_v1' / 'gpu'
# 2026-12-11: NEON limited-data regimes missing vs the other targets (20 %, last 30 days), 2023 test year (data/neon_v1).
BATCH_NEONLOW = []
for _k in ('T20', 'hist30'):
    ARMS[f'C_{_k}_neon_imp0'] = ARMS[f'C_{_k}'] + POOL2 + NEON + IMP
    ARMS[f'ta_{_k}_neon_imp0'] = ARMS[f'C_{_k}'] + POOL2 + TA + NEON + IMP
    REF[f'ta_{_k}_neon_imp0'] = f'C_{_k}_neon_imp0'
    BATCH_NEONLOW += [f'C_{_k}_neon_imp0', f'ta_{_k}_neon_imp0']
NEONLOW_OUT = REPO / 'results' / 'v3_rerun' / 'neon_low_v1' / 'gpu'
# 2026-12-11: bring Cahaba (set A) and the NEON lakes to the same coverage as GA/Ohio/Mendota.
# (1) Cahaba 5 % and last-30-days, with/without target aug; (2) every Table 11 ablation arm, run once for
# Cahaba+LIRO+PRPO together (fine-tuning reseeds per target, so co-running targets does not change results;
# verified by chk_C_satcap_cahaba_setA_imp0_only, max |diff| 0.0). Ablation flags are copied from the pool2 arms.
CAH_SETA = ' --extra-targets Cahaba --cahaba-panel v2 --target-stations Cahaba=02423130,02423160,02423496,02423555,02423647'
ALLT = (' --extra-targets Cahaba,LIRO,PRPO --cahaba-panel v2 --target-stations Cahaba=02423130,02423160,02423496,02423555,02423647'
        ' --only-targets Cahaba,LIRO,PRPO')
BATCH_ALLT = []
for _k in ('T05', 'hist30'):
    ARMS[f'C_{_k}_cahaba_setA_imp0'] = ARMS[f'C_{_k}'] + POOL2 + CAH_SETA + IMP + ' --only-targets Cahaba'
    ARMS[f'ta_{_k}_cahaba_setA_imp0_bf'] = ARMS[f'C_{_k}'] + POOL2 + TA + CAH_SETA + IMP + ' --only-targets Cahaba'
    REF[f'ta_{_k}_cahaba_setA_imp0_bf'] = f'C_{_k}_cahaba_setA_imp0'
    BATCH_ALLT += [f'C_{_k}_cahaba_setA_imp0', f'ta_{_k}_cahaba_setA_imp0_bf']
_ABL = ['C_T05_pool2_rawtarget_imp0', 'C_satcap_pool2_zeroshot_imp0', 'C_T20_pool2_notransfer_imp0',
        'C_T05_pool2_notransfer_imp0', 'C_T20_nolake_imp0', 'ta_T20_nolake_imp0', 'C_T20_noriver_imp0',
        'ta_satcap_pool2_physoff_imp0', 'ta_T05_pool2_physoff_imp0', 'ta_T05_pool2_sat_only_imp0',
        'ta_T05_pool2_fd_only_imp0', 'ta_T05_pool2_lam0.1_imp0', 'ta_T05_pool2_lam0.5_imp0', 'ta_T05_pool2_lam2_imp0',
        'ta_satcap_pool2_filmoff_imp0', 'ta_T05_pool2_filmoff_imp0', 'ta_T05_pool2_smoteoff_imp0',
        'ta_T05_pool2_K1_imp0', 'ta_T05_pool2_K4_imp0']
for _a in _ABL:
    assert ARMS[_a].endswith(IMP), _a
    ARMS[_a + '_allt'] = ARMS[_a][:-len(IMP)] + ALLT + IMP
    BATCH_ALLT.append(_a + '_allt')
ALLT_OUT = REPO / 'results' / 'v3_rerun' / 'alltargets_v1' / 'gpu'
BATCH_2026_11_10B = ['B_balanced', 'B_balanced_no_transfer']
BATCH_2026_11_10C = ['C_satcap', 'S_fd_only']
BATCH_2026_11_10D = ['C_no_transfer', 'C_T60', 'C_T60_no_transfer', 'C_T20', 'C_T20_no_transfer', 'C_T05', 'C_T05_no_transfer']
BATCH_2026_11_20 = ['C_satcap_lst', 'C_zero_shot', 'C_hist30', 'C_hist90']
BATCH_MSAUG = ['aug_temporal', 'aug_spatial', 'aug_both', 'diel_features', 'diel_features_aug_both', 'components_input']
MSAUG_OUT = REPO / 'results' / 'v3_rerun' / 'msaug_v1' / 'gpu'
COLDSTART = {'zero_shot': '--zero-shot', 'hist30': '--target-history-days 30', 'hist90': '--target-history-days 90', 'full': ''}


def add_coldstart_arms(best):
    """Cold-start grid with the best augmentation arm (chosen after BATCH_MSAUG): {zero-shot, 30 d, 90 d,
    full} x best. The no-augmentation side of the grid is the 2026-11-20 batch (C_zero_shot, C_hist30,
    C_hist90) + C_satcap; 'full' with augmentation is the best arm itself (rerun here only if absent)."""
    names = []
    for k, flag in COLDSTART.items():
        name = f'{best}_{k}' if flag else best
        ARMS[name] = (ARMS[best] + ' ' + flag).strip()
        REF[name] = {'zero_shot': 'C_zero_shot', 'hist30': 'C_hist30', 'hist90': 'C_hist90'}.get(k, 'C_satcap')
        names.append(name)
    return names
BATCH_COLDSTART = []  # filled by add_coldstart_arms(--best-aug)
LAB_OUT_2026_11_20 = REPO / 'results' / 'lab_pc_2026-11-20' / 'gpu'
LEGACY_OUT = REPO / 'results' / 'v3_rerun' / 'local_gpu'
# 2026-11-20 batch: C_satcap reference runs (lab GPU, 2026-11-10), read only
REF_IN_2026_11_20 = REPO / 'results' / 'lab_pc_2026-11-20' / 'inputs' / 'lab-gpu-results_76a7f4e'
# inputs the runs read; the batch refuses to start if any is missing or 0 bytes (OneDrive not synced)
REQUIRED = ['model_v3/run.py', 'model_v3/data.py', 'model_v3/model.py', 'model_v3/losses.py',
            'model_v3/assets/GA_link_mtx_phy.xlsx',
            'data/all_wq_v3/ME_LF_wq_v3.csv', 'data/all_wq_v3/ME_HF_wq_v3.csv', 'data/all_wq_v3/ME_HF_wq_v3_lst.csv',
            'data/all_wq_v3/GA_stations_daily_wq_v3.csv', 'data/all_wq_v3/Ohio_wq_v3.csv',
            'data/all_wq_v3/Tolo_1997_2004_wq_v3.csv', 'data/all_wq_v3/site_descriptors_v3.csv',
            'data/pretrain_pool_v1/site_descriptors_pool_v1_arch.csv', 'data/pretrain_pool_v1/harmonized/_descriptors.csv']
BATCH_2026_11_10 = ['A_control_gs', 'P1_absolute_target', 'P2_no_physics', 'T60', 'T60_no_transfer',
                    'T20', 'T20_no_transfer', 'T05', 'T05_no_transfer']


def run_one(arm, seed, gpu):
    stem = f'abl_{arm}_s{seed}'
    done = OUT / f'{stem}.done'
    if done.exists():
        return f'skip {stem}'
    log = OUT / f'{stem}.log'
    env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTHONUNBUFFERED='1')
    t0 = time.time()
    with open(log, 'w') as fh:
        extra = ['--out-dir', str(OUT)] if OUT != LEGACY_OUT else []
        subprocess.run([sys.executable, '-u', 'model_v3/run.py', *f'{BASE} {ARMS[arm]}'.split(),
                        '--seed', str(seed), '--out-name', f'{stem}.csv', *extra],
                       cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT)
    txt = log.read_text(errors='replace')
    if 'Device: cuda' not in txt:
        return f'FAIL {stem}: ran on CPU, see {log}'
    if 'Traceback' in txt:
        return f'FAIL {stem}: crashed, see {log}'
    _only = re.search(r'--only-targets (\S+)', ARMS[arm])   # 2026-12-11: check only the targets the run fine-tunes
    _req = tuple(_only.group(1).split(',')) if _only else (
        (('Mendota',) if 'lakebed' in arm else ('Mendota', 'GA', 'Ohio')) + (('Cahaba',) if 'cahaba' in arm.lower() else ()))
    for t in _req:
        if not re.search(t + r'\s+DO\s+H=14d:\s+R2=', txt):
            return f'FAIL {stem}: no {t} result, see {log}'
    for f in [*(REPO / 'results/v3_rerun/preds').glob(f'{stem}_*.csv'), REPO / f'results/v3_rerun/{stem}.csv',
              *(REPO / 'results/v3_rerun/gapstress').glob(f'{stem}_*.csv.gz')] if OUT == LEGACY_OUT else []:
        if f.exists():
            shutil.copy(f, OUT)
    done.write_text(gpu)
    return f'done {stem} in {(time.time() - t0) / 60:.1f} min'


def summarize():
    pat = re.compile(r'(Mendota|GA|Ohio|Cahaba)\s+DO\s+H=(\d+)d:\s+R2=([-\d.]+)\s+RMSE=([-\d.]+)\s+N=(\d+)')
    rows, gpus = [], {}
    dones = list(OUT.glob('abl_*.done'))
    if OUT != LEGACY_OUT:   # reference arms come from earlier lab batches, read only
        own = {f.name for f in dones}
        refs = {REF.get(a, 'A_control') for a in ARMS}
        for src in (REF_IN_2026_11_20, LAB_OUT_2026_11_20, POOL2_OUT, IMP0_OUT):   # POOL2_OUT: *_pool2 references for har / loto / cahaba, read only
            new = [f for f in src.glob('abl_*.done') if f.name not in own
                   and re.search(r'abl_(.+)_s\d+\.done', f.name)[1] in refs]
            dones += new
            own |= {f.name for f in new}
    for f in dones:
        arm, seed = re.search(r'abl_(.+)_s(\d+)\.done', f.name).groups()
        gpus.setdefault(f.read_text().strip(), set()).add(arm)
        for ln in f.with_suffix('.log').read_text(errors='replace').splitlines():
            m = pat.search(ln)
            if m:
                rows.append(dict(arm=arm, seed=int(seed), target=m[1], H=int(m[2]), R2=float(m[3]),
                                 RMSE=float(m[4]), N=int(m[5])))
    if not rows:
        print('No finished runs yet.')
        return
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'ablation_by_seed.csv', index=False)
    print('Seeds finished:', df.groupby('arm').seed.nunique().to_dict())
    print('GPUs used:', gpus)
    if len(gpus) > 1:
        print('WARNING: more than one GPU type. Do not compare arms across GPU types.')
    # decision rule: mean gap > larger seed sd, on seeds finished by both arms
    out = []
    for arm in sorted(set(df.arm) - {'A_control'}):
        ref = REF.get(arm, 'A_control')
        ctrl = df[df.arm == ref]
        cur = df[df.arm == arm]
        both = set(cur.seed) & set(ctrl.seed)
        if len(both) < 2:
            continue
        for (t, h), a in ctrl[ctrl.seed.isin(both)].groupby(['target', 'H']):
            b = cur[cur.seed.isin(both) & (cur.target == t) & (cur.H == h)]
            if b.empty:
                continue
            gap = a.R2.mean() - b.R2.mean()
            sd = max(a.R2.std(), b.R2.std())
            out.append(dict(arm=arm, ref=ref, target=t, H=h, seeds=len(both), R2_ref=round(a.R2.mean(), 3),
                            R2_arm=round(b.R2.mean(), 3), ref_minus_arm=round(gap, 3), max_sd=round(sd, 3),
                            verdict='tie' if abs(gap) <= sd else 'ref better' if gap > 0 else 'arm better'))
    if out:
        res = pd.DataFrame(out)
        res.to_csv(OUT / 'ablation_decisions.csv', index=False)
        print(res.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='+', default=list(ARMS), choices=list(ARMS))
    ap.add_argument('--batch', choices=['2026-11-10', '2026-11-10b', '2026-11-10c', '2026-11-10d', '2026-11-20', 'msaug', 'coldstart', 'lowdata', 'spatial', 'pool2', 'har', 'loto', 'cahaba', 'algo', 'imp0', 'cahaba0', 'rest0', 'lam0', 'fixneon', 'neonyr', 'neonlow', 'allt'],
                    help='run a named batch of arms instead of --arms')
    ap.add_argument('--best-aug', choices=BATCH_MSAUG, help='--batch coldstart: augmentation arm to cross with the cold-start settings')
    ap.add_argument('--jobs', type=int, default=3, help='runs at once on the GPU')
    ap.add_argument('--summary-only', action='store_true')
    args = ap.parse_args()
    global OUT
    if args.batch == 'coldstart':
        if not args.best_aug:
            sys.exit('--batch coldstart needs --best-aug <arm>')
        BATCH_COLDSTART[:] = add_coldstart_arms(args.best_aug)
    if args.batch in ('msaug', 'coldstart', 'lowdata', 'pool2', 'har', 'loto', 'cahaba', 'algo', 'imp0', 'cahaba0', 'rest0', 'lam0', 'fixneon', 'neonyr', 'neonlow', 'allt'):
        OUT = {'pool2': POOL2_OUT, 'har': HAR_OUT, 'loto': LOTO_OUT, 'cahaba': CAHABA_OUT, 'algo': ALGO_OUT, 'imp0': IMP0_OUT, 'cahaba0': FINAL_OUT, 'rest0': FINAL_OUT, 'lam0': FINAL_OUT, 'fixneon': FIX_OUT, 'neonyr': NEONY_OUT, 'neonlow': NEONLOW_OUT, 'allt': ALLT_OUT}.get(args.batch, MSAUG_OUT)
        extra = ['model_v3/msaug.py', 'model_v3/haraug.py', 'data/pretrain_pool_v1/harmonized/_descriptors.csv']
        if args.batch in ('loto', 'rest0', 'allt'):
            extra += [f'data/pretrain_pool_v2_{t}/harmonized/_descriptors.csv' for t in ('nolake', 'noriver')]
        if args.batch in ('pool2', 'har', 'cahaba', 'algo', 'imp0', 'cahaba0', 'rest0', 'lam0', 'fixneon', 'neonyr', 'neonlow', 'allt'):
            extra += ['data/pretrain_pool_v2_rivers/harmonized/_descriptors.csv']
        if args.batch in ('cahaba', 'algo', 'cahaba0', 'fixneon', 'allt'):
            extra += ['data/cahaba_v2/Cahaba_wq_v3.csv']
        if args.batch in ('fixneon', 'neonlow', 'allt'):
            extra += ['data/neon_v1/LIRO_wq.csv', 'data/neon_v1/PRPO_wq.csv']
        if args.batch == 'neonyr':
            extra += [f'data/{v}/{s}_wq.csv' for v in ('neon_v2', 'neon_v3') for s in ('LIRO', 'PRPO')]
        extra += [f'data/diel_features_v1/{k}.csv' for k in ('GA', 'Ohio', 'Mendota', 'nerrs_gtmfmwq', 'lakebed_SP')]
        bad = [p for p in REQUIRED + extra if not (REPO / p).is_file() or (REPO / p).stat().st_size == 0]
        if bad:
            sys.exit('Refusing to start: missing or empty input (OneDrive not synced?):\n  ' + '\n  '.join(bad))
    if args.batch == '2026-11-20':
        OUT = LAB_OUT_2026_11_20
        bad = [p for p in REQUIRED if not (REPO / p).is_file() or (REPO / p).stat().st_size == 0]
        pool = REPO / 'data/pretrain_pool_v1/harmonized'
        bad += [str(p) for p in pool.glob('*.csv') if p.stat().st_size == 0]
        if bad:
            sys.exit('Refusing to start: missing or empty input (OneDrive not synced?):\n  ' + '\n  '.join(bad))
        if len(list(REF_IN_2026_11_20.glob('abl_C_satcap_s*.done'))) < 5:
            sys.exit(f'Refusing to start: C_satcap reference runs missing in {REF_IN_2026_11_20} (OneDrive not synced?)')
    if args.batch == 'spatial':
        OUT = SPATIAL_OUT
        bad = [p for p in REQUIRED if not (REPO / p).is_file() or (REPO / p).stat().st_size == 0]
        if bad:
            sys.exit('Refusing to start: missing or empty input (OneDrive not synced?):\n  ' + '\n  '.join(bad))
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.summary_only:
        import torch
        assert torch.cuda.is_available(), 'No CUDA. Install a CUDA build of torch (cu128 or newer for RTX 50xx).'
        gpu = torch.cuda.get_device_name(0)
        print('GPU:', gpu)
        arms = {'2026-11-10': BATCH_2026_11_10, '2026-11-10b': BATCH_2026_11_10B, '2026-11-10c': BATCH_2026_11_10C, '2026-11-10d': BATCH_2026_11_10D,
                '2026-11-20': BATCH_2026_11_20, 'msaug': BATCH_MSAUG, 'coldstart': BATCH_COLDSTART,
                'lowdata': BATCH_LOWDATA, 'spatial': BATCH_SPATIAL, 'pool2': BATCH_POOL2, 'har': BATCH_HAR, 'loto': BATCH_LOTO, 'cahaba': BATCH_CAHABA, 'algo': BATCH_ALGO, 'imp0': BATCH_IMP0, 'cahaba0': BATCH_CAH0, 'rest0': BATCH_REST0, 'lam0': BATCH_LAM0, 'fixneon': BATCH_FIX, 'neonyr': BATCH_NEONY, 'neonlow': BATCH_NEONLOW, 'allt': BATCH_ALLT}[args.batch] if args.batch else args.arms
        if 'A_control' in arms:   # control finishes before any arm starts
            arms = [a for a in arms if a != 'A_control']
            with ThreadPoolExecutor(args.jobs) as ex:
                for msg in ex.map(lambda s: run_one('A_control', s, gpu), SEEDS):
                    print(msg, flush=True)
        with ThreadPoolExecutor(args.jobs) as ex:
            for msg in ex.map(lambda p: run_one(*p, gpu), [(a, s) for a in arms for s in SEEDS]):
                print(msg, flush=True)
    summarize()


if __name__ == '__main__':
    main()
