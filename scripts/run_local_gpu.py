"""Run the protocol-v1 ablation arms on a local GPU (lab RTX 5070), N runs at a time.

Same flags and seeds as colab_experiments_2026-11-05/make_notebooks.py. Control runs
first; every other arm is compared only against the control from this same GPU.

    python scripts/run_local_gpu.py                       # control, then all arms, 3 at a time
    python scripts/run_local_gpu.py --arms A_control E2_physics_off --jobs 2
    python scripts/run_local_gpu.py --summary-only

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
for k, keep in (('60', '0.6'), ('20', '0.2'), ('05', '0.05')):
    ARMS[f'C_T{k}'] = f'--spatial off --lambda adaptive --sat-cap 0.99 --target-keep {keep}'
    ARMS[f'C_T{k}_no_transfer'] = ARMS[f'C_T{k}'] + ' --no-transfer'
# reference arm each arm is compared with; default A_control
REF = {'C_no_transfer': 'C_satcap', 'C_T60': 'C_satcap', 'C_T20': 'C_satcap', 'C_T05': 'C_satcap', 'C_T60_no_transfer': 'C_T60', 'C_T20_no_transfer': 'C_T20',
       'C_T05_no_transfer': 'C_T05', 'B_balanced_no_transfer': 'B_balanced', 'T60_no_transfer': 'T60', 'T20_no_transfer': 'T20', 'T05_no_transfer': 'T05'}
BATCH_2026_11_10B = ['B_balanced', 'B_balanced_no_transfer']
BATCH_2026_11_10C = ['C_satcap', 'S_fd_only']
BATCH_2026_11_10D = ['C_no_transfer', 'C_T60', 'C_T60_no_transfer', 'C_T20', 'C_T20_no_transfer', 'C_T05', 'C_T05_no_transfer']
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
        subprocess.run([sys.executable, '-u', 'model_v3/run.py', *f'{BASE} {ARMS[arm]}'.split(),
                        '--seed', str(seed), '--out-name', f'{stem}.csv'],
                       cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT)
    txt = log.read_text(errors='replace')
    if 'Device: cuda' not in txt:
        return f'FAIL {stem}: ran on CPU, see {log}'
    if 'Traceback' in txt:
        return f'FAIL {stem}: crashed, see {log}'
    for t in ('Mendota', 'GA', 'Ohio') + (('Cahaba',) if 'Cahaba' in arm else ()):
        if not re.search(t + r'\s+DO\s+H=14d:\s+R2=', txt):
            return f'FAIL {stem}: no {t} result, see {log}'
    for f in [*(REPO / 'results/v3_rerun/preds').glob(f'{stem}_*.csv'), REPO / f'results/v3_rerun/{stem}.csv',
              *(REPO / 'results/v3_rerun/gapstress').glob(f'{stem}_*.csv.gz')]:
        if f.exists():
            shutil.copy(f, OUT)
    done.write_text(gpu)
    return f'done {stem} in {(time.time() - t0) / 60:.1f} min'


def summarize():
    pat = re.compile(r'(Mendota|GA|Ohio|Cahaba)\s+DO\s+H=(\d+)d:\s+R2=([-\d.]+)\s+RMSE=([-\d.]+)\s+N=(\d+)')
    rows, gpus = [], {}
    for f in OUT.glob('abl_*.done'):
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
    ap.add_argument('--batch', choices=['2026-11-10', '2026-11-10b', '2026-11-10c', '2026-11-10d'], help='run a named batch of arms instead of --arms')
    ap.add_argument('--jobs', type=int, default=3, help='runs at once on the GPU')
    ap.add_argument('--summary-only', action='store_true')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.summary_only:
        import torch
        assert torch.cuda.is_available(), 'No CUDA. Install a CUDA build of torch (cu128 or newer for RTX 50xx).'
        gpu = torch.cuda.get_device_name(0)
        print('GPU:', gpu)
        arms = {'2026-11-10': BATCH_2026_11_10, '2026-11-10b': BATCH_2026_11_10B, '2026-11-10c': BATCH_2026_11_10C, '2026-11-10d': BATCH_2026_11_10D}[args.batch] if args.batch else args.arms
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
