"""Summarize the ablations (runs without input interpolation) against their references, from saved predictions.

Metrics per seed via metrics.met (RMSE mg/L, MAE, R2, NSE, KGE),
then mean +/- sd over the 5 seeds. Decision: |mean gap| > larger seed sd
(RMSE and NSE each). Reference configurations are looked up in every results/v3_rerun/*/gpu/preds dir.
"""
import sys, re
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
sys.argv = sys.argv[:1]
import metrics as M  # noqa: E402
import run_local_gpu as G

REPO = Path(__file__).resolve().parents[1]
FINAL = REPO / 'results/v3_rerun/final_imp0/gpu/preds'
DIRS = [FINAL] + sorted(p for p in (REPO / 'results/v3_rerun').glob('*/gpu/preds') if p != FINAL)
TARGETS = ['GA', 'Ohio', 'Mendota', 'Cahaba']


def frames(arm, t):
    for d in DIRS:
        fs = sorted(d.glob(f'abl_{arm}_s*_{t}.csv'))
        if len(fs) == 5:
            out = []
            for f in fs:
                x = pd.read_csv(f, dtype={'station': str})
                if 'do_obs' not in x: return None, None
                x = x.dropna(subset=['do_obs', 'do_pred'])
                if t == 'Ohio':
                    x = x[x.station.str.lstrip('0') != M.OHIO_NO_TRAIN]
                out.append(x)
            return out, d
    return None, None


def stats(fr, h):
    m = pd.DataFrame([M.met(f[f.H == h].do_obs, f[f.H == h].do_pred) for f in fr])
    return m.mean(), m.std(ddof=1)


arms = sorted({re.match(r'abl_(.+)_s\d+_', f.name)[1] for f in FINAL.glob('abl_*.csv')})
rows = []
for a in arms:
    ref = G.REF.get(a)
    if ref is None or 'cahaba' in a:
        continue
    for t in TARGETS:
        fa, _ = frames(a, t); fr, dref = frames(ref, t)
        if fa is None or fr is None:
            continue
        for h in sorted(set(fa[0].H)):
            ma, sa = stats(fa, h); mr, sr = stats(fr, h)
            r = dict(arm=a, ref=ref, ref_dir=str(dref.relative_to(REPO)), target=t, H=h)
            for k in ['RMSE', 'MAE', 'R2', 'NSE', 'KGE']:
                r[f'{k}_ref'] = round(mr[k], 3); r[f'{k}_arm'] = round(ma[k], 3)
                r[f'{k}_sd_ref'] = round(sr[k], 3); r[f'{k}_sd_arm'] = round(sa[k], 3)
            g = mr['RMSE'] - ma['RMSE']
            r['decision'] = ('gain' if g > 0 else 'loss') if abs(g) > max(sr['RMSE'], sa['RMSE']) else 'tie'
            rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(REPO / 'results/v3_rerun/final_imp0/rest_summary.csv', index=False)
print(df[['arm', 'target', 'H', 'RMSE_ref', 'RMSE_arm', 'RMSE_sd_ref', 'RMSE_sd_arm', 'NSE_ref', 'NSE_arm', 'KGE_ref', 'KGE_arm', 'decision']].to_string(index=False))
missing = [a for a in arms if 'cahaba' not in a and a not in set(df.arm)]
print('configurations with no reference found:', missing)
