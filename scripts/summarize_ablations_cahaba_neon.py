"""Ablation results for Cahaba (set A), LIRO and PRPO (batch allt in scripts/run_local_gpu.py).

Each configuration <base>_allt is the same ablation as the GA/Ohio/Mendota configuration <base> (scripts/run_local_gpu.py), run on the
three new targets. Its reference is that target's own baseline in the same regime and augmentation setting:
  Cahaba: C_<reg>_cahaba_setA_imp0  /  ta_<reg>_cahaba_setA_imp0_bf   (ta = with target augmentation, river donor cell)
  NEON  : C_<reg>_neon_imp0         /  ta_<reg>_neon_imp0
<reg> in {satcap (all data), T20, T05}. Metrics per seed with metrics.met, mean +/- sd over 5 seeds.
Decision as in summarize_ablations.py: |RMSE gap| > larger seed sd -> gain/loss, else tie.
Output: results/v3_rerun/alltargets_v1/rest_summary_allt.csv
"""
import sys, re
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
sys.argv = sys.argv[:1]
import metrics as M  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ALLT = REPO / 'results/v3_rerun/alltargets_v1/gpu/preds'
DIRS = [ALLT] + sorted(p for p in (REPO / 'results/v3_rerun').glob('*/gpu/preds') if p != ALLT)


def frames(arm, t):
    for d in DIRS:
        fs = sorted(d.glob(f'abl_{arm}_s*_{t}.csv'))
        fs = [f for f in fs if re.fullmatch(rf'abl_{re.escape(arm)}_s\d+_{t}\.csv', f.name)]
        if len(fs) == 5:
            return [pd.read_csv(f).dropna(subset=['do_obs', 'do_pred']) for f in fs], d
    return None, None


def ref_for(arm, t):
    m = re.match(r'(C|ta)_(satcap|T20|T05)_', arm)
    aug, reg = m[1], m[2]
    if arm.startswith('ta_T20_nolake'):   # GA/Ohio/Mendota convention: ta_T20_nolake vs ta_T20 full pool
        aug = 'ta'
    if t == 'Cahaba':
        return f'{aug}_{reg}_cahaba_setA_imp0' + ('_bf' if aug == 'ta' else '')
    return f'{aug}_{reg}_neon_imp0'


arms = sorted({re.match(r'abl_(.+_allt)_s\d+_', f.name)[1] for f in ALLT.glob('abl_*_allt_s*.csv')})
rows, miss = [], []
for a in arms:
    for t in ['Cahaba', 'LIRO', 'PRPO']:
        ref = ref_for(a, t)
        fa, _ = frames(a, t); fr, dref = frames(ref, t)
        if fa is None or fr is None:
            miss.append((a, t, ref)); continue
        for h in sorted(set(fa[0].H)):
            ma = pd.DataFrame([M.met(f[f.H == h].do_obs, f[f.H == h].do_pred) for f in fa])
            mr = pd.DataFrame([M.met(f[f.H == h].do_obs, f[f.H == h].do_pred) for f in fr])
            r = dict(arm=a.replace('_allt', ''), ref=ref, ref_dir=str(dref.relative_to(REPO)), target=t, H=h)
            for k in ['RMSE', 'MAE', 'R2', 'NSE', 'KGE']:
                r[f'{k}_ref'] = round(mr[k].mean(), 3); r[f'{k}_arm'] = round(ma[k].mean(), 3)
                r[f'{k}_sd_ref'] = round(mr[k].std(ddof=1), 3); r[f'{k}_sd_arm'] = round(ma[k].std(ddof=1), 3)
            g = mr.RMSE.mean() - ma.RMSE.mean()
            r['decision'] = ('gain' if g > 0 else 'loss') if abs(g) > max(mr.RMSE.std(ddof=1), ma.RMSE.std(ddof=1)) else 'tie'
            rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(REPO / 'results/v3_rerun/alltargets_v1/rest_summary_allt.csv', index=False)
print(df[df.H == 14][['arm', 'target', 'RMSE_ref', 'RMSE_arm', 'NSE_ref', 'NSE_arm', 'decision']].to_string(index=False))
print('missing refs:', miss)
