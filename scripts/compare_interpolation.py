"""Does the limited-data result hold without input interpolation? Old (--impute linear) vs new (--impute none).

Saved predictions only. Per configuration, target, horizon (7, 14): metric per seed, mean over the seeds available in BOTH
(so a partial batch is compared like for like). Metrics from metrics.met (RMSE, MAE, R2 = r^2, NSE, KGE).
Also: does "with augmentation" still beat "without" (NSE and RMSE), old vs new?
Output: results/v3_rerun/imp0_v1/IMP0_COMPARISON.md + imp0_comparison.csv
"""
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
import metrics as M  # noqa: E402

NEW = REPO / 'results/v3_rerun/imp0_v1/gpu/preds'
HAR = REPO / 'results/v3_rerun/haraug_v1/gpu/preds'       # with --impute linear, target augmentation
P2 = REPO / 'results/v3_rerun/pool2_rivers_v1/gpu/preds'   # with --impute linear, no augmentation
SEEDS = [1337, 42, 123, 7, 2024]
REG = [('5 % of training data', 'T05'), ('All training data', 'satcap'), ('20 % of training data', 'T20'),
       ('Last 30 days only', 'hist30')]


def load(d, arm, tgt, seeds):
    out = []
    for s in seeds:
        f = Path(d) / f'abl_{arm}_s{s}_{tgt}.csv'
        x = pd.read_csv(f, dtype={'station': str}).dropna(subset=['do_obs', 'do_pred'])
        if tgt == 'Ohio':
            x = x[x.station.str.lstrip('0') != M.OHIO_NO_TRAIN]
        out.append(x)
    return out


def main():
    rows = []
    for lab, k in REG:
        for tgt in ['Mendota', 'GA', 'Ohio']:
            arms = {'Without augmentation': (P2, f'C_{k}_pool2'), 'With augmentation': (HAR, f'ta_{k}_pool2')}
            seeds = [s for s in SEEDS if all((NEW / f'abl_{a}_imp0_s{s}_{tgt}.csv').exists() for _, a in arms.values())]
            if not seeds:
                continue
            for mod, (old_dir, a) in arms.items():
                old, new = load(old_dir, a, tgt, seeds), load(NEW, f'{a}_imp0', tgt, seeds)
                for h in [7, 14]:
                    mo = pd.DataFrame([M.met(f[f.H == h].do_obs, f[f.H == h].do_pred) for f in old]).mean()
                    mn = pd.DataFrame([M.met(f[f.H == h].do_obs, f[f.H == h].do_pred) for f in new]).mean()
                    for m in ['RMSE', 'MAE', 'R2', 'NSE', 'KGE']:
                        rows.append(dict(regime=lab, target=tgt, model=mod, H=h, metric=m, seeds=len(seeds),
                                         old_linear=mo[m], new_none=mn[m], change=mn[m] - mo[m]))
    r = pd.DataFrame(rows)
    out = REPO / 'results/v3_rerun/imp0_v1'
    out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / 'imp0_comparison.csv', index=False)
    lines = ['# Limited-data results with --impute linear (old) vs --impute none (new) (scripts/compare_interpolation.py)', '',
             'Mean over the seeds present in both. "Holds" = with augmentation still better than without (NSE higher, RMSE lower).', '',
             '| training data | target | H | NSE without (old / new) | NSE with (old / new) | RMSE without (old / new) | RMSE with (old / new) | NSE win old | NSE win new | RMSE win old | RMSE win new | seeds |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for (lab, tgt, h), g in r.groupby(['regime', 'target', 'H'], sort=False):
        v = {(x.model, x.metric): (x.old_linear, x.new_none) for x in g.itertuples()}
        nw, nn = v[('Without augmentation', 'NSE')], v[('With augmentation', 'NSE')]
        rw, rn = v[('Without augmentation', 'RMSE')], v[('With augmentation', 'RMSE')]
        win = lambda a, b, hi: 'yes' if (a > b if hi else a < b) else 'no'  # noqa: E731
        lines.append(f'| {lab} | {tgt} | {h} | {nw[0]:.3f} / {nw[1]:.3f} | {nn[0]:.3f} / {nn[1]:.3f} | '
                     f'{rw[0]:.3f} / {rw[1]:.3f} | {rn[0]:.3f} / {rn[1]:.3f} | {win(nn[0], nw[0], True)} | '
                     f'{win(nn[1], nw[1], True)} | {win(rn[0], rw[0], False)} | {win(rn[1], rw[1], False)} | {g.seeds.iloc[0]} |')
    (out / 'IMP0_COMPARISON.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
