"""Uncertainty and paired significance for the main-result comparisons (no training; saved predictions only).

Method: moving-block bootstrap over forecast-origin days (block = 14 days, so overlapping 1..14-day horizons and
day-to-day autocorrelation stay inside blocks), B = 2000, rng seed 0. Each resample draws the SAME days for both
models (paired). Within a resample each model's metric is computed per training seed and averaged over seeds
(= the 'mean over seeds' reported in the tables). Reported: point estimate, 95 % percentile CI of each model's
metric and of the difference A - B, and a two-sided bootstrap p (2 x share of resamples where the difference
crosses 0). Metrics: RMSE (mg/L), R2 = NSE, KGE (Gupta 2009), from day-level sufficient statistics.

Comparisons:
  1. GA, our model with target augmentation vs PGSTNN 500 ep best-val (fair), per H, on the 43,473 shared cells.
  2. GA, target augmentation on vs off, same cells.
  3. Mendota, LakeBeD-US protocol, on vs off, H 1-14 pooled; plus our RMSE CI vs LakeBeD's 1.40 mg/L.

Output: results/stats_main/STATS_MAIN.md, stats_main.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
from compare_pgstnn import CELLS, KEY, PG_SEEDS, PGSTNN, OUR_MODEL, SEEDS, read_model_preds  # noqa: E402

OUT = REPO / 'results/stats_main'
B, BLOCK, RNG = 2000, 14, 0
STATS = ['n', 'so', 'soo', 'sp', 'spp', 'sop', 'see', 'sae']  # sae (sum |error|, for MAE) added 2026-12-11


def day_sums(df):
    """df: forecast_day, do_obs, do_pred -> per-day sufficient statistics (index = sorted day)."""
    o, p = df.do_obs.to_numpy(float), df.do_pred.to_numpy(float)
    t = pd.DataFrame({'d': df.forecast_day.to_numpy(), 'n': 1.0, 'so': o, 'soo': o * o, 'sp': p, 'spp': p * p,
                      'sop': o * p, 'see': (p - o) ** 2, 'sae': np.abs(p - o)})
    return t.groupby('d')[STATS].sum()


def metrics(S):
    """S: (..., 7) summed stats -> dict of arrays RMSE, R2, KGE."""
    n, so, soo, sp, spp, sop, see, sae = np.moveaxis(S, -1, 0)
    mo, mp = so / n, sp / n
    vo, vp = soo / n - mo ** 2, spp / n - mp ** 2
    r = (sop / n - mo * mp) / np.sqrt(vo * vp)
    kge = 1 - np.sqrt((r - 1) ** 2 + (np.sqrt(vp / vo) - 1) ** 2 + (mp / mo - 1) ** 2)
    return {'RMSE': np.sqrt(see / n), 'NSE': 1 - see / (n * vo), 'KGE': kge, 'R2': r ** 2, 'MAE': sae / n}  # R2 = squared Pearson r (added 2026-12-11)


def block_indices(ndays, rng):
    nb = int(np.ceil(ndays / BLOCK))
    starts = rng.integers(0, ndays - BLOCK + 1, size=(B, nb))
    return (starts[:, :, None] + np.arange(BLOCK)).reshape(B, -1)[:, :ndays]


def model_stat_array(per_seed_frames, days):
    """list of per-seed frames -> array (seeds, days, 7), days aligned (missing day = 0)."""
    return np.stack([day_sums(f).reindex(days, fill_value=0.0).to_numpy() for f in per_seed_frames])


def compare(label, a_name, a_frames, b_name, b_frames, rng, ref_rmse=None):
    days = np.array(sorted(set().union(*[set(f.forecast_day) for f in a_frames + b_frames])))
    A, Bm = model_stat_array(a_frames, days), model_stat_array(b_frames, days)
    idx = block_indices(len(days), rng)                       # (B, ndays)
    Ab = A[:, idx, :].sum(2)                                  # (seeds, B, 7)
    Bb = Bm[:, idx, :].sum(2)
    pa, pb = metrics(A.sum(1)), metrics(Bm.sum(1))            # point: per seed on all cells
    ma, mb = metrics(Ab), metrics(Bb)
    rows = []
    for m in ['RMSE', 'NSE', 'KGE', 'R2', 'MAE']:
        da, db = ma[m].mean(0), mb[m].mean(0)                  # mean over seeds, per resample
        d = da - db
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        row = dict(comparison=label, metric=m, A=a_name, B=b_name, N_cells=int(A[0, :, 0].sum()), n_days=len(days),
                   A_point=pa[m].mean(), A_lo=np.percentile(da, 2.5), A_hi=np.percentile(da, 97.5),
                   B_point=pb[m].mean(), B_lo=np.percentile(db, 2.5), B_hi=np.percentile(db, 97.5),
                   diff_point=pa[m].mean() - pb[m].mean(), diff_lo=np.percentile(d, 2.5),
                   diff_hi=np.percentile(d, 97.5), p_boot=p)
        if ref_rmse is not None and m == 'RMSE':
            row['share_A_below_ref'] = (da < ref_rmse).mean()
        rows.append(row)
    return rows


def pgstnn_frames(pat, key, c0):
    frames = []
    for s in PG_SEEDS:
        d = np.load(str(pat).format(s=s), allow_pickle=True)
        o, st, hs, arr = d['origins'], d['stations'], d['H'], d[key]
        long = pd.DataFrame({'forecast_day': np.repeat(pd.to_datetime(o), len(hs) * len(st)),
                             'H': np.tile(np.repeat(hs, len(st)), len(o)),
                             'station': np.tile(st.astype(int), len(o) * len(hs)), 'do_pred': arr.reshape(-1)})
        m = c0.merge(long, on=KEY, how='left')
        assert m.do_pred.notna().all()
        frames.append(m)
    return frames


def model_frames(pat, c0):
    out = []
    for s in SEEDS:
        m = c0.merge(read_model_preds(str(pat).format(s=s)).drop(columns='do_obs'), on=KEY, how='left')
        assert m.do_pred.notna().all()
        out.append(m)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG)
    rows = []
    c0 = read_model_preds(CELLS / 'abl_C_satcap_s1337_GA.csv')[KEY + ['do_obs']]
    names = list(OUR_MODEL)
    ta, off = model_frames(OUR_MODEL[names[0]], c0), model_frames(OUR_MODEL[names[1]], c0)
    pgn = list(PGSTNN)[0]
    pg = pgstnn_frames(*PGSTNN[pgn], c0)
    print(f'[stats] GA: {len(c0)} shared cells; our model 5 seeds, PGSTNN 6 seeds; B={B}, block={BLOCK} days')
    for h in [1, 3, 5, 7, 14]:
        sel = lambda fs: [f[f.H == h] for f in fs]  # noqa: E731
        rows += compare(f'GA H{h}: algorithm vs PGSTNN', 'Our model (target augmentation)', sel(ta), pgn, sel(pg), rng)
        rows += compare(f'GA H{h}: aug ON vs OFF', 'aug ON', sel(ta), 'aug OFF', sel(off), rng)
    pdir = REPO / 'results/v3_rerun/algo_v1/gpu/preds'
    me = {a: [pd.read_csv(f, parse_dates=['forecast_day']).dropna(subset=['do_obs', 'do_pred'])
              for f in sorted(pdir.glob(f'abl_{a}_s*_Mendota.csv'))] for a in ['ta_satcap_lakebed', 'C_satcap_lakebed']}
    print(f'[stats] Mendota, LakeBeD-US protocol: {len(me["ta_satcap_lakebed"])} / {len(me["C_satcap_lakebed"])} seeds')
    rows += compare('Mendota H1-14 pooled (LakeBeD protocol): aug ON vs OFF', 'aug ON', me['ta_satcap_lakebed'],
                    'aug OFF', me['C_satcap_lakebed'], rng, ref_rmse=1.40)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / 'stats_main.csv', index=False)
    f = lambda v: f'{v:.3f}'  # noqa: E731
    lines = ['# Main-result uncertainty and paired tests (generated by scripts/stats_main.py)', '',
             f'Moving-block bootstrap over origin days, block {BLOCK} d, B={B}, paired days, metric = mean over seeds '
             'per resample. 95 % percentile CIs. p = two-sided bootstrap p for the difference A - B. RMSE in mg/L.', '',
             '| comparison | metric | A (95 % CI) | B (95 % CI) | A - B (95 % CI) | p |', '|---|---|---|---|---|---|']
    for _, x in r.iterrows():
        lines.append(f'| {x.comparison} | {x.metric} | {f(x.A_point)} ({f(x.A_lo)}, {f(x.A_hi)}) | {f(x.B_point)} '
                     f'({f(x.B_lo)}, {f(x.B_hi)}) | {f(x.diff_point)} ({f(x.diff_lo)}, {f(x.diff_hi)}) | {x.p_boot:.4f} |')
    mr = r[(r.comparison.str.startswith('Mendota')) & (r.metric == 'RMSE')].iloc[0]
    lines += ['', f'Mendota vs LakeBeD-US published RMSE 1.40 mg/L (their 5-trial mean; no LakeBeD predictions exist '
              f'to pair with): our RMSE 95 % CI ({f(mr.A_lo)}, {f(mr.A_hi)}); share of resamples below 1.40 = '
              f'{mr.share_A_below_ref:.4f}. This is a one-sample comparison against a published number, not a paired test.']
    (OUT / 'STATS_MAIN.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
