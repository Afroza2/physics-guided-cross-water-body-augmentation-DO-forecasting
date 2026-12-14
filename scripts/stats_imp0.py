"""Bootstrap CIs on the no-interpolation (--impute none) runs. No training; saved predictions only.

Same method as scripts/stats_main.py (moving-block bootstrap over forecast-origin days, block 14 d,
B = 2000, rng seed 0, paired days, metric = mean over 5 seeds per resample); its functions are imported.

Comparisons (aug ON = ta_*, aug OFF = C_*):
  1. Mendota, LakeBeD-US-matched protocol, H 1-14 pooled, ON vs OFF + our RMSE CI vs published 1.40 mg/L
     (final_imp0 *_satcap_lakebed_imp0). Also per-horizon point metrics for Table 3.
  0. GA vs PGSTNN and GA aug ON vs OFF, per H, on the shared PGSTNN cells (Table 2 / Table 6), with
     imp0_v1 ta_satcap_pool2_imp0 / C_satcap_pool2_imp0 replacing the haraug_v1 / pool2_rivers_v1 runs
     (those used linear input interpolation). PGSTNN frames unchanged (compare_pgstnn_algo).
  2. Table 5 limited data, per target x regime x H in {7, 14}: imp0_v1 *_{satcap,hist30,T20,T05}_pool2_imp0
     (GA, Ohio, Mendota) and final_imp0 *_{satcap,T20}_cahaba_setA_imp0 (Cahaba).
Ohio drops station 3145483 (no training data), as in journal_update_dec4.

Output: results/stats_imp0/STATS_IMP0.md, stats_imp0.csv, mendota_lakebed_by_h.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
from stats_main import B, BLOCK, RNG, compare, day_sums, metrics, pgstnn_frames, pistnn_frames  # noqa: E402
from compare_pgstnn_algo import CELLS, KEY, PGSTNN, read_pistnn  # noqa: E402

OUT = REPO / 'results/stats_imp0'
IMP0 = REPO / 'results/v3_rerun/imp0_v1/gpu/preds'
FINAL = REPO / 'results/v3_rerun/final_imp0/gpu/preds'
NEONLOW = REPO / 'results/v3_rerun/neon_low_v1/gpu/preds'  # NEON LIRO/PRPO at 20 % and last 30 d (2026-12-11)
ALLT = REPO / 'results/v3_rerun/alltargets_v1/gpu/preds'  # Cahaba T05/hist30 + ablations for Cahaba/LIRO/PRPO (batch allt, commit 6480514)
FIX = REPO / 'results/v3_rerun/fix_neon_v1/gpu/preds'  # Cahaba ta_ arms rerun with river body-type fix (TARGET_BODY_FALLBACK, commit 7b1a670)
OHIO_NO_TRAIN = '3145483'


def load(d, arm, t):
    fs = sorted(d.glob(f'abl_{arm}_s*_{t}.csv'))
    assert len(fs) == 5, (arm, t, len(fs))
    out = []
    for f in fs:
        x = pd.read_csv(f, parse_dates=['forecast_day'], dtype={'station': str}).dropna(subset=['do_obs', 'do_pred'])
        if t == 'Ohio':
            x = x[x.station.str.lstrip('0') != OHIO_NO_TRAIN]
        out.append(x)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG)
    rows = []
    c0 = read_pistnn(CELLS / 'abl_C_satcap_s1337_GA.csv')[KEY + ['do_obs']]
    ga_on = pistnn_frames(IMP0 / 'abl_ta_satcap_pool2_imp0_s{s}_GA.csv', c0)
    ga_off = pistnn_frames(IMP0 / 'abl_C_satcap_pool2_imp0_s{s}_GA.csv', c0)
    pgn = list(PGSTNN)[0]
    pg = pgstnn_frames(*PGSTNN[pgn], c0)
    for h in [1, 3, 5, 7, 14]:
        sel = lambda fs: [f[f.H == h] for f in fs]  # noqa: E731
        rows += compare(f'GA H{h}: algorithm vs PGSTNN', 'PISTNN (aug ON, imp0)', sel(ga_on), pgn, sel(pg), rng)
        rows += compare(f'GA H{h}: aug ON vs OFF', 'aug ON', sel(ga_on), 'aug OFF', sel(ga_off), rng)
    on, off = load(FINAL, 'ta_satcap_lakebed_imp0', 'Mendota'), load(FINAL, 'C_satcap_lakebed_imp0', 'Mendota')
    rows += compare('Mendota H1-14 pooled (LakeBeD protocol): aug ON vs OFF', 'aug ON', on, 'aug OFF', off, rng,
                    ref_rmse=1.40)
    # per-horizon point metrics (mean +/- sd over seeds) for Table 3, plus pooled seed sd
    per_h = []
    for h in sorted(set(on[0].H)) + ['pooled']:
        fr = on if h == 'pooled' else [f[f.H == h] for f in on]
        m = pd.DataFrame([{k: float(v) for k, v in metrics(day_sums(f).to_numpy().sum(0)).items()} |
                          {'MAE': float((f.do_pred - f.do_obs).abs().mean()), 'N': len(f)} for f in fr])
        per_h.append({'H': h, 'N_cells': int(m.N.iloc[0])} |
                     {f'{k}_mean': round(m[k].mean(), 3) for k in ['RMSE', 'MAE', 'NSE', 'KGE']} |
                     {f'{k}_sd': round(m[k].std(ddof=1), 3) for k in ['RMSE', 'NSE']})
    pd.DataFrame(per_h).to_csv(OUT / 'mendota_lakebed_by_h.csv', index=False)

    regimes = [('satcap', 'All training data'), ('hist30', 'Last 30 days only'), ('T20', '20 %'), ('T05', '5 %')]
    for t in ['Mendota', 'GA', 'Ohio']:
        for reg, lab in regimes:
            a_on, a_off = load(IMP0, f'ta_{reg}_pool2_imp0', t), load(IMP0, f'C_{reg}_pool2_imp0', t)
            for h in [7, 14]:
                sel = lambda fs: [f[f.H == h] for f in fs]  # noqa: E731
                rows += compare(f'T5 {t} | {lab} | H{h}', 'aug ON', sel(a_on), 'aug OFF', sel(a_off), rng)
    for reg, lab in [('satcap', 'All training data'), ('T20', '20 %')]:
        a_on = load(FIX, f'ta_{reg}_cahaba_setA_imp0_bf', 'Cahaba')
        a_off = load(FINAL, f'C_{reg}_cahaba_setA_imp0', 'Cahaba')
        for h in [7, 14]:
            sel = lambda fs: [f[f.H == h] for f in fs]  # noqa: E731
            rows += compare(f'T5 Cahaba setA | {lab} | H{h}', 'aug ON', sel(a_on), 'aug OFF', sel(a_off), rng)
    for t in ['LIRO', 'PRPO']:   # NEON, 2023 test year (added 2026-12-11)
        for reg, lab in regimes:
            nd = FIX if reg in ('satcap', 'T05') else NEONLOW
            a_on, a_off = load(nd, f'ta_{reg}_neon_imp0', t), load(nd, f'C_{reg}_neon_imp0', t)
            for h in [7, 14]:
                sel = lambda fs: [f[f.H == h] for f in fs]  # noqa: E731
                rows += compare(f'T5 {t} | {lab} | H{h}', 'aug ON', sel(a_on), 'aug OFF', sel(a_off), rng)

    for reg, lab in [('hist30', 'Last 30 days only'), ('T05', '5 %')]:   # allt batch; placed LAST so earlier rows keep their bootstrap RNG draws
        a_on = load(ALLT, f'ta_{reg}_cahaba_setA_imp0_bf', 'Cahaba')
        a_off = load(ALLT, f'C_{reg}_cahaba_setA_imp0', 'Cahaba')
        for h in [7, 14]:
            sel = lambda fs: [f[f.H == h] for f in fs]  # noqa: E731
            rows += compare(f'T5 Cahaba setA | {lab} | H{h}', 'aug ON', sel(a_on), 'aug OFF', sel(a_off), rng)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / 'stats_imp0.csv', index=False)
    f = lambda v: f'{v:.3f}'  # noqa: E731
    lines = ['# Bootstrap CIs, no-interpolation runs (generated by scripts/stats_imp0.py)', '',
             f'Moving-block bootstrap over origin days, block {BLOCK} d, B={B}, rng seed {RNG}, paired days, metric = '
             'mean over 5 seeds (1337, 42, 123, 7, 2024) per resample. 95 % percentile CIs. p = two-sided bootstrap p '
             'for A - B. RMSE in mg/L. A = aug ON, B = aug OFF.', '',
             '| comparison | metric | A (95 % CI) | B (95 % CI) | A - B (95 % CI) | p |', '|---|---|---|---|---|---|']
    for _, x in r.iterrows():
        lines.append(f'| {x.comparison} | {x.metric} | {f(x.A_point)} ({f(x.A_lo)}, {f(x.A_hi)}) | {f(x.B_point)} '
                     f'({f(x.B_lo)}, {f(x.B_hi)}) | {f(x.diff_point)} ({f(x.diff_lo)}, {f(x.diff_hi)}) | {x.p_boot:.4f} |')
    mr = r[(r.comparison.str.startswith('Mendota')) & (r.metric == 'RMSE')].iloc[0]
    lines += ['', f'Mendota vs LakeBeD-US published RMSE 1.40 mg/L (one-sample, not paired): our RMSE 95 % CI '
              f'({f(mr.A_lo)}, {f(mr.A_hi)}); share of resamples below 1.40 = {mr.share_A_below_ref:.4f}.', '',
              '## Mendota LakeBeD protocol, aug ON, per horizon (mean / sd over 5 seeds)', '',
              pd.DataFrame(per_h).to_string(index=False)]
    (OUT / 'STATS_IMP0.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
