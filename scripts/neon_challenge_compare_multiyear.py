"""NEON challenge comparison over three test years (2023, 2024, 2025), LIRO and PRPO, daily surface DO.

Sources
- 2023: challenge = Zenodo 11087208 scores (as in neon_challenge_compare.py); ours = fix_neon_v1 C_satcap_neon_imp0
  (targets LIRO, PRPO; test issue days 2022-10..2023-10).
- 2024 / 2025: challenge = live EFI scores, data/external/neon_challenge_live_2026-12-11/scores_LIRO_PRPO.parquet
  (data_build/fetch_neon_scores_live.py); ours = neon_years_v1 C_satcap_neonyr_imp0 (targets LIRO24/PRPO24, LIRO25/PRPO25).
  Model "NULL" (2.6 GB file, forecasts end 2024-07-18) was not fetched; see fetch listing.
Our test windows do not overlap across years, so each (site, issue day, H) cell belongs to one year.
Matching and metrics as in neon_challenge_compare.py, with two fixes found 2026-12-11:
(1) the challenge 'observation' column is not one series: models were scored at different times against NEON data that
was later revised (763 of 1,631 LIRO/PRPO days carry >1 distinct observation across models; e.g. cb_f1 LIRO 2024-04-01
7.37 vs current 11.07 mg/L). Every model AND ours is therefore scored against ONE observation per day: the current
targets file (data/external/neon_challenge_live_2026-12-11/aquatics-targets.csv.gz), which is also what our panels hold.
(2) models cover different subsets of days, so the lowest raw RMSE favours models with easy days. The strongest
competitor per site x H is the model with the largest (our RMSE - its RMSE) on the SAME cells, among models with
>= MIN_N shared cells. Bootstrap = stats_main.compare (block 14 d, B=2000, rng seed 0).
Out: results/neon_benchmark_v1/multiyear_{table,bootstrap_vs_best,by_year,reference}.csv
Reference rows: challenge climatology (point = mean) and persistenceRW (point = MEDIAN: its ensemble mean is broken by
runaway random-walk members, up to 341 mg/L on PRPO; see project-memory/STATUS_2026-12-11.md).
"""
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from neon_challenge_compare import HS, SEEDS, SITES, met, load_challenge  # noqa: E402
from stats_main import RNG, compare  # noqa: E402

LIVE = ROOT / 'data/external/neon_challenge_live_2026-12-11/scores_LIRO_PRPO.parquet'
OUT = ROOT / 'results/neon_benchmark_v1'
SRC = {2023: (ROOT / 'results/v3_rerun/fix_neon_v1/gpu/preds', 'abl_C_satcap_neon_imp0', ''),
       2024: (ROOT / 'results/v3_rerun/neon_years_v1/gpu/preds', 'abl_C_satcap_neonyr_imp0', '24'),
       2025: (ROOT / 'results/v3_rerun/neon_years_v1/gpu/preds', 'abl_C_satcap_neonyr_imp0', '25')}
MIN_N = 30
# Optional (2026-12-15): NEON_ARM=<arm> scores another 2023 arm (e.g. ta_T05_neon_imp0 = 5 % data) against the same
# challenge cells; outputs go to results/neon_benchmark_v1/arm_<arm>/. Default (unset) = unchanged behaviour.
if os.environ.get('NEON_ARM'):
    _a = os.environ['NEON_ARM']
    _d = 'fix_neon_v1' if ('satcap' in _a or 'T05' in _a) else 'neon_low_v1'
    SRC = {2023: (ROOT / f'results/v3_rerun/{_d}/gpu/preds', f'abl_{_a}', '')}
    OUT = OUT / f'arm_{_a}'
    OUT.mkdir(parents=True, exist_ok=True)
M = ['RMSE', 'MAE', 'R2', 'NSE', 'KGE']
KEY = ['site_id', 'issue', 'H']


def ours():
    fr = []
    for yr, (d, stem, suf) in SRC.items():
        for s in SEEDS:
            for site in SITES:
                p = pd.read_csv(d / f'{stem}_s{s}_{site}{suf}.csv')
                p['site_id'], p['year'] = site, yr
                fr.append(p)
    o = pd.concat(fr, ignore_index=True)
    o['issue'] = pd.to_datetime(o.forecast_day)
    return o


def live():
    c = pd.read_parquet(LIVE).dropna(subset=['observation', 'mean'])
    c['issue'] = c.reference_datetime.dt.tz_convert(None).dt.normalize()
    c['H'] = (c.datetime.dt.tz_convert(None).dt.normalize() - c.issue).dt.days
    c = c[c.H.isin(HS)].sort_values('issue')
    return c.drop_duplicates(['model_id', 'site_id', 'issue', 'H'], keep='last')


def main():
    o = ours()
    win = o.groupby(['year', 'site_id']).issue.agg(['min', 'max'])
    print('[NEON 3y] our test issue-day windows:\n', win)
    z, lv = load_challenge(), live()
    # load_challenge keeps only 'mean'; add the Zenodo 'median' (needed for persistenceRW) by exact row key
    zm = pd.read_parquet(ROOT / 'data/external/neon_challenge_2023_zenodo11087208/scores/model_id=persistenceRW',
                         columns=['reference_datetime', 'site_id', 'datetime', 'variable', 'median'])
    zm = zm[(zm.variable == 'oxygen') & zm.site_id.isin(SITES)].copy()
    zm['issue'] = pd.to_datetime(zm.reference_datetime).dt.tz_localize(None).dt.normalize()
    zm['H'] = (pd.to_datetime(zm.datetime).dt.tz_localize(None).dt.normalize() - zm.issue).dt.days
    zm = zm.drop_duplicates(['site_id', 'issue', 'H'], keep='last')[['site_id', 'issue', 'H', 'median']]
    zm['model_id'] = 'persistenceRW'
    z = z.merge(zm, on=['model_id', 'site_id', 'issue', 'H'], how='left')
    parts = []
    for yr, src in [(y, z if y == 2023 else lv) for y in SRC]:
        for site in SITES:
            lo, hi = win.loc[(yr, site)]
            x = src[(src.site_id == site) & (src.issue >= lo) & (src.issue <= hi)].copy()
            x['year'] = yr
            x['median'] = x['median'] if 'median' in x else np.nan
            parts.append(x[['model_id', 'year'] + KEY + ['observation', 'mean', 'median']])
    c = pd.concat(parts, ignore_index=True)
    tg = pd.read_csv(ROOT / 'data/external/neon_challenge_live_2026-12-11/aquatics-targets.csv.gz')
    tg = tg[tg.site_id.isin(SITES) & (tg.variable == 'oxygen')].dropna(subset=['observation'])
    tg['tday'] = pd.to_datetime(tg.datetime).dt.tz_localize(None)
    c['tday'] = c.issue + pd.to_timedelta(c.H, unit='D')
    c = c.drop(columns='observation').merge(tg[['site_id', 'tday', 'observation']], on=['site_id', 'tday'], how='inner')
    ob = o[(o.seed == SEEDS[0])].merge(c.drop_duplicates(KEY), on=KEY + ['year'])
    print('[NEON 3y] obs agreement ours vs challenge, max |diff| mg/L by year:',
          ob.assign(d=(ob.do_obs - ob.observation).abs()).groupby('year').d.max().to_dict())

    def score(cells):
        r = dict(N=len(cells), **{f'ch_{k}': v for k, v in met(cells.observation, cells['mean']).items()})
        per = []
        for s in SEEDS:
            j = o[o.seed == s].merge(cells, on=KEY + ['year'])
            per.append(met(j.observation, j.do_pred))
        per = pd.DataFrame(per)
        for k in M:
            r[f'ours_{k}'], r[f'ours_{k}_sd'] = per[k].mean(), per[k].std()
        return r

    rows, by_year = [], []
    for (m, site, H), g in c.groupby(['model_id', 'site_id', 'H']):
        if len(g) < MIN_N:
            continue
        rows.append(dict(challenge_model=m, site=site, H=H, years=','.join(map(str, sorted(g.year.unique()))), **score(g)))
        for yr, gy in g.groupby('year'):
            if len(gy) >= MIN_N:
                by_year.append(dict(challenge_model=m, site=site, H=H, year=yr, **score(gy)))
    T = pd.DataFrame(rows)
    T['beaten'] = T.ours_RMSE + T.ours_RMSE_sd < T.ch_RMSE
    T.sort_values(['site', 'H', 'ch_RMSE']).to_csv(OUT / 'multiyear_table.csv', index=False, float_format='%.6f')
    pd.DataFrame(by_year).to_csv(OUT / 'multiyear_by_year.csv', index=False, float_format='%.6f')

    rng = np.random.default_rng(RNG)
    brows = []
    T['gap'] = T.ours_RMSE - T.ch_RMSE   # > 0: that model beats ours on its cells
    best = T.sort_values('gap', ascending=False).groupby(['site', 'H']).head(1).sort_values(['site', 'H'])
    for _, b in best.iterrows():
        cells = c[(c.model_id == b.challenge_model) & (c.site_id == b.site) & (c.H == b.H)]
        A = []
        for s in SEEDS:
            j = o[o.seed == s].merge(cells, on=KEY + ['year'])
            A.append(pd.DataFrame({'forecast_day': j.issue, 'do_obs': j.observation, 'do_pred': j.do_pred}))
        Bf = [pd.DataFrame({'forecast_day': cells.issue, 'do_obs': cells.observation, 'do_pred': cells['mean']})]
        for r in compare(f'NEON3y {b.site} H{b.H}', 'ours C_satcap', A, b.challenge_model, Bf, rng):
            r['years'], r['n_models'] = b.years, int((T.site == b.site).sum() / len(HS))
            brows.append(r)
    R = pd.DataFrame(brows)
    R.to_csv(OUT / 'multiyear_bootstrap_vs_best.csv', index=False, float_format='%.6f')
    for (site, H), g in T.groupby(['site', 'H']):
        x = R[(R.comparison == f'NEON3y {site} H{H}') & (R.metric == 'RMSE')].iloc[0]
        print(f'[NEON 3y] {site} H={H}d: best {x.B} ({x.years}, N={x.N_cells}) RMSE {x.B_point:.3f} vs ours {x.A_point:.3f}; '
              f'dRMSE {x.diff_point:+.3f} [{x.diff_lo:+.3f}, {x.diff_hi:+.3f}] p={x.p_boot:.4f}; '
              f'ours beats {int(g.beaten.sum())}/{len(g)} models')

    ref = []
    for m, col, lab in [('climatology', 'mean', 'challenge climatology'), ('persistenceRW', 'median', 'challenge persistence (median)')]:
        for (site, H), g in c[c.model_id == m].groupby(['site_id', 'H']):
            g = g.assign(mean=g[col])
            ref.append(dict(reference=lab, site=site, H=H, **score(g)))
    pd.DataFrame(ref).to_csv(OUT / 'multiyear_reference.csv', index=False, float_format='%.6f')
    print('[NEON 3y] reference rows written:', len(ref))


if __name__ == '__main__':
    main()
