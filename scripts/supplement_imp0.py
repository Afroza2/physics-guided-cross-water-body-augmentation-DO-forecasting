"""Supplement numbers for draft v3 open items (2026-12-10), all on --impute none runs, 5 seeds (1337/42/123/7/2024).
S1  per-seed RMSE/MAE/R2/NSE/KGE, main arm (aug ON, full data), H 7 and 14.
S2  limited-data table: all five metrics, mean and sd over seeds, without (C_) / with (ta_) augmentation.
S3  saturation violation rate: share of forecast cells with do_pred > DOsat(T_obs on forecast day) + 0.5 mg/L.
    DOsat = model_v3.data.do_sat_np (Benson-Krause, freshwater). T = daily mean water temperature from the panel.
S4  low-DO detection: obs < threshold (3 and 5 mg/L); recall, precision, N events; per horizon 7 and 14.
Output: results/stats_imp0/supplement_imp0/*.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts')); sys.path.insert(0, str(REPO))
sys.argv = sys.argv[:1]
import journal_update_dec4 as J  # noqa
from stats_imp0 import FINAL, FIX, IMP0, NEONLOW, load  # noqa
ALLT = REPO / 'results/v3_rerun/alltargets_v1/gpu/preds'  # Cahaba 5 %/30 d (2026-12-11)
from compare_pgstnn_algo import CELLS, KEY, read_pistnn  # noqa
from stats_main import pistnn_frames  # noqa
from compare_pgstnn_algo import SEEDS  # noqa
from model_v3.data import do_sat_np  # noqa
OUT = REPO / 'results/stats_imp0/supplement_imp0'; OUT.mkdir(parents=True, exist_ok=True)
SEEDS_ORDER = None
c0 = read_pistnn(CELLS / 'abl_C_satcap_s1337_GA.csv')[KEY + ['do_obs']]
main = {'GA': [f.assign(seed=s) for f, s in zip(pistnn_frames(IMP0 / 'abl_ta_satcap_pool2_imp0_s{s}_GA.csv', c0), SEEDS)],
        'Ohio': load(IMP0, 'ta_satcap_pool2_imp0', 'Ohio'),
        'Cahaba setA': load(FIX, 'ta_satcap_cahaba_setA_imp0_bf', 'Cahaba'),
        'Mendota LakeBeD': load(FINAL, 'ta_satcap_lakebed_imp0', 'Mendota'),
        'LIRO': load(FIX, 'ta_satcap_neon_imp0', 'LIRO'), 'PRPO': load(FIX, 'ta_satcap_neon_imp0', 'PRPO')}  # NEON 2023 test year
# S1
rows = []
for t, fr in main.items():
    for f in fr:
        s = int(f.seed.iloc[0]) if 'seed' in f else None
        for h in (7, 14):
            g = f[f.H == h]; rows.append(dict(target=t, seed=s, H=h, N=len(g), **J.met(g.do_obs, g.do_pred)))
s1 = pd.DataFrame(rows); s1.to_csv(OUT / 'S1_seeds_main.csv', index=False, float_format='%.4f')
# S2
rows = []
for reg in ['T20', 'T05', 'hist30']:
    for t in ['GA', 'Ohio', 'Mendota', 'Cahaba', 'LIRO', 'PRPO']:
        for arm, lab in [('C', 'without'), ('ta', 'with')]:
            if t == 'Cahaba':   # set A; T20 from final_imp0 / fix_neon_v1, T05 and hist30 from alltargets_v1
                if arm == 'C': d_, a_ = (FINAL if reg == 'T20' else ALLT), f'C_{reg}_cahaba_setA_imp0'
                else: d_, a_ = (FIX if reg == 'T20' else ALLT), f'ta_{reg}_cahaba_setA_imp0_bf'
            elif t in ('LIRO', 'PRPO'):
                d_, a_ = (FIX if reg == 'T05' else NEONLOW), f'{arm}_{reg}_neon_imp0'
            else:
                d_, a_ = IMP0, f'{arm}_{reg}_pool2_imp0'
            try: fr = load(d_, a_, t)
            except AssertionError: continue
            for h in J.HS:
                m = pd.DataFrame([J.met(f[f.H == h].do_obs, f[f.H == h].do_pred) for f in fr])
                d = dict(regime=reg, target=t, augmentation=lab, H=h, N=len(fr[0][fr[0].H == h]))
                for k in ['RMSE', 'MAE', 'R2', 'NSE', 'KGE']: d[k] = m[k].mean(); d[k + '_sd'] = m[k].std(ddof=1)
                rows.append(d)
pd.DataFrame(rows).to_csv(OUT / 'S2_limited_data_five_metrics.csv', index=False, float_format='%.4f')
# temperature panels (daily mean)
dd = REPO / 'data'
def tp(df, st, dt, tc):
    x = df[[st, dt, tc]].copy(); x.columns = ['station', 'day', 'T']
    x['station'] = x.station.astype(str).str.lstrip('0'); x['day'] = pd.to_datetime(x.day).dt.normalize()
    return x.dropna().groupby(['station', 'day']).T.mean()
temps = {'GA': tp(pd.read_csv(dd / 'all_wq_v3/GA_stations_daily_wq_v3.csv', dtype={'site_no': str}), 'site_no', 'datetime', 'TEMP'),
         'Ohio': tp(pd.read_csv(dd / 'all_wq_v3/Ohio_wq_v3.csv', dtype={'station_id': str}), 'station_id', 'datetime', 'temp'),
         'Cahaba setA': tp(pd.read_csv(dd / 'cahaba_v2/Cahaba_wq_v3.csv', dtype={'station_id': str}), 'station_id', 'datetime', 'temp')}
me = pd.read_csv(dd / 'all_wq_v3/ME_HF_wq_v3.csv', low_memory=False, usecols=['datetime', 'temp'])
me['station'] = 'SITE0'; temps['Mendota LakeBeD'] = tp(me, 'station', 'datetime', 'temp')
for _s in ('LIRO', 'PRPO'):
    _n = pd.read_csv(dd / f'neon_v1/{_s}_wq.csv'); _n['station'] = 'SITE0'; temps[_s] = tp(_n, 'station', 'datetime', 'temp')
rows3, rows4 = [], []
for t, fr in main.items():
    for f in fr:
        k = pd.MultiIndex.from_arrays([f.station.astype(str).str.lstrip('0'), pd.to_datetime(f.forecast_day).dt.normalize()])
        T = temps[t].reindex(k).values; sat = do_sat_np(T); ok = ~np.isnan(T)
        for h in (7, 14):
            m = ok & (f.H.values == h)
            v = f.do_pred.values[m] > sat[m] + 0.5; vo = f.do_obs.values[m] > sat[m] + 0.5
            rows3.append(dict(target=t, seed=int(f.seed.iloc[0]), H=h, N_with_T=int(m.sum()), N_total=int((f.H.values == h).sum()),
                              pred_viol_pct=100 * v.mean(), obs_viol_pct=100 * vo.mean()))
            for thr in (3, 5):
                g = f[f.H == h]; o = g.do_obs < thr; p = g.do_pred < thr
                rows4.append(dict(target=t, seed=int(f.seed.iloc[0]), H=h, thr=thr, N=len(g), N_events=int(o.sum()),
                                  recall=(o & p).sum() / o.sum() if o.sum() else np.nan,
                                  precision=(o & p).sum() / p.sum() if p.sum() else np.nan))
s3 = pd.DataFrame(rows3); s3.to_csv(OUT / 'S3_saturation_violation_per_seed.csv', index=False, float_format='%.3f')
s4 = pd.DataFrame(rows4); s4.to_csv(OUT / 'S4_lowDO_per_seed.csv', index=False, float_format='%.3f')
print('S1 NSE sd:\n', s1.groupby(['target', 'H']).NSE.agg(['mean', 'std']).round(3))
print('S3:\n', s3.groupby(['target', 'H'])[['N_with_T', 'N_total', 'pred_viol_pct', 'obs_viol_pct']].agg(['mean', 'std']).round(2))
print('S4:\n', s4.groupby(['target', 'H', 'thr'])[['N', 'N_events', 'recall', 'precision']].agg(['mean', 'std']).round(3))
