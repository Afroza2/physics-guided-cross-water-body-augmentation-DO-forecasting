"""Figures of the paper, from runs without input interpolation (--impute none), 5 seeds.
fig_gain_vs_data: NSE (mean +- sd over seeds) vs training-data regime (5 %, 20 %, full), without/with augmentation,
  GA / Ohio / Mendota (own split), H = 7 and 14. Configurations {C,ta}_{T05,T20,satcap}_pool2_imp0.
fig_forecast_ts: Lake Mendota 14-day forecasts, 5 % regime, seed-mean prediction without vs with augmentation vs observed.
  fig_forecast_ts_mendota_open_water: the same series from the first forecast day after the winter gap.
Output: results/figures/"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts')); sys.argv = sys.argv[:1]
import metrics as M  # noqa: E402
from bootstrap_stats import IMP0, load  # noqa
OUT = REPO / 'results/figures'; OUT.mkdir(parents=True, exist_ok=True)
REG = [('T05', '5 %'), ('T20', '20 %'), ('satcap', 'Full')]
rows = []
fig, ax = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True)
for j, t in enumerate(['GA', 'Ohio', 'Mendota']):
    for i, h in enumerate([7, 14]):
        a = ax[i, j]
        for arm, lab, c, mk in [('C', 'Without augmentation', '#888888', 'o'), ('ta', 'With augmentation', '#1f5fa8', 's')]:
            mu, sd = [], []
            for r, rl in REG:
                fr = load(IMP0, f'{arm}_{r}_pool2_imp0', t)
                v = np.array([M.met(f[f.H == h].do_obs, f[f.H == h].do_pred)['NSE'] for f in fr])
                mu.append(v.mean()); sd.append(v.std(ddof=1))
                rows.append(dict(target=t, H=h, regime=rl, arm=arm, NSE_mean=v.mean(), NSE_sd=v.std(ddof=1)))
            a.errorbar(range(3), mu, yerr=sd, label=lab, color=c, marker=mk, capsize=3)
        a.axhline(0, color='k', lw=0.5, ls=':')
        a.set_title(f'{t}, {h}-day', fontsize=10); a.set_xticks(range(3)); a.set_xticklabels([x[1] for x in REG])
        if j == 0: a.set_ylabel('NSE')
for a in ax[1]: a.set_xlabel('Target training data')
ax[0, 0].legend(fontsize=8, loc='lower right'); fig.tight_layout()
for ext in ('png', 'pdf'): fig.savefig(OUT / f'fig_gain_vs_data.{ext}', dpi=300)
pd.DataFrame(rows).to_csv(OUT / 'fig_gain_vs_data_values.csv', index=False, float_format='%.4f')
# time series
fig, a = plt.subplots(figsize=(10, 3.4))
for arm, lab, c in [('C', 'Without augmentation', '#888888'), ('ta', 'With augmentation', '#1f5fa8')]:
    fr = [f[f.H == 14].set_index('forecast_day').do_pred for f in load(IMP0, f'{arm}_T05_pool2_imp0', 'Mendota')]
    m = pd.concat(fr, axis=1).mean(axis=1).sort_index(); m = m.asfreq('D')  # NaN breaks the line across the no-data gap
    a.plot(m.index, m.values, color=c, lw=1.2, label=f'{lab} (mean of 5 seeds)')
o = load(IMP0, 'ta_T05_pool2_imp0', 'Mendota')[0]; o = o[o.H == 14].set_index('forecast_day').do_obs.sort_index()
a.plot(o.index, o.values, 'k.', ms=3, label='Observed')
a.set_ylabel('DO (mg/L)'); a.set_title('Lake Mendota, 14-day forecasts, 5 % of training data', fontsize=10); a.legend(fontsize=8)
fig.tight_layout()
for ext in ('png', 'pdf'): fig.savefig(OUT / f'fig_forecast_ts_mendota.{ext}', dpi=300)

# same series from the first forecast day after the winter gap (the buoy is removed in winter), so the
# open-water season is readable without zooming. Start = first date after the longest gap in the observations.
import matplotlib.dates as mdates  # noqa: E402
gap = o.index.to_series().diff().dt.days
start = gap.idxmax()
fig, a = plt.subplots(figsize=(10, 3.4))
for arm, lab, c in [('C', 'Without augmentation', '#888888'), ('ta', 'With augmentation', '#1f5fa8')]:
    fr = [f[f.H == 14].set_index('forecast_day').do_pred for f in load(IMP0, f'{arm}_T05_pool2_imp0', 'Mendota')]
    m = pd.concat(fr, axis=1).mean(axis=1).sort_index().asfreq('D')
    m = m[m.index >= start]
    a.plot(m.index, m.values, color=c, lw=1.2, label=f'{lab} (mean of 5 seeds)')
oo = o[o.index >= start]
a.plot(oo.index, oo.values, 'k.', ms=3, label='Observed')
a.xaxis.set_major_locator(mdates.MonthLocator()); a.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
a.set_ylabel('DO (mg/L)'); a.set_title('Lake Mendota, 14-day forecasts, 5 % of training data', fontsize=10); a.legend(fontsize=8)
fig.tight_layout()
for ext in ('png', 'pdf'): fig.savefig(OUT / f'fig_forecast_ts_mendota_open_water.{ext}', dpi=300)
print('open-water figure from', start.date(), 'to', oo.index.max().date(), '|', len(oo), 'observed days')
print(pd.DataFrame(rows).round(3).to_string())
