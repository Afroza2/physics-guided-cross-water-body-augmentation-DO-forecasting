"""NEON lakes (LIRO, PRPO; 2023 test year) for the per-target tables of draft v3 (2026-12-11).
(1) Table 1 rows: same rule as journal_update_dec4.py section 2 (grid = every day from first to last DO record;
    missing % = share of grid days with no value); test period = min/max forecast_day of our predictions.
(2) Per-horizon table like Tables 6-7: our method (ta_satcap_neon_imp0, full data, with augmentation), mean of 5 seeds,
    H = 1, 3, 5, 7, 14.
Out: results/stats_imp0/v3_full_metric/neon_table1_rows.csv, neon_by_h.csv"""
import sys
from pathlib import Path
import pandas as pd
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
from stats_imp0 import FIX, load  # noqa: E402
from neon_challenge_compare import met  # noqa: E402
OUT = REPO / 'results/stats_imp0/v3_full_metric'
r1, r2 = [], []
for s, lab in [('LIRO', 'Little Rock Lake (NEON)'), ('PRPO', 'Prairie Pothole (NEON)')]:
    df = pd.read_csv(REPO / f'data/neon_v1/{s}_wq.csv', parse_dates=['datetime'])
    have = df.dropna(subset=['do']); a, b = have.datetime.min(), have.datetime.max()
    g = df.set_index('datetime')[['do', 'temp']].reindex(pd.date_range(a, b))
    fr = load(FIX, 'ta_satcap_neon_imp0', s)
    fd = pd.to_datetime(fr[0].forecast_day)
    r1.append(dict(target=lab, stations=1, start=a.date(), end=b.date(), days=len(g),
                   DO_missing_pct=100 * g.do.isna().mean(), temp_missing_pct=100 * g.temp.isna().mean(),
                   test_start=fd.min().date(), test_end=fd.max().date()))
    for h in (1, 3, 5, 7, 14):
        m = pd.DataFrame([met(f[f.H == h].do_obs, f[f.H == h].do_pred) for f in fr])
        r2.append(dict(target=lab, H=h, N=len(fr[0][fr[0].H == h]), **m.mean().to_dict(), **{k + '_sd': v for k, v in m.std().items()}))
t1, t2 = pd.DataFrame(r1), pd.DataFrame(r2)
t1.to_csv(OUT / 'neon_table1_rows.csv', index=False, float_format='%.4f'); t2.to_csv(OUT / 'neon_by_h.csv', index=False, float_format='%.6f')
print(t1.round(1).to_string(index=False)); print(t2[['target', 'H', 'N', 'RMSE', 'MAE', 'R2', 'NSE', 'KGE']].round(3).to_string(index=False))
