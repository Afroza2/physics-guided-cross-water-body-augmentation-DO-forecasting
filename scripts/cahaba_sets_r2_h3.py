"""Cahaba, 6 five-station sets, full data, H = 3 d: R2 (squared Pearson) with vs without target augmentation, mean of
5 seeds. Without = final_imp0 C_satcap_cahaba_<set>_imp0; with = fix_neon_v1 ta_satcap_cahaba_<set>_imp0_bf (body-type fix).
Backs the v3 sentence "R2 at 3 days is about 0.002 higher with augmentation across the 6 station sets".
Out: results/stats_imp0/cahaba_sets_r2_h3.csv"""
import sys
from pathlib import Path
import pandas as pd
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
from stats_imp0 import FINAL, FIX, load  # noqa: E402
from neon_challenge_compare import met  # noqa: E402
rows = []
for st in ['setA', 'set1', 'set2', 'set3', 'set4', 'set5']:
    r = {}
    for lab, d, a in [('without', FINAL, f'C_satcap_cahaba_{st}_imp0'), ('with', FIX, f'ta_satcap_cahaba_{st}_imp0_bf')]:
        fs = load(d, a, 'Cahaba')
        r[f'R2_{lab}'] = pd.DataFrame([met(f[f.H == 3].do_obs, f[f.H == 3].do_pred) for f in fs]).R2.mean()
    rows.append(dict(set=st, **r, diff=r['R2_with'] - r['R2_without']))
out = pd.DataFrame(rows)
out.to_csv(REPO / 'results/stats_imp0/cahaba_sets_r2_h3.csv', index=False, float_format='%.6f')
print(out.round(4).to_string(index=False))
