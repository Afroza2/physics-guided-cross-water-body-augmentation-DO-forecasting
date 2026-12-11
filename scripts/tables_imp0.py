"""Per-horizon tables 3, 4a, 4b of the draft from the no-interpolation (--impute none) runs.

Metric: journal_update_dec4.met per seed (RMSE, MAE mg/L; R2 = squared Pearson r; NSE; KGE), then mean over the
5 seeds (1337, 42, 123, 7, 2024). Ohio drops station 3145483 (no training data), as in journal_update_dec4.
  Table 2  GA ours, aug ON, on the shared PGSTNN cells: imp0_v1 ta_satcap_pool2_imp0 (PGSTNN columns unchanged)
  Table 3  Mendota, LakeBeD protocol, aug ON: final_imp0 ta_satcap_lakebed_imp0 (H 1,3,5,7,14 and 1-14 pooled)
  Table 4a Ohio, aug ON, full data:          imp0_v1   ta_satcap_pool2_imp0
  Table 4b Cahaba set A, aug ON, full data:   final_imp0 ta_satcap_cahaba_setA_imp0
Output: results/stats_imp0/tables_3_4_imp0.csv
"""
import sys
from pathlib import Path
import pandas as pd
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
sys.argv = sys.argv[:1]
import journal_update_dec4 as J  # noqa: E402
from stats_imp0 import FINAL, IMP0, load  # noqa: E402

rows = []
from compare_pgstnn_algo import CELLS, KEY, read_pistnn  # noqa: E402
from stats_main import pistnn_frames  # noqa: E402
c0 = read_pistnn(CELLS / 'abl_C_satcap_s1337_GA.csv')[KEY + ['do_obs']]
ga = pistnn_frames(IMP0 / 'abl_ta_satcap_pool2_imp0_s{s}_GA.csv', c0)
for h in [1, 3, 5, 7, 14]:
    m = pd.DataFrame([J.met(f[f.H == h].do_obs, f[f.H == h].do_pred) for f in ga])
    rows.append(dict(table='2', target='GA', arm='ta_satcap_pool2_imp0', H=h, N=int((ga[0].H == h).sum()),
                     **m.mean().round(3).to_dict()))
for tab, d, arm, t in [('3', FINAL, 'ta_satcap_lakebed_imp0', 'Mendota'), ('4a', IMP0, 'ta_satcap_pool2_imp0', 'Ohio'),
                       ('4b', FINAL, 'ta_satcap_cahaba_setA_imp0', 'Cahaba')]:
    fr = load(d, arm, t)
    for h in [1, 3, 5, 7, 14] + (['1-14 all'] if tab == '3' else []):
        sel = fr if h == '1-14 all' else [f[f.H == h] for f in fr]
        m = pd.DataFrame([J.met(f.do_obs, f.do_pred) for f in sel])
        rows.append(dict(table=tab, target=t, arm=arm, H=h, N=len(sel[0]), **m.mean().round(3).to_dict()))
df = pd.DataFrame(rows)
df.to_csv(REPO / 'results/stats_imp0/tables_3_4_imp0.csv', index=False)
print(df.to_string(index=False))
