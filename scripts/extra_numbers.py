"""Additional numbers quoted in the text, from runs without input interpolation (--impute none).
Per seed via metrics.met, then mean / sd (ddof=1) over the 5 seeds.
Output: results/stats_imp0/extras_imp0.txt"""
import sys
from pathlib import Path
import pandas as pd
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
sys.argv = sys.argv[:1]
import metrics as M  # noqa: E402
from bootstrap_stats import FINAL, IMP0, load  # noqa: E402
from compare_pgstnn import CELLS, KEY, read_model_preds  # noqa: E402
from stats_main import model_frames  # noqa: E402
out = []
def ms(fr, h=None):
    return pd.DataFrame([M.met(f.do_obs, f.do_pred) for f in (fr if h is None else [f[f.H == h] for f in fr])])
for a in ['ta_satcap_lakebed_imp0', 'C_satcap_lakebed_imp0']:
    m = ms(load(FINAL, a, 'Mendota'))
    out.append(f'Mendota LakeBeD pooled H1-14 {a}: RMSE seed sd {m.RMSE.std(ddof=1):.3f}')
c0 = read_model_preds(CELLS / 'abl_C_satcap_s1337_GA.csv')[KEY + ['do_obs']]
src = {'GA': model_frames(IMP0 / 'abl_ta_satcap_pool2_imp0_s{s}_GA.csv', c0),
       'Ohio': load(IMP0, 'ta_satcap_pool2_imp0', 'Ohio'),
       'Cahaba setA': load(FINAL, 'ta_satcap_cahaba_setA_imp0', 'Cahaba'),
       'Mendota LakeBeD': load(FINAL, 'ta_satcap_lakebed_imp0', 'Mendota')}
for t, fr in src.items():
    out.append(f'{t} aug ON full data: NSE seed sd H7 {ms(fr, 7).NSE.std(ddof=1):.3f}, H14 {ms(fr, 14).NSE.std(ddof=1):.3f}')
n = 0
for s in ['setA', 'set1', 'set2', 'set3', 'set4', 'set5']:
    on = ms(load(FINAL, f'ta_satcap_cahaba_{s}_imp0', 'Cahaba'), 3).R2.mean()
    off = ms(load(FINAL, f'C_satcap_cahaba_{s}_imp0', 'Cahaba'), 3).R2.mean()
    n += on < off
    out.append(f'Cahaba {s} H3 R2 ON {on:.3f} OFF {off:.3f} diff {on - off:+.3f}')
out.append(f'Cahaba sets with lower H3 R2 under aug: {n} of 6')
txt = '\n'.join(out)
(REPO / 'results/stats_imp0/extras_imp0.txt').write_text(txt + '\n')
print(txt)
