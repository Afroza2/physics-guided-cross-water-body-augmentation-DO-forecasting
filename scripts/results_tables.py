"""Results tables for the DO runs on the lab RTX 5070: R2 (= NSE), RMSE, KGE, MAE, PBIAS per arm.

    python scripts/results_tables.py
        -> results/v3_rerun/RESULTS_TABLES.md        (R2=NSE, RMSE, KGE tables)
        -> results/v3_rerun/RESULTS_TABLES_long.csv  (every arm x group x H x metric, mean / sd / n_seeds)
        -> results/v3_rerun/RESULTS_TABLES_by_station.csv  (GA and Ohio: every arm x station x H, mean over seeds)

Metrics are recomputed from the saved test predictions (do_obs, do_pred) of finished runs (a .done file
next to the .log). Formulas are the ones in scripts/lab_cpu_2026-11-20.py score():
  R2 = NSE = 1 - SSE/SST;  KGE = 1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2), alpha = sd_pred/sd_obs,
  beta = mean_pred/mean_obs;  PBIAS = 100 * sum(pred-obs)/sum(obs);  RMSE, MAE in mg/L.
Ohio = the 13 stations with training labels; Ohio 03145483 (no train-period DO) is its own group (CSV only);
Ohio_all (14 stations) is used only to check against the R2 / RMSE printed in the run logs.
A pooled score over many stations also counts between-station differences in mean DO as explained variance
(reviewer point on pooling the Ohio stations), so GA and Ohio are also scored station by station (Table G).
Every value is a mean over the seeds listed (1337, 42, 123, 7, 2024). Decision marks use the rule of
scripts/run_local_gpu.py: |mean gap| > larger seed sd, on seeds finished by both arms.
Arms with no finished run print as "pending"; re-run after a batch lands.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DIRS = [REPO / 'results/lab_pc_2026-11-20/inputs/lab-gpu-results_76a7f4e',   # C_satcap, C_T*, C_T*_no_transfer (2026-11-10)
        REPO / 'results/lab_pc_2026-11-20/gpu',                               # C_satcap_lst, C_zero_shot, C_hist30/90
        REPO / 'results/v3_rerun/msaug_v1/gpu',                               # augmentation / input arms, coldstart, lowdata
        REPO / 'results/v3_rerun/spatial_csatcap_v1/gpu',                     # spatial ablation on C_satcap
        REPO / 'results/v3_rerun/pool2_rivers_v1/gpu',                        # pool v2 (12 USGS rivers added), 2026-12-01
        REPO / 'results/v3_rerun/haraug_v1/gpu',                              # HAR-aug / target-aug on pool v2 (Table I)
        REPO / 'results/v3_rerun/loto_v1/gpu',                                # leave-one-type-out pools (Table J)
        REPO / 'results/v3_rerun/cahaba_v2/gpu',                              # Cahaba daily panel v2, 6 five-station sets (Table K)
        REPO / 'results/v3_rerun/algo_v1/gpu']                                # current algorithm: Cahaba ta_satcap per set (Table K); LakeBeD-matched Mendota scored by score_lakebed_match.py
OUT_MD = REPO / 'results/v3_rerun/RESULTS_TABLES.md'
OUT_CSV = REPO / 'results/v3_rerun/RESULTS_TABLES_long.csv'
OUT_ST = REPO / 'results/v3_rerun/RESULTS_TABLES_by_station.csv'
MULTI = ['GA', 'Ohio']   # multi-station targets
LAB_METRICS = REPO / 'results/lab_pc_2026-11-20/cpu/metrics/metrics_mean_sd.csv'   # lab PC output, read only (check)
GROUPS, HS = ['GA', 'Mendota', 'Ohio'], [1, 3, 5, 7, 14]
NO_TRAIN = {('Ohio', '3145483'): 'Ohio_03145483'}
METRICS = [('R2_NSE', 'R2 = NSE', +1), ('RMSE', 'RMSE, mg/L', -1), ('KGE', 'KGE', +1)]   # sign: +1 higher is better
MODEL = re.compile(r'(Mendota|GA|Ohio|Cahaba)\s+DO\s+H=(\d+)d:\s+R2=([-\d.]+)\s+RMSE=([-\d.]+)\s+N=(\d+)')
PERSIST = re.compile(r'(Mendota|GA|Ohio|Cahaba)\s+DO\s+H=(\d+)d:\s+PERSIST R2=([-\d.]+)\s+RMSE=([-\d.]+) vs MODEL R2=([-\d.]+) on N=(\d+)')
# (title, note, [(arm, reference arm or None)])
TABLES = [
    ('Table A. Reference model (C_satcap)', '', [('C_satcap', None)]),
    ('Table B. Pretraining under target thinning (with vs without transfer)',
     'Each no-transfer arm is compared with the same thinning with transfer.',
     [('C_T60', 'C_satcap'), ('C_T60_no_transfer', 'C_T60'), ('C_T20', 'C_satcap'), ('C_T20_no_transfer', 'C_T20'),
      ('C_T05', 'C_satcap'), ('C_T05_no_transfer', 'C_T05')]),
    ('Table C. Target history (cold start)',
     'Zero-shot = no fine-tuning; hist30/hist90 = fine-tune on the last 30 / 90 days before the test year.',
     [('C_zero_shot', 'C_satcap'), ('C_hist30', 'C_satcap'), ('C_hist90', 'C_satcap')]),
    ('Table D. Augmentation and input arms, full fine-tuning', '',
     [(a, 'C_satcap') for a in ('aug_temporal', 'aug_spatial', 'aug_both', 'diel_features', 'diel_features_aug_both',
                                'components_input')]),
    ('Table E. Augmentation where target data is scarce',
     'Each arm is compared with the same regime without augmentation.',
     [('aug_temporal_zero_shot', 'C_zero_shot'), ('aug_temporal_hist30', 'C_hist30'), ('aug_temporal_hist90', 'C_hist90'),
      ('aug_temporal_T05', 'C_T05'), ('aug_temporal_T20', 'C_T20')]),
    ('Table F. Spatial module on the reference model', '',
     [(f'C_spatial_{m}', 'C_satcap') for m in ('gated', 'flow', 'phys', 'hybridgraph')]),
    ('Table H1. Pool v2 (river-extended) vs pool v1, no augmentation',
     'Same regime, pool v1 vs pool v2. (a) = cells balanced to the v2 median (8,265 windows); _bt (b) = fixed 2,927 (v1 median), only river cells change.',
     [(f'{a}{s}', a) for s in ('_pool2', '_pool2_bt') for a in ('C_satcap', 'C_T20', 'C_T05', 'C_hist30')]),
    ('Table H2. River-only temporal augmentation on pool v2',
     'Each arm vs the same regime on the same pool without augmentation (gap fill <= 3 d, donors = river cells only).',
     [(f'augriv_{r}{s}', f'C_{r}{s}') for s in ('_pool2', '_pool2_bt') for r in ('T20', 'T05', 'hist30')]),
    ('Table I. HAR-aug on pool v2 (pool augmentation, target augmentation, both)',
     'Compared: har = augment the pool, ta = augment the target, harta = both, each vs the same regime without augmentation on pool v2 (reference = the *_pool2 arm, option (a) balancing).\n'
     'Gain / tie / loss: **+** / no mark / **−** when |mean gap| > the larger seed sd (seeds finished by both arms; for RMSE lower is better).',
     [(f'{t}_{r}_pool2', f'C_{r}_pool2') for r in ('T05', 'T20', 'hist30', 'satcap') for t in ('har', 'ta', 'harta')]),
    ('Table J. Leave-one-type-out (LOTO) pretraining pools',
     'Compared: pretraining without a water-body type (nolake: lakes + FCR reservoir removed, tested on Mendota; noriver: all 16 rivers removed, tested on GA and Ohio) vs the full pool v2 (reference = the *_pool2 arm); ta_T20 is also compared with C_T20 inside the same LOTO pool.\n'
     'Gain / tie / loss: **+** / no mark / **−** when |mean gap| > the larger seed sd (seeds finished by both arms; for RMSE lower is better). Held-out type columns: nolake -> Mendota, noriver -> GA, Ohio.',
     [('C_satcap_nolake', 'C_satcap_pool2'), ('C_T20_nolake', 'C_T20_pool2'), ('ta_T20_nolake', 'C_T20_nolake'), ('ta_T20_nolake', 'C_T20_pool2'),
      ('C_satcap_noriver', 'C_satcap_pool2'), ('C_T20_noriver', 'C_T20_pool2'), ('ta_T20_noriver', 'C_T20_noriver'), ('ta_T20_noriver', 'C_T20_pool2')]),
]
CAH_SETS = ['setA', 'set1', 'set2', 'set3', 'set4', 'set5']
CAH_STATIONS = {}


def cahaba_table(df, seeds):
    """Table K: Cahaba daily panel v2, one arm per five-station set, pooled over the scored stations."""
    out = ['## Table K. Cahaba River daily panel v2, all six five-station sets',
           'Compared: C_satcap + pool v2 fine-tuned on each five-station set (FSGCN names no stations; C(6,5) = 6 sets, set A = Trussville, Whites Chapel, Hoover, Helena, West Blocton). Cells = mean ± sd over seeds, scored pooled over the stations that have DO in the test year; reference rows for T20 / ta_T20 on set A are the same-set arms noted in the "vs" column.\n'
           'Gain / tie / loss (rows with a reference only): **+** / no mark / **−** when |mean gap| > the larger seed sd (RMSE: lower is better). Mean and range across sets are over the set means.', '']
    arms = [f'C_satcap_cahaba_{s}' for s in CAH_SETS]
    got = [a for a in arms if seeds.get(a, 0)]
    cols = ' | '.join(f'H{h}' for h in HS)
    names = {'02423130': 'Trussville', '02423160': 'Whites Chapel', '02423380': 'Mountain Brook', '02423496': 'Hoover',
             '02423555': 'Helena', '02423647': 'West Blocton'}
    for col, label, sign in METRICS:
        out += [f'**{label}**', '', f'| arm | vs | seeds | {cols} |', '|---|---|---|' + '---|' * len(HS)]
        for a in arms:
            n = seeds.get(a, 0)
            out.append(f'| {a} | | {n}/5{"" if n else " pending"} | ' + ' | '.join(cell(df, a, None, 'Cahaba', h, col, sign) if n else '' for h in HS) + ' |')
        if got:
            m = {h: [df[(df.arm == a) & (df.target == 'Cahaba') & (df.H == h)][col].mean() for a in got] for h in HS}
            out.append(f'| mean across {len(got)} sets | | | ' + ' | '.join(f'{np.nanmean(m[h]):.3f}' for h in HS) + ' |')
            out.append(f'| range across sets (min – max) | | | ' + ' | '.join(f'{np.nanmin(m[h]):.3f} – {np.nanmax(m[h]):.3f}' for h in HS) + ' |')
        ta_arms = [f'ta_satcap_cahaba_{s}' for s in CAH_SETS]   # current algorithm (target augmentation ON), vs same set OFF
        for a in ta_arms:
            n = seeds.get(a, 0)
            out.append(f'| {a} | C_satcap_cahaba_{a.rsplit("_", 1)[1]} | {n}/5{"" if n else " pending"} | ' + ' | '.join(cell(df, a, f'C_satcap_cahaba_{a.rsplit("_", 1)[1]}', 'Cahaba', h, col, sign) if n else '' for h in HS) + ' |')
        got_ta = [a for a in ta_arms if seeds.get(a, 0)]
        if got_ta:
            m = {h: [df[(df.arm == a) & (df.target == 'Cahaba') & (df.H == h)][col].mean() for a in got_ta] for h in HS}
            out.append(f'| ta: mean across {len(got_ta)} sets | | | ' + ' | '.join(f'{np.nanmean(m[h]):.3f}' for h in HS) + ' |')
            out.append(f'| ta: range across sets (min – max) | | | ' + ' | '.join(f'{np.nanmin(m[h]):.3f} – {np.nanmax(m[h]):.3f}' for h in HS) + ' |')
        for a, ref in (('C_T20_cahaba_setA', 'C_satcap_cahaba_setA'), ('ta_T20_cahaba_setA', 'C_T20_cahaba_setA')):
            n = seeds.get(a, 0)
            out.append(f'| {a} | {ref} | {n}/5{"" if n else " pending"} | ' + ' | '.join(cell(df, a, ref, 'Cahaba', h, col, sign) if n else '' for h in HS) + ' |')
        out.append('')
    out += ['**Stations scored per set** (test-year DO days at H7, seed mean over runs; stations with no DO in the test year are input only, e.g. Mountain Brook 02423380, DO ends 2025-04-25)', '']
    for a in arms + ['C_T20_cahaba_setA', 'ta_T20_cahaba_setA']:
        st = CAH_STATIONS.get(a)
        out.append(f'- {a}: ' + ('pending' if not st else ', '.join(f'{names.get(k.zfill(8), k)} {k.zfill(8)} (N={v})' for k, v in sorted(st.items()))))
    out.append('')
    return out


def score(o, p):
    o, p = np.asarray(o, float), np.asarray(p, float)
    e = p - o
    r = np.corrcoef(o, p)[0, 1] if len(o) > 1 and o.std() > 0 and p.std() > 0 else np.nan
    a = p.std() / o.std() if o.std() > 0 else np.nan
    b = p.mean() / o.mean() if o.mean() != 0 else np.nan
    return dict(N=len(o), RMSE=np.sqrt(np.mean(e ** 2)), MAE=np.mean(np.abs(e)),
                R2_NSE=1 - np.sum(e ** 2) / np.sum((o - o.mean()) ** 2) if o.std() > 0 else np.nan,
                KGE=1 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2), PBIAS=100 * e.sum() / o.sum())


def load():
    """Per (arm, seed): metrics from the prediction files, plus the R2/RMSE and persistence lines of the log."""
    rows, logs, pers, stn, seen = [], [], [], [], set()
    global CAH_STATIONS
    CAH_STATIONS = {}   # arm -> {station: test-year DO days at H=7} (Table K note)
    for d in DIRS:
        for done in sorted(d.glob('abl_*.done')):
            arm, seed = re.search(r'abl_(.+)_s(\d+)\.done', done.name).groups()
            if (arm, seed) in seen:      # first folder wins, as in run_local_gpu.summarize
                continue
            seen.add((arm, seed))
            for ln in done.with_suffix('.log').read_text(errors='replace').splitlines():
                m = MODEL.search(ln)
                if m:
                    logs.append(dict(arm=arm, seed=int(seed), target=m[1], H=int(m[2]), R2=float(m[3]), RMSE=float(m[4]), N=int(m[5])))
                p = PERSIST.search(ln)
                if p:
                    pers.append(dict(arm=arm, seed=int(seed), target=p[1], H=int(p[2]), R2_persist=float(p[3]),
                                     RMSE_persist=float(p[4]), R2_model_same=float(p[5])))
            for t in GROUPS + ['Cahaba']:
                f = next((x for x in (d / f'abl_{arm}_s{seed}_{t}.csv', d / 'preds' / f'abl_{arm}_s{seed}_{t}.csv') if x.exists()), None)
                if f is None:
                    continue
                p = pd.read_csv(f, dtype={'station': str})
                if t == 'Cahaba':
                    CAH_STATIONS.setdefault(arm, {}).update(p[p.H == 7].groupby(p['station'].map(lambda s: str(s).strip().lstrip('0'))).size().to_dict())
                st = p['station'].map(lambda s: str(s).strip().lstrip('0'))
                p['group'] = [NO_TRAIN.get((t, x), t) for x in st]
                if t in MULTI:
                    for (s_, h), g in p.groupby([st, 'H']):
                        stn.append(dict(arm=arm, seed=int(seed), target=t, station=s_, H=int(h), **score(g['do_obs'], g['do_pred'])))
                parts = list(p.groupby('group')) + ([(f'{t}_all', p)] if any(tt == t for tt, _ in NO_TRAIN) else [])
                for grp, gp in parts:
                    for h, g in gp.groupby('H'):
                        rows.append(dict(arm=arm, seed=int(seed), target=grp, H=int(h), **score(g['do_obs'], g['do_pred'])))
    return pd.DataFrame(rows), pd.DataFrame(logs), pd.DataFrame(pers), pd.DataFrame(stn)


def cell(df, arm, ref, t, h, col, sign):
    a = df[(df.arm == arm) & (df.target == t) & (df.H == h)]
    if a.empty:
        return ''
    if ref is None or ref not in set(df.arm):
        return f'{a[col].mean():.3f} ± {a[col].std():.3f}'
    r = df[(df.arm == ref) & (df.target == t) & (df.H == h)]
    both = set(a.seed) & set(r.seed)
    a, r = a[a.seed.isin(both)], r[r.seed.isin(both)]
    if len(both) < 2:
        return f'{a[col].mean():.3f}'
    gap, sd = a[col].mean() - r[col].mean(), max(a[col].std(), r[col].std())
    mark = '' if abs(gap) <= sd else ' **+**' if gap * sign > 0 else ' **−**'
    return f'{a[col].mean():.3f} ({gap:+.3f}){mark}'


def main():
    df, logs, pers, stn = load()
    seeds = df.groupby('arm').seed.nunique().to_dict()
    num = ['N', 'RMSE', 'MAE', 'R2_NSE', 'KGE', 'PBIAS']
    g = df.groupby(['arm', 'target', 'H'])[num]
    long = pd.concat([g.mean().add_suffix('_mean'), g.std().add_suffix('_sd'), g.size().rename('n_seeds')], axis=1).reset_index()
    long.to_csv(OUT_CSV, index=False)
    cols = ' | '.join(f'{t} H{h}' for t in GROUPS for h in HS)
    out = ['# Results tables — DO, lab RTX 5070 runs (generated by scripts/results_tables.py; do not edit by hand)', '',
           'Source: saved test predictions of runs with a .done file in ' + ', '.join(f'`{d.relative_to(REPO)}`' for d in DIRS if d.exists()) + '.',
           'Each value = mean over seeds (count in the "seeds" column; seeds 1337, 42, 123, 7, 2024). Flags per arm: `scripts/run_local_gpu.py` (BASE + ARMS).',
           'R2 = NSE = 1 − SSE/SST. KGE = 1 − sqrt((r−1)² + (α−1)² + (β−1)²). RMSE in mg/L. MAE, PBIAS, N and Ohio 03145483: `RESULTS_TABLES_long.csv`.',
           'Ohio = 13 stations with training labels (03145483 separate, CSV only). Test window: 365 days per target (`--test-days 365`).',
           'Cells with a reference show `mean (arm minus reference)`; **+** arm better, **−** reference better, no mark = tie',
           '(rule: |gap| > larger seed sd, on seeds finished by both; for RMSE lower is better). Blank row = no finished run yet.', '']
    for title, note, arms in TABLES:
        out += [f'## {title}'] + ([note] if note else []) + ['']
        for col, label, sign in METRICS:
            out += [f'**{label}**', '', f'| arm | vs | seeds | {cols} |', '|---|---|---|' + '---|' * (len(GROUPS) * len(HS))]
            for arm, ref in arms:
                n = seeds.get(arm, 0)
                cells = [cell(df, arm, ref, t, h, col, sign) if n else '' for t in GROUPS for h in HS]
                out.append(f'| {arm} | {ref or ""} | {n}/5{"" if n else " pending"} | ' + ' | '.join(cells) + ' |')
            out.append('')
        if arms[0][1] is None and len(pers):   # persistence, from the run logs
            p = pers[pers.arm == arms[0][0]].groupby(['target', 'H']).mean(numeric_only=True)
            out += ['**Persistence vs model on the same cells** (cells with a real last observation; from the run-log PERSIST lines; Ohio here = all 14 stations)', '',
                    f'| row | {cols} |', '|---|' + '---|' * (len(GROUPS) * len(HS))]
            for label, c in (('persistence R2', 'R2_persist'), ('model R2, same cells', 'R2_model_same'), ('persistence RMSE, mg/L', 'RMSE_persist')):
                out.append(f'| {label} | ' + ' | '.join(f'{p.loc[(t, h), c]:.3f}' if (t, h) in p.index else '' for t in GROUPS for h in HS) + ' |')
            out.append('')
    out += cahaba_table(df, seeds)
    # per-station scores: metric per station and seed, then mean over seeds per station
    num_s = ['N', 'RMSE', 'MAE', 'R2_NSE', 'KGE', 'PBIAS']
    gs = stn.groupby(['arm', 'target', 'station', 'H'])[num_s]
    st_long = pd.concat([gs.mean().add_suffix('_mean'), gs.std().add_suffix('_sd'), gs.size().rename('n_seeds')], axis=1).reset_index()
    st_long.to_csv(OUT_ST, index=False)
    ref = st_long[st_long.arm == 'C_satcap']
    out += ['## Table G. Station-by-station scores, reference model (C_satcap)',
            'Each station is scored on its own test series (per seed, then mean over 5 seeds). Cells: median across stations [min, max].',
            'Pooled = one score over all stations of the target together (GA 24; Ohio 14, i.e. including 03145483).', '',
            '| target | stations | metric | ' + ' | '.join(f'H{h}' for h in HS) + ' |', '|---|---|---|' + '---|' * len(HS)]
    for t in MULTI:
        r, pooled = ref[ref.target == t], long[(long.arm == 'C_satcap') & (long.target == (f'{t}_all' if f'{t}_all' in set(long.target) else t))]
        for col, label, _ in METRICS:
            q = r.groupby('H')[col + '_mean']
            out.append(f'| {t} | {r.station.nunique()} | {label}, per station | ' + ' | '.join(
                f'{q.median()[h]:.3f} [{q.min()[h]:.3f}, {q.max()[h]:.3f}]' for h in HS) + ' |')
            out.append(f'| {t} | | {label}, pooled | ' + ' | '.join(f'{pooled[pooled.H == h][col + "_mean"].iloc[0]:.3f}' for h in HS) + ' |')
    out += ['', '**Ohio, each station, H7 and H14** (N = test days scored at H7; station 3145483 has no training labels)', '',
            '| station | N | R2 = NSE H7 | RMSE H7 | KGE H7 | R2 = NSE H14 | RMSE H14 | KGE H14 |', '|---|---|---|---|---|---|---|---|']
    o = ref[ref.target == 'Ohio'].set_index(['station', 'H'])
    for s_ in sorted(o.index.get_level_values(0).unique(), key=lambda x: o.loc[(x, 14), 'R2_NSE_mean']):
        out.append(f'| {s_} | {o.loc[(s_, 7), "N_mean"]:.0f} | ' + ' | '.join(
            f'{o.loc[(s_, h), c + "_mean"]:.3f}' for h in (7, 14) for c in ('R2_NSE', 'RMSE', 'KGE')) + ' |')
    out += ['', 'All arms, GA and Ohio, every station and horizon: `RESULTS_TABLES_by_station.csv`.', '']
    out += ['## Not from these runs (separate work)',
            '- PGSTNN on GA: plan and code findings in `project-memory/2026-12-01_pgstnn_clean_rerun_plan.md`; native rerun in `results/baseline_pgstnn_clean/native/`.',
            '- Low-DO event recall / precision (2 mg/L, station p10) for C_satcap and C_T*: `results/lab_pc_2026-11-20/cpu/metrics/`.', '']
    OUT_MD.write_text('\n'.join(out), encoding='utf-8')
    print(f'wrote {OUT_MD.name} and {OUT_CSV.name}: {len(df)} (arm, seed, group, H) rows; finished seeds per arm: {seeds}')
    sN = stn.groupby(['arm', 'seed', 'target', 'H']).N.sum().reset_index().merge(
        df.assign(target=df.target.str.replace('_all', '', regex=False))[lambda x: ~df.target.isin(['Ohio', 'Ohio_03145483'])],
        on=['arm', 'seed', 'target', 'H'], suffixes=('_st', ''))
    print(f'wrote {OUT_ST.name}: {len(st_long)} (arm, station, H) rows; station N sums vs pooled N: {(sN.N_st != sN.N).sum()} mismatches of {len(sN)}')
    # check 1: recomputed R2 / RMSE (GA, Mendota, Ohio_all) vs the values the runs printed
    tgt = df.assign(target=df.target.str.replace('_all', '', regex=False))[lambda x: ~df.target.isin(['Ohio', 'Ohio_03145483'])]
    c = logs.merge(tgt, on=['arm', 'seed', 'target', 'H'], suffixes=('_log', ''))
    print(f'check vs run logs: {len(c)} rows of {len(logs)} log rows, max |dR2|={abs(c.R2 - c.R2_NSE).max():.2g}, '
          f'max |dRMSE|={abs(c.RMSE_log - c.RMSE).max():.2g}, N mismatches={(c.N_log != c.N).sum()}')
    # check 2: vs the lab PC metrics file for the arms it holds
    if LAB_METRICS.exists():
        c = pd.read_csv(LAB_METRICS).merge(long, on=['arm', 'target', 'H'], suffixes=('_lab', ''))
        print(f'check vs {LAB_METRICS.relative_to(REPO)}: {len(c)} rows, max |d| ' +
              ', '.join(f'{k}={abs(c[k + "_mean_lab"] - c[k + "_mean"]).max():.2g}' for k in ('R2_NSE', 'RMSE', 'KGE', 'MAE', 'PBIAS')))


if __name__ == '__main__':
    main()
