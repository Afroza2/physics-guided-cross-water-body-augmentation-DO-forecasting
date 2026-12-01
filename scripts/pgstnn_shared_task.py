"""PGSTNN on the shared task: daily GA data, forecasts out to 14 days, scored on PISTNN's GA test cells.

    python scripts/pgstnn_shared_task.py --work <dir outside OneDrive>
        -> results/baseline_pgstnn_clean/shared_task/{metrics_by_run.csv, metrics_mean_sd.csv, SHARED_TASK.md,
           build_log.txt, preds/*.npz}

The author's model code (baseline_pgstnn/, identical to PGSTNNcode&data/codes/) is executed UNCHANGED with
runpy; only command-line arguments differ from the defaults: --out_len 14, --in_len, --tr, --seed.
Everything else is the author default (lr 1e-3, hidden 16, batch 64, epochs 100, fr 0.2, alpha 1, beta 1,
delta 0.8, speed 2 — speed has no effect, see project-memory/2026-12-01_pgstnn_clean_rerun_plan.md).

Data: data/all_wq_v3/GA_stations_daily_wq_v3.csv -> arrays in the author's layout (time, feature, station),
features DO, TEMP, EC, PH, gage height (water_level_m), stations in link-matrix order, gaps filled by linear
interpolation and x min-max scaled per feature over the whole record, both as in the author's
data_preprocess.py. One padding row is appended because the author's window loop drops the last window.

Test cells = PISTNN's: origin days 2021-04-03 .. 2022-04-02, target = origin + H, H in 1,3,5,7,14, scored only
where PISTNN has a real DO observation (do_obs of the C_satcap prediction files). Training windows are those
whose last target day is on or before 2021-04-03, so no test-period label is trained on.

Two training set-ups x three ways of choosing the epoch (the author's code reports the epoch with the lowest
TEST RMSE; that is kept as one labelled variant, not as the headline):
  train_all : train on all pre-test windows.  selections: best_test_epoch (as authored), last_epoch
  train_val : train on the first 85 % of pre-test windows, last 15 % = validation.  selection: best_val_epoch
Metrics: RMSE, MAE (mg/L), R2 = NSE, KGE, PBIAS — same formulas as scripts/results_tables.py.

--epochs N (default 100 = author default) writes to shared_task/epochs<N>/ instead. Reason: the daily task has
about 430 training windows (7 batches per epoch) against about 14,000 in the hourly task, so 100 epochs is
roughly 30x fewer gradient steps than in the author's own setting; in the 100-epoch runs the lowest test RMSE
was at the last epoch in almost every run, i.e. the model was still improving.
"""
import argparse
import os
import runpy
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
from results_tables import score  # noqa: E402

AUTH = REPO / 'baseline_pgstnn'
CSV = REPO / 'data/all_wq_v3/GA_stations_daily_wq_v3.csv'
LINK = REPO / 'model_v3/assets/GA_link_mtx_phy.xlsx'
CELLS = REPO / 'results/lab_pc_2026-11-20/inputs/lab-gpu-results_76a7f4e'
OUT = REPO / 'results/baseline_pgstnn_clean/shared_task'
FEATS = ['DO', 'TEMP', 'EC', 'PH', 'water_level_m']
HS, OUT_LEN, TEST0 = [1, 3, 5, 7, 14], 14, '2021-04-03'
SEEDS = [2022, 1337, 42, 123, 7, 2024]      # author's seed + PISTNN's five
PISTNN_SEEDS = [1337, 42, 123, 7, 2024]


def build(work):
    stations = [int(s) for s in pd.read_excel(LINK, header=0, index_col=0).index]
    d = pd.read_csv(CSV, parse_dates=['datetime'])
    idx = pd.date_range(d.datetime.min(), d.datetime.max(), freq='D')
    log, arr = [f'days {idx[0].date()} .. {idx[-1].date()} ({len(idx)}), stations {len(stations)} in link-matrix order'], []
    for f in FEATS:
        p = d.pivot(index='datetime', columns='site_no', values=f).reindex(index=idx, columns=stations)
        log.append(f'{f}: {int(p.isna().sum().sum())} of {p.size} station-days filled by linear interpolation '
                   f'({100 * p.isna().sum().sum() / p.size:.2f} %), worst station {100 * p.isna().mean().max():.1f} %')
        arr.append(p.interpolate(method='linear', axis=0, limit_direction='both').to_numpy(float))
    allx = np.stack(arr, axis=1)                      # (T, 5, 24)
    assert not np.isnan(allx).any()
    y = allx[:, 0:1, :].copy()                        # DO, mg/L
    x = allx.copy()
    for f in range(x.shape[1]):                       # min-max per feature over the whole record (as authored)
        x[:, f, :] = (x[:, f, :] - x[:, f, :].min()) / (x[:, f, :].max() - x[:, f, :].min())
    (work / 'data').mkdir(parents=True, exist_ok=True)
    np.save(work / 'data/x.npy', np.concatenate([x, x[-1:]]))     # + 1 padding row (never a target of a real window)
    np.save(work / 'data/y.npy', np.concatenate([y, y[-1:]]))
    shutil.copy(LINK, work / 'data/link_mtx_phy.xlsx')
    (work / 'code').mkdir(exist_ok=True)
    (work / 'result').mkdir(exist_ok=True)
    for f in AUTH.glob('*.py'):
        shutil.copy(f, work / 'code')
    (work / 'code/tqdm.py').write_text('def trange(n, *a, **k):\n    return range(n)\n')
    return idx, stations, log


def run_author(work, in_len, train_size, n_rows, seed, epochs):
    """Execute the unmodified PGSTNN.py; return per-epoch predictions (epochs, windows, 14, 24) in mg/L and its test RMSE list."""
    tr = (train_size + 0.5) / n_rows
    assert int(n_rows * tr) == train_size
    cwd, argv = os.getcwd(), sys.argv
    os.chdir(work / 'code')
    sys.path.insert(0, str(work / 'code'))
    sys.argv = ['PGSTNN.py', '--out_len', str(OUT_LEN), '--in_len', str(in_len), '--tr', repr(tr), '--seed', str(seed), '--epochs', str(epochs)]
    try:
        g = runpy.run_path('PGSTNN.py', run_name='__main__')
    finally:
        os.chdir(cwd)
        sys.argv = argv
        sys.path.remove(str(work / 'code'))
    return np.stack(g['pre']).astype(np.float32), np.stack(g['obs']).astype(np.float32)[0], list(g['rmse'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True, help='scratch folder outside OneDrive (rebuilt each run)')
    ap.add_argument('--in-lens', default='12,14', help='12 = author default; 14 = PISTNN lookback')
    ap.add_argument('--epochs', type=int, default=100, help='100 = author default')
    ap.add_argument('--setups', default='train_all,train_val', help='subset of train_all,train_val')
    args = ap.parse_args()
    global OUT
    if args.epochs != 100:
        OUT = OUT / f'epochs{args.epochs}'
    setups = args.setups.split(',')
    if len(setups) == 1:
        OUT = OUT.parent / (OUT.name + '_' + setups[0])
    work = Path(args.work)
    shutil.rmtree(work, ignore_errors=True)
    idx, stations, log = build(work)
    T, n_rows = len(idx), len(idx) + 1
    o0 = idx.get_loc(pd.Timestamp(TEST0))
    cells = {s: pd.read_csv(CELLS / f'abl_C_satcap_s{s}_GA.csv', dtype={'station': str}, parse_dates=['forecast_day']) for s in PISTNN_SEEDS}
    c0 = cells[PISTNN_SEEDS[0]][['forecast_day', 'station', 'H', 'do_obs']].assign(station=lambda x: x.station.astype(int))
    (OUT / 'preds').mkdir(parents=True, exist_ok=True)
    rows = []
    for s, c in cells.items():            # PISTNN reference on the same cells
        for h, gg in c.groupby('H'):
            rows.append(dict(model='PISTNN C_satcap', in_len=14, setup='', selection='val early stop', seed=s, epoch=np.nan,
                             H=int(h), **score(gg.do_obs, gg.do_pred)))
    for in_len in [int(v) for v in args.in_lens.split(',')]:
        n_pre = o0 - in_len - OUT_LEN + 2                       # windows whose last target day <= 2021-04-03
        n_tr_val = int(0.85 * n_pre)
        log.append(f'in_len {in_len}: pre-test windows {n_pre} (train_all), train_val {n_tr_val} train + {n_pre - n_tr_val} validation; '
                   f'windows total {n_rows - in_len - OUT_LEN}')
        for setup, train_size in (('train_all', n_pre), ('train_val', n_tr_val)):
            if setup not in setups:
                continue
            for seed in SEEDS:
                pre, obs, rmse = run_author(work, in_len, train_size, n_rows, seed, args.epochs)
                origin = np.arange(train_size, train_size + pre.shape[1]) + in_len - 1      # day index of last input day
                assert origin[-1] == T - OUT_LEN - 1, (origin[-1], T)
                test_w, val_w = origin >= o0, origin < o0
                if setup == 'train_all':
                    sel = {'best_test_epoch (as authored)': int(np.argmin(rmse)), 'last_epoch': len(rmse) - 1}
                else:
                    v_rmse = np.sqrt(((pre[:, val_w] - obs[None, val_w]) ** 2).mean(axis=(1, 2, 3)))
                    sel = {'best_val_epoch': int(np.argmin(v_rmse))}
                keep = {}
                for name, e in sel.items():
                    p = pre[e][test_w][:, [h - 1 for h in HS], :]                              # (origins, 5, 24)
                    long = pd.DataFrame({'forecast_day': np.repeat(idx[origin[test_w]], len(HS) * len(stations)),
                                         'H': np.tile(np.repeat(HS, len(stations)), test_w.sum()),
                                         'station': np.tile(stations, test_w.sum() * len(HS)), 'pred': p.reshape(-1)})
                    m = c0.merge(long, on=['forecast_day', 'station', 'H'], how='left')
                    assert m.pred.notna().all() and len(m) == len(c0), 'PGSTNN does not cover every PISTNN test cell'
                    for h, gg in m.groupby('H'):
                        rows.append(dict(model='PGSTNN', in_len=in_len, setup=setup, selection=name, seed=seed, epoch=e + 1,
                                         H=int(h), **score(gg.do_obs, gg.pred)))
                    keep[name.split(' ')[0]] = p
                np.savez_compressed(OUT / 'preds' / f'pgstnn_{setup}_in{in_len}_s{seed}.npz', origins=idx[origin[test_w]].strftime('%Y-%m-%d').to_numpy(),
                                    stations=np.array(stations), H=np.array(HS), **keep)
                print(f'in_len {in_len} {setup} seed {seed}: epochs chosen {dict((k, v + 1) for k, v in sel.items())}', flush=True)
    # sanity: PISTNN's observed value equals the daily csv value at origin + H
    yday = pd.DataFrame(np.load(work / 'data/y.npy')[:T, 0, :], index=idx, columns=stations)
    chk = c0.assign(csv=[yday.at[d + pd.Timedelta(days=int(h)), s] for d, s, h in zip(c0.forecast_day, c0.station, c0.H)])
    log.append(f'check: PISTNN do_obs vs daily csv at origin + H over {len(chk)} cells: max |diff| = {abs(chk.do_obs - chk.csv).max():.3g} mg/L')
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'metrics_by_run.csv', index=False)
    keys = ['model', 'in_len', 'setup', 'selection', 'H']
    num = ['N', 'RMSE', 'MAE', 'R2_NSE', 'KGE', 'PBIAS']
    g = df.groupby(keys, sort=False)[num]
    ms = pd.concat([g.mean().add_suffix('_mean'), g.std().add_suffix('_sd'), g.size().rename('n_seeds')], axis=1).reset_index()
    ms.to_csv(OUT / 'metrics_mean_sd.csv', index=False)
    (OUT / 'build_log.txt').write_text('\n'.join(log) + '\n')
    out = ['# PGSTNN vs PISTNN on the shared GA task (generated by scripts/pgstnn_shared_task.py; do not edit by hand)', '',
           f'Daily GA data, 24 stations, test origins {TEST0} .. 2022-04-02, target = origin + H, identical cells for every row (N per H in the CSV).',
           f'PGSTNN = the author code unchanged, author defaults except out_len 14, in_len, tr, seed, epochs = {args.epochs} (author default 100); seeds 2022, 1337, 42, 123, 7, 2024 (mean ± sd over 6).',
           'PISTNN C_satcap = lab RTX 5070 runs, seeds 1337, 42, 123, 7, 2024 (mean ± sd over 5). RMSE in mg/L.',
           '"best_test_epoch (as authored)" picks the epoch on the test set and is optimistic; read "best_val_epoch" or "last_epoch" for a like-for-like row.', '']
    for col, label in (('R2_NSE', 'R2 = NSE'), ('RMSE', 'RMSE, mg/L'), ('KGE', 'KGE')):
        out += [f'**{label}**', '', '| model | in_len | set-up | epoch chosen by | ' + ' | '.join(f'H{h}' for h in HS) + ' |', '|---|---|---|---|' + '---|' * len(HS)]
        for key, gg in ms.groupby(keys[:4], sort=False):
            gg = gg.set_index('H')
            out.append('| ' + ' | '.join(str(k) for k in key) + ' | ' + ' | '.join(f'{gg.at[h, col + "_mean"]:.3f} ± {gg.at[h, col + "_sd"]:.3f}' for h in HS) + ' |')
        out.append('')
    out += ['Build details and checks: `build_log.txt`. Per run: `metrics_by_run.csv` (with the epoch chosen). Chosen-epoch predictions: `preds/`.', '']
    (OUT / 'SHARED_TASK.md').write_text('\n'.join(out), encoding='utf-8')
    print('\n'.join(log))
    print((OUT / 'SHARED_TASK.md').read_text())


if __name__ == '__main__':
    main()
