"""FSGCN-matched hourly Cahaba benchmark (Qiao et al., IEEE TASE 2025, Table III, Alabama dataset).

Setting copied from the paper (p.5): hourly DO, 5 Cahaba stations, 2017-03-03..2019-08-09,
chronological split 7:1:2, multi-step forecast, RMSE/MAE/MAPE at 5/10/15 steps (= hours).
Their 5 stations are not named -> we run every 5-of-6 set (6 sets) and report mean and range.

Our model (trained from scratch per set, like FSGCN; no pretraining):
  input  = last LOOKBACK hours per station: DO, water temp, DOsat(T) (Benson-Krause, model_v3.data.do_sat_np),
           observed-mask, hour-of-day sin/cos, station one-hot. Missing DO/T filled with last value (mask says so).
  target = DO(t+h) - DOsat(T(t)), h = 1..15, z-scored on train (physics-anchored anomaly, like the daily model).
  model  = Transformer encoder (model_v3.model.TransformerTemporalEncoder) + linear head to 15 horizons.
  stop   = early stopping on EMA-smoothed val loss (no fixed epoch count).
Scored cells = test hours t with DO(t) and DO(t+h) observed (same rule as persistence_check.txt), so persistence
on these cells must reproduce persistence_check.txt for set A (checked and printed: PASS/FAIL).

Usage: python scripts/fsgcn_hourly.py --set A --seed 1337 [--device cuda] [--max-epochs-cap 200]
Output: results/fsgcn_hourly_v1/preds_<set>_s<seed>.csv and summary_<set>_s<seed>.csv
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from model_v3.data import do_sat_np  # noqa: E402
from model_v3.model import TransformerTemporalEncoder  # noqa: E402

PANEL = REPO / 'data/cahaba_fsgcn_hourly_v2/Cahaba_DO_T_hourly_2017-03-03_2019-08-09.csv'
OUT = REPO / 'results/fsgcn_hourly_v1'
ALL = ['02423130', '02423160', '02423496', '02423555', '02423647', '02423380']
NAMES = {'02423130': 'Trussville', '02423160': 'Whites Chapel', '02423496': 'Hoover', '02423555': 'Helena',
         '02423647': 'West Blocton', '02423380': 'Mountain Brook'}
# set A = paper's most likely five (no Mountain Brook); sets B..F each drop one of the A stations for Mountain Brook
SETS = {'A': [s for s in ALL if s != '02423380']}
for k, drop in zip('BCDEF', ALL[:5]):
    SETS[k] = [s for s in ALL if s != drop]
H = 15
REPORT_H = [5, 10, 15]
PERSIST_A = {5: (0.972, 18440), 10: (1.413, 18373), 15: (1.381, 18326)}  # persistence_check.txt, set A
FSGCN = {5: (0.29, 0.21, 2.78), 10: (0.37, 0.27, 3.51), 15: (0.41, 0.29, 3.87)}  # Table III p.6 (RMSE, MAE, MAPE%)


def metrics(y, p):
    e = p - y
    rmse = float(np.sqrt(np.mean(e ** 2))); mae = float(np.mean(np.abs(e)))
    mape = float(np.mean(np.abs(e) / np.abs(y)) * 100)
    nse = float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))
    r = np.corrcoef(y, p)[0, 1]
    kge = float(1 - np.sqrt((r - 1) ** 2 + (p.std() / y.std() - 1) ** 2 + (p.mean() / y.mean() - 1) ** 2))
    return dict(RMSE=rmse, MAE=mae, MAPE=mape, R2=float(r ** 2), NSE=nse, KGE=kge, N=int(len(y)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='A', choices=list(SETS))
    ap.add_argument('--seed', type=int, default=1337)
    ap.add_argument('--lookback', type=int, default=48)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--max-epochs-cap', type=int, default=200, help='safety cap only; early stopping decides')
    ap.add_argument('--patience', type=int, default=10)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    st = SETS[a.set]
    print(f'[FSGCN-hourly] Set {a.set}: {", ".join(NAMES[s] for s in st)}. Seed {a.seed}. Lookback {a.lookback} h, horizons 1..{H} h.')

    df = pd.read_csv(PANEL, dtype={'station_id': str}, parse_dates=['datetime_utc'])
    df = df[df.station_id.isin(st)]
    DO = df.pivot(index='datetime_utc', columns='station_id', values='do_mgl')[st].to_numpy()
    T = df.pivot(index='datetime_utc', columns='station_id', values='temp_c')[st].to_numpy()
    times = df.datetime_utc.drop_duplicates().sort_values().to_numpy()
    n = len(times); i_tr, i_va = int(n * 0.7), int(n * 0.8)
    print(f'[FSGCN-hourly] {n} hours. Split 7:1:2 -> train to {str(times[i_tr-1])[:10]}, val to {str(times[i_va-1])[:10]}, '
          f'test {str(times[i_va])[:10]}..{str(times[-1])[:10]}.')

    obs = ~np.isnan(DO)
    Tf = pd.DataFrame(T).ffill().bfill().to_numpy()
    DOf = pd.DataFrame(DO).ffill().bfill().to_numpy()
    sat = do_sat_np(Tf)
    hr = pd.DatetimeIndex(times).hour.to_numpy()
    mu = {k: np.nanmean(v[:i_tr]) for k, v in dict(do=DO, t=T).items()}
    sd = {k: np.nanstd(v[:i_tr]) for k, v in dict(do=DO, t=T).items()}
    anom_tr = (DO[:i_tr] - sat[:i_tr])
    am, asd = np.nanmean(anom_tr), np.nanstd(anom_tr)
    S = len(st)
    feat = np.stack([(DOf - mu['do']) / sd['do'], (Tf - mu['t']) / sd['t'], (sat - mu['do']) / sd['do'], obs.astype(float),
                     np.repeat(np.sin(2 * np.pi * hr / 24)[:, None], S, 1), np.repeat(np.cos(2 * np.pi * hr / 24)[:, None], S, 1)], -1)
    feat = np.concatenate([feat, np.broadcast_to(np.eye(S)[None], (n, S, S))], -1).astype(np.float32)  # (n, S, F)

    def cells(lo, hi):  # forecast origins t in [lo, hi) with DO(t) observed and full lookback
        t = np.arange(max(lo, a.lookback - 1), hi - 1)
        out = [(ti, s) for s in range(S) for ti in t if obs[ti, s]]
        return np.array(out)

    def batch(c):
        ti, s = c[:, 0], c[:, 1]
        idx = ti[:, None] + np.arange(-a.lookback + 1, 1)[None]
        x = feat[idx, s[:, None]]
        fut = ti[:, None] + np.arange(1, H + 1)[None]
        fut_c = np.clip(fut, 0, n - 1)
        y = (DO[fut_c, s[:, None]] - sat[ti, s][:, None] - am) / asd
        y[fut >= n] = np.nan
        return torch.from_numpy(x), torch.from_numpy(y.astype(np.float32))

    ctr, cva, cte = cells(0, i_tr), cells(i_tr, i_va), cells(i_va, n)
    print(f'[FSGCN-hourly] forecast origins: train {len(ctr)}, val {len(cva)}, test {len(cte)}.')
    dev = torch.device(a.device)
    enc = TransformerTemporalEncoder(feat.shape[-1], d_model=64, n_layers=2, nhead=4, dropout=0.1, max_len=a.lookback + 8)
    with torch.no_grad():
        d_out = enc(batch(ctr[:2])[0]).shape[-1]
    model = nn.Sequential(enc, nn.Linear(d_out, H)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    def loss_on(c, train):
        model.train(train); tot, cnt = 0.0, 0
        perm = np.random.permutation(len(c)) if train else np.arange(len(c))
        for k in range(0, len(c), 256):
            x, y = batch(c[perm[k:k + 256]]); x, y = x.to(dev), y.to(dev)
            with torch.set_grad_enabled(train):
                p = model(x); m = ~torch.isnan(y)
                l = ((p - torch.nan_to_num(y)) ** 2 * m).sum() / m.sum().clamp(min=1)
                if train:
                    opt.zero_grad(); l.backward(); opt.step()
            tot += l.item() * len(x); cnt += len(x)
        return tot / cnt

    best, ema, bad, state, t0 = np.inf, None, 0, None, time.time()
    for ep in range(a.max_epochs_cap):
        tr = loss_on(ctr, True); va = loss_on(cva, False)
        ema = va if ema is None else 0.7 * ema + 0.3 * va
        if ema < best - 1e-4:
            best, bad, state = ema, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if ep % 5 == 0:
            print(f'  epoch {ep}: train {tr:.4f} val {va:.4f} (EMA {ema:.4f})')
        if bad >= a.patience:
            print(f'[FSGCN-hourly] early stop at epoch {ep} (EMA val did not improve for {a.patience} epochs). {time.time()-t0:.0f} s.')
            break
    model.load_state_dict(state); model.eval()

    preds = []
    with torch.no_grad():
        for k in range(0, len(cte), 1024):
            preds.append(model(batch(cte[k:k + 1024])[0].to(dev)).cpu().numpy())
    P = np.concatenate(preds) * asd + am + sat[cte[:, 0], cte[:, 1]][:, None]
    rows, summ = [], []
    print(f'[FSGCN-hourly] Test results, set {a.set}, mg/L. Scored cells: DO observed at t and t+h (same rule as persistence).')
    for h in range(1, H + 1):
        fut = cte[:, 0] + h; ok = fut < n
        ok[ok] = obs[fut[ok], cte[ok, 1]]
        y = DO[fut[ok], cte[ok, 1]]; p = P[ok, h - 1]; pp = DO[cte[ok, 0], cte[ok, 1]]
        for (ti, s), yy, p1, p0 in zip(cte[ok], y, p, pp):
            rows.append((str(times[ti]), st[s], h, yy, p1, p0))
        if h in REPORT_H:
            mo, mp = metrics(y, p), metrics(y, pp)
            summ.append(dict(set=a.set, seed=a.seed, H=h, model='ours', **mo)); summ.append(dict(set=a.set, seed=a.seed, H=h, model='persistence', **mp))
            chk = ''
            if a.set == 'A':
                r0, n0 = PERSIST_A[h]; chk = 'PASS' if (abs(mp['RMSE'] - r0) < 6e-4 and mp['N'] == n0) else f'FAIL (expected {r0}, N {n0})'
                chk = f' | persistence check vs persistence_check.txt: {chk}'
            f = FSGCN[h]
            print(f'  h={h:2d} h  ours RMSE {mo["RMSE"]:.3f} MAE {mo["MAE"]:.3f} MAPE {mo["MAPE"]:.2f}% NSE {mo["NSE"]:.3f} KGE {mo["KGE"]:.3f} | '
                  f'persistence RMSE {mp["RMSE"]:.3f} | FSGCN (reported) RMSE {f[0]} MAE {f[1]} MAPE {f[2]}% | N {mo["N"]}{chk}')
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=['datetime_utc', 'station_id', 'H', 'obs', 'pred', 'persistence']).to_csv(OUT / f'preds_{a.set}_s{a.seed}.csv', index=False)
    pd.DataFrame(summ).to_csv(OUT / f'summary_{a.set}_s{a.seed}.csv', index=False)
    print(f'[FSGCN-hourly] wrote {OUT}/preds_{a.set}_s{a.seed}.csv, summary_{a.set}_s{a.seed}.csv')


if __name__ == '__main__':
    main()
