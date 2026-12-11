"""NEON lake target panels v1 (2026-12-11): Little Rock Lake (LIRO) and Prairie Pothole (PRPO).
Source: NEON Ecological Forecasting Challenge targets, Zenodo record 11087208 (CC-BY-4.0), file
targets/targets_2016-2023.csv (daily mean surface DO mg/L and water temperature degC, top 1 m; Olsson et al. 2025,
Ecol. Appl. 35(1) e70004). Neither lake is in pretrain_pool_v2_rivers.
Output: data/neon_v1/{LIRO,PRPO}_wq.csv, one row per calendar day from first to last observation (missing = NaN),
columns datetime, do, temp. Values copied unchanged."""
from pathlib import Path
import pandas as pd
REPO = Path(__file__).resolve().parents[1]
SRC = REPO / 'data/external/neon_challenge_2023_zenodo11087208/targets/targets_2016-2023.csv'
OUT = REPO / 'data/neon_v1'; OUT.mkdir(parents=True, exist_ok=True)
t = pd.read_csv(SRC, parse_dates=['datetime'])
for site in ['LIRO', 'PRPO']:
    w = t[t.site_id == site].pivot_table(index='datetime', columns='variable', values='observation', aggfunc='first')
    w = w.rename(columns={'oxygen': 'do', 'temperature': 'temp'}).sort_index()
    w = w.asfreq('D')
    w.index.name = 'datetime'
    w[['do', 'temp']].to_csv(OUT / f'{site}_wq.csv')
    print(f'[neon] {site}: {w.index.min().date()}..{w.index.max().date()}, {len(w)} days, DO days {int(w.do.notna().sum())}, '
          f'temp days {int(w.temp.notna().sum())}; DO in last 365 days {int(w.do.iloc[-365:].notna().sum())}')
