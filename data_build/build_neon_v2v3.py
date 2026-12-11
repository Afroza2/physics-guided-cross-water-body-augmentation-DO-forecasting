"""NEON lake target panels for later test years (2026-12-11): LIRO and PRPO, cut so that the test year
(last 365 forecast-start days in run.py) is 2024 (neon_v2, data <= 2024-11-30) or 2025 (neon_v3, data <= 2025-11-30).
Source: live NEON challenge targets, https://sdsc.osn.xsede.org/bio230014-bucket01/challenges/targets/
project_id=neon4cast/duration=P1D/aquatics-targets.csv.gz (downloaded 2026-12-11, md5 75d5c4b384c7cb237c32623249129069,
data/external/neon_challenge_live_2026-12-11/). Same variables and layout as data/neon_v1 (build_neon_v1.py):
daily mean surface DO (mg/L) and water temperature (degC), values unchanged, one row per calendar day, trailing
days with neither variable dropped. Also checks live vs Zenodo (v1) values on the overlapping days."""
from pathlib import Path
import pandas as pd
REPO = Path(__file__).resolve().parents[1]
SRC = REPO / 'data/external/neon_challenge_live_2026-12-11/aquatics-targets.csv.gz'
t = pd.read_csv(SRC)
t = t[t.site_id.isin(['LIRO', 'PRPO']) & t.variable.isin(['oxygen', 'temperature'])]
t['datetime'] = pd.to_datetime(t.datetime).dt.tz_localize(None)
for ver, cut in [('neon_v2', '2024-11-30'), ('neon_v3', '2025-11-30')]:
    out = REPO / 'data' / ver; out.mkdir(parents=True, exist_ok=True)
    for site in ['LIRO', 'PRPO']:
        w = t[t.site_id == site].pivot_table(index='datetime', columns='variable', values='observation', aggfunc='first')
        w = w.rename(columns={'oxygen': 'do', 'temperature': 'temp'}).sort_index()
        w = w[w.index <= cut].dropna(how='all')
        w = w.asfreq('D'); w.index.name = 'datetime'
        w[['do', 'temp']].to_csv(out / f'{site}_wq.csv')
        v1 = pd.read_csv(REPO / f'data/neon_v1/{site}_wq.csv', parse_dates=['datetime']).set_index('datetime')
        j = v1.join(w, rsuffix='_live', how='inner').dropna(subset=['do', 'do_live'])
        print(f'[neon {ver}] {site}: {w.index.min().date()}..{w.index.max().date()}, DO days {int(w.do.notna().sum())}, '
              f'DO in last 365 days {int(w.do.iloc[-365:].notna().sum())}; live vs v1 DO on {len(j)} shared days: '
              f'max |diff| {(j.do - j.do_live).abs().max():.2e} mg/L')
