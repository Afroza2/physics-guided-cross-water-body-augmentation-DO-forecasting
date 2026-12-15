"""Hourly Cahaba DO panel matching FSGCN (Qiao et al., IEEE TASE 2025) Alabama dataset.

Paper: 5 Cahaba River stations, hourly, 2017-03-03 to 2019-08-09, USGS NWIS, DO only, split 7:1:2.
Station IDs are not given in the paper; all 6 main-stem candidates are kept here, flagged by set
(see data_build/reference/fsgcn_cahaba_stations_2026-11-10/README.md).
Input: raw USGS iv responses saved in that reference folder (15-min DO, param 00300).
Output: data/cahaba_fsgcn_hourly_v1/Cahaba_DO_hourly_2017-03-03_2019-08-09.csv (long format).
"""
import gzip
import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
REF = REPO / 'data_build/reference/fsgcn_cahaba_stations_2026-11-10'
OUT = REPO / 'data/cahaba_fsgcn_hourly_v1'
START, END = '2017-03-03', '2019-08-10'   # END exclusive -> last day 2019-08-09
# set A = most likely FSGCN five; Mountain Brook is the alternative to one of Helena/West Blocton
SITES = {'02423130': ('CAHABA RIVER AT TRUSSVILLE', 'A'),
         '02423160': ('CAHABA RIVER NEAR WHITES CHAPEL', 'A'),
         '02423496': ('CAHABA RIVER NEAR HOOVER', 'A'),
         '02423555': ('CAHABA RIVER NEAR HELENA', 'A'),
         '02423647': ('CAHABA RIVER NEAR WEST BLOCTON', 'A'),
         '02423380': ('CAHABA RIVER NEAR MOUNTAIN BROOK', 'alt')}

frames = []
for site, (name, cand) in SITES.items():
    j = json.load(gzip.open(REF / f'iv_DO_{site}.json.gz'))
    rows = [(v['dateTime'], float(v['value']), 'P' in v.get('qualifiers', []))
            for ts in j['value']['timeSeries'] for blk in ts['values'] for v in blk['value']]
    d = pd.DataFrame(rows, columns=['t', 'do', 'prov'])
    d['t'] = pd.to_datetime(d.t, utc=True)
    d = d[d.do > -999]
    h = d.set_index('t').resample('1h').agg({'do': ['mean', 'count'], 'prov': 'max'})
    h.columns = ['do_mgl', 'n_readings', 'do_provisional']
    h = h.reindex(pd.date_range(START, END, freq='1h', tz='UTC', inclusive='left'))
    h['n_readings'] = h.n_readings.fillna(0).astype(int)
    h['do_provisional'] = h.do_provisional.astype('boolean')
    h = h.rename_axis('datetime_utc').reset_index()
    h.insert(1, 'station_id', site)
    h.insert(2, 'station_name', name)
    h.insert(3, 'fsgcn_candidate_set', cand)
    frames.append(h)

df = pd.concat(frames, ignore_index=True)
OUT.mkdir(parents=True, exist_ok=True)
f = OUT / 'Cahaba_DO_hourly_2017-03-03_2019-08-09.csv'
df.to_csv(f, index=False)
s = df.groupby('station_id').agg(hours_with_do=('do_mgl', 'count'), first=('datetime_utc', lambda x: x[df.loc[x.index, 'do_mgl'].notna()].min()),
                                 last=('datetime_utc', lambda x: x[df.loc[x.index, 'do_mgl'].notna()].max()),
                                 provisional_hours=('do_provisional', lambda x: int(x.fillna(False).sum())))
print(f'wrote {f} ({len(df)} rows)')
print(s.to_string())
