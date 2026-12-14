"""Hourly Cahaba panel v2 = v1 DO (unchanged) + hourly water temperature (USGS iv param 00010).

Why: the physics baseline (DOsat(T)) needs temperature; FSGCN itself used DO only.
Inputs: data/cahaba_fsgcn_hourly_v1/Cahaba_DO_hourly_2017-03-03_2019-08-09.csv (read only),
        data_build/reference/fsgcn_cahaba_temp_2026-12-14/iv_T_<site>.json.gz (raw USGS, fetched 2026-12-14, query.txt).
Output: data/cahaba_fsgcn_hourly_v2/Cahaba_DO_T_hourly_2017-03-03_2019-08-09.csv (v1 columns + temp_c, n_temp_readings).
"""
import gzip, json
from pathlib import Path
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
V1 = REPO / 'data/cahaba_fsgcn_hourly_v1/Cahaba_DO_hourly_2017-03-03_2019-08-09.csv'
REF = REPO / 'data_build/reference/fsgcn_cahaba_temp_2026-12-14'
OUT = REPO / 'data/cahaba_fsgcn_hourly_v2'

do = pd.read_csv(V1, dtype={'station_id': str}, parse_dates=['datetime_utc'])
tf = []
for site in do.station_id.unique():
    j = json.load(gzip.open(REF / f'iv_T_{site}.json.gz'))
    rows = [(v['dateTime'], float(v['value'])) for ts in j['value']['timeSeries'] for blk in ts['values'] for v in blk['value']]
    d = pd.DataFrame(rows, columns=['t', 'temp'])
    d['t'] = pd.to_datetime(d.t, utc=True)
    d = d[d.temp > -999]
    h = d.set_index('t').resample('1h').temp.agg(['mean', 'count']).rename(columns={'mean': 'temp_c', 'count': 'n_temp_readings'})
    h = h.rename_axis('datetime_utc').reset_index(); h['station_id'] = site
    tf.append(h)
t = pd.concat(tf)
out = do.merge(t, on=['datetime_utc', 'station_id'], how='left')
out['n_temp_readings'] = out.n_temp_readings.fillna(0).astype(int)
assert len(out) == len(do) and out.do_mgl.equals(do.do_mgl)   # v1 rows unchanged
OUT.mkdir(parents=True, exist_ok=True)
f = OUT / 'Cahaba_DO_T_hourly_2017-03-03_2019-08-09.csv'
out.to_csv(f, index=False)
print(f'[cahaba v2] wrote {f} ({len(out)} rows). v1 DO column identical.')
print(out.groupby('station_id').agg(hours_do=('do_mgl', 'count'), hours_temp=('temp_c', 'count'),
      hours_both=('temp_c', lambda x: int((x.notna() & out.loc[x.index, 'do_mgl'].notna()).sum())),
      temp_mean=('temp_c', 'mean')).round(1).to_string())
