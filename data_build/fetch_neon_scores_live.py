"""Extract LIRO/PRPO daily-oxygen score rows from the EFI NEON challenge live scores bucket.

Source: https://sdsc.osn.xsede.org/bio230014-bucket01/challenges/scores/bundled-parquet/
        project_id=neon4cast/duration=P1D/variable=oxygen/model_id=*/data_0.parquet
Only row groups whose site_id min/max range includes LIRO or PRPO are fetched (HTTP range reads),
then rows are filtered exactly. Out: data/external/neon_challenge_live_2026-12-11/scores_LIRO_PRPO.parquet
+ fetch_log.csv (model, file size, row groups read, rows kept).
"""
import io, sys, urllib.request
from pathlib import Path
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

B = 'https://sdsc.osn.xsede.org/bio230014-bucket01/'
OUT = Path(__file__).resolve().parents[1] / 'data/external/neon_challenge_live_2026-12-11'
SITES = ['LIRO', 'PRPO']
COLS = ['reference_datetime', 'site_id', 'datetime', 'observation', 'mean', 'median', 'crps', 'model_id']


class RF(io.RawIOBase):
    def __init__(s, url, size): s.u, s.n, s.p = url, size, 0
    def readable(s): return True
    def seekable(s): return True
    def tell(s): return s.p
    def seek(s, o, w=0): s.p = {0: o, 1: s.p + o, 2: s.n + o}[w]; return s.p
    def read(s, k=-1):
        if k < 0: k = s.n - s.p
        if k == 0 or s.p >= s.n: return b''
        r = urllib.request.Request(s.u, headers={'Range': f'bytes={s.p}-{min(s.n, s.p + k) - 1}'})
        b = urllib.request.urlopen(r, timeout=120).read(); s.p += len(b); return b
    def readinto(s, b): d = s.read(len(b)); b[:len(d)] = d; return len(d)


def main(listing):
    frames, log = [], []
    for line in open(listing):
        key, *_, size = line.split()
        m = key.split('model_id=')[1].split('/')[0]
        pf = pq.ParquetFile(RF(B + key, int(size)))
        names = pf.schema_arrow.names
        si = names.index('site_id')
        rgs = [g for g in range(pf.metadata.num_row_groups)
               if (st := pf.metadata.row_group(g).column(si).statistics) is None or not st.has_min_max
               or any(st.min <= s <= st.max for s in SITES)]
        kept = 0
        if rgs:
            t = pf.read_row_groups(rgs, columns=[c for c in COLS if c in names])
            df = t.to_pandas()
            df = df[df.site_id.isin(SITES)]
            if 'model_id' not in df: df['model_id'] = m
            df['model_id'] = m
            kept = len(df)
            if kept: frames.append(df)
        log.append(dict(model=m, file_bytes=int(size), row_groups=pf.metadata.num_row_groups, row_groups_read=len(rgs), rows_kept=kept))
        print(f'[fetch] {m}: read {len(rgs)}/{pf.metadata.num_row_groups} row groups, kept {kept} LIRO/PRPO rows', flush=True)
    pd.DataFrame(log).to_csv(OUT / 'fetch_log.csv', index=False)
    all_ = pd.concat(frames, ignore_index=True)
    for c in ['reference_datetime', 'datetime']:
        all_[c] = pd.to_datetime(all_[c], utc=True)
    all_.to_parquet(OUT / 'scores_LIRO_PRPO.parquet', index=False)
    print('[fetch] total rows', len(all_), 'models', all_.model_id.nunique())


if __name__ == '__main__':
    main(sys.argv[1])
