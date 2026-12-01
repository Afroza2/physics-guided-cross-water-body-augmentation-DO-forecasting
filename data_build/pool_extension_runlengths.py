"""Longest gap-tolerant run of days with BOTH daily-mean DO (00300) and water temp (00010) observed,
from USGS NWIS daily-value RDB files (statCd 00003). Used for the 2026-12-01 pool-extension check.

    python data_build/pool_extension_runlengths.py <file.rdb> [...]  -> one line per site (gap 0 and gap <= 3 d)

A run may contain gaps of up to G consecutive missing days (G = 0, 3); length = first..last observed day.
Qualifiers are kept as-is (A = approved, P = provisional); counts of each are printed.
"""
import sys
import pandas as pd


def read_rdb(path):
    # multi-site files repeat a header block per site: split on header lines
    blocks, cur = [], []
    for line in open(path):
        if line.startswith('#'):
            continue
        if line.startswith('agency_cd'):
            cur = [line]; blocks.append(cur)
        elif cur and not line.startswith('5s'):
            cur.append(line)
    import io
    out = []
    for blk in blocks:
        g = pd.read_csv(io.StringIO(''.join(blk)), sep='\t', dtype=str)
        if g.empty:
            continue
        site = g.site_no.iloc[0]
        do_c = [c for c in g.columns if c.endswith('_00300_00003')]
        t_c = [c for c in g.columns if c.endswith('_00010_00003')]
        if not do_c or not t_c:
            continue
        # several time series per parameter possible: take the first non-null across them
        do = g[do_c].apply(pd.to_numeric, errors='coerce').bfill(axis=1).iloc[:, 0]
        t = g[t_c].apply(pd.to_numeric, errors='coerce').bfill(axis=1).iloc[:, 0]
        s = pd.Series((do.notna() & t.notna()).values, index=pd.to_datetime(g.datetime.values, format='%Y-%m-%d'))
        days = s[s].index
        quals = g[[c + '_cd' for c in do_c if c + '_cd' in g]].stack().str[0].value_counts().to_dict()
        out.append((site, days, quals))
    return out


def longest_run(days, max_gap):
    if len(days) == 0:
        return 0, None, None
    best, start, b0, b1 = 0, days[0], None, None
    for prev, cur in zip(days[:-1], days[1:]):
        if (cur - prev).days - 1 > max_gap:
            start = cur
        n = (cur - start).days + 1
        if n > best:
            best, b0, b1 = n, start, cur
    if best == 0:
        best, b0, b1 = 1, days[0], days[0]
    return best, b0, b1


if __name__ == '__main__':
    print('site\tboth_days\tfirst\tlast\trun_gap0\trun_gap0_span\trun_gap3\trun_gap3_span\tDO_qualifiers')
    for p in sys.argv[1:]:
        for site, days, q in read_rdb(p):
            r0 = longest_run(days, 0)
            r3 = longest_run(days, 3)
            f = lambda d: d.strftime('%Y-%m-%d') if d is not None else ''
            print(f'{site}\t{len(days)}\t{f(days.min()) if len(days) else ""}\t{f(days.max()) if len(days) else ""}\t'
                  f'{r0[0]}\t{f(r0[1])}..{f(r0[2])}\t{r3[0]}\t{f(r3[1])}..{f(r3[2])}\t{q}')
