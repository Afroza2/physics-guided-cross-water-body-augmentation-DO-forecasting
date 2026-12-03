"""Build leave-one-type-out (LOTO) pretraining pools from pool v2 (data/pretrain_pool_v2_rivers, read only).

    data/pretrain_pool_v2_nolake  = pool v2 without body_type in {lake, reservoir}   (standing water held out)
    data/pretrain_pool_v2_noriver = pool v2 without body_type == river               (rivers held out)

Kept harmonized files are byte copies. _descriptors.csv, _manifest.csv, site_descriptors_pool_v1.csv and
site_descriptors_pool_v1_arch.csv keep their names (run.py looks them up by name) and keep only the rows of kept sites
(the original text lines, unchanged). target_station_morphology.csv is a byte copy. No model code changes: run.py reads
the pool through --pool-dir.

    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 codebase/.venv/bin/python data_build/build_pool_loto.py
"""
import filecmp
import shutil
import subprocess
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / 'data' / 'pretrain_pool_v2_rivers'
POOLS = {'nolake': ({'lake', 'reservoir'}, 'standing water (lakes + the FCR reservoir)', 'Mendota'),
         'noriver': ({'river'}, 'rivers', 'GA and Ohio')}
ROW_FILES = ['harmonized/_descriptors.csv', 'harmonized/_manifest.csv',
             'site_descriptors_pool_v1.csv', 'site_descriptors_pool_v1_arch.csv']


def git_rev():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True, timeout=300).stdout.strip()
    except Exception:
        return 'unknown'


def days_do_temp(f):
    d = pd.read_csv(f, usecols=['do', 'temp'])
    return int((d['do'].notna() & d['temp'].notna()).sum())


def main():
    desc = pd.read_csv(SRC / 'harmonized' / '_descriptors.csv')
    desc['days_do_temp'] = [days_do_temp(SRC / 'harmonized' / f'{s}.csv') for s in desc.site_id]
    desc['cell'] = desc.body_type + ' | ' + desc.climate
    rev = git_rev()
    for name, (drop_types, what, tested) in POOLS.items():
        dst = REPO / 'data' / f'pretrain_pool_v2_{name}'
        drop = desc[desc.body_type.isin(drop_types)]
        keep = desc[~desc.body_type.isin(drop_types)]
        keep_ids, drop_ids = set(keep.site_id), set(drop.site_id)
        print(f'\n[LOTO] Held-out type: {what}. Pool v2 has {len(desc)} sites; the {name} pool keeps {len(keep)} '
              f'(removed {len(drop)}: {", ".join(f"{n} {t}" for t, n in drop.body_type.value_counts().items())}). '
              f'{tested} is tested on a type the model never saw in pretraining.')
        # before / after per cell
        tab = pd.DataFrame({'sites_before': desc.groupby('cell').size(), 'days_before': desc.groupby('cell').days_do_temp.sum(),
                            'sites_after': keep.groupby('cell').size(), 'days_after': keep.groupby('cell').days_do_temp.sum()}).fillna(0).astype(int)
        print(f'[LOTO] Per cell (body type | thermal class): sites and days with both DO and temperature, before -> after:')
        print(tab.to_string())
        print(f'[LOTO] Totals: sites {len(desc)} -> {len(keep)}; days with DO+temp {desc.days_do_temp.sum()} -> {keep.days_do_temp.sum()}')
        (dst / 'harmonized').mkdir(parents=True, exist_ok=True)
        copied, dropped = [], []
        for f in sorted((SRC / 'harmonized').glob('*.csv')):
            if f.name in ('_descriptors.csv', '_manifest.csv'):
                continue
            if f.stem in keep_ids:
                shutil.copy2(f, dst / 'harmonized' / f.name)
                copied.append(f.name)
            else:
                dropped.append(f.name)
        print(f'[LOTO] Copied {len(copied)} harmonized site files byte for byte. Dropped {len(dropped)} (their body type is held out): {", ".join(dropped)}')
        for rel in ROW_FILES:
            lines = (SRC / rel).read_text().splitlines(keepends=True)
            kept = [lines[0]] + [l for l in lines[1:] if l.split(',')[0] in keep_ids]
            (dst / rel).write_text(''.join(kept))
            print(f'[LOTO] {rel}: {len(lines) - 1} rows -> {len(kept) - 1} rows (rows of held-out sites removed; file name kept because run.py finds it by name).')
        shutil.copy2(SRC / 'target_station_morphology.csv', dst / 'target_station_morphology.csv')
        print('[LOTO] target_station_morphology.csv copied unchanged (it describes the targets, not pool sites).')
        (dst / 'PROVENANCE.md').write_text(f"""# pretrain_pool_v2_{name}: provenance

Built {pd.Timestamp.today().date()} by data_build/build_pool_loto.py from data/pretrain_pool_v2_rivers (read only); repo git rev at build {rev} (working tree may have uncommitted changes).

Purpose: leave-one-type-out test of transfer. Held-out type: {what}; sites removed: {len(drop)} ({", ".join(sorted(drop_ids))}). Remaining: {len(keep)} sites. Used with --pool-dir data/pretrain_pool_v2_{name}; no model code changes.

## Files
- harmonized/<site>.csv ({len(copied)} files): byte copies of the kept sites (checked with cmp).
- harmonized/_descriptors.csv, _manifest.csv, site_descriptors_pool_v1.csv, site_descriptors_pool_v1_arch.csv: the v2 rows of kept sites only, original text lines unchanged; names kept because run.py looks them up by name.
- target_station_morphology.csv: byte copy.
- Dropped harmonized files ({len(dropped)}): {", ".join(dropped)}. Reason: body_type in {sorted(drop_types)}.

## Before / after per cell (body type | thermal class)
Days = days with both DO and temperature present.

```
{tab.to_string()}
```

Totals: sites {len(desc)} -> {len(keep)}; days with DO+temp {desc.days_do_temp.sum()} -> {keep.days_do_temp.sum()}.
""")
        # verification: kept files identical to the source
        bad = [n for n in copied if not filecmp.cmp(SRC / 'harmonized' / n, dst / 'harmonized' / n, shallow=False)]
        print(f'[LOTO] Verification (byte compare of {len(copied)} kept files against pool v2): {"all identical" if not bad else "MISMATCH " + str(bad)}')


if __name__ == '__main__':
    main()
