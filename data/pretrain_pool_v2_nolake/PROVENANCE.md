# pretrain_pool_v2_nolake: provenance

Built 2026-12-03 by data_build/build_pool_loto.py from data/pretrain_pool_v2_rivers (read only); repo git rev at build f8cd79dc551f642a222e0dd3a9800fcfb838790b (working tree may have uncommitted changes).

Purpose: leave-one-type-out test of transfer. Held-out type: standing water (lakes + the FCR reservoir); sites removed: 7 (fcr_site50, lakebed_BARC, lakebed_CRAM, lakebed_GL4, lakebed_PRLA, lakebed_SP, lakebed_SUGG). Remaining: 29 sites. Used with --pool-dir data/pretrain_pool_v2_nolake; no model code changes.

## Files
- harmonized/<site>.csv (29 files): byte copies of the kept sites (checked with cmp).
- harmonized/_descriptors.csv, _manifest.csv, site_descriptors_pool_v1.csv, site_descriptors_pool_v1_arch.csv: the v2 rows of kept sites only, original text lines unchanged; names kept because run.py looks them up by name.
- target_station_morphology.csv: byte copy.
- Dropped harmonized files (7): fcr_site50.csv, lakebed_BARC.csv, lakebed_CRAM.csv, lakebed_GL4.csv, lakebed_PRLA.csv, lakebed_SP.csv, lakebed_SUGG.csv. Reason: body_type in ['lake', 'reservoir'].

## Before / after per cell (body type | thermal class)
Days = days with both DO and temperature present.

```
                  sites_before  days_before  sites_after  days_after
cell                                                                
estuary | Cool               1         1124            1        1124
estuary | Hot                9        18441            9       18441
estuary | Warm               3         5760            3        5760
lake | Cool                  4         5772            0           0
lake | Hot                   2         1634            0           0
reservoir | Warm             1         2641            0           0
river | Cool                 6        36895            6       36895
river | Hot                  4        29404            4       29404
river | Warm                 6        38643            6       38643
```

Totals: sites 36 -> 29; days with DO+temp 140314 -> 130267.
