# pretrain_pool_v2_noriver: provenance

Built 2026-12-03 by data_build/build_pool_loto.py from data/pretrain_pool_v2_rivers (read only); repo git rev at build f8cd79dc551f642a222e0dd3a9800fcfb838790b (working tree may have uncommitted changes).

Purpose: leave-one-type-out test of transfer. Held-out type: rivers; sites removed: 16 (glos_obs_117, glos_obs_121, glos_obs_155, nwis_0208062765, nwis_02160700, nwis_021989773, nwis_02266200, nwis_02266300, nwis_02304517, nwis_02357150, nwis_02397530, nwis_04137500, nwis_04231600, nwis_08211200, nwis_14202980, nwis_420451121510000). Remaining: 20 sites. Used with --pool-dir data/pretrain_pool_v2_noriver; no model code changes.

## Files
- harmonized/<site>.csv (20 files): byte copies of the kept sites (checked with cmp).
- harmonized/_descriptors.csv, _manifest.csv, site_descriptors_pool_v1.csv, site_descriptors_pool_v1_arch.csv: the v2 rows of kept sites only, original text lines unchanged; names kept because run.py looks them up by name.
- target_station_morphology.csv: byte copy.
- Dropped harmonized files (16): glos_obs_117.csv, glos_obs_121.csv, glos_obs_155.csv, nwis_0208062765.csv, nwis_02160700.csv, nwis_021989773.csv, nwis_02266200.csv, nwis_02266300.csv, nwis_02304517.csv, nwis_02357150.csv, nwis_02397530.csv, nwis_04137500.csv, nwis_04231600.csv, nwis_08211200.csv, nwis_14202980.csv, nwis_420451121510000.csv. Reason: body_type in ['river'].

## Before / after per cell (body type | thermal class)
Days = days with both DO and temperature present.

```
                  sites_before  days_before  sites_after  days_after
cell                                                                
estuary | Cool               1         1124            1        1124
estuary | Hot                9        18441            9       18441
estuary | Warm               3         5760            3        5760
lake | Cool                  4         5772            4        5772
lake | Hot                   2         1634            2        1634
reservoir | Warm             1         2641            1        2641
river | Cool                 6        36895            0           0
river | Hot                  4        29404            0           0
river | Warm                 6        38643            0           0
```

Totals: sites 36 -> 20; days with DO+temp 140314 -> 35372.
