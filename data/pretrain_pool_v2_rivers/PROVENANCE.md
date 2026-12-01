# pretrain_pool_v2_rivers: provenance

Built 2026-12-01 by data_build/build_pool_v2_rivers.py; repo git rev (HEAD at build; working tree had uncommitted changes) 59a0dd733a229ee8fc487e2ae7a8dfb6adb6a2e4.

Pool v1 (data/pretrain_pool_v1, read only) + river sites. Purpose: more MSSA-eligible river donors for temporal augmentation.

## Files

- harmonized/<every v1 file>: byte copies of data/pretrain_pool_v1/harmonized/ (checked with cmp).
- harmonized/_descriptors.csv, _manifest.csv: v1 bytes + appended rows for the new sites. Manifest `climate` column for new rows = lower-case thermal class (v1 manifest uses legacy labels warm/temperate/tropical; the model reads _descriptors.csv, not _manifest.csv).
- site_descriptors_pool_v1.csv, site_descriptors_pool_v1_arch.csv: v1 bytes + appended rows (file names kept: run.py looks them up by name). temp_seasonal_amp = half peak-to-peak of monthly-mean temp (data/pretrain_pool_v1/balanced_sampler.py:write_cond_descriptors). drain_area = USGS drain_area_va in square miles (v1 pool rows have it empty; run.py does not read drain_area for pool sites).
- target_station_morphology.csv: byte copy.
- harmonized/nwis_<site>.csv (new): USGS NWIS daily values. do = 00300 mean (mg/L), temp = 00010 mean (deg C), discharge_m3s = 00060 mean (cfs x 0.0283168). Values kept only if qualifier starts with A or P. Daily index first..last day with DO or temp; missing stays empty (no interpolation).

## Sources

- Site info (HUC, coordinates, drainage area), fetched 2026-12-01: https://waterservices.usgs.gov/nwis/site/?format=rdb&siteOutput=expanded&sites=<ids, <=100 per call>; raw: data_build/reference/pool_extension_2026-12-01/site_info_*.rdb
- DO + temp daily values (fetched earlier on 2026-12-01): data_build/reference/pool_extension_2026-12-01/dv/*.rdb
- Discharge, fetched 2026-12-01: https://waterservices.usgs.gov/nwis/dv/?format=rdb&sites=<selected ids>&parameterCd=00060&statCd=00003&startDT=1990-01-01&endDT=2026-11-30&siteStatus=all; raw: dv_00060_selected_sites.rdb
- Candidate list + run lengths: eligible_usgs_river_donors.csv, runlengths_candidates.tsv (data_build/pool_extension_runlengths.py)

## Selection

Rule in the docstring of data_build/build_pool_v2_rivers.py; per-site decision and reason for all 244 candidates: data_build/reference/pool_extension_2026-12-01/selection_table.csv. Before/after report: POOL_V2_BEFORE_AFTER.md in the same folder.

Selected sites (N = 12): 14202980, 04231600, 420451121510000, 04137500, 02160700, 02357150, 0208062765, 02266300, 021989773, 08211200, 02304517, 02397530

run.py reads raw/nerrs/.../sampling_stations.csv through a default argument bound at import, so it still reads the v1 copy when --pool-dir is given; this folder has no raw/ directory.
