# QC report — all_wq_v3

Build date: 2026-08-19

## 1. Chlorophyll unit split (chla -> chla_rfu / chla_ugl)

| lake | freq | variable | unit |
|---|---|---|---|
| AL | LF | chla_ugl | MicroGM-PER-L |
| BARC | LF | chla_ugl | MicroGM-PER-L |
| BM | LF | chla_ugl | MicroGM-PER-L |
| BVR | LF | chla_ugl | MicroGM-PER-L |
| CB | LF | chla_ugl | MicroGM-PER-L |
| CR | LF | chla_ugl | MicroGM-PER-L |
| CRAM | LF | chla_ugl | MicroGM-PER-L |
| FCR | LF | chla_ugl | MicroGM-PER-L |
| FI | LF | chla_ugl | MicroGM-PER-L |
| GL4 | LF | chla_ugl | MicroGM-PER-L |
| LIRO | LF | chla_ugl | MicroGM-PER-L |
| ME | LF | chla_ugl | MicroGM-PER-L |
| MO | LF | chla_ugl | MicroGM-PER-L |
| PRLA | LF | chla_ugl | MicroGM-PER-L |
| PRPO | LF | chla_ugl | MicroGM-PER-L |
| SP | LF | chla_ugl | MicroGM-PER-L |
| SUGG | LF | chla_ugl | MicroGM-PER-L |
| TB | LF | chla_ugl | MicroGM-PER-L |
| TOOK | LF | chla_ugl | MicroGM-PER-L |
| TR | LF | chla_ugl | MicroGM-PER-L |
| WI | LF | chla_ugl | MicroGM-PER-L |
| BARC | HF | chla_ugl | MicroGM-PER-L |
| BVR | HF | chla_rfu | RFU |
| CRAM | HF | chla_ugl | MicroGM-PER-L |
| FCR | HF | chla_ugl | MicroGM-PER-L |
| GL4 | HF | chla_ugl | MicroGM-PER-L |
| LIRO | HF | chla_ugl | MicroGM-PER-L |
| ME | HF | chla_rfu | RFU |
| PRLA | HF | chla_ugl | MicroGM-PER-L |
| PRPO | HF | chla_ugl | MicroGM-PER-L |
| SUGG | HF | chla_ugl | MicroGM-PER-L |
| TOOK | HF | chla_ugl | MicroGM-PER-L |

## 2. Sentinel + physical-bounds drop counts (per lake, frequency, variable)

Sentinel values dropped: -9999, -7999, -999, -99. Bounds: do [0,40] mg/L, temp [-2,45] C, ph [0,14], chla_rfu/chla_ugl/other [0, +inf).

| lake | freq | variable | sentinel_dropped | bounds_dropped |
|---|---|---|---|---|
| AL | LF | chla_ugl | 0 | 40 |
| AL | LF | nh4 | 1 | 0 |
| AL | LF | no3no2 | 1 | 0 |
| BARC | HF | chla_ugl | 0 | 3346 |
| BARC | HF | fdom | 0 | 31964 |
| BARC | HF | no3 | 0 | 3058 |
| BARC | HF | par | 0 | 780831 |
| BARC | LF | do | 0 | 4 |
| BM | LF | chla_ugl | 0 | 73 |
| BM | LF | dic | 1 | 0 |
| BM | LF | doc | 1 | 0 |
| BM | LF | nh4 | 5 | 0 |
| BM | LF | no3no2 | 3 | 0 |
| CB | HF | temp | 0 | 34398 |
| CB | LF | chla_ugl | 0 | 28 |
| CB | LF | nh4 | 2 | 0 |
| CB | LF | no3no2 | 1 | 0 |
| CB | LF | par | 0 | 1 |
| CR | LF | chla_ugl | 0 | 93 |
| CR | LF | dic | 1 | 0 |
| CR | LF | tp | 1 | 0 |
| CRAM | HF | do | 0 | 41 |
| CRAM | HF | fdom | 0 | 2499 |
| CRAM | HF | no3 | 0 | 226 |
| CRAM | HF | par | 0 | 1201817 |
| CRAM | LF | do | 0 | 1 |
| FI | LF | chla_ugl | 0 | 32 |
| FI | LF | dic | 1 | 0 |
| FI | LF | doc | 1 | 0 |
| GL4 | HF | chla_ugl | 0 | 540 |
| GL4 | HF | par | 0 | 2 |
| LIRO | HF | chla_ugl | 0 | 26 |
| LIRO | HF | fdom | 0 | 280 |
| LIRO | HF | par | 0 | 1073653 |
| ME | HF | chla_rfu | 1 | 56596 |
| ME | HF | fdom | 0 | 3822 |
| ME | HF | phyco | 0 | 109900 |
| ME | HF | temp | 0 | 4956 |
| ME | LF | dic | 1 | 0 |
| ME | LF | doc | 1 | 0 |
| MO | LF | chla_ugl | 0 | 10 |
| MO | LF | dic | 1 | 0 |
| MO | LF | doc | 1 | 0 |
| PRLA | HF | chla_ugl | 0 | 1 |
| PRLA | HF | do | 0 | 3 |
| PRLA | HF | fdom | 0 | 3308 |
| PRLA | HF | no3 | 0 | 8 |
| PRLA | HF | par | 0 | 1108832 |
| PRLA | HF | temp | 0 | 133 |
| PRLA | LF | do | 0 | 1 |
| PRPO | HF | chla_ugl | 0 | 7862 |
| PRPO | HF | fdom | 0 | 3126 |
| PRPO | HF | no3 | 0 | 2 |
| PRPO | HF | par | 0 | 1053076 |
| SP | HF | par | 0 | 55489 |
| SP | HF | temp | 0 | 674 |
| SP | LF | chla_ugl | 0 | 86 |
| SP | LF | dic | 1 | 0 |
| SP | LF | nh4 | 1 | 0 |
| SP | LF | no3no2 | 1 | 0 |
| SUGG | HF | fdom | 0 | 1427 |
| SUGG | HF | no3 | 0 | 103 |
| SUGG | HF | par | 0 | 1444000 |
| SUGG | LF | chla_ugl | 0 | 4 |
| SUGG | LF | do | 0 | 1 |
| TB | HF | do | 0 | 6 |
| TB | HF | temp | 0 | 15875 |
| TB | LF | chla_ugl | 0 | 53 |
| TB | LF | do | 0 | 22 |
| TB | LF | nh4 | 3 | 0 |
| TB | LF | no3no2 | 2 | 0 |
| TOOK | HF | fdom | 0 | 332 |
| TOOK | HF | par | 0 | 780186 |
| TOOK | LF | do | 0 | 19 |
| TR | HF | do | 1585 | 47 |
| TR | HF | par | 0 | 16698 |
| TR | HF | temp | 0 | 360 |
| TR | LF | chla_ugl | 0 | 96 |
| TR | LF | dic | 2 | 0 |
| TR | LF | nh4 | 2 | 0 |
| TR | LF | no3no2 | 2 | 0 |
| WI | LF | nh4 | 1 | 0 |

**Totals**: sentinel_dropped=1624, bounds_dropped=7800067


## 3. Ohio — USGS time-series column selection per (site, parameter)

Where a parameter had multiple sensor/TS_ID columns, the column with the most valid (qualification-code A / "A e" / P) non-null values in-window was kept.

| site | param | chosen_column | n_candidate_columns | n_valid_values |
|---|---|---|---|---|
| 03230427 | 00300 | 319549_00300_00003 | 1 | 579 |
| 03230427 | 00010 | 319540_00010_00003 | 1 | 588 |
| 03230427 | 00060 | 334093_00060_00003 | 1 | 627 |
| 03230427 | 00095 | 319543_00095_00003 | 1 | 579 |
| 04188496 | 00300 | 325124_00300_00003 | 1 | 1375 |
| 04188496 | 00010 | 109426_00010_00003 | 1 | 1513 |
| 04188496 | 00060 | 109417_00060_00003 | 1 | 1576 |
| 04188496 | 00095 | 325122_00095_00003 | 1 | 1506 |
| 03145483 | 00300 | 339858_00300_00003 | 1 | 360 |
| 03145483 | 00010 | 339830_00010_00003 | 1 | 365 |
| 03145483 | 00060 | 108891_00060_00003 | 1 | 1579 |
| 03145483 | 00095 | 339823_00095_00003 | 1 | 357 |
| 04199500 | 00300 | 109541_00300_00003 | 1 | 1566 |
| 04199500 | 00010 | 109534_00010_00003 | 1 | 1594 |
| 04199500 | 00060 | 109535_00060_00003 | 1 | 1575 |
| 04199500 | 00095 | 237436_00095_00003 | 1 | 1379 |
| 04199000 | 00300 | 229729_00300_00003 | 1 | 1567 |
| 04199000 | 00010 | 229697_00010_00003 | 1 | 1569 |
| 04199000 | 00060 | 109527_00060_00003 | 1 | 1615 |
| 04199000 | 00095 | 217402_00095_00003 | 1 | 1457 |
| 03219500 | 00300 | 109021_00300_00003 | 1 | 1276 |
| 03219500 | 00010 | 324922_00010_00003 | 1 | 1286 |
| 03219500 | 00060 | 324926_00060_00003 | 1 | 1637 |
| 03219500 | 00095 | 109018_00095_00003 | 1 | 1272 |
| 04212100 | 00300 | 222903_00300_00003 | 1 | 1553 |
| 04212100 | 00010 | 222906_00010_00003 | 1 | 1567 |
| 04212100 | 00060 | 109687_00060_00003 | 1 | 1622 |
| 04212100 | 00095 | 222925_00095_00003 | 1 | 1450 |
| 04208000 | 00300 | 109637_00300_00003 | 1 | 1602 |
| 04208000 | 00010 | 109640_00010_00003 | 1 | 1652 |
| 04208000 | 00060 | 109644_00060_00003 | 1 | 1732 |
| 04208000 | 00095 | 109634_00095_00003 | 1 | 1557 |
| 03098600 | 00300 | 108657_00300_00003 | 1 | 1700 |
| 03098600 | 00010 | 108660_00010_00003 | 2 | 1749 |
| 03098600 | 00060 | 108645_00060_00003 | 1 | 1728 |
| 03098600 | 00095 | 108654_00095_00003 | 1 | 1721 |
| 03220510 | 00300 | 109037_00300_00003 | 1 | 1257 |
| 03220510 | 00010 | 109031_00010_00003 | 1 | 1406 |
| 03220510 | 00095 | 109034_00095_00003 | 1 | 1373 |
| 03099500 | 00300 | 258605_00300_00003 | 1 | 1650 |
| 03099500 | 00010 | 108668_00010_00003 | 1 | 1749 |
| 03099500 | 00060 | 108665_00060_00003 | 1 | 1716 |
| 03099500 | 00095 | 108664_00095_00003 | 1 | 1749 |
| 03228039 | 00300 | 109084_00300_00003 | 1 | 1477 |
| 03228039 | 00010 | 109078_00010_00003 | 1 | 1537 |
| 03228039 | 00095 | 109081_00095_00003 | 1 | 1542 |
| 04183500 | 00300 | 241845_00300_00003 | 1 | 1399 |
| 04183500 | 00010 | 241835_00010_00003 | 1 | 1378 |
| 04183500 | 00060 | 109392_00060_00003 | 1 | 1666 |
| 04183500 | 00095 | 241838_00095_00003 | 1 | 1303 |
| 04193500 | 00300 | 321518_00300_00003 | 1 | 737 |
| 04193500 | 00010 | 321451_00010_00003 | 1 | 774 |
| 04193500 | 00060 | 109477_00060_00003 | 1 | 1317 |
| 04193500 | 00095 | 321521_00095_00003 | 1 | 666 |

## 4. Ohio — per-station DO coverage of the 1749-day window (2020-01-01..2024-10-14)

NOTE: 03230427 (Clover Groff), 03145483 (Raccoon), and 04193500 (Maumee-Waterville) have DO records beginning after 2020-01-01 per USGS metadata — expected; reported as actual coverage, not a failure.

| station | first_do_date | last_do_date | n_do_obs | pct_coverage |
|---|---|---|---|---|
| 03098600 | 2020-01-01 | 2024-10-14 | 1700 | 97.2% |
| 03099500 | 2020-01-01 | 2024-10-14 | 1650 | 94.3% |
| 03145483 | 2023-09-27 | 2024-10-14 | 360 | 20.6% |
| 03219500 | 2020-01-01 | 2024-10-14 | 1276 | 73.0% |
| 03220510 | 2020-01-01 | 2024-10-14 | 1257 | 71.9% |
| 03228039 | 2020-01-01 | 2024-10-14 | 1477 | 84.4% |
| 03230427 | 2023-01-18 | 2024-10-14 | 579 | 33.1% |
| 04183500 | 2020-01-01 | 2024-10-14 | 1399 | 80.0% |
| 04188496 | 2020-01-01 | 2024-10-14 | 1375 | 78.6% |
| 04193500 | 2021-11-24 | 2024-10-10 | 737 | 42.1% |
| 04199000 | 2020-01-01 | 2024-10-14 | 1567 | 89.6% |
| 04199500 | 2020-01-01 | 2024-10-14 | 1566 | 89.5% |
| 04208000 | 2020-01-01 | 2024-10-14 | 1602 | 91.6% |
| 04212100 | 2020-01-01 | 2024-10-14 | 1553 | 88.8% |

## 5. Sites lacking a descriptor value (site_descriptors_v3.csv)

| site_id | reason |
|---|---|
| GA_2203603 | no chlorophyll column in GA source |
| GA_2203655 | no chlorophyll column in GA source |
| GA_2203700 | no chlorophyll column in GA source |
| GA_2203831 | no chlorophyll column in GA source |
| GA_2203863 | no chlorophyll column in GA source |
| GA_2203873 | no chlorophyll column in GA source |
| GA_2203900 | no chlorophyll column in GA source |
| GA_2203950 | no chlorophyll column in GA source |
| GA_2203960 | no chlorophyll column in GA source |
| GA_2204037 | no chlorophyll column in GA source |
| GA_2207135 | no chlorophyll column in GA source |
| GA_2207160 | no chlorophyll column in GA source |
| GA_2336120 | no chlorophyll column in GA source |
| GA_2336152 | no chlorophyll column in GA source |
| GA_2336240 | no chlorophyll column in GA source |
| GA_2336300 | no chlorophyll column in GA source |
| GA_2336313 | no chlorophyll column in GA source |
| GA_2336340 | no chlorophyll column in GA source |
| GA_2336360 | no chlorophyll column in GA source |
| GA_2336410 | no chlorophyll column in GA source |
| GA_2336526 | no chlorophyll column in GA source |
| GA_2336728 | no chlorophyll column in GA source |
| GA_2337170 | no chlorophyll column in GA source |
| GA_23362095 | no chlorophyll column in GA source |
| OH_3098600 | no chlorophyll data in USGS DO/temp/discharge pull |
| OH_3099500 | no chlorophyll data in USGS DO/temp/discharge pull |
| OH_3145483 | no chlorophyll data in USGS DO/temp/discharge pull |
| OH_3219500 | no chlorophyll data in USGS DO/temp/discharge pull |
| OH_3220510 | no chlorophyll data in USGS DO/temp/discharge pull |
| OH_3228039 | no chlorophyll data in USGS DO/temp/discharge pull |
| OH_3230427 | no chlorophyll data in USGS DO/temp/discharge pull |
| OH_4183500 | no chlorophyll data in USGS DO/temp/discharge pull |
| OH_4188496 | no chlorophyll data in USGS DO/temp/discharge pull |
| OH_4193500 | no chlorophyll data in USGS DO/temp/discharge pull |
| OH_4199000 | no chlorophyll data in USGS DO/temp/discharge pull |
| OH_4199500 | no chlorophyll data in USGS DO/temp/discharge pull |
| OH_4208000 | no chlorophyll data in USGS DO/temp/discharge pull |
| OH_4212100 | no chlorophyll data in USGS DO/temp/discharge pull |
