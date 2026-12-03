# Cahaba River daily panel v2

Built 2026-12-03 by `data_build/build_cahaba_v2.py`. data/cahaba_v1 is untouched.

- Stations 02423130, 02423160, 02423380, 02423496: rows copied unchanged from data/cahaba_v1/Cahaba_wq_v3.csv (USGS daily values; checked identical after sorting).
- Stations 02423555 (Helena) and 02423647 (West Blocton): USGS publishes no daily values for DO or temperature, only instantaneous values. Daily means of IV DO (00300), temperature (00010) and discharge (00060), A and P qualifiers only, local calendar day as stamped, kept for days with at least 0.7 of that day's expected readings (expected = 1440 / median reading interval of the site, parameter and year). EC and PH are NaN. do_provisional = any provisional DO reading that day. Same day grid as v1 (2017-01-01 .. 2026-11-04); rows kept if DO, temperature or discharge exists.
- Raw IV responses (gzipped JSON, per site and year, fetched 2026-12-03), query list and site info: data_build/reference/cahaba_v2_2026-12-03/ (query.txt, iv_<site>_<year>.json.gz, site_info.rdb).

## Valid-day rule calibration (against USGS dv at the 4 dv stations; calibration_table.csv in the reference folder)
Threshold = minimum share of the day's expected readings. MAE over days present in both; F1 = agreement of day presence.

```
 thr  f1_do  f1_temp  f1_mean  mae_do  mae_temp  n_do  n_temp  days_iv_do  days_dv_do
 0.5  0.968    0.968    0.968  0.0307    0.0422 10711   12046       11071       11053
 0.6  0.972    0.969    0.970  0.0304    0.0422 10695   12045       10956       11053
 0.7  0.974    0.970    0.972  0.0302    0.0422 10662   12043       10851       11053
 0.8  0.965    0.971    0.968  0.0301    0.0422 10405   12040       10521       11053
 0.9  0.963    0.971    0.967  0.0298    0.0422 10334   12031       10403       11053
 1.0  0.931    0.955    0.943  0.0295    0.0422  9671   11658        9717       11053
```
Chosen: 0.7 (best mean F1 0.972, ties to lower DO MAE). DO MAE 0.0302 mg/L over 10662 days, temperature MAE 0.0422 degC over 12043 days.

## New stations
| site | name | source | DO days | first | last | provisional DO days | temp days | DO days under the v1 rule (48 readings) |
|---|---|---|---|---|---|---|---|---|
| 02423555 | CAHABA RIVER NEAR HELENA AL | IV daily mean, share >= 0.7 | 1678 | 2017-04-20 | 2026-10-05 | 37 | 1782 | 84 |
| 02423647 | CAHABA RIVER NEAR WEST BLOCTON AL | IV daily mean, share >= 0.7 | 1642 | 2017-05-04 | 2026-10-04 | 124 | 1599 | 91 |
