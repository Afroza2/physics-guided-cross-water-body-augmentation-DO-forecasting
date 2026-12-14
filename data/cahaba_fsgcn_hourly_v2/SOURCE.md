# cahaba_fsgcn_hourly_v2 (built 2026-12-14)
= cahaba_fsgcn_hourly_v1 DO (byte-for-value identical column, asserted) + hourly mean water temperature (USGS iv 00010, 15-min -> 1 h mean, UTC).
Raw: data_build/reference/fsgcn_cahaba_temp_2026-12-14/iv_T_<site>.json.gz; URLs + fetch time in query.txt (Trussville refetched once after an HTML error page).
Builder: data_build/build_cahaba_fsgcn_hourly_v2.py. Purpose: FSGCN-matched hourly benchmark (Qiao 2025 Table III), physics baseline needs DOsat(T).
