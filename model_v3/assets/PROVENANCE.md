# model_v3/assets — provenance

Portable, repo-relative edge-feature assets for the target water bodies. Copied
into the repo (2026-08-24) so the code is OS-independent and survives `git pull`
to the lab PC (the OS-independence hard rule). No absolute platform paths.

## GA_link_mtx_phy.xlsx (not included)
- The directed river graph for the 24 Georgia stations comes from the PGSTNN authors' code files and is not redistributed here. Obtain it from the PGSTNN authors and place it at `model_v3/assets/GA_link_mtx_phy.xlsx` to run the Georgia experiments.

## Absent legacy assets (documented, not required)
`GA_station_flowpath_COMID_final.xlsx` and
`GA_adjacency_trueHydroseq_24km_joined.xlsx` do **not** exist on any non-Mac
machine and are **not** needed: when the directed link matrix loads, the directed
branch never uses them (they only ever fed the legacy fallback distance). GA
distance = link-matrix metres on links + haversine elsewhere. Their constants in
`run.py` are kept as optional `assets/`-relative paths so a future drop-in is
found without code changes.

## Adding a NEW target water body (checklist)
The edge dispatch is geometry-general (by `body_type`, not by target name). To add
a target, supply DATA — no dispatch code branch needed:
1. `load_<name>(dd)` in `run.py` → returns `(df, station_col, coords_key)`.
2. Register in `TARGET_LOADERS` and `TARGET_COND_ID` (`run.py`).
3. Add the name to the `targets` list (`run.py`).
4. Add `site_descriptors_v3.csv` row(s) for its stations, **including `body_type`**
   (`lake` / `river` / `estuary`) — this drives edge construction.
5. Provide the geometry the body actually has (optional):
   - river with a directed graph → drop `assets/<name>_link_mtx_phy.xlsx`
     (same 24×24-style one-way matrix, ids = the target's station ids, values in
     metres);
   - estuary/transect → `assets/<name>_coords.csv` (columns: station,lat,lon,…);
   - river with drainage info → ensure a `drain_area_sqmi` column + chains.
6. If none of the above, the **graceful-degradation ladder** applies: coords →
   haversine proximity graph; no coords → identity (self-loop only, each station
   modelled independently, spatial term contributes nothing). The model never
   fabricates structure it lacks.
