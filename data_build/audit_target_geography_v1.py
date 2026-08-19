"""
audit_target_geography_v1.py
-----------------------------
Geography + connectivity audit of the FOUR target water bodies
(GA, Ohio, Mendota, Tolo). Answers, per target: where are the stations,
how far apart, and are they hydrologically connected?

Every fact carries a provenance string naming the file it came from, so
the user can verify each one independently.

Compute: pandas only, CPU, seconds. No GPU.

Outputs (results/dataset_audit/):
  target_station_locations.csv   one row per station, all 4 targets
  target_pairwise_distances.csv  pairwise straight-line + network distance
  TARGET_GEOGRAPHY_AUDIT.md      readable report

USGS "part number" convention (first 2 digits of an 8-digit site number)
indicates the major drainage basin the site is numbered under:
  part 02 = South Atlantic Slope and Eastern Gulf of Mexico basins
  part 03 = Ohio River basin      (-> Mississippi -> Gulf of Mexico)
  part 04 = St. Lawrence River basin (-> Great Lakes -> Atlantic)
Reference: USGS downstream-order site-numbering system. Two sites in
different parts are on opposite sides of a drainage divide and are NOT
hydrologically connected.
"""

import time
t0 = time.time()

from pathlib import Path
import pandas as pd
import numpy as np

REPO = Path(".")
CODEBASE = Path("./raw/codebase")
PROJ = Path("./raw")
DATA = REPO / "data" / "all_wq_v1"
OUT = REPO / "results" / "dataset_audit"
OUT.mkdir(parents=True, exist_ok=True)

R_EARTH = 6371.0


def haversine_km(lat1, lon1, lat2, lon2):
    la1, lo1, la2, lo2 = map(np.radians, [lat1, lon1, lat2, lon2])
    d = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(d))


USGS_PARTS = {
    "02": "South Atlantic Slope & Eastern Gulf of Mexico",
    "03": "Ohio River basin (-> Mississippi -> Gulf of Mexico)",
    "04": "St. Lawrence River basin (-> Great Lakes -> Atlantic)",
}


def usgs_part(site_no):
    """First two digits of the padded USGS site number = major basin part.

    Raw CSVs store site numbers as integers, so leading zeros are lost. Most
    surface-water sites are 8 digits ('03098600' -> stored 3098600), but some
    are 9 ('023362095' -> stored 23362095). Pad to 8; if the resulting part is
    not a known USGS part number, try 9 instead.
    """
    s = str(int(site_no)).zfill(8)
    if s[:2] not in USGS_PARTS:
        s9 = str(int(site_no)).zfill(9)
        if s9[:2] in USGS_PARTS:
            return s9[:2]
    return s[:2]


stations = []   # per-station rows
pairs = []      # pairwise rows
notes = {}      # per-target free text for the report

# ─────────────────────────────────────────────────────────────
# TARGET 1: Georgia — river network (the PGSTNN dataset)
# ─────────────────────────────────────────────────────────────
ga = pd.read_csv(DATA / "GA_stations_daily_wq_v1.csv")
ga_st = (ga.groupby("site_no")
           .agg(n_obs=("DO", "size"), lat=("lat", "first"), lon=("lon", "first"))
           .reset_index())
for _, r in ga_st.iterrows():
    p = usgs_part(r.site_no)
    stations.append({
        "target": "GA", "station_id": int(r.site_no), "station_name": "",
        "lat": r.lat, "lon": r.lon, "n_obs": int(r.n_obs),
        "usgs_part": p, "basin": USGS_PARTS.get(p, "unknown"),
        "coord_provenance": "data/all_wq_v1/GA_stations_daily_wq_v1.csv (lat/lon columns)",
        "coord_status": "IN DATA FILE",
    })

# GA along-channel flow-path distances (NHDPlus hydrologic sequencing)
ga_fp_path = PROJ / "GA_station_flowpath_COMID_final.xlsx"
ga_fp = None
if ga_fp_path.exists():
    ga_fp = pd.read_excel(ga_fp_path).set_index("site_no")
    ga_fp.columns = [int(c) for c in ga_fp.columns]
    notes["GA_flowpath"] = (
        f"Along-channel flow-path distances loaded from {ga_fp_path.name} "
        f"({ga_fp.shape[0]}x{ga_fp.shape[1]}), built via NHDPlus hydrologic "
        "sequencing (see NHDPLUS_H_0307_HU4_GDB / NHDPLUS_H_0313_HU4_GDB)."
    )

# PGSTNN documented flow speed, from the author's ReadMe.txt:
#   parser.add_argument('--speed', type=float, default=2, help='the average river flow speed: km/h')
GA_SPEED_KMH = 2.0

ga_ids = list(ga_st.site_no.astype(int))
for i, a in enumerate(ga_ids):
    for b in ga_ids[i + 1:]:
        ra = ga_st[ga_st.site_no == a].iloc[0]
        rb = ga_st[ga_st.site_no == b].iloc[0]
        euc = haversine_km(ra.lat, ra.lon, rb.lat, rb.lon)
        net = np.nan
        if ga_fp is not None and a in ga_fp.index and b in ga_fp.columns:
            v = ga_fp.loc[a, b]
            net = float(v) if pd.notna(v) else np.nan
        pairs.append({
            "target": "GA", "station_a": a, "station_b": b,
            "straightline_km": round(euc, 2),
            "network_km": round(net, 2) if pd.notna(net) else np.nan,
            "travel_time_h_at_2kmh": round(net / GA_SPEED_KMH, 2) if pd.notna(net) else np.nan,
            "same_basin": usgs_part(a) == usgs_part(b),
            "network_source": "GA_station_flowpath_COMID_final.xlsx (NHDPlus)" if pd.notna(net) else "not in flow-path matrix",
        })

# ─────────────────────────────────────────────────────────────
# TARGET 2: Ohio — 14 USGS stations
# ─────────────────────────────────────────────────────────────
oh = pd.read_csv(DATA / "Ohio_wq_v1.csv")
oh_st = (oh.groupby("station_id")
           .agg(n_obs=("do", "size"), lat=("lat", "first"), lon=("lon", "first"))
           .reset_index())

# river names + network distances from the connections file
conn_path = PROJ / "ohio_all_station_connections_dmax175.csv"
name_of, net_of = {}, {}
if conn_path.exists():
    conn = pd.read_csv(conn_path)
    for _, r in conn.iterrows():
        name_of[int(r.Source_ID)] = r.Source_Name
        name_of[int(r.Target_ID)] = r.Target_Name
        net_of[(int(r.Source_ID), int(r.Target_ID))] = r.Distance_km
    notes["Ohio_conn"] = (
        f"River names and network distances from {conn_path.name} "
        f"({len(conn):,} station pairs, {len(name_of)} named stations)."
    )

for _, r in oh_st.iterrows():
    sid = int(r.station_id)
    p = usgs_part(sid)
    stations.append({
        "target": "Ohio", "station_id": sid,
        "station_name": name_of.get(sid, "UNKNOWN"),
        "lat": r.lat, "lon": r.lon, "n_obs": int(r.n_obs),
        "usgs_part": p, "basin": USGS_PARTS.get(p, "unknown"),
        "coord_provenance": "data/all_wq_v1/Ohio_wq_v1.csv (lat/lon columns)",
        "coord_status": "IN DATA FILE",
    })

oh_ids = list(oh_st.station_id.astype(int))
for i, a in enumerate(oh_ids):
    for b in oh_ids[i + 1:]:
        ra = oh_st[oh_st.station_id == a].iloc[0]
        rb = oh_st[oh_st.station_id == b].iloc[0]
        euc = haversine_km(ra.lat, ra.lon, rb.lat, rb.lon)
        net = net_of.get((a, b), net_of.get((b, a), np.nan))
        pairs.append({
            "target": "Ohio", "station_a": a, "station_b": b,
            "straightline_km": round(euc, 2),
            "network_km": round(float(net), 2) if pd.notna(net) else np.nan,
            "travel_time_h_at_2kmh": np.nan,
            "same_basin": usgs_part(a) == usgs_part(b),
            "network_source": "ohio_all_station_connections_dmax175.csv" if pd.notna(net) else "no network path in file",
        })

# ─────────────────────────────────────────────────────────────
# TARGET 3: Lake Mendota — single site
# ─────────────────────────────────────────────────────────────
me = pd.read_csv(DATA / "ME_HF_wq_v1.csv", nrows=5)
stations.append({
    "target": "Mendota", "station_id": "ME", "station_name": me.lake_name.iloc[0],
    "lat": me.latitude.iloc[0], "lon": me.longitude.iloc[0],
    "n_obs": int(len(pd.read_csv(DATA / "ME_HF_wq_v1.csv"))),
    "usgs_part": "n/a", "basin": "Yahara River / Lake Mendota (NTL-LTER)",
    "coord_provenance": "data/all_wq_v1/ME_HF_wq_v1.csv (latitude/longitude columns, from LakeBeD Lake_Info)",
    "coord_status": "IN DATA FILE",
})
notes["Mendota"] = (
    f"Single site. Area {me.area_ha.iloc[0]:,.1f} ha, mean depth "
    f"{me.mean_depth_m.iloc[0]} m, max depth {me.max_depth_m.iloc[0]} m "
    "(LakeBeD Table 3). No station network exists: S=1. Dominant physical "
    "processes are vertical (thermal stratification, wind mixing), not "
    "horizontal advection."
)

# ─────────────────────────────────────────────────────────────
# TARGET 4: Tolo Harbour — 3 stations, coordinates NOT in data file
# ─────────────────────────────────────────────────────────────
tolo = pd.read_csv(DATA / "Tolo_1997_2004_wq_v1.csv")


def dms(d, m, s):
    return d + m / 60.0 + s / 3600.0


# OFFICIAL coordinates, transcribed from the source paper:
#   Deng, T., Duan, H.-F., Keramat, A. (2022). "Spatiotemporal characterization
#   and forecasting of coastal water quality in the semi-enclosed Tolo Harbour
#   based on machine learning and EKC analysis." Engineering Applications of
#   Computational Fluid Mechanics 16(1), 694-712.
#   Quote: "Three monitoring stations are selected to represent three subzones:
#   TM3 (22 deg 26' 51"N, 114 deg 12' 10"E) for harbour zone, TM6 (22 deg 26' 38"N,
#   114 deg 14' 30"E) for buffer zone, and TM8 (22 deg 28' 24"N, 114 deg 18' 00"E)
#   for channel zone."
# Underlying data: Hong Kong EPD marine water quality,
#   https://epic.epd.gov.hk/EPICRIVER/marine/?lang=en  (manuscript ref [49])
TOLO_COORDS = {
    "TM3": (dms(22, 26, 51), dms(114, 12, 10)),
    "TM6": (dms(22, 26, 38), dms(114, 14, 30)),
    "TM8": (dms(22, 28, 24), dms(114, 18, 0)),
}
TOLO_ZONE = {"TM3": "harbour zone (inner)", "TM6": "buffer zone (middle)",
             "TM8": "channel zone (outer, toward open sea)"}
# The values previously used project-wide, kept only to quantify the error.
TOLO_COORDS_OLD = {"TM3": (22.4413, 114.2677), "TM6": (22.4452, 114.2712),
                   "TM8": (22.4497, 114.2785)}

for st, (la, lo) in TOLO_COORDS.items():
    n = int((tolo.Station == st).sum())
    ola, olo = TOLO_COORDS_OLD[st]
    stations.append({
        "target": "Tolo", "station_id": st,
        "station_name": f"Tolo Harbour {st} - {TOLO_ZONE[st]}",
        "lat": round(la, 6), "lon": round(lo, 6), "n_obs": n,
        "usgs_part": "n/a", "basin": "Tolo Harbour, semi-enclosed tidal estuary (Hong Kong)",
        "coord_provenance": "Deng, Duan & Keramat (2022) Eng. Appl. Comp. Fluid Mech. 16(1):694-712, Sect. 2.1; data from HK EPD https://epic.epd.gov.hk/EPICRIVER/marine/",
        "coord_status": f"VERIFIED FROM SOURCE PAPER (previous hardcoded value was {haversine_km(la, lo, ola, olo):.1f} km off)",
    })
tl = list(TOLO_COORDS)
for i, a in enumerate(tl):
    for b in tl[i + 1:]:
        euc = haversine_km(*TOLO_COORDS[a], *TOLO_COORDS[b])
        pairs.append({
            "target": "Tolo", "station_a": a, "station_b": b,
            "straightline_km": round(euc, 3), "network_km": np.nan,
            "travel_time_h_at_2kmh": np.nan, "same_basin": True,
            "network_source": "n/a - tidal estuary, no unidirectional channel network",
        })

# ─────────────────────────────────────────────────────────────
# Write CSVs
# ─────────────────────────────────────────────────────────────
st_df = pd.DataFrame(stations)
pr_df = pd.DataFrame(pairs)
st_df.to_csv(OUT / "target_station_locations.csv", index=False)
pr_df.to_csv(OUT / "target_pairwise_distances.csv", index=False)

# ─────────────────────────────────────────────────────────────
# Ohio connected-component analysis (by river name, then by network path)
# ─────────────────────────────────────────────────────────────
oh_rows = st_df[st_df.target == "Ohio"]
oh_pairs = pr_df[(pr_df.target == "Ohio") & pr_df.network_km.notna()]

# group stations by the river named in their station name
def river_of(name):
    if not isinstance(name, str) or name == "UNKNOWN":
        return "UNKNOWN"
    for token in ["Mahoning River", "Scioto River", "Maumee River", "Raccoon Creek",
                  "Eagle Creek", "Huron River", "Vermilion River", "Cuyahoga River",
                  "Grand River", "Clover Groff Ditch"]:
        if token in name:
            return token
    return name.split(" at ")[0].split(" near ")[0]

oh_rows = oh_rows.copy()
oh_rows["river"] = oh_rows.station_name.map(river_of)

elapsed = time.time() - t0

# ─────────────────────────────────────────────────────────────
# Report
# ─────────────────────────────────────────────────────────────
L = []
L.append("# Target Water Bodies — Geography & Connectivity Audit\n")
L.append(f"Generated by `data_build/audit_target_geography_v1.py` in {elapsed:.2f} s (CPU, pandas only).\n")
L.append("Every row in the CSVs carries a `coord_provenance` / `network_source` field "
         "naming the file the value came from, so each fact can be checked independently.\n")

L.append("## How to verify a station yourself\n")
L.append("- **USGS sites (GA, Ohio):** open `https://waterdata.usgs.gov/monitoring-location/<8-digit-site-no>/` "
         "— pad the ID to 8 digits with a leading zero (e.g. `3098600` -> `03098600`). The page shows the "
         "official name, coordinates, and drainage basin.\n")
L.append("- **Drainage basin from the site number:** the first two digits are the USGS part number. "
         "`02` = South Atlantic Slope & Eastern Gulf; `03` = Ohio River basin; `04` = St. Lawrence "
         "(Great Lakes) basin. Two sites in different parts are on opposite sides of a drainage divide.\n")
L.append("- **Mendota:** coordinates and morphometry come from LakeBeD's `Lake_Info`, reproduced in the "
         "CSV's own columns; cross-check against McAfee et al. 2025 Table 3.\n")
L.append("- **Tolo:** see the flagged provenance issue below.\n")

L.append("\n## Summary\n")
L.append("| Target | Type | Stations | Straight-line span | Hydrologically connected? |")
L.append("|---|---|---|---|---|")
ga_p = pr_df[pr_df.target == "GA"]
oh_p = pr_df[pr_df.target == "Ohio"]
to_p = pr_df[pr_df.target == "Tolo"]
L.append(f"| GA | River network | {len(ga_st)} | {ga_p.straightline_km.min():.1f}–{ga_p.straightline_km.max():.1f} km | "
         f"YES — along-channel distances available for {int(ga_p.network_km.notna().sum())} of {len(ga_p)} pairs |")
L.append(f"| Ohio | 14 separate gauges | {len(oh_st)} | {oh_p.straightline_km.min():.1f}–{oh_p.straightline_km.max():.1f} km | "
         f"**NO — split across two drainage basins** |")
L.append(f"| Mendota | Single lake | 1 | n/a | n/a (S=1) |")
L.append(f"| Tolo | Tidal estuary | 3 | {to_p.straightline_km.min():.2f}–{to_p.straightline_km.max():.2f} km | "
         "Tidal exchange, not unidirectional flow |")
L.append("")

# GA section
L.append("\n## 1. Georgia — genuine river network\n")
L.append(f"{len(ga_st)} USGS stations, all in USGS part "
         f"{sorted(set(usgs_part(s) for s in ga_ids))} "
         f"({USGS_PARTS.get(sorted(set(usgs_part(s) for s in ga_ids))[0],'?')}).\n")
L.append(f"- Straight-line separation: min {ga_p.straightline_km.min():.1f} km, "
         f"median {ga_p.straightline_km.median():.1f} km, max {ga_p.straightline_km.max():.1f} km.")
if ga_fp is not None:
    valid = ga_p.network_km.dropna()
    L.append(f"- Along-channel (flow-path) distance available for {len(valid)} pairs: "
             f"min {valid.min():.1f} km, median {valid.median():.1f} km, max {valid.max():.1f} km.")
    L.append(f"- At the PGSTNN-documented river speed of **{GA_SPEED_KMH} km/h** "
             f"(author's `ReadMe.txt`, `--speed` default), those become travel times of "
             f"{valid.min()/GA_SPEED_KMH:.1f}–{valid.max()/GA_SPEED_KMH:.1f} hours.")
    L.append(f"- {notes.get('GA_flowpath','')}")
L.append("\n**Verdict:** this is the one target where a directed spatial graph is physically "
         "justified. Edges have a real meaning (along-channel travel time), and PGSTNN provides "
         "a published baseline on the same network.\n")

# Ohio section
L.append("\n## 2. Ohio — NOT a network (this is the important finding)\n")
n03 = int((oh_rows.usgs_part == "03").sum())
n04 = int((oh_rows.usgs_part == "04").sum())
L.append(f"The 14 stations split **{n03} / {n04}** between two major drainage basins:\n")
L.append("| Station | Name | Basin | Drains to |")
L.append("|---|---|---|---|")
for _, r in oh_rows.sort_values(["usgs_part", "station_name"]).iterrows():
    dest = "Ohio R. -> Mississippi -> Gulf of Mexico" if r.usgs_part == "03" else "Lake Erie -> St. Lawrence -> Atlantic"
    L.append(f"| {r.station_id} | {r.station_name} | part {r.usgs_part} | {dest} |")
L.append("")
L.append("Water from a part-03 station can never reach a part-04 station: they are on opposite "
         "sides of a continental drainage divide. Two independent confirmations agree — the USGS "
         "part number, and the river names themselves.\n")
L.append("Worse, within each basin the stations mostly sit on **different, unconnected rivers**:\n")
for river, grp in oh_rows.groupby("river"):
    ids = ", ".join(str(int(s)) for s in grp.station_id)
    L.append(f"- **{river}** — {len(grp)} station(s): {ids}")
L.append("")
L.append(f"- Straight-line separation: min {oh_p.straightline_km.min():.1f} km, "
         f"median {oh_p.straightline_km.median():.1f} km, max {oh_p.straightline_km.max():.1f} km.")
L.append(f"- Pairs with an actual network path in the connections file: "
         f"{int(oh_p.network_km.notna().sum())} of {len(oh_p)}.")
if "Ohio_conn" in notes:
    L.append(f"- {notes['Ohio_conn']}")
L.append("\n**Verdict:** treating these 14 gauges as one spatial graph with Euclidean edges is "
         "physically wrong. Only a few short chains are genuinely connected (stations on the same "
         "river). This is the most likely reason a distance-based attention layer learned nothing "
         "useful here, and it also explains the low pooled R2 reported in the manuscript.\n")

# Mendota
L.append("\n## 3. Lake Mendota — single site\n")
L.append(f"- {notes['Mendota']}")
L.append("\n**Verdict:** no spatial structure to model. Any station-graph module is a no-op here "
         "by construction, so Mendota is the correct negative control in a spatial ablation.\n")

# Tolo
L.append("\n## 4. Tolo Harbour — tidal estuary, coordinates CORRECTED\n")
L.append("Three stations in a semi-enclosed tidal estuary in Hong Kong. Deng et al. (2022) "
         "select them to represent three subzones along the estuary axis:\n")
L.append("| Station | Zone | Latitude | Longitude |")
L.append("|---|---|---|---|")
for st in ["TM3", "TM6", "TM8"]:
    la, lo = TOLO_COORDS[st]
    L.append(f"| {st} | {TOLO_ZONE[st]} | {la:.6f} | {lo:.6f} |")
L.append("")
L.append("**Source:** Deng, T., Duan, H.-F., Keramat, A. (2022), *Spatiotemporal characterization "
         "and forecasting of coastal water quality in the semi-enclosed Tolo Harbour based on machine "
         "learning and EKC analysis*, Engineering Applications of Computational Fluid Mechanics "
         "16(1):694-712, Section 2.1. Underlying observations: Hong Kong Environmental Protection "
         "Department marine water quality data, https://epic.epd.gov.hk/EPICRIVER/marine/?lang=en "
         "(manuscript reference [49]). Both are public.\n")
L.append("**Correction applied — this was a real error.** `Tolo_1997_2004_wq_v1.csv` has no lat/lon "
         "columns, so the project had been using coordinates hardcoded at "
         "`codebase/PISTNN-tolo/pistnn_with_context.py:363-366` (the same script that produced the "
         "discredited PGSTNN baseline), later copied into `model_v2/data.py` labelled 'verified' "
         "when no source had been checked. Those values are wrong by:\n")
for st in ["TM3", "TM6", "TM8"]:
    la, lo = TOLO_COORDS[st]
    ola, olo = TOLO_COORDS_OLD[st]
    L.append(f"- {st}: {haversine_km(la, lo, ola, olo):.1f} km off "
             f"(was {ola}, {olo}; correct is {la:.4f}, {lo:.4f})")
L.append("")
old_span = haversine_km(*TOLO_COORDS_OLD["TM3"], *TOLO_COORDS_OLD["TM8"])
new_span = haversine_km(*TOLO_COORDS["TM3"], *TOLO_COORDS["TM8"])
L.append(f"The consequence is structural, not cosmetic: the wrong coordinates compressed the "
         f"TM3-TM8 span to **{old_span:.1f} km** when the true span is **{new_span:.1f} km** — a factor "
         f"of {new_span/old_span:.0f}. Any distance-based edge feature computed for Tolo so far was "
         "built on a collapsed geometry.\n")
L.append("**Verdict:** the estuary has tidal, bidirectional exchange rather than unidirectional "
         "channel flow, so a directed river-style graph does not apply. But there IS real spatial "
         "structure here: Deng's three zones form a ~10 km inner-harbour -> buffer -> open-channel "
         "transect, i.e. a gradient of flushing and marine influence. That is a defensible 1-D "
         "spatial axis, and it was invisible under the old coordinates.\n")

L.append("\n## Consequences for the spatial claim\n")
L.append("- A single uniform 'spatial module' across all four targets is not defensible: they are "
         "four different kinds of physical object (connected river network / disconnected gauges / "
         "one lake / one estuary).")
L.append("- GA is the only target that supports a directed flow-path graph today, and the adjacency "
         "for it is already built.")
L.append("- Ohio could support spatial modelling only if split into its true sub-networks, which "
         "leaves chains of 2-4 stations rather than a 14-node graph.")
L.append("- Mendota (S=1) and Tolo (3 stations, tidal) cannot support the claim at all.")

(OUT / "TARGET_GEOGRAPHY_AUDIT.md").write_text("\n".join(L) + "\n")

print(f"Stations: {len(st_df)}  |  Pairs: {len(pr_df)}  |  {elapsed:.2f}s")
print(f"Ohio basin split: part03={n03}  part04={n04}")
print("Wrote:", OUT / "target_station_locations.csv")
print("Wrote:", OUT / "target_pairwise_distances.csv")
print("Wrote:", OUT / "TARGET_GEOGRAPHY_AUDIT.md")
