"""Figure 1, study-site map: overview of the contiguous US plus panels for the three lakes (Lake Mendota, Little Rock
Lake / LIRO, Prairie Pothole Lake / PRPO), the Ohio rivers, the Georgia rivers and the Cahaba River.

Outputs (results/figures/): site_map.pdf, site_map.png (300 dpi), site_map_stations.csv (every plotted coordinate).
Run:  python scripts/make_site_map.py            (downloads the Natural Earth files on first use)

Inputs
  data/site_map/nwis_sites_2026-12-11.rdb  USGS NWIS site service (query in data/site_map/nwis_query.txt): lat/lon of
                                           every USGS station (Georgia, Ohio, Cahaba); public site metadata only
  data/all_wq_v3/site_descriptors_v3.csv   lat/lon of Lake Mendota (ME), Little Rock Lake (LIRO), Prairie Pothole (PRPO)
  data/external/natural_earth/             Natural Earth basemap (public domain), fetched by download_natural_earth();
                                           not committed. Needs geopandas (pin its version in requirements.txt).
Only station coordinates are used here; no Georgia DO data are read.
"""
import io
import urllib.request
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DESC = REPO / 'data/all_wq_v3/site_descriptors_v3.csv'
NWIS = REPO / 'data/site_map/nwis_sites_2026-12-11.rdb'
NE = REPO / 'data/external/natural_earth'
OUT = REPO / 'results/figures'

# Natural Earth files used (official mirror: https://naturalearth.s3.amazonaws.com/<scale>_<category>/<name>.zip,
# the same files as https://www.naturalearthdata.com/downloads/)
NE_FILES = [('10m_cultural', 'ne_10m_admin_1_states_provinces_lakes'),
            ('50m_cultural', 'ne_50m_admin_0_countries'),
            ('10m_physical', 'ne_10m_rivers_lake_centerlines'),
            ('10m_physical', 'ne_10m_rivers_north_america'),
            ('10m_physical', 'ne_10m_lakes')]
NE_URL = 'https://naturalearth.s3.amazonaws.com/{cat}/{name}.zip'

# Okabe-Ito colourblind-safe palette, one colour per water body
COL = {'GA': '#0072B2', 'Ohio': '#E69F00', 'Cahaba': '#009E73', 'Lakes': '#404040',
       'Mendota': '#D55E00', 'LIRO': '#CC79A7', 'PRPO': '#56B4E9'}
TITLE = {'GA': 'Georgia rivers', 'Ohio': 'Ohio rivers', 'Cahaba': 'Cahaba River, AL'}

# station ids (public USGS site numbers)
GA_IDS = ['02203603', '02203655', '02203700', '02203831', '02203863', '02203873', '02203900', '02203950',
          '02203960', '02204037', '02207135', '02207160', '02336120', '02336152', '02336240', '02336300',
          '02336313', '02336340', '02336360', '02336410', '02336526', '02336728', '02337170', '023362095']
OH_SCORED = ['03098600', '03099500', '03219500', '03220510', '03228039', '03230427', '04183500', '04188496',
             '04193500', '04199000', '04199500', '04208000', '04212100']
OH_INPUT_ONLY = ['03145483']  # no training-period DO: used as input only, not scored
CAH_SETA = ['02423130', '02423160', '02423496', '02423555', '02423647']

PANELS = {  # lon0, lon1, lat0, lat1
    'Lakes': (-102.0, -87.0, 41.9, 49.2),
    'GA': (-84.80, -83.95, 33.55, 33.97),
    'Ohio': (-85.2, -80.2, 39.5, 42.1),
    'Cahaba': (-87.3, -86.35, 32.95, 33.75),
}
CONUS = (-125, -66.5, 24, 50)


# ---------------------------------------------------------------- stations
def build_stations():
    desc = pd.read_csv(DESC, dtype={'site_id': str}).set_index('site_id')
    nwis = pd.read_csv(NWIS, sep='\t', comment='#', dtype=str).iloc[1:].set_index('site_no')
    nwis = nwis[['dec_lat_va', 'dec_long_va']].astype(float)
    src = 'data/site_map/nwis_sites_2026-12-11.rdb'
    rows = []

    def add(group, sid, lat, lon, role, src):
        rows.append(dict(group=group, station_id=sid, lat=float(lat), lon=float(lon), role=role, coord_source=src))

    for s in GA_IDS:
        add('GA', s, nwis.loc[s, 'dec_lat_va'], nwis.loc[s, 'dec_long_va'], 'scored', src)
    for s in OH_SCORED + OH_INPUT_ONLY:
        add('Ohio', s, nwis.loc[s, 'dec_lat_va'], nwis.loc[s, 'dec_long_va'],
            'scored' if s in OH_SCORED else 'input_only', src)
    for s in CAH_SETA:
        add('Cahaba', s, nwis.loc[s, 'dec_lat_va'], nwis.loc[s, 'dec_long_va'], 'scored', src)
    for k, sid in (('Mendota', 'ME'), ('LIRO', 'LIRO'), ('PRPO', 'PRPO')):
        r = desc.loc[sid]
        add(k, sid, r.lat, r.lon, 'scored', 'data/all_wq_v3/site_descriptors_v3.csv')
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- basemap
def download_natural_earth():
    """Fetch the Natural Earth files listed in NE_FILES into data/external/natural_earth/ (skipped if present)."""
    for cat, name in NE_FILES:
        dest = NE / name
        if (dest / f'{name}.shp').exists():
            continue
        dest.mkdir(parents=True, exist_ok=True)
        url = NE_URL.format(cat=cat, name=name)
        print('downloading', url)
        with urllib.request.urlopen(url, timeout=120) as resp:
            zipfile.ZipFile(io.BytesIO(resp.read())).extractall(dest)


def load_ne():
    import geopandas as gpd
    download_natural_earth()

    def rd(name):
        return gpd.read_file(NE / name / f'{name}.shp')

    states = rd('ne_10m_admin_1_states_provinces_lakes')
    states = states[states.adm0_a3.isin(['USA', 'CAN', 'MEX'])]
    countries = rd('ne_50m_admin_0_countries')
    rivers = pd.concat([rd('ne_10m_rivers_lake_centerlines'), rd('ne_10m_rivers_north_america')])
    lakes = rd('ne_10m_lakes')
    return states, countries, rivers, lakes


def km_per_deg_lon(lat):
    return 111.32 * np.cos(np.radians(lat))


def nice_len(km):
    for v in [1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500]:
        if v >= km:
            return v
    return 1000


def decorate(ax, ext):
    x0, x1, y0, y1 = ext
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect(1 / np.cos(np.radians((y0 + y1) / 2)))
    ax.tick_params(labelsize=6, length=2, pad=1)
    ax.xaxis.set_major_formatter(lambda v, _: f'{abs(v):g}°W')
    ax.yaxis.set_major_formatter(lambda v, _: f'{v:g}°N')
    ax.locator_params(nbins=4)
    lat = y0 + 0.08 * (y1 - y0)
    L = nice_len((x1 - x0) * km_per_deg_lon(lat) * 0.22)
    dlon = L / km_per_deg_lon(lat)
    xs = x0 + 0.05 * (x1 - x0)
    ax.plot([xs, xs + dlon], [lat, lat], color='k', lw=1.6, solid_capstyle='butt', zorder=9)
    ax.text(xs + dlon / 2, lat + 0.025 * (y1 - y0), f'{L:g} km', ha='center', va='bottom', fontsize=5.5, zorder=9)
    ax.annotate('N', xy=(0.93, 0.95), xytext=(0.93, 0.80), xycoords='axes fraction', ha='center', va='center',
                fontsize=6.5, fontweight='bold', zorder=9,
                arrowprops=dict(arrowstyle='-|>', lw=0.8, color='k', shrinkA=4, shrinkB=0))


def draw_base(ax, ext, states, rivers, lakes, river_lw=0.6):
    x0, x1, y0, y1 = ext
    c = (x0 - 1.0, y0 - 1.0, x1 + 1.0, y1 + 1.0)
    states.cx[c[0]:c[2], c[1]:c[3]].plot(ax=ax, facecolor='#F2F2F2', edgecolor='#7F7F7F', lw=0.5, zorder=1)
    rivers.cx[c[0]:c[2], c[1]:c[3]].plot(ax=ax, color='#9DC3E6', lw=river_lw, zorder=2)
    lakes.cx[c[0]:c[2], c[1]:c[3]].plot(ax=ax, facecolor='#CFE3F3', edgecolor='#6FA8DC', lw=0.4, zorder=2)


def main():
    df = build_stations()
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / 'site_map_stations.csv', index=False)
    states, countries, rivers, lakes = load_ne()

    fig = plt.figure(figsize=(7.0, 5.0))
    gs = fig.add_gridspec(2, 3, left=0.06, right=0.99, top=0.96, bottom=0.06, wspace=0.28, hspace=0.30)
    axes = {'CONUS': fig.add_subplot(gs[0, 0:2]), 'Lakes': fig.add_subplot(gs[0, 2]),
            'Ohio': fig.add_subplot(gs[1, 0]), 'GA': fig.add_subplot(gs[1, 1]), 'Cahaba': fig.add_subplot(gs[1, 2])}

    ax = axes['CONUS']
    countries.cx[-130:-60, 20:55].plot(ax=ax, facecolor='#F2F2F2', edgecolor='#7F7F7F', lw=0.4, zorder=1)
    states[states.adm0_a3 == 'USA'].plot(ax=ax, facecolor='#F2F2F2', edgecolor='#A6A6A6', lw=0.3, zorder=1)
    lakes.cx[-130:-60, 20:55].plot(ax=ax, facecolor='#CFE3F3', edgecolor='none', zorder=2)
    decorate(ax, CONUS)
    for k, (a, b, c, d) in PANELS.items():  # tiny extents are drawn as a minimum-size box centred on the panel
        cx, cy = (a + b) / 2, (c + d) / 2
        w, h = max(b - a, 1.6), max(d - c, 1.2)
        ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fill=False, ec=COL[k], lw=1.3, zorder=5))

    for k, ext in PANELS.items():
        ax = axes[k]
        draw_base(ax, ext, states, rivers, lakes, river_lw=0.6 if k == 'Ohio' else 0.9)
        decorate(ax, ext)
        for s in ax.spines.values():
            s.set_edgecolor(COL[k])
            s.set_linewidth(1.3)
    for k in ('GA', 'Ohio', 'Cahaba'):
        ax = axes[k]
        sub = df[df.group == k]
        sc = sub[sub.role == 'scored']
        ax.scatter(sc.lon, sc.lat, s=22, c=COL[k], edgecolors='k', linewidths=0.4, zorder=6)
        io = sub[sub.role != 'scored']
        if len(io):
            ax.scatter(io.lon, io.lat, s=22, facecolors='white', edgecolors=COL[k], linewidths=1.0, zorder=6)
        ax.set_title(f'{TITLE[k]} (n = {len(sc)})', fontsize=7, pad=2, loc='left')
    ax = axes['Ohio']
    io = df[(df.group == 'Ohio') & (df.role != 'scored')]
    ax.scatter([], [], s=22, facecolors='white', edgecolors=COL['Ohio'], linewidths=1.0,
               label=f'{io.station_id.iloc[0]} (input only)')
    ax.legend(loc='lower right', fontsize=5, frameon=True, handletextpad=0.2, borderpad=0.3)

    ax = axes['Lakes']
    lab = {'PRPO': ('Prairie Pothole (PRPO)', (4, 4)), 'LIRO': ('Little Rock (LIRO)', (-4, 5)),
           'Mendota': ('Mendota', (-4, 5))}
    for k in ('PRPO', 'LIRO', 'Mendota'):
        r = df[df.group == k].iloc[0]
        ax.scatter([r.lon], [r.lat], s=45 if k == 'Mendota' else 28, c=COL[k], edgecolors='k', linewidths=0.4,
                   zorder=6, marker='^' if k == 'Mendota' else 'o')
        text, off = lab[k]
        ax.annotate(text, (r.lon, r.lat), xytext=off, textcoords='offset points', fontsize=5.5, zorder=9,
                    ha='left' if off[0] > 0 else 'right', va='bottom')
    ax.set_title('Lakes (n = 3)', fontsize=7, pad=2, loc='left')
    axes['CONUS'].set_title('Overview', fontsize=7, pad=2, loc='left')

    fig.savefig(OUT / 'site_map.pdf')
    fig.savefig(OUT / 'site_map.png', dpi=300)
    plt.close(fig)
    print(df.groupby(['group', 'role']).size())


if __name__ == '__main__':
    main()
