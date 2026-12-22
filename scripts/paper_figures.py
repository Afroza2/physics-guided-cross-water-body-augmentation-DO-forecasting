"""Result figures of the paper (numbering of the submitted PDF): Figures 3, 6, 7, 8, 9, 10, 11.

Every plotted number is read from a result file under results/, except two published comparison values\n(LAKEBED_US_RMSE, FSGCN_REPORTED_RMSE) that are cited constants:
  Fig 3  fig_skill_vs_horizon               results/stats_imp0/tables_3_4_imp0.csv, v3_full_metric/neon_by_h.csv,
                                            stats_imp0.csv (PGSTNN rows), neon_benchmark_v1/ (strongest NEON
                                            submission), fsgcn_hourly_v1/summary_*.csv (hourly Cahaba); two
                                            published values (LakeBeD-US, FSGCN) are cited constants
  Fig 6  fig_cahaba_neon_gain_vs_data       results/stats_imp0/supplement_imp0/S2_limited_data_five_metrics.csv
                                            (5 %, 20 %), stats_imp0.csv "T5 ... | All training data" rows (full record)
  Fig 7  fig_all_targets_by_data_share      same sources as Fig 6, plus the "Last 30 days" regime from S2
  Fig 8  fig_aug_effect_ci                  results/stats_imp0/stats_imp0.csv, rows "T5 <target> | <regime> | H7/H14"
  Fig 9  fig_bootstrap_ci                   results/stats_imp0/stats_imp0.csv, "GA H<h>: ..." and Mendota pooled rows
  Fig 10 fig_ablation_impact                results/v3_rerun/final_imp0/rest_summary.csv and
                                            results/v3_rerun/alltargets_v1/rest_summary_allt.csv (H == 14)
  Fig 11 fig_sensitivity                    same two files as Fig 10

Output per figure: results/figures/<name>.pdf, .png (300 dpi) and <name>_values.csv (every plotted number).
Run:  python scripts/paper_figures.py [--only NAME ...]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RES = REPO / 'results'
OUT = RES / 'figures'
S0 = RES / 'stats_imp0'
HS = [1, 3, 5, 7, 14]
BLUE, GREY = '#1f5fa8', '#8c8c8c'
FILLED_P = 0.05

TARGETS = ['GA', 'Ohio', 'Cahaba', 'Mendota', 'LIRO', 'PRPO']  # column order of Figures 10 and 11
# plain-word names used in figure text and CSV series
PLAIN = {'GA': 'Georgia rivers', 'Ohio': 'Ohio rivers', 'Cahaba': 'Cahaba River', 'Mendota': 'Lake Mendota',
         'LIRO': 'Little Rock Lake', 'PRPO': 'Prairie Pothole Lake'}
# key of each target in the "T5 <key> | <regime> | H<h>" comparison rows of stats_imp0.csv
T5_KEY = {'GA': 'GA', 'Ohio': 'Ohio', 'Mendota': 'Mendota', 'Cahaba': 'Cahaba setA', 'LIRO': 'LIRO', 'PRPO': 'PRPO'}
METRIC_LABEL = {'RMSE': 'RMSE (mg/L)', 'R2': 'R²', 'NSE': 'NSE'}

# ablation rows of Table 12, in paper order: (label, source arm name, group index). The arm names are the
# source-file keys; they are only read from the CSVs and never drawn. The mapping to Table 12 rows is verified by
# scripts/check_paper_figures.py (all ten numbers of every row must match the paper).
ABLATIONS = [
    ('Raw DO target, 5 %, no aug', 'C_T05_pool2_rawtarget_imp0', 0),
    ('Zero-shot, full, no aug', 'C_satcap_pool2_zeroshot_imp0', 0),
    ('w/o pretraining, 20 %, no aug', 'C_T20_pool2_notransfer_imp0', 1),
    ('w/o pretraining, 5 %, no aug', 'C_T05_pool2_notransfer_imp0', 1),
    ('Pool w/o lakes, 20 %, no aug', 'C_T20_nolake_imp0', 2),
    ('Pool w/o lakes, 20 %, with aug', 'ta_T20_nolake_imp0', 2),
    ('Pool w/o rivers, 20 %, no aug', 'C_T20_noriver_imp0', 2),
    ('Physics loss off (λ = 0), full', 'ta_satcap_pool2_physoff_imp0', 3),
    ('Physics loss off (λ = 0), 5 %', 'ta_T05_pool2_physoff_imp0', 3),
    ('Saturation term only, 5 %', 'ta_T05_pool2_sat_only_imp0', 3),
    ('DO-budget term only, 5 %', 'ta_T05_pool2_fd_only_imp0', 3),
    ('w/o FiLM, full', 'ta_satcap_pool2_filmoff_imp0', 4),
    ('w/o FiLM, 5 %', 'ta_T05_pool2_filmoff_imp0', 4),
    ('w/o SMOTE, 5 %', 'ta_T05_pool2_smoteoff_imp0', 5),
]
# Table 13 settings, in paper order: (label, arm name)
SENSITIVITY = [('Physics weights × 0.1', 'ta_T05_pool2_lam0.1_imp0'),
               ('Physics weights × 0.5', 'ta_T05_pool2_lam0.5_imp0'),
               ('Physics weights × 2', 'ta_T05_pool2_lam2_imp0'),
               ('K = 1', 'ta_T05_pool2_K1_imp0'),
               ('K = 4', 'ta_T05_pool2_K4_imp0')]
PHYS_OFF_5 = 'ta_T05_pool2_physoff_imp0'  # "physics loss off, 5 %" row of Table 12 = weight multiplier 0


# ------------------------------------------------------------------ loaders
def load_stats():
    return pd.read_csv(S0 / 'stats_imp0.csv')


def load_rest():
    """Ablation summaries at 14 days for all six targets, indexed by (arm, target)."""
    a = pd.read_csv(RES / 'v3_rerun/final_imp0/rest_summary.csv')
    b = pd.read_csv(RES / 'v3_rerun/alltargets_v1/rest_summary_allt.csv')
    d = pd.concat([a, b], ignore_index=True)
    d = d[d.H == 14]
    assert not d.duplicated(['arm', 'target']).any(), 'an (arm, target) pair appears twice'
    return d.set_index(['arm', 'target'])


def save(fig, name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=300)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT / f'{name}_values.csv', index=False)
    print(f'wrote {name}: {len(rows)} values')


def stat_row(st, comparison, metric):
    r = st[(st.comparison == comparison) & (st.metric == metric)]
    assert len(r) == 1, (comparison, metric, len(r))
    return r.iloc[0]


# ------------------------------------------------------------------ Figure 3
# Published comparison values that cannot be recomputed from this repository (cited in the paper):
LAKEBED_US_RMSE = 1.40  # McAfee et al. 2025, ESSD 17:3141, Table 12: Mendota DO, testing split, pooled over 1-14 d (mg/L)
FSGCN_REPORTED_RMSE = {5: 0.29, 10: 0.37, 15: 0.41}  # Qiao et al. 2025, IEEE TASE, Table III (Alabama), hourly (mg/L)
FSGCN_DIR = RES / 'fsgcn_hourly_v1'
NEON_DIR = RES / 'neon_benchmark_v1'


def neon_strongest():
    """Strongest NEON Challenge submission per lake and horizon (Table 9, first block): the model chosen as B in
    multiyear_bootstrap_vs_best.csv, with its scores from multiyear_table.csv on the cells shared with our model
    (2023-2025 test years; our side there is full data without augmentation, so these cells differ from Table 11)."""
    bb = pd.read_csv(NEON_DIR / 'multiyear_bootstrap_vs_best.csv', dtype={'years': str})
    mt = pd.read_csv(NEON_DIR / 'multiyear_table.csv', dtype={'years': str})
    out = {}
    for site in ('LIRO', 'PRPO'):
        rows = {}
        for h in HS:
            b = bb[(bb.comparison == f'NEON3y {site} H{h}') & (bb.metric == 'RMSE')].iloc[0]
            m = mt[(mt.site == site) & (mt.H == h) & (mt.challenge_model == b.B) & (mt.years == b.years)].iloc[0]
            rows[h] = dict(RMSE=m.ch_RMSE, R2=m.ch_R2, NSE=m.ch_NSE)
        out[site] = pd.DataFrame(rows).T.rename_axis('H')
    return out


def fsgcn_hourly_ours():
    """Our hourly Cahaba RMSE at 5/10/15 h: mean over seeds per station set, then mean (and range) over the 6 sets,
    from the summary files written by scripts/fsgcn_hourly.py; persistence from set A (it is the same for every seed)."""
    import glob
    s = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(FSGCN_DIR / 'summary_*_s*.csv')))])
    ours = s[s.model == 'ours'].groupby(['H', 'set']).RMSE.mean().groupby('H').agg(['mean', 'min', 'max'])
    pers = s[(s.model == 'persistence') & (s.set == 'A')].groupby('H').RMSE.first()
    return ours, pers


def fig_skill_vs_horizon():
    t34 = pd.read_csv(S0 / 'tables_3_4_imp0.csv', dtype={'table': str, 'H': str})
    neon = pd.read_csv(S0 / 'v3_full_metric/neon_by_h.csv')
    st = load_stats()
    cols = {'RMSE': 'RMSE', 'R2': 'R2', 'NSE': 'NSE'}
    series = []  # (label, df with H, RMSE, R2, NSE, style)
    for label, tab, color, mk in [('Georgia rivers, ours', '2', '#1f5fa8', 'o'),
                                  ('Ohio rivers, ours', '4a', '#1b9e8a', 's'),
                                  ('Cahaba River, ours', '4b', '#e8a33d', '^'),
                                  ('Lake Mendota (LakeBeD protocol), ours', '3', '#8a5cb8', 'D')]:
        d = t34[(t34.table == tab) & (t34.H.isin([str(h) for h in HS]))].copy()
        d['H'] = d.H.astype(int)
        series.append((label, d.set_index('H'), dict(color=color, marker=mk)))
    lake_col = {'LIRO': '#cc4c3a', 'PRPO': '#6b8e23'}
    for label, key, site, mk in [('Little Rock Lake, ours', 'Little Rock Lake (NEON)', 'LIRO', 'v'),
                                 ('Prairie Pothole Lake, ours', 'Prairie Pothole (NEON)', 'PRPO', 'P')]:
        d = neon[neon.target == key].set_index('H')
        series.append((label, d, dict(color=lake_col[site], marker=mk)))
    pg = pd.DataFrame({m: {h: stat_row(st, f'GA H{h}: algorithm vs PGSTNN', m).B_point for h in HS}
                       for m in cols}).rename_axis('H')
    series.append(('Georgia rivers, PGSTNN', pg, dict(color='#1f5fa8', marker='o', ls='--', mfc='white', lw=1.0)))
    best = neon_strongest()
    for site, mk in (('LIRO', 'v'), ('PRPO', 'P')):
        series.append((f'{PLAIN[site]}, strongest NEON Challenge submission', best[site],
                       dict(color=lake_col[site], marker=mk, ls='--', mfc='white', lw=1.0)))

    fig, axs = plt.subplots(1, 4, figsize=(9.6, 4.4), gridspec_kw=dict(width_ratios=[1, 1, 1, 0.8]))
    rows = []
    handles, labels = [], []
    for label, d, sty in series:
        for ax, m in zip(axs[:3], cols):
            ln, = ax.plot(range(len(HS)), [d.loc[h, cols[m]] for h in HS], ms=4, lw=sty.get('lw', 1.2),
                          **{k: v for k, v in sty.items() if k != 'lw'})
            for h in HS:
                rows.append(dict(panel=METRIC_LABEL[m], series=label, x=h, y=float(d.loc[h, cols[m]])))
        handles.append(ln); labels.append(label)
    # LakeBeD-US reports one RMSE pooled over 1-14 days: draw it, and our pooled Mendota value, as levels
    pooled = float(t34[(t34.table == '3') & (t34.H == '1-14 all')].RMSE.iloc[0])
    ax = axs[0]
    l1 = ax.axhline(LAKEBED_US_RMSE, color='black', ls=':', lw=1.2)
    l2 = ax.axhline(pooled, color='#8a5cb8', ls=':', lw=1.2)
    rows += [dict(panel=METRIC_LABEL['RMSE'], series='LakeBeD-US benchmark, Lake Mendota (pooled over 1-14 d)', x='1-14',
                  y=LAKEBED_US_RMSE),
             dict(panel=METRIC_LABEL['RMSE'], series='Lake Mendota, ours (pooled over 1-14 d)', x='1-14', y=pooled)]
    handles += [l1, l2]
    labels += ['LakeBeD-US benchmark, Lake Mendota (pooled 1-14 d)', 'Lake Mendota, ours (pooled 1-14 d)']
    for ax, m in zip(axs[:3], cols):
        ax.set_xticks(range(len(HS)))
        ax.set_xticklabels(HS)
        ax.set_xlabel('Forecast horizon (days)')
        ax.set_ylabel(METRIC_LABEL[m])
        if m != 'RMSE':
            ax.axhline(0, color='#bbbbbb', lw=0.7, ls='--', zorder=0)
    # hourly Cahaba panel (FSGCN setting)
    ours_h, pers_h = fsgcn_hourly_ours()
    ax = axs[3]
    hh = list(FSGCN_REPORTED_RMSE)
    e = ax.errorbar(hh, ours_h.loc[hh, 'mean'], yerr=[ours_h.loc[hh, 'mean'] - ours_h.loc[hh, 'min'],
                    ours_h.loc[hh, 'max'] - ours_h.loc[hh, 'mean']], color='#e8a33d', marker='^', ms=4, lw=1.2,
                    capsize=2)
    f, = ax.plot(hh, [FSGCN_REPORTED_RMSE[h] for h in hh], color='black', marker='s', ms=4, ls='--', mfc='white', lw=1.0)
    pz, = ax.plot(hh, pers_h.loc[hh].values, color=GREY, marker='x', ms=4, ls=':', lw=1.0)
    for h in hh:
        rows += [dict(panel='Cahaba River, hourly RMSE (mg/L)', series='Cahaba River, ours (mean of 6 station sets; '
                      'bars = range across sets)', x=h, y=float(ours_h.loc[h, 'mean']),
                      y_min=float(ours_h.loc[h, 'min']), y_max=float(ours_h.loc[h, 'max'])),
                 dict(panel='Cahaba River, hourly RMSE (mg/L)', series='FSGCN (reported)', x=h, y=FSGCN_REPORTED_RMSE[h]),
                 dict(panel='Cahaba River, hourly RMSE (mg/L)', series='Persistence (set A)', x=h,
                      y=float(pers_h.loc[h]))]
    ax.set_xticks(hh)
    ax.set_xlabel('Horizon (hours)')
    ax.set_ylabel('Hourly Cahaba RMSE (mg/L)')
    ax.set_ylim(0, None)
    handles += [e, f, pz]
    labels += ['Cahaba River hourly, ours (range over 6 station sets)', 'Cahaba River hourly, FSGCN (reported)',
               'Cahaba River hourly, persistence']
    fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=7, frameon=False)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.98, bottom=0.36, wspace=0.42)
    save(fig, 'fig_skill_vs_horizon', rows)


# ------------------------------------------------------------------ data share (Figures 6, 7)
REGIME_ORDER = ['5 %', '20 %', 'Full']
S2_REGIME = {'T05': '5 %', 'T20': '20 %', 'hist30': 'Last 30 d'}


def data_share_table():
    """target, regime, augmentation ('without'/'with'), H, RMSE, R2, NSE."""
    s2 = pd.read_csv(S0 / 'supplement_imp0/S2_limited_data_five_metrics.csv')
    s2 = s2[s2.H.isin([7, 14])]
    parts = [pd.DataFrame(dict(target=s2.target, regime=s2.regime.map(S2_REGIME), augmentation=s2.augmentation,
                               H=s2.H, RMSE=s2.RMSE, R2=s2.R2, NSE=s2.NSE, source='Table S2'))]
    st = load_stats()
    full = []
    for t in TARGETS:
        for h in (7, 14):
            for aug, col in (('with', 'A_point'), ('without', 'B_point')):
                r = dict(target=t, regime='Full', augmentation=aug, H=h, source='Table S1')
                for m in ('RMSE', 'R2', 'NSE'):
                    r[m] = stat_row(st, f'T5 {T5_KEY[t]} | All training data | H{h}', m)[col]
                full.append(r)
    out = pd.concat(parts + [pd.DataFrame(full)], ignore_index=True)
    assert not out[['RMSE', 'R2', 'NSE']].isna().any().any()
    return out


def fig_cahaba_neon_gain_vs_data():
    d = data_share_table()
    tg = ['Cahaba', 'LIRO', 'PRPO']
    rowsdef = [('RMSE', 7), ('RMSE', 14), ('R2', 7), ('R2', 14), ('NSE', 7), ('NSE', 14)]
    fig, axs = plt.subplots(6, 3, figsize=(7.2, 9.4), sharex=True)
    rows = []
    for i, (m, h) in enumerate(rowsdef):
        for j, t in enumerate(tg):
            ax = axs[i, j]
            for aug, lab, c, mk in (('without', 'Without augmentation', GREY, 'o'),
                                    ('with', 'With augmentation', BLUE, 's')):
                v = [d[(d.target == t) & (d.H == h) & (d.augmentation == aug) & (d.regime == r)].iloc[0][m]
                     for r in REGIME_ORDER]
                ax.plot(range(3), v, color=c, marker=mk, ms=4, lw=1.2, label=lab)
                for r, y in zip(REGIME_ORDER, v):
                    rows.append(dict(panel=f'{PLAIN[t]}, {h}-day, {METRIC_LABEL[m]}', series=lab, x=r, y=float(y)))
            if m != 'RMSE':
                ax.axhline(0, color='#bbbbbb', lw=0.7, ls='--', zorder=0)
            if i < 2:
                ax.set_title(f'{PLAIN[t]}, {h}-day', fontsize=8)
            if j == 0:
                ax.set_ylabel(f'{METRIC_LABEL[m]}, {h}-day', fontsize=8)
            ax.tick_params(labelsize=7)
    for ax in axs[-1]:
        ax.set_xticks(range(3))
        ax.set_xticklabels(REGIME_ORDER)
        ax.set_xlabel('Target training data', fontsize=8)
    h_ = [Line2D([], [], color=GREY, marker='o', ms=4, lw=1.2), Line2D([], [], color=BLUE, marker='s', ms=4, lw=1.2)]
    fig.legend(h_, ['Without augmentation', 'With augmentation'], loc='lower center', ncol=2, fontsize=8,
               frameon=False)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.97, bottom=0.08, hspace=0.25, wspace=0.28)
    save(fig, 'fig_cahaba_neon_gain_vs_data', rows)


def fig_all_targets_by_data_share():
    d = data_share_table()
    order = ['Mendota', 'GA', 'Ohio', 'Cahaba', 'LIRO', 'PRPO']
    head = {'Mendota': 'Lake Mendota', 'GA': 'Georgia\nrivers', 'Ohio': 'Ohio\nrivers', 'Cahaba': 'Cahaba\nRiver',
            'LIRO': 'Little Rock\nLake', 'PRPO': 'Prairie Pothole\nLake'}
    regs = ['Full', 'Last 30 d', '20 %', '5 %']
    rowsdef = [('RMSE', 7), ('RMSE', 14), ('R2', 7), ('R2', 14), ('NSE', 7), ('NSE', 14)]
    ylab = {('RMSE', 7): 'RMSE, 7-day\n(mg/L)', ('RMSE', 14): 'RMSE, 14-day\n(mg/L)'}
    fig, axs = plt.subplots(6, 6, figsize=(7.2, 9.3))
    rows = []
    for i, (m, h) in enumerate(rowsdef):
        for j, t in enumerate(order):
            ax = axs[i, j]
            allv = []
            for k, (aug, lab, c) in enumerate((('without', 'Without augmentation', GREY),
                                               ('with', 'With augmentation', BLUE))):
                v = [d[(d.target == t) & (d.H == h) & (d.augmentation == aug) & (d.regime == r)].iloc[0][m]
                     for r in regs]
                allv += v
                ax.bar(np.arange(4) + (k - 0.5) * 0.4, v, width=0.4, color=c)
                for r, y in zip(regs, v):
                    rows.append(dict(panel=f'{PLAIN[t]}, {h}-day, {METRIC_LABEL[m]}', series=lab, x=r, y=float(y)))
            if min(allv) >= 0:
                ax.set_ylim(bottom=0)
            else:
                ax.axhline(0, color='k', lw=0.6)
            ax.set_xticks(range(4))
            ax.set_xticklabels(regs if i == 5 else [], rotation=60, ha='right', fontsize=7)
            ax.tick_params(labelsize=6.5)
            if i == 0:
                ax.set_title(head[t], fontsize=8)
            if j == 0:
                ax.set_ylabel(ylab.get((m, h), f'{METRIC_LABEL[m]}, {h}-day'), fontsize=8)
    fig.supxlabel('Target training data', fontsize=8.5, y=0.075)
    h_ = [Rectangle((0, 0), 1, 1, color=GREY), Rectangle((0, 0), 1, 1, color=BLUE)]
    fig.legend(h_, ['Without augmentation', 'With augmentation'], loc='lower center', ncol=2, fontsize=8,
               frameon=False)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.95, bottom=0.17, hspace=0.3, wspace=0.42)
    save(fig, 'fig_all_targets_by_data_share', rows)


# ------------------------------------------------------------------ Figure 8
def fig_aug_effect_ci():
    st = load_stats()
    regs = [('All training data', 'Full'), ('Last 30 days only', 'Last 30 d'), ('20 %', '20 %'), ('5 %', '5 %')]
    mets = [('RMSE', 'ΔRMSE, with − without (mg/L)'), ('R2', 'ΔR², with − without'),
            ('NSE', 'ΔNSE, with − without')]
    order = ['Mendota', 'GA', 'Ohio', 'Cahaba', 'LIRO', 'PRPO']
    fig, axs = plt.subplots(6, 3, figsize=(7.2, 9.4))
    rows = []
    for i, t in enumerate(order):
        for j, (m, title) in enumerate(mets):
            ax = axs[i, j]
            for k, (rk, rl) in enumerate(regs):
                y0 = 3 - k
                for h, c, mk, off in ((7, GREY, 'o', 0.16), (14, BLUE, 's', -0.16)):
                    r = stat_row(st, f'T5 {T5_KEY[t]} | {rk} | H{h}', m)
                    assert not np.isnan(r.p_boot)
                    filled = r.p_boot < FILLED_P
                    ax.errorbar(r.diff_point, y0 + off, xerr=[[r.diff_point - r.diff_lo], [r.diff_hi - r.diff_point]],
                                fmt=mk, color=c, mfc=c if filled else 'white', ms=4, lw=0.8, capsize=1.5, capthick=0.8)
                    rows.append(dict(panel=f'{PLAIN[t]}, {METRIC_LABEL[m]}', series=f'{h}-day', x=rl,
                                     y=float(r.diff_point), ci_lo=float(r.diff_lo), ci_hi=float(r.diff_hi),
                                     p=float(r.p_boot)))
            ax.axvline(0, color='#bbbbbb', lw=0.7, ls='--', zorder=0)
            for yy in (0.5, 1.5, 2.5):
                ax.axhline(yy, color='#dddddd', lw=0.5, zorder=0)
            ax.set_ylim(-0.6, 3.6)
            ax.set_yticks([3, 2, 1, 0])
            ax.set_yticklabels([x[1] for x in regs] if j == 0 else [], fontsize=7.5)
            ax.tick_params(labelsize=7)
            if i == 0:
                ax.set_title(title, fontsize=8)
            if j == 0:
                ax.set_ylabel(PLAIN[t], fontsize=8.5)
    h_ = [Line2D([], [], color=GREY, marker='o', ls='', ms=4), Line2D([], [], color=GREY, marker='o', ls='', ms=4,
          mfc='white'), Line2D([], [], color=BLUE, marker='s', ls='', ms=4),
          Line2D([], [], color=BLUE, marker='s', ls='', ms=4, mfc='white')]
    fig.legend(h_, ['7-day, p < 0.05', '7-day, p ≥ 0.05', '14-day, p < 0.05', '14-day, p ≥ 0.05'],
               loc='lower center', ncol=4, fontsize=7.5, frameon=False)
    fig.subplots_adjust(left=0.13, right=0.99, top=0.96, bottom=0.07, hspace=0.35, wspace=0.28)
    save(fig, 'fig_aug_effect_ci', rows)


# ------------------------------------------------------------------ Figure 9
def fig_bootstrap_ci():
    st = load_stats()
    mets = [('RMSE', 'ΔRMSE, ours − comparison (mg/L)'), ('R2', 'ΔR², ours − comparison'),
            ('NSE', 'ΔNSE, ours − comparison')]
    # (series, comparison-name template, horizons, colour, marker)
    groups = [('Georgia rivers, ours vs PGSTNN', 'GA H{h}: algorithm vs PGSTNN', HS, BLUE, 's'),
              ('Georgia rivers, augmentation on vs off', 'GA H{h}: aug ON vs OFF', HS, GREY, 'o'),
              ('Lake Mendota (LakeBeD protocol), augmentation on vs off',
               'Mendota H1-14 pooled (LakeBeD protocol): aug ON vs OFF', [None], '#333333', 'D')]
    ylabels, pos = [], []
    y = 0
    for g in groups:
        for h in g[2]:
            pos.append(y)
            ylabels.append('1–14 d pooled' if h is None else f'{h} d')
            y += 1
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 4.4), sharey=True)
    rows = []
    for ax, (m, title) in zip(axs, mets):
        n = 0
        for gname, tmpl, hs, c, mk in groups:
            for h in hs:
                r = stat_row(st, tmpl.format(h=h), m)
                yy = n
                filled = r.p_boot < FILLED_P
                ax.errorbar(r.diff_point, yy, xerr=[[r.diff_point - r.diff_lo], [r.diff_hi - r.diff_point]], fmt=mk,
                            color=c, mfc=c if filled else 'white', ms=4.5, lw=0.9, capsize=2, capthick=0.9)
                rows.append(dict(panel=METRIC_LABEL[m], series=gname, x='pooled 1-14' if h is None else h,
                                 y=float(r.diff_point), ci_lo=float(r.diff_lo), ci_hi=float(r.diff_hi),
                                 p=float(r.p_boot)))
                n += 1
        ax.axvline(0, color='#bbbbbb', lw=0.7, ls='--', zorder=0)
        for yy in (4.5, 9.5):
            ax.axhline(yy, color='#dddddd', lw=0.6, zorder=0)
        ax.set_ylim(10.6, -0.6)
        ax.set_xlabel(title, fontsize=8)
        ax.tick_params(labelsize=7.5)
    axs[0].set_yticks(pos)
    axs[0].set_yticklabels(ylabels)
    h_ = [Line2D([], [], color=BLUE, marker='s', ls='', ms=5), Line2D([], [], color=GREY, marker='o', ls='', ms=5),
          Line2D([], [], color='#333333', marker='D', ls='', ms=5), Line2D([], [], color='k', marker='o', ls='',
                                                                            ms=5, mfc='white')]
    fig.legend(h_, [g[0] for g in groups] + ['Open marker: p ≥ 0.05'], loc='lower center', ncol=2,
               fontsize=7.5, frameon=False)
    fig.subplots_adjust(left=0.13, right=0.99, top=0.98, bottom=0.27, wspace=0.12)
    save(fig, 'fig_bootstrap_ci', rows)


# ------------------------------------------------------------------ Figure 10
def fig_ablation_impact():
    rest = load_rest()
    mets = [('RMSE', 'ΔRMSE (mg/L)'), ('R2', 'ΔR²'), ('NSE', 'ΔNSE')]
    cap = 0.3
    nrow, ncol = len(ABLATIONS), len(TARGETS)
    fig, axs = plt.subplots(1, 3, figsize=(7.66, 4.74), sharey=True)
    rows = []
    im = None
    for ax, (m, title) in zip(axs, mets):
        z = np.zeros((nrow, ncol))
        for i, (lab, arm, grp) in enumerate(ABLATIONS):
            for j, t in enumerate(TARGETS):
                r = rest.loc[(arm, t)]
                dlt = r[f'{m}_arm'] - r[f'{m}_ref']
                z[i, j] = -dlt if m == 'RMSE' else dlt  # colour value: negative = worse
                rows.append(dict(panel=METRIC_LABEL[m], series=PLAIN[t], x=lab, y=float(dlt),
                                 reference=float(r[f'{m}_ref']), ablated=float(r[f'{m}_arm']),
                                 outlined=bool(m == 'RMSE' and r.decision != 'tie')))
                if abs(dlt) > cap:
                    ax.text(j, i, f'{dlt:+.1f}'.replace('-', '−'), ha='center', va='center', fontsize=5.5,
                            color='white')
                if m == 'RMSE' and r.decision != 'tie':
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec='k', lw=1.0, zorder=5))
        im = ax.imshow(z, cmap='RdBu', vmin=-cap, vmax=cap, aspect='auto')
        ax.set_xticks(range(ncol))
        ax.set_xticklabels(TARGETS, rotation=45, ha='left', fontsize=7.5)
        ax.xaxis.tick_top()
        ax.set_title(title, fontsize=9, pad=42)
        ax.tick_params(length=0)
        bounds = np.cumsum([sum(1 for a in ABLATIONS if a[2] == g) for g in range(6)])[:-1]
        for b in bounds:
            ax.axhline(b - 0.5, color='k', lw=0.8, zorder=6)
    axs[0].set_yticks(range(nrow))
    axs[0].set_yticklabels([a[0] for a in ABLATIONS], fontsize=7.5)
    fig.subplots_adjust(left=0.24, right=0.99, top=0.76, bottom=0.14, wspace=0.05)
    cax = fig.add_axes([0.30, 0.06, 0.45, 0.035])
    cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[-cap, -cap / 2, 0, cap / 2, cap])
    cb.ax.set_xticklabels(['0.3 worse', '0.15', '0', '0.15', '0.3 better'], fontsize=7)
    save(fig, 'fig_ablation_impact', rows)


# ------------------------------------------------------------------ Figure 11
def fig_sensitivity():
    rest = load_rest()
    style = {'GA': ('#1f5fa8', 'o'), 'Ohio': ('#d95f02', 's'), 'Cahaba': ('#1b9e77', '^'),
             'Mendota': ('#7570b3', 'D'), 'LIRO': ('#e7298a', 'v'), 'PRPO': ('#66a61e', 'P')}
    pan_a = [('0 (off)', PHYS_OFF_5), ('0.1', 'ta_T05_pool2_lam0.1_imp0'), ('0.5', 'ta_T05_pool2_lam0.5_imp0'),
             ('1 (default)', None), ('2', 'ta_T05_pool2_lam2_imp0')]
    pan_b = [('1', 'ta_T05_pool2_K1_imp0'), ('2 (default)', None), ('4', 'ta_T05_pool2_K4_imp0')]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.41), sharey=True, gridspec_kw=dict(width_ratios=[5, 3]))
    rows = []
    for ax, pan, name in ((axs[0], pan_a, '(a) Physics-loss weight'), (axs[1], pan_b, '(b) Number of synthetic series')):
        for t in TARGETS:
            c, mk = style[t]
            xs, ys, fl = [], [], []
            for k, (lab, arm) in enumerate(pan):
                if arm is None:
                    pct, ref, new, filled = 0.0, np.nan, np.nan, False
                else:
                    r = rest.loc[(arm, t)]
                    ref, new = r.RMSE_ref, r.RMSE_arm
                    pct, filled = 100 * (new - ref) / ref, r.decision != 'tie'
                xs.append(k)
                ys.append(pct)
                fl.append(filled)
                rows.append(dict(panel=name, series=PLAIN[t], x=lab, y=float(pct), reference_rmse=float(ref),
                                 changed_rmse=float(new), filled=bool(filled)))
            ax.plot(xs, ys, color=c, lw=1.2, zorder=2)
            for x, y_, f in zip(xs, ys, fl):
                ax.plot(x, y_, marker=mk, color=c, mfc=c if f else 'white', ms=5, ls='', zorder=3)
        ax.axhline(0, color='#888888', lw=0.8, zorder=1)
        ax.set_xticks(range(len(pan)))
        ax.set_xticklabels([p[0] for p in pan], fontsize=8)
        ax.set_title(name, fontsize=8.5)
        ax.grid(axis='y', color='#eeeeee', lw=0.6, zorder=0)
        ax.tick_params(labelsize=8)
    axs[0].set_xlabel('Physics-loss weight multiplier', fontsize=8.5)
    axs[1].set_xlabel('Synthetic series per target, $K$', fontsize=8.5)
    axs[0].set_ylabel('Change in 14-day RMSE (%)', fontsize=8.5)
    h_ = [Line2D([], [], color=style[t][0], marker=style[t][1], ms=5, lw=1.2) for t in TARGETS]
    fig.legend(h_, [PLAIN[t] if t not in ('LIRO', 'PRPO') else f'Lake {t}' for t in TARGETS], loc='lower center',
               ncol=6, fontsize=7.5, frameon=False, columnspacing=1.0, handlelength=1.6)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.93, bottom=0.30, wspace=0.06)
    save(fig, 'fig_sensitivity', rows)


FIGS = {'fig_skill_vs_horizon': fig_skill_vs_horizon,
        'fig_cahaba_neon_gain_vs_data': fig_cahaba_neon_gain_vs_data,
        'fig_all_targets_by_data_share': fig_all_targets_by_data_share,
        'fig_aug_effect_ci': fig_aug_effect_ci,
        'fig_bootstrap_ci': fig_bootstrap_ci,
        'fig_ablation_impact': fig_ablation_impact,
        'fig_sensitivity': fig_sensitivity}

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--only', nargs='+', choices=list(FIGS), help='figure names to build (default: all)')
    args = ap.parse_args()
    plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.8, 'pdf.fonttype': 42})
    for n in (args.only or list(FIGS)):
        FIGS[n]()
