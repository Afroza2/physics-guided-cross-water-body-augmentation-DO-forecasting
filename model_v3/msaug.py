"""
model_v3/msaug.py -- multi-scale decomposition + physics-consistent augmentation of PRETRAINING-POOL
sites.

Nothing here is called unless run.py gets --msaug != off. Targets never enter this module.

Space. Every decomposition works on the saturation ratio r = DO / DOsat(T, S) (Benson-Krause,
data.do_sat_np), S = observed salinity at estuary sites, 0 elsewhere. A synthetic day is turned back into
DO with DO' = r' * DOsat(T', S), so DO, temperature and DOsat stay physically consistent.

Seeds. Only OBSERVED daily values seed a synthetic series: each site contributes its longest run of
consecutive days on which DO, temperature (and salinity at estuaries) are all observed in the harmonized
daily file (data/pretrain_pool_v1/harmonized/<site>.csv, daily means of raw readings, no interpolation).
A run must be >= MIN_RUN days (two annual cycles) to be decomposed.
  --msaug-gap-fill G (max_gap, default 0 = off): a run may contain up to G consecutive MISSING days; the
            run is returned on a complete daily index and the gap days of DO / temp (/ salinity) are filled
            by linear interpolation in time (other channels stay NaN there). run.attrs["n_filled"] counts them.
  --msaug-cells (cells, default None = all): only sites whose body_type is in the set are eligible as
            donors (temporal parents AND spatial donors).

Decomposition (--msaug-decomp):
  mssa      Multichannel SSA as in Hu et al. 2026 (Water Research 295:125593, Sec. 2.2): per-site
            trajectory matrices (window L = 365 d) of the centred ratio are concatenated across all
            eligible sites of one partition (body_type|thermal) and share one eigenbasis. Leading
            eigenvectors are kept up to 95 % cumulative variance (Hu et al.); the rest is residual.
  harmonic  Per-site fallback (statsmodels/STL is not installed in this repo's environments):
            4 annual harmonics (OLS) = seasonal; centred 365-d mean of the rest = trend; centred 61-d
            mean of what remains is added to trend; centred 3-d mean of the remainder = synoptic.
Grouping rule (written down, both methods): a component's dominant period P is the peak of its FFT.
  P = inf (DC bin) or 60 < P and not seasonal  -> trend (slow)
  P within 15 % of 365/k, k = 1..4             -> seasonal (annual and its harmonics)
  P <= 60 d                                    -> synoptic (multi-day)
  residual = series - trend - seasonal - synoptic (exact, so components always sum back).
For MSSA the period is read from the eigenvector (length L = 365, FFT bin k <-> P = 365/k), so bin 0 is
trend, bins 1-4 seasonal, bins 5-6 (73, 61 d) trend, bins >= 7 (<= 52 d) synoptic.

Entropy. "MSTE-like": multiscale sample entropy (Costa et al. 2002, PRL 89:068102; m = 2, r = 0.15 sd,
scales 1-5, coarse-graining by non-overlapping means), logged per component. Hu et al.'s exact MSTE is in
their Supplement S3, which is not on disk, so this is NOT their formula. Used only to size the residual
resampling (below), never to discard a component.

Augmentation (one synthetic site per copy; time is never stretched or shifted):
  temporal  r' = trend + a_s * seasonal + a_y * synoptic + resid';  T' = T + dT (one dT per copy);
            DO' = r' * DOsat(T', S). resid' replaces each 7-day block of the residual, with probability
            w, by a randomly drawn 7-day block of the same residual; w = MSE(residual) / MSE(shuffled
            residual) clipped to [0, 1] (noise-like residual -> resampled, structured -> kept).
  spatial   virtual water body inside one partition, over dates shared by the donors:
            r_v = trend_i + seasonal_j + synoptic_k + resid_l (sites i, j, k, l of that partition);
            temperature, salinity and every other channel come from the seasonal donor j, so the
            seasonal ratio stays tied to the temperature it was observed with. DO_v = r_v * DOsat(T_j, S_j).
            Drivers that cannot be recombined consistently: chla_ugl, salinity, tn, tp, par, phyco,
            fdom, chla_rfu, discharge -- all taken from donor j unchanged (logged).
Descriptors (decision 6): temp_mean and temp_seasonal_amp are recomputed from the synthetic series
(same formulas as data/pretrain_pool_v1/balanced_sampler.py:write_cond_descriptors); Ts90 -> thermal class
(harmonize.thermal_class cuts 4/25/28 degC); a change of class is logged. chla_ugl_median, body_type and
morphology come from the parent (temporal) or the seasonal donor (spatial).

Diel (sub-daily) augmentation: diel_augment_day() scales a day's within-day DO-ratio and temperature
anomalies and re-aggregates with the daily MEAN (the pool aggregator). Because the anomalies average to
zero, the daily mean changes only through the curvature of DOsat(T) -- see tests_msaug.py for the size.

Causal components for targets (Step 2.5, not wired into the model): causal_components() fits the annual
harmonics on the train period only and uses trailing means only, so a value at day t never depends on
any day after t.
"""
import numpy as np
import pandas as pd

import data as D

L_WIN = 365
MIN_RUN = 730
VAR_KEEP = 0.95
ENT_SCALES = (1, 2, 3, 4, 5)
GROUPS = ("trend", "seasonal", "synoptic", "residual")
CHANNELS = ["do", "chla_ugl", "temp", "tn", "tp", "discharge_m3s", "par", "phyco", "fdom", "chla_rfu"]
THERMAL_CUTS = ((4.0, "Cold"), (25.0, "Cool"), (28.0, "Warm"))  # harmonize.thermal_class


def thermal_class(ts90):
    if pd.isna(ts90):
        return "unknown"
    for cut, name in THERMAL_CUTS:
        if ts90 < cut:
            return name
    return "Hot"


# ------------------------------------------------------------------ seeds
def _observed_run_gaps(d, need, max_gap):
    """observed_run with max_gap > 0: longest span of observed days whose consecutive observed days are
    at most max_gap + 1 days apart; complete daily index, `need` columns linearly interpolated."""
    ok = d[need].notna().all(axis=1).to_numpy()
    if not ok.any():
        return None
    o = d[ok].copy()
    o["datetime"] = o["datetime"].dt.floor("D")
    o = o.drop_duplicates("datetime").reset_index(drop=True)
    gap = o["datetime"].diff().dt.days.to_numpy()
    brk = np.r_[0, np.flatnonzero(gap[1:] > max_gap + 1) + 1, len(o)]
    best = max(range(len(brk) - 1),
               key=lambda b: (o["datetime"].iloc[brk[b + 1] - 1] - o["datetime"].iloc[brk[b]]).days)
    seg = o.iloc[brk[best]: brk[best + 1]]
    full = pd.date_range(seg["datetime"].iloc[0], seg["datetime"].iloc[-1], freq="D")
    seg = seg.set_index("datetime").reindex(full)
    filled = seg[need[0]].isna()
    seg[need] = seg[need].interpolate(method="linear")
    seg.index.name = "datetime"
    run = seg.reset_index()
    run.attrs["n_filled"] = int(filled.sum())
    run.attrs["max_gap"] = int(max_gap)
    return run


def observed_run(df, estuary, max_gap=0):
    """Longest run of consecutive days with observed DO, temp (and salinity at estuaries).
    df: harmonized daily frame with a 'datetime' column. Returns the run's rows (copy) or None.
    max_gap > 0: up to max_gap consecutive missing days are tolerated and linearly filled (see docstring);
    max_gap = 0 is the original behaviour."""
    d = df.sort_values("datetime").reset_index(drop=True)
    need = ["do", "temp"] + (["salinity"] if estuary else [])
    if any(c not in d.columns for c in need):
        return None
    if max_gap > 0:
        return _observed_run_gaps(d, need, max_gap)
    ok = d[need].notna().all(axis=1).to_numpy()
    day = d["datetime"].dt.floor("D")
    consec = np.r_[False, (day.diff().dt.days == 1).to_numpy()[1:]]
    best, cur, best_end = 0, 0, -1
    for i in range(len(d)):
        cur = cur + 1 if ok[i] and (cur > 0 and consec[i]) else (1 if ok[i] else 0)
        if cur > best:
            best, best_end = cur, i
    if best == 0:
        return None
    run = d.iloc[best_end - best + 1: best_end + 1].reset_index(drop=True)
    run.attrs["n_filled"] = 0
    run.attrs["max_gap"] = 0
    return run


def ratio(run, estuary):
    S = run["salinity"].to_numpy(float) if estuary else 0.0
    return run["do"].to_numpy(float) / D.do_sat_np(run["temp"].to_numpy(float), S)


# ------------------------------------------------------------------ grouping
def period_group(k_bin, n):
    """FFT bin k of a length-n signal -> group name (rule in the module docstring)."""
    if k_bin == 0:
        return "trend"
    P = n / k_bin
    for h in (1, 2, 3, 4):
        if abs(P - 365.0 / h) <= 0.15 * 365.0 / h:
            return "seasonal"
    return "synoptic" if P <= 60 else "trend"


def dominant_bin(x):
    a = np.abs(np.fft.rfft(np.asarray(x, float) - (0 if len(x) == L_WIN else np.mean(x))))
    return int(np.argmax(a))


# ------------------------------------------------------------------ MSSA
def _hankel(x, L):
    K = len(x) - L + 1
    idx = np.arange(L)[:, None] + np.arange(K)[None, :]
    return x[idx]


def _diag_avg(A):
    L, K = A.shape
    n = L + K - 1
    out = np.zeros(n)
    cnt = np.zeros(n)
    idx = (np.arange(L)[:, None] + np.arange(K)[None, :]).ravel()
    np.add.at(out, idx, A.ravel())
    np.add.at(cnt, idx, 1)
    return out / cnt


def mssa_decompose(series, L=L_WIN, var_keep=VAR_KEEP):
    """series: dict site -> 1-D array (centred inside). Joint eigenbasis of the concatenated trajectory
    matrices. Returns dict site -> {group: array} (sums back exactly to the input) and a log dict."""
    means = {s: float(np.mean(x)) for s, x in series.items()}
    traj = {s: _hankel(np.asarray(x, float) - means[s], L) for s, x in series.items()}
    H = np.concatenate(list(traj.values()), axis=1)
    with np.errstate(all="ignore"):   # spurious Accelerate matmul warnings, see _harmonic_fit
        lam, U = np.linalg.eigh(H @ H.T)
    order = np.argsort(lam)[::-1]
    lam, U = np.clip(lam[order], 0, None), U[:, order]
    r = int(np.searchsorted(np.cumsum(lam) / lam.sum(), var_keep) + 1)
    groups = {g: [] for g in GROUPS[:3]}
    for j in range(r):
        groups[period_group(dominant_bin(U[:, j]), L)].append(j)
    out = {}
    for s, X in traj.items():
        comps = {}
        for g, js in groups.items():
            with np.errstate(all="ignore"):
                comps[g] = _diag_avg(U[:, js] @ (U[:, js].T @ X)) if js else np.zeros(X.shape[0] + X.shape[1] - 1)
            assert np.isfinite(comps[g]).all(), (s, g)
        comps["trend"] = comps["trend"] + means[s]
        comps["residual"] = np.asarray(series[s], float) - comps["trend"] - comps["seasonal"] - comps["synoptic"]
        out[s] = comps
    log = {"n_components_kept": r, "n_trend": len(groups["trend"]), "n_seasonal": len(groups["seasonal"]),
           "n_synoptic": len(groups["synoptic"]), "var_kept": float(np.cumsum(lam)[r - 1] / lam.sum())}
    return out, log


# ------------------------------------------------------------------ harmonic fallback
def _centred_mean(x, w):
    return pd.Series(x).rolling(w, center=True, min_periods=1).mean().to_numpy()


def harmonic_decompose(x, doy):
    x = np.asarray(x, float)
    t = 2 * np.pi * np.asarray(doy, float) / 365.25
    A = np.column_stack([np.ones_like(t)] + [f(h * t) for h in (1, 2, 3, 4) for f in (np.sin, np.cos)])
    seasonal = _harmonic_fit(A, x, np.ones(len(x), bool))
    rest = x - seasonal
    trend = _centred_mean(rest, 365)
    mid = _centred_mean(rest - trend, 61)
    trend = trend + mid
    synoptic = _centred_mean(rest - trend, 3)
    return {"trend": trend, "seasonal": seasonal, "synoptic": synoptic,
            "residual": x - trend - seasonal - synoptic}


# ------------------------------------------------------------------ entropy (MSTE-like)
def sample_entropy(x, m=2, r=None):
    x = np.asarray(x, float)
    n = len(x)
    if n < m + 2:
        return np.nan
    r = 0.15 * np.std(x) if r is None else r
    if r == 0:
        return 0.0
    def count(mm):
        emb = np.lib.stride_tricks.sliding_window_view(x, mm)[: n - m]
        c = 0
        for i in range(len(emb) - 1):
            c += int((np.max(np.abs(emb[i + 1:] - emb[i]), axis=1) <= r).sum())
        return c
    B, A = count(m), count(m + 1)
    return float(-np.log(A / B)) if A > 0 and B > 0 else np.nan


def multiscale_entropy(x, scales=ENT_SCALES):
    x = np.asarray(x, float)
    r = 0.15 * np.std(x)
    vals = []
    for s in scales:
        n = len(x) // s
        vals.append(sample_entropy(x[: n * s].reshape(n, s).mean(axis=1), r=r))
    return float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan


def residual_weight(resid, rng):
    """w = MSE(residual) / MSE(shuffled residual), clipped to [0, 1]."""
    h = multiscale_entropy(resid)
    h0 = multiscale_entropy(rng.permutation(resid))
    if not np.isfinite(h) or not np.isfinite(h0) or h0 <= 0:
        return 0.0, h
    return float(np.clip(h / h0, 0.0, 1.0)), h


def block_resample(resid, w, rng, block=7):
    out = np.array(resid, float)
    n = len(out)
    if w <= 0 or n < 2 * block:
        return out
    for b0 in range(0, n, block):
        if rng.random() < w:
            src = rng.integers(0, n - block + 1)
            m = min(block, n - b0)
            out[b0:b0 + m] = resid[src:src + m]
    return out


# ------------------------------------------------------------------ descriptors
def temp_descriptors(dates, temp):
    temp = pd.Series(np.asarray(temp, float))
    mon = temp.groupby(pd.DatetimeIndex(dates).month).mean()
    return {"temp_mean": round(float(temp.mean()), 3),
            "temp_seasonal_amp": round(float((mon.max() - mon.min()) / 2), 3),
            "ts90": float(np.quantile(temp, 0.9))}


# ------------------------------------------------------------------ synthetic frame
DIEL_DO = ("do_max", "do_min")
DIEL_T = ("temp_max", "temp_min")
DIEL_RANGE = ("do_range", "temp_range")


def _frame(base_run, do_new, temp_new, sid):
    """Harmonized-format daily frame for a synthetic site: base_run's dates and other channels,
    DO and temp replaced. Within-day features (--diel-features), when present, follow the daily shift:
    DO max/min move by DO' - DO, temp max/min by T' - T, ranges unchanged."""
    f = pd.DataFrame({"date": base_run["datetime"].dt.strftime("%Y-%m-%d")})
    for c in CHANNELS + ["salinity"]:
        f[c] = base_run[c].to_numpy() if c in base_run.columns else np.nan
    dDO = np.asarray(do_new, float) - base_run["do"].to_numpy(float)
    dT = np.asarray(temp_new, float) - base_run["temp"].to_numpy(float)
    for c in DIEL_DO + DIEL_T + DIEL_RANGE:
        if c in base_run.columns:
            v = base_run[c].to_numpy(float)
            f[c] = v + dDO if c in DIEL_DO else (v + dT if c in DIEL_T else v)
    f["do"] = do_new
    f["temp"] = temp_new
    out = D.parse_datetime(f)
    out.attrs["site_id"] = sid
    return out


def _harmonic_fit(A, x, rows):
    """OLS of x on the harmonic design A (rows used for the fit), seasonal part only. The products run
    under errstate: numpy 2.0 + Apple Accelerate BLAS raises spurious divide/overflow warnings in matmul
    on finite inputs (checked 2026-11-20 against an einsum path: max diff 3e-16); the result is asserted
    finite instead."""
    beta = np.linalg.lstsq(A[rows], x[rows], rcond=None)[0]
    with np.errstate(all="ignore"):
        seasonal = A[:, 1:] @ beta[1:]
    assert np.isfinite(seasonal).all()
    return seasonal


def _uniform(rng, lohi):
    lo, hi = lohi
    return float(rng.uniform(lo, hi))


def make_synthetic_sites(real_dfs, partition_map, body_types, mode, decomp="mssa", copies=2,
                         alpha_seasonal=(0.7, 1.3), alpha_synoptic=(0.5, 1.5), dT=(-2.0, 2.0),
                         seed=0, log=print, max_gap=0, cells=None):
    """real_dfs: dict pool site_id -> harmonized daily frame (as loaded by data.load_pool_site_v3).
    mode: 'temporal', 'spatial' or 'both'. Returns (list of dicts with keys site_id, df, parent,
    partition, descriptors, kind), log rows). Input frames are not modified.
    max_gap: missing days tolerated and linearly filled inside a donor run (0 = none).
    cells: optional iterable of body_type strings; only those sites are eligible donors."""
    rng = np.random.default_rng(seed + 104729)
    runs, rat, doys = {}, {}, {}
    cells = None if not cells else {str(c).lower() for c in cells}
    for sid, df in real_dfs.items():
        est = str(body_types.get(sid, "")).lower() == "estuary"
        if cells is not None and str(body_types.get(sid, "")).lower() not in cells:
            continue
        run = observed_run(df, est, max_gap=max_gap)
        if run is None or len(run) < MIN_RUN:
            continue
        runs[sid] = run
        rat[sid] = ratio(run, est)
        doys[sid] = run["datetime"].dt.dayofyear.to_numpy()
    if cells is not None:
        log(f"  [msaug] cells={sorted(cells)}: eligible sites {sorted(runs)} ({len(runs)})")
    rows, out = [], []
    by_part = {}
    for sid in runs:
        by_part.setdefault(partition_map.get(sid, "unknown"), []).append(sid)
    comps = {}
    for part, sids in by_part.items():
        if decomp == "mssa":
            c, lg = mssa_decompose({s: rat[s] for s in sids})
            log(f"  [msaug] MSSA {part}: sites={sids} {lg}")
            comps.update(c)
        else:
            for s in sids:
                comps[s] = harmonic_decompose(rat[s], doys[s])
    for sid, c in comps.items():
        ent = {g: multiscale_entropy(c[g]) for g in GROUPS}
        rows.append(dict(site_id=sid, partition=partition_map.get(sid), run_days=len(runs[sid]),
                         run_start=runs[sid]["datetime"].iloc[0].date(), run_end=runs[sid]["datetime"].iloc[-1].date(),
                         n_filled=runs[sid].attrs.get("n_filled", 0), max_gap=max_gap,
                         **{f"sd_{g}": float(np.std(c[g])) for g in GROUPS}, **{f"mste_{g}": ent[g] for g in GROUPS}))
        log(f"  [msaug] {sid}: run {len(runs[sid])} d, {runs[sid].attrs.get('n_filled', 0)} filled (gap<={max_gap}), MSTE-like " + ", ".join(f"{g}={ent[g]:.3f}" for g in GROUPS))

    def finish(sid, parent, kind, run, r_new, T_new, est):
        S = run["salinity"].to_numpy(float) if est else 0.0
        do_new = np.clip(r_new, 0, None) * D.do_sat_np(T_new, S)
        desc = temp_descriptors(run["datetime"], T_new)
        p_desc = temp_descriptors(runs[parent]["datetime"], runs[parent]["temp"])
        body = str(body_types.get(parent, "")).lower()
        part = f"{body}|{thermal_class(desc['ts90'])}"
        old = partition_map.get(parent)
        if part != old:
            log(f"  [msaug] {sid}: thermal class change {old} -> {part} (Ts90 {p_desc['ts90']:.2f} -> {desc['ts90']:.2f})")
        out.append(dict(site_id=sid, df=_frame(run, do_new, T_new, sid), parent=parent, kind=kind,
                        partition=part, descriptors=desc))

    if mode in ("temporal", "both"):
        for sid, c in comps.items():
            est = str(body_types.get(sid, "")).lower() == "estuary"
            w_res, _ = residual_weight(c["residual"], rng)
            for k in range(copies):
                a_s, a_y, d_t = _uniform(rng, alpha_seasonal), _uniform(rng, alpha_synoptic), _uniform(rng, dT)
                r_new = c["trend"] + a_s * c["seasonal"] + a_y * c["synoptic"] + block_resample(c["residual"], w_res, rng)
                T_new = runs[sid]["temp"].to_numpy(float) + d_t
                finish(f"syn_t{k}_{sid}", sid, f"temporal a_s={a_s:.3f} a_y={a_y:.3f} dT={d_t:.3f} w_res={w_res:.3f}",
                       runs[sid], r_new, T_new, est)
    if mode in ("spatial", "both"):
        for part, sids in by_part.items():
            if len(sids) < 2:
                log(f"  [msaug] spatial: {part} has {len(sids)} eligible site(s), no recombination")
                continue
            made, tries = 0, 0
            while made < copies and tries < 20 * copies:   # redraw donors until `copies` virtual sites exist
                tries += 1
                k = made
                i, j, kk, l = rng.choice(sids, size=4, replace=True)
                if len({i, j, kk, l}) < 2:
                    continue
                idx = {}
                common = None
                for s in (i, j, kk, l):
                    dd = pd.DatetimeIndex(runs[s]["datetime"]).tz_localize(None) if runs[s]["datetime"].dt.tz else pd.DatetimeIndex(runs[s]["datetime"])
                    idx[s] = dd
                    common = dd if common is None else common.intersection(dd)
                if common is None or len(common) < MIN_RUN:
                    continue
                pos = {s: idx[s].get_indexer(common) for s in idx}
                r_v = (comps[i]["trend"][pos[i]] + comps[j]["seasonal"][pos[j]]
                       + comps[kk]["synoptic"][pos[kk]] + comps[l]["residual"][pos[l]])
                run_j = runs[j].iloc[pos[j]].reset_index(drop=True)
                est = str(body_types.get(j, "")).lower() == "estuary"
                finish(f"syn_s{k}_{part.replace('|', '_')}", j,
                       f"spatial trend={i} seasonal+temp+drivers={j} synoptic={kk} residual={l}",
                       run_j, r_v, run_j["temp"].to_numpy(float), est)
                log(f"  [msaug] spatial {part}: chla_ugl, salinity, tn, tp, par, phyco, fdom, chla_rfu, "
                    f"discharge taken from donor {j} (not recombinable)")
                made += 1
            if made < copies:
                log(f"  [msaug] spatial {part}: only {made}/{copies} donor sets share >= {MIN_RUN} d in {tries} draws")
    return out, pd.DataFrame(rows)


# ------------------------------------------------------------------ diel (sub-daily)
def diel_augment_day(do, temp, S, alpha_do, alpha_t, dT):
    """One day of sub-daily readings (equal spacing). Ratio r = DO/DOsat(T,S); scale the within-day
    anomalies of r and T, shift T, rebuild DO. Returns (daily mean DO before, after)."""
    do, temp = np.asarray(do, float), np.asarray(temp, float)
    r = do / D.do_sat_np(temp, S)
    r2 = r.mean() + alpha_do * (r - r.mean())
    T2 = temp.mean() + alpha_t * (temp - temp.mean()) + dT
    return float(do.mean()), float(np.mean(r2 * D.do_sat_np(T2, S)))


# ------------------------------------------------------------------ causal components (targets)
def causal_components(dates, x, train_end, trend_win=90, syn_win=7):
    """Causal decomposition for a TARGET series (Step 2.5 leakage rule). Annual harmonics are fit on
    days <= train_end only; trend = trailing mean over trend_win days of (x - seasonal); synoptic =
    trailing mean over syn_win days of (x - seasonal - trend). Every output at day t uses x[<= t] only.
    NaNs in x are skipped by the trailing means (min_periods=1)."""
    dates = pd.DatetimeIndex(dates)
    x = np.asarray(x, float)
    t = 2 * np.pi * dates.dayofyear.to_numpy(float) / 365.25
    A = np.column_stack([np.ones_like(t)] + [f(h * t) for h in (1, 2, 3, 4) for f in (np.sin, np.cos)])
    tr = np.asarray(dates <= pd.Timestamp(train_end)) & np.isfinite(x)
    seasonal = _harmonic_fit(A, x, tr)
    rest = pd.Series(x - seasonal)
    trend = rest.rolling(trend_win, min_periods=1).mean().to_numpy()
    syn = pd.Series(x - seasonal - trend).rolling(syn_win, min_periods=1).mean().to_numpy()
    return {"seasonal": seasonal, "trend": trend, "synoptic": syn}
