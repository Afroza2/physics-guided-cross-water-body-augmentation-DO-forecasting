"""
model_v3/haraug.py -- hierarchical anomaly-AR augmentation: hierarchical anomaly-AR augmentation.

Per site s:
  1. base_s(t) = DOsat(T_t, S) + d_s(month(t)),  d_s(m) = monthly mean of (DO - DOsat(T)); S = salinity at estuaries else 0.
  2. e = DO - base; linear trend beta_s * (t - t0) removed (t in years); z = (e - beta_s (t - t0)) / sigma_s(month).
     Months with < 2 observations use the site's overall d / sigma (logged).
  3. AR(p) on z by OLS (no intercept) on every day whose p lags are all observed; p by pooled BIC per cell.
  4. Partial pooling per cell (body_type|thermal class): precision-weighted cell mean phi_bar, DerSimonian-Laird tau2 per
     coefficient, shrink(phi_hat, se) = (phi_hat/se2 + phi_bar/tau2) / (1/se2 + 1/tau2). Not stationary -> phi_bar.
  5. simulate: z' = AR(phi_shrunk) driven by bootstrap innovations: own residuals with probability w, cell residuals else.
  6. redress: DO' = max(0, base_s(t) + beta_s (t - t0) + sigma_s(month) z'), on the site's own dates / observed temperature.

Implementation choices not fixed by the design (all logged or returned):
  * BIC across p is compared as BIC / n (n = stacked lag-complete rows for that p), because n changes with p.
  * The innovation weight w is the mean over coefficients of the per-coefficient shrinkage weights.
  * tau2 is floored at TAU2_FLOOR (logged) when the DL estimate is <= 0 or fewer than 2 sites exist.
  * If neither the shrunk phi nor phi_bar is stationary, phi = 0 (white-noise innovations) is used (logged).
Nothing here modifies msaug.py; msaug._frame builds the synthetic frames.
"""
import numpy as np
import pandas as pd
from scipy.signal import lfilter

import data as D
import msaug as MS

PMAX = 14
TAU2_FLOOR = 1e-8
SE2_FLOOR = 1e-12
SIGMA_FLOOR = 1e-8
CLASSES = ["Cold", "Cool", "Warm", "Hot"]


# ------------------------------------------------------------------ anomaly
def _naive_days(dt):
    """datetime column (tz-aware or naive) -> tz-naive DatetimeIndex floored to the day."""
    idx = pd.DatetimeIndex(dt)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.floor("D")


def _years(dates, t0):
    return (pd.DatetimeIndex(dates) - pd.Timestamp(t0)) / pd.Timedelta(days=365.25)


def anomaly(df, estuary, train_mask=None):
    """df: frame with 'datetime', 'do', 'temp' (and 'salinity' at estuaries). train_mask: optional boolean array
    over df's rows; only those rows are used. Returns None if < 2 days have DO and temp (and S), else
    dict(params, z, index): z on the complete daily index (tz-naive) from the first to the last such day, NaN where
    DO / temp (/ S) is missing. params: d [12], sigma [12], beta, t0, estuary, n_obs, fallback_d, fallback_sigma."""
    d = df if train_mask is None else df[np.asarray(train_mask, bool)]
    need = ["do", "temp"] + (["salinity"] if estuary else [])
    if any(c not in d.columns for c in need) or len(d) == 0:
        return None
    day = _naive_days(d["datetime"])
    t = pd.DataFrame({"day": day, **{c: pd.to_numeric(d[c], errors="coerce").to_numpy(float) for c in need}})
    t = t.drop_duplicates("day").sort_values("day")
    ok = t[need].notna().all(axis=1).to_numpy()
    if ok.sum() < 2:
        return None
    t = t[ok]
    idx = pd.date_range(t["day"].iloc[0], t["day"].iloc[-1], freq="D")
    pos = idx.get_indexer(pd.DatetimeIndex(t["day"]))
    do = np.full(len(idx), np.nan); T = do.copy(); S = np.zeros(len(idx))
    do[pos], T[pos] = t["do"].to_numpy(), t["temp"].to_numpy()
    if estuary:
        S[pos] = t["salinity"].to_numpy()
    fin = np.isfinite(do) & np.isfinite(T)
    dev = np.full(len(idx), np.nan)
    dev[fin] = do[fin] - D.do_sat_np(T[fin], S[fin])
    mon = idx.month.to_numpy()
    d_all = float(np.mean(dev[fin]))
    dm = np.full(12, d_all)
    fb_d = []
    for m in range(1, 13):
        v = dev[fin & (mon == m)]
        if len(v) >= 2:
            dm[m - 1] = float(v.mean())
        else:
            fb_d.append(m)
    e = dev - dm[mon - 1]
    t0 = idx[fin].mean()
    ty = _years(idx, t0)
    n_obs = int(fin.sum())
    beta = 0.0
    sxx = float(np.sum(ty[fin] ** 2))
    if n_obs >= 3 and sxx > 0:
        beta = float(np.sum(ty[fin] * e[fin]) / sxx)
    e2 = e - beta * ty
    s_all = float(np.std(e2[fin], ddof=1))
    if not np.isfinite(s_all) or s_all <= 0:
        s_all = SIGMA_FLOOR
    sg = np.full(12, s_all)
    fb_s = []
    for m in range(1, 13):
        v = e2[fin & (mon == m)]
        if len(v) >= 2 and np.std(v, ddof=1) > 0:
            sg[m - 1] = float(np.std(v, ddof=1))
        else:
            fb_s.append(m)
    z = e2 / sg[mon - 1]
    params = dict(d=dm, sigma=sg, beta=beta, t0=t0, estuary=bool(estuary), n_obs=n_obs,
                  fallback_d=fb_d, fallback_sigma=fb_s)
    return dict(params=params, z=z, index=idx)


def redress(dates, temp, S, params, z_new):
    """DO' = max(0, DOsat(T, S) + d(month) + beta (t - t0) + sigma(month) z'). dates tz-naive."""
    dates = pd.DatetimeIndex(dates)
    mon = dates.month.to_numpy() - 1
    with np.errstate(all="ignore"):
        do = (D.do_sat_np(np.asarray(temp, float), S) + params["d"][mon]
              + params["beta"] * _years(dates, params["t0"]) + params["sigma"][mon] * np.asarray(z_new, float))
    return np.clip(do, 0, None)


# ------------------------------------------------------------------ AR(p)
def _lags(z, p):
    z = np.asarray(z, float)
    n = len(z)
    if n <= p:
        return np.empty((0, p)), np.empty(0)
    Y = z[p:]
    X = np.column_stack([z[p - j: n - j] for j in range(1, p + 1)])
    ok = np.isfinite(Y) & np.isfinite(X).all(axis=1)
    return X[ok], Y[ok]


def fit_ar(z, p):
    """OLS AR(p), no intercept, on days whose p lags are all observed. z: complete daily index, NaN = missing.
    Returns (phi_hat [p], se [p], residuals [m], m). phi / se are NaN if m < p + 2."""
    X, Y = _lags(z, p)
    m = len(Y)
    if m < p + 2:
        return np.full(p, np.nan), np.full(p, np.nan), np.empty(0), m
    with np.errstate(all="ignore"):
        XtX = X.T @ X
        phi = np.linalg.lstsq(X, Y, rcond=None)[0]
        res = Y - X @ phi
        s2 = float(res @ res) / (m - p)
        cov = s2 * np.linalg.pinv(XtX)
    assert np.isfinite(phi).all() and np.isfinite(res).all()
    return phi, np.sqrt(np.clip(np.diag(cov), 0, None)), res, m


def bic_table(zs, pmax=PMAX):
    """Pooled BIC/n for p = 1..pmax over all series in zs (stack every series' lag-complete rows). {p: bic_per_obs}."""
    out = {}
    for p in range(1, pmax + 1):
        parts = [_lags(z, p) for z in zs]
        X = np.concatenate([a for a, _ in parts]) if parts else np.empty((0, p))
        Y = np.concatenate([b for _, b in parts]) if parts else np.empty(0)
        m = len(Y)
        if m < p + 2:
            continue
        with np.errstate(all="ignore"):
            phi = np.linalg.lstsq(X, Y, rcond=None)[0]
            rss = float(np.sum((Y - X @ phi) ** 2))
        if rss <= 0 or not np.isfinite(rss):
            continue
        out[p] = float(np.log(rss / m) + p * np.log(m) / m)
    return out


def choose_p(zs, pmax=PMAX):
    """p in 1..pmax minimising the pooled BIC (per observation; see module docstring). 1 if no p is estimable."""
    tab = bic_table(zs, pmax)
    return min(tab, key=tab.get) if tab else 1


def is_stationary(phi):
    phi = np.asarray(phi, float)
    p = len(phi)
    if p == 0:
        return True
    C = np.zeros((p, p))
    C[0, :] = phi
    if p > 1:
        C[1:, :-1] = np.eye(p - 1)
    return bool(np.max(np.abs(np.linalg.eigvals(C))) < 1.0)


# ------------------------------------------------------------------ partial pooling
def pool_cell(estimates, log=print, label=""):
    """estimates: list of (phi_hat [p], se [p]). Returns dict(phi_bar, tau2, floored [p bool], k).
    phi_bar: precision-weighted mean; tau2: DerSimonian-Laird per coefficient, floored at TAU2_FLOOR."""
    phi = np.array([e[0] for e in estimates], float)
    se2 = np.clip(np.array([e[1] for e in estimates], float) ** 2, SE2_FLOOR, None)
    k, p = phi.shape
    wt = 1.0 / se2
    sw = wt.sum(axis=0)
    bar = (wt * phi).sum(axis=0) / sw
    tau2 = np.full(p, TAU2_FLOOR)
    floored = np.ones(p, bool)
    if k >= 2:
        Q = (wt * (phi - bar) ** 2).sum(axis=0)
        c = sw - (wt ** 2).sum(axis=0) / sw
        with np.errstate(all="ignore"):
            est = (Q - (k - 1)) / c
        ok = np.isfinite(est) & (est > TAU2_FLOOR)
        tau2[ok] = est[ok]
        floored = ~ok
    if floored.any():
        log(f"  [haraug] {label} tau2 floored at {TAU2_FLOOR:g} for coefficient(s) "
            f"{[int(j) + 1 for j in np.flatnonzero(floored)]} (k={k} sites)")
    return dict(phi_bar=bar, tau2=tau2, floored=floored, k=k)


def shrink(phi_hat, se, phi_bar, tau2):
    """phi_tilde = (phi_hat/se2 + phi_bar/tau2) / (1/se2 + 1/tau2); returns (phi_tilde, w) with
    w = (1/se2) / (1/se2 + 1/tau2) per coefficient."""
    ps = 1.0 / np.clip(np.asarray(se, float) ** 2, SE2_FLOOR, None)
    pt = 1.0 / np.asarray(tau2, float)
    return (np.asarray(phi_hat) * ps + np.asarray(phi_bar) * pt) / (ps + pt), ps / (ps + pt)


# ------------------------------------------------------------------ simulate / cell fits
def simulate(phi, own_resid, cell_resid, w, n, rng, burn=None):
    """z' = AR(phi) with bootstrap innovations (own residual with probability w, cell residual otherwise).
    Returns n values after a burn-in of 10 p."""
    phi = np.asarray(phi, float)
    p = len(phi)
    burn = 10 * p if burn is None else burn
    N = n + burn
    own, cell = np.asarray(own_resid, float), np.asarray(cell_resid, float)
    if len(own) == 0 and len(cell) == 0:
        raise ValueError("simulate: no residuals to resample")
    if len(own) == 0:
        eps = cell[rng.integers(0, len(cell), N)]
    elif len(cell) == 0:
        eps = own[rng.integers(0, len(own), N)]
    else:
        use_own = rng.random(N) < w
        eps = np.where(use_own, own[rng.integers(0, len(own), N)], cell[rng.integers(0, len(cell), N)])
    z = lfilter([1.0], np.r_[1.0, -phi], eps)
    return z[burn:]


def _cell_fit(zs, pmax, log, label):
    """p, phi_bar, tau2, pooled residuals for one cell from its z series."""
    tab = bic_table(zs, pmax)
    p = min(tab, key=tab.get) if tab else 1
    est, res = [], []
    for z in zs:
        phi, se, r, m = fit_ar(z, p)
        if np.isfinite(phi).all() and m >= 2 * (p + 1):
            est.append((phi, se))
            res.append(r)
    if est:
        pc = pool_cell(est, log, label)
        bar, tau2 = pc["phi_bar"], pc["tau2"]
        resid = np.concatenate(res)
    else:   # no site rich enough: pooled OLS on the stacked rows, tau2 floored
        parts = [_lags(z, p) for z in zs]
        X = np.concatenate([a for a, _ in parts]); Y = np.concatenate([b for _, b in parts])
        if len(Y) >= p + 2:
            bar = np.linalg.lstsq(X, Y, rcond=None)[0]
            resid = Y - X @ bar
        else:
            bar, resid = np.zeros(p), np.concatenate([z[np.isfinite(z)] for z in zs])
        tau2 = np.full(p, TAU2_FLOOR)
        log(f"  [haraug] {label}: no site with >= 2(p+1) lag-complete rows; phi_bar from pooled OLS, tau2 floored")
    if not is_stationary(bar):
        log(f"  [haraug] {label}: phi_bar not stationary, replaced by zeros")
        bar = np.zeros(p)
    return dict(p=p, phi_bar=bar, tau2=tau2, resid=resid, n_sites=len(est), n_series=len(zs),
                bic=tab.get(p, float("nan")))


def fit_cells(site_z, cell_of, pmax=PMAX, log=print):
    """site_z: sid -> z; cell_of: sid -> cell label. Returns dict cell -> fit, plus 'all' (every series pooled)."""
    out = {}
    for cell in sorted(set(cell_of[s] for s in site_z)):
        zs = [site_z[s] for s in site_z if cell_of[s] == cell]
        out[cell] = _cell_fit(zs, pmax, log, f"cell {cell}")
    out["all"] = _cell_fit(list(site_z.values()), pmax, log, "cell all")
    for c, f in out.items():
        log(f"  [haraug] cell {c}: p={f['p']}, series={f['n_series']}, rich sites={f['n_sites']}, "
            f"phi_bar={np.round(f['phi_bar'], 3).tolist()}, tau2={np.array2string(f['tau2'], precision=3)}, "
            f"pooled residuals={len(f['resid'])}")
    return out


def site_params(z, cell, log=print, label=""):
    """Shrunk AR for one series toward `cell` (a fit from _cell_fit). Returns dict(phi_hat, se, n_fit_rows, phi,
    w, own_resid, mode). mode 'cell_only' when the series has < 2(p+1) lag-complete rows (phi = phi_bar, w = 0)."""
    p = cell["p"]
    phi_hat, se, res, m = fit_ar(z, p)
    if not np.isfinite(phi_hat).all() or m < 2 * (p + 1):
        log(f"  [haraug] {label}: {m} lag-complete rows < 2(p+1)={2 * (p + 1)}: phi_bar and cell residuals only")
        return dict(phi_hat=phi_hat, se=se, n_fit_rows=m, phi=cell["phi_bar"].copy(), w=0.0,
                    own_resid=np.empty(0), mode="cell_only")
    phi, wj = shrink(phi_hat, se, cell["phi_bar"], cell["tau2"])
    if not is_stationary(phi):
        log(f"  [haraug] {label}: shrunk phi not stationary, phi_bar used")
        phi = cell["phi_bar"].copy()
    return dict(phi_hat=phi_hat, se=se, n_fit_rows=m, phi=phi, w=float(np.mean(wj)),
                own_resid=res, mode="shrunk")


# ------------------------------------------------------------------ pool sites
def _site_base(df, estuary):
    """Rows of df on days with observed temp (and salinity at estuaries), one per day, sorted."""
    d = df.sort_values("datetime").copy()
    d["_day"] = _naive_days(d["datetime"])
    d = d.drop_duplicates("_day")
    need = ["temp"] + (["salinity"] if estuary else [])
    d = d[d[need].notna().all(axis=1)]
    return d.reset_index(drop=True)


def _log_fallbacks(sid, par, log):
    if par["fallback_d"] or par["fallback_sigma"]:
        log(f"  [haraug] {sid}: < 2 observations in months d={par['fallback_d']} sigma={par['fallback_sigma']}: "
            f"overall value used")


def make_synthetic_sites(real_dfs, partition_map, body_types, copies=2, seed=0, log=print, cells=None, pmax=PMAX):
    """hierarchical anomaly-AR augmentation synthetic pool sites, same return schema as msaug.make_synthetic_sites: (list of dicts with keys
    site_id, df, parent, kind, partition, descriptors; per-site log DataFrame). cells: optional body_type set."""
    rng = np.random.default_rng(seed + 15485863)
    cells = None if not cells else {str(c).lower() for c in cells}
    an, site_z, cell_of = {}, {}, {}
    for sid, df in real_dfs.items():
        bt = str(body_types.get(sid, "")).lower()
        if cells is not None and bt not in cells:
            continue
        a = anomaly(df, bt == "estuary")
        if a is None:
            log(f"  [haraug] {sid}: < 2 days with DO and temperature, skipped")
            continue
        an[sid], site_z[sid], cell_of[sid] = a, a["z"], partition_map.get(sid, "unknown")
        _log_fallbacks(sid, a["params"], log)
    if not an:
        return [], pd.DataFrame()
    fits = fit_cells(site_z, cell_of, pmax, log)
    out, rows, n_by_cell = [], [], {}
    for sid, a in an.items():
        par, cell = a["params"], cell_of[sid]
        est = par["estuary"]
        sp = site_params(a["z"], fits[cell], log, sid)
        base = _site_base(real_dfs[sid], est)
        if len(base) == 0:
            log(f"  [haraug] {sid}: no day with observed temperature, skipped")
            continue
        days = pd.DatetimeIndex(base["_day"])
        sim_idx = pd.date_range(days[0], days[-1], freq="D")
        pos = (days - sim_idx[0]).days.to_numpy()
        T = base["temp"].to_numpy(float)
        S = base["salinity"].to_numpy(float) if est else 0.0
        rows.append(dict(site_id=sid, cell=cell, p=fits[cell]["p"], mode=sp["mode"], n_fit_rows=sp["n_fit_rows"],
                         w=sp["w"], n_do_days=par["n_obs"], beta_per_year=par["beta"],
                         phi_hat=";".join(f"{v:.4f}" for v in sp["phi_hat"]),
                         phi_shrunk=";".join(f"{v:.4f}" for v in sp["phi"]),
                         phi_bar=";".join(f"{v:.4f}" for v in fits[cell]["phi_bar"]),
                         tau2=";".join(f"{v:.3g}" for v in fits[cell]["tau2"])))
        body = str(body_types.get(sid, "")).lower()
        p_desc = MS.temp_descriptors(days, T)
        for k in range(copies):
            z_sim = simulate(sp["phi"], sp["own_resid"], fits[cell]["resid"], sp["w"], len(sim_idx), rng)
            do_new = redress(days, T, S, par, z_sim[pos])
            desc = MS.temp_descriptors(days, T)
            part = f"{body}|{MS.thermal_class(desc['ts90'])}"
            if part != partition_map.get(sid):
                log(f"  [haraug] {sid}: thermal class change {partition_map.get(sid)} -> {part} "
                    f"(Ts90 {p_desc['ts90']:.2f} -> {desc['ts90']:.2f})")
            out.append(dict(site_id=f"syn_h{k}_{sid}", df=MS._frame(base, do_new, T, f"syn_h{k}_{sid}"), parent=sid,
                            kind=f"har p={fits[cell]['p']} w={sp['w']:.3f} mode={sp['mode']}", partition=part,
                            descriptors=desc))
            n_by_cell[cell] = n_by_cell.get(cell, 0) + 1
    log(f"  [haraug] synthetic sites per cell: {n_by_cell} (copies={copies})")
    return out, pd.DataFrame(rows)


# ------------------------------------------------------------------ target use
def choose_cell(cell_fits, body_type, ts90, log=print):
    """Cell for a target: 'body|class' of its train temperatures; if absent, the nearest thermal class of the same
    body type; else 'all'. Returns the cell key."""
    cls = MS.thermal_class(ts90)
    key = f"{body_type}|{cls}"
    if key in cell_fits:
        return key
    same = [c for c in cell_fits if c != "all" and c.split("|")[0] == body_type]
    if same and cls in CLASSES:
        best = min(same, key=lambda c: abs(CLASSES.index(c.split("|")[1]) - CLASSES.index(cls))
                   if c.split("|")[1] in CLASSES else 99)
        log(f"  [haraug] target cell {key} absent in pool: nearest class of body type '{body_type}' -> {best}")
        return best
    log(f"  [haraug] target cell {key} absent and no pool cell of body type '{body_type}': all-pool cell")
    return "all"


def target_params(target_df_train, estuary, cell_fits, body_type=None, log=print, label="target"):
    """Fit the target's anomaly + AR on the given TRAIN rows only and shrink toward the matching pool cell.
    Returns dict(an, sp, cell) or None if the rows hold < 2 days with DO and temperature."""
    a = anomaly(target_df_train, estuary)
    if a is None:
        log(f"  [haraug] {label}: < 2 train days with DO and temperature, no augmentation")
        return None
    _log_fallbacks(label, a["params"], log)
    temp = pd.to_numeric(target_df_train["temp"], errors="coerce").to_numpy(float)
    ts90 = float(np.nanquantile(temp, 0.9)) if np.isfinite(temp).any() else float("nan")
    cell = choose_cell(cell_fits, str(body_type or "").lower(), ts90, log)
    sp = site_params(a["z"], cell_fits[cell], log, label)
    return dict(an=a, sp=sp, cell=cell, p=cell_fits[cell]["p"])


def synth_target_do(rows, tp, cell_fits, cut, rng):
    """One synthetic DO column for one station's rows (frame with datetime, temp[, salinity]). DO' replaces DO on
    rows with datetime < cut and observed temp (/ salinity at estuaries); NaN elsewhere (validation / test days
    included). Returns a float array aligned with rows."""
    par = tp["an"]["params"]
    est = par["estuary"]
    out = np.full(len(rows), np.nan)
    day = _naive_days(rows["datetime"])
    temp = pd.to_numeric(rows["temp"], errors="coerce").to_numpy(float)
    ok = np.asarray(rows["datetime"] < cut) & np.isfinite(temp)
    if est:
        sal = pd.to_numeric(rows["salinity"], errors="coerce").to_numpy(float)
        ok &= np.isfinite(sal)
    if not ok.any():
        return out
    d_ok = day[ok]
    sim_idx = pd.date_range(d_ok.min(), d_ok.max(), freq="D")
    pos = (d_ok - sim_idx[0]).days.to_numpy()
    z_sim = simulate(tp["sp"]["phi"], tp["sp"]["own_resid"], cell_fits[tp["cell"]]["resid"], tp["sp"]["w"],
                     len(sim_idx), rng)
    out[ok] = redress(d_ok, temp[ok], sal[ok] if est else 0.0, par, z_sim[pos])
    return out
