"""
model_v3/run.py
==================
Two-phase (pretrain -> fine-tune) pipeline for PISTNN-ST v3, adapted from
model_v2/run_pretrain_finetune.py (read-only reference; untouched).

Ablation flags (D8/D5/D7/D9/D2):
  --spatial {off,gated}       D5 gated station attention on/off
  --cond {partition,global,global_cond}   D8 pretraining arms
  --lambda {fixed,adaptive}   D7 lambda schedule
  --chla {on,off}             D2 dual-head vs DO-only
  --missing {d9,ffill}        D9 default vs the ffill ablation compat mode
  --seed INT                  default 1337
  --epochs-p1 INT / --epochs-p2 INT
  --smoke                     3 source lakes, 2 epochs/phase, Mendota+Tolo
                               targets only, writes results/v3_smoke/

HOW TO RUN
----------
python model_v3/run.py --smoke \
    --spatial gated --cond global_cond --lambda adaptive --chla on
(run from PISTNN_paper_repro/, or DATA_DIR below will not resolve)
"""
import argparse
import subprocess
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D
import losses as L
from model import PISTNN_ST_v3

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "all_wq_v3"
# --pretrain-pool (additive, flag-guarded): pretrain source pool, replacing
# SOURCE_LAKES/all_wq_v3 with the harmonized multi-source pool. Targets stay
# on DATA_DIR/all_wq_v3 unchanged regardless of this flag.
POOL_DIR = REPO_ROOT / "data" / "pretrain_pool_v1"
BALANCE_TARGET = 0   # --balance-target: fixed per-cell window count for pool balancing; 0 = median of cells
# OS-INDEPENDENCE (2026-08-24): edge-feature assets resolve repo-relative, not to
# an absolute Mac path. The directed link matrix lives in model_v3/assets/ (copied
# into the repo, portable to the lab PC). The GA flowpath/adjacency xlsx are
# OPTIONAL legacy assets, absent on non-Mac machines; when missing, the link
# matrix + haversine carry GA (see D.build_edge_features_ga). Kept as assets/-
# relative paths so a future drop-in is found without code changes.
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
GA_FLOWPATH_XLSX = ASSETS_DIR / "GA_station_flowpath_COMID_final.xlsx"
GA_ADJACENCY_XLSX = ASSETS_DIR / "GA_adjacency_trueHydroseq_24km_joined.xlsx"

BATCH_SIZE = 1024
DO_TARGET_MODE = "absolute"  # set from --do-target in main (used by _eval_data_loss persist skip)
PERSIST_GAIN_MODE = "ls"  # set from --persist-gain in main
TARGET_START = {}  # target name -> "YYYY-MM-DD", set from --target-start in main
TRAIN_HIDE = None  # (lo, hi) share of window days hidden per training sample; None = off (--train-hide)
SAT_CAP_Q = None  # --sat-cap: fine-tune DOsat bound = this quantile of the target's train DO/DOsat (None = bound at 1.0)
SAT_CAP = 1.0     # current multiplier on DOsat in the saturation penalty; set per target, 1.0 in pretraining
CAHABA_PANEL = "v1"   # --cahaba-panel: data/cahaba_<v1|v2>/Cahaba_wq_v3.csv
TARGET_STATIONS = {}  # --target-stations NAME=id1,id2: keep only these stations of a target; {} = off
TARGET_KEEP = None  # share of target DO readings kept before the test period; None = all (--target-keep)
MENDOTA_SOURCE = "merged"  # --mendota-source: "merged" = LF+HF (reference), "hf" = 1 m buoy file only (LakeBeD-matched)
MENDOTA_DAY = "utc"  # --mendota-day: "utc" = ME_HF_wq_v3.csv (reference), "lst" = ME_HF_wq_v3_lst.csv (UTC-6 days)
ZERO_SHOT = False  # --zero-shot: no phase 2; pretrained model + pretrain scalers predict the target
TARGET_HISTORY_DAYS = None  # --target-history-days N: target keeps only its last N days before the test cut
OUT_DIR = None  # --out-dir: write result CSV, preds/ and gapstress/ here instead of results/v3_rerun
DIEL_FEATS = ["do_max", "do_min", "do_range", "temp_max", "temp_min", "temp_range"]  # --diel-features
COMP_COLS = ["comp_trend", "comp_seasonal", "comp_synoptic"]  # --components-input
DIEL_ON = False
COMP_ON = False
DIEL_DIR = REPO_ROOT / "data" / "diel_features_v1"
LAMBDA_SCALE = 1.0  # --lambda-scale: multiplies both physics weights after the lambda mode (1.0 = unchanged)
CONTRASTIVE_LAMBDA = 0.0  # Co-TSFA alignment weight; 0.0 = off (set from --contrastive/--contrastive-lambda in main)
LR_PRETRAIN = 0.0004
LR_FINETUNE = 0.0005
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # CPU/CUDA only, never MPS. Was hardcoded cpu until 2026-09-09 -- every earlier Colab run was CPU.

SMOKE_LAKES = ["BM", "CR", "TR"]  # 3 source lakes for --smoke, from BUCKETS["Meso_Cool"]

# D8 partition arm, --smoke only: SMOKE_LAKES above is entirely inside one
# bucket (Meso_Cool), so pretrain_partition() would produce a single-bucket
# library that cannot match either smoke target (Mendota -> Hyper_Cool,
# Tolo -> Eutro_Hot per D.get_bucket -- verified directly against
# data/all_wq_v3) and finetune_and_evaluate would skip every target,
# never exercising the fine-tune half of the partition arm. One lake per
# bucket needed by the smoke targets (plus Meso_Cool, kept so the smoke
# log still shows the same bucket as the global arm's source pool) --
# still 3 lakes total, same smoke cost as SMOKE_LAKES.
SMOKE_LAKES_PARTITION = ["BM", "MO", "BARC"]  # Meso_Cool, Hyper_Cool, Eutro_Hot


def set_seed(s):
    np.random.seed(s); torch.manual_seed(s)


class Scaler:
    def __init__(self):
        self.mean_ = None; self.scale_ = None

    def fit(self, x_flat):
        x_flat = np.asarray(x_flat, dtype=np.float64)
        if x_flat.ndim == 1:
            x_flat = x_flat[:, None]
        self.mean_ = x_flat.mean(axis=0)
        std = x_flat.std(axis=0)
        std[std < 1e-6] = 1.0
        self.scale_ = std
        return self

    def transform(self, x):
        return (x - self.mean_) / self.scale_

    def inverse_transform_torch(self, x_t):
        mean = torch.as_tensor(self.mean_, dtype=x_t.dtype, device=x_t.device)
        scale = torch.as_tensor(self.scale_, dtype=x_t.dtype, device=x_t.device)
        return x_t * scale + mean


def fit_target_scaler(y_log, mask):
    valid = mask.reshape(-1) > 0
    vals = y_log.reshape(-1)[valid]
    if len(vals) < 2:
        vals = y_log.reshape(-1)
    return Scaler().fit(vals[:, None])


# ---------------------------------------------------------------------
# Early-stopping validation splits.
#
# Fine-tune (chronological data): the val slice is carved off the tail of
# the TRAIN portion, immediately before the existing test cut -- it never
# touches test_idx. With val_frac=0 this degenerates to
# train_idx=[0,n_train_full), val_idx=[] -- byte-identical to the pre-
# early-stopping split, which is exactly what --no-early-stop requests.
#
# Pretrain (pooled, cross-lake windows, no chronological meaning across
# the concatenation): val is a random val_frac slice of the pool, drawn
# from a LOCAL np.random.RandomState(seed) so it never perturbs the
# global np.random stream train_pistnn's per-epoch shuffle relies on.
# val_frac=0 again degenerates to "use everything for train", identical
# to pre-early-stopping behavior.
# ---------------------------------------------------------------------
def chronological_split(n, val_frac=0.15, test_frac=0.1, n_train_full=None):
    """Returns (train_idx, val_idx, test_idx), chronological, val carved
    from the tail of the train portion only. Never touches test_idx.
    n_train_full (optional) overrides the test_frac cut."""
    if n_train_full is None:
        n_train_full = int(round(n * (1 - test_frac)))
    test_idx = np.arange(n_train_full, n)
    n_val = int(round(n_train_full * val_frac)) if val_frac > 0 else 0
    n_val = min(n_val, max(n_train_full - 1, 0))
    train_idx = np.arange(0, n_train_full - n_val)
    val_idx = np.arange(n_train_full - n_val, n_train_full)
    return train_idx, val_idx, test_idx


def apply_test_period(w, horizons, test_days):
    """--test-days: test = windows anchored after (last anchor - test_days). Pre-test
    windows whose target day falls after that cutoff get their target masked (m=0) in
    place, so no test-period value is trained on. Returns (n_train_full, n_embargoed)."""
    wd = pd.DatetimeIndex(w["dates"])
    cutoff = (wd.max() - pd.Timedelta(days=test_days)).to_datetime64()
    n_cut = int(np.searchsorted(wd.values, cutoff, side="right"))
    return n_cut, embargo_targets(w, horizons, n_cut, cutoff)


def embargo_targets(w, horizons, n_cut, cutoff):
    """Mask (m=0, in place) targets of windows [0, n_cut) whose target day is after cutoff.
    Returns the number of window-horizons masked."""
    wd = pd.DatetimeIndex(w["dates"])
    tgt = wd.values[:n_cut, None] + np.array(horizons, dtype="timedelta64[D]")[None, :]
    keep_t = (tgt <= np.datetime64(cutoff)).astype(np.float32)[:, None, :]
    for mk in ("m_do", "m_chla"):
        if w.get(mk) is not None:
            w[mk][:n_cut] = w[mk][:n_cut] * keep_t
    return int((1 - keep_t).sum())


def ratio_split_points(n, ratio):
    """--split-ratio tr,va,te (percent, chronological over windows) -> (n_train, n_trainval)."""
    tr, va, te = ratio
    n_te = int(round(n * te / 100.0))
    n_va = int(round(n * va / 100.0))
    return n - n_te - n_va, n - n_te


def save_test_predictions(args, name, w, test_idx, y_true_te, y_hat, m_te):
    """--save-preds: one row per scored DO test cell (window x station x horizon) ->
    results/<run dir>/preds/<out-name stem>_<target>.csv."""
    do_i = D.DYN_COLS.index("do")
    dates = pd.DatetimeIndex(w["dates"])[test_idx]
    today_m = w["M"][test_idx][:, :, -1, do_i] > 0
    today_v = np.where(today_m, np.nan_to_num(w["X"][test_idx][:, :, -1, do_i]), np.nan)
    # days since the last real DO at or before the forecast day (0 = measured today)
    gap = np.where(today_m, 0.0, w["dt"][test_idx][:, :, -1, do_i])
    rows = []
    for hi, H in enumerate(args.horizons_list):
        b, s = np.nonzero(m_te[:, :, hi] > 0)
        rows.append(pd.DataFrame({
            "target": name, "seed": args.seed, "forecast_day": dates[b].date, "station": np.asarray(w["stations"])[s],
            "H": H, "do_obs": y_true_te[b, s, hi], "do_pred": y_hat[b, s, hi],
            "do_today": today_v[b, s], "days_since_real_do": gap[b, s]}))
    out = (OUT_DIR or REPO_ROOT / "results" / ("v3_smoke" if args.smoke else "v3_rerun")) / "preds"
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.out_name).stem if args.out_name else f"run_s{args.seed}"
    f = out / f"{stem}_{name}.csv"
    pd.concat(rows, ignore_index=True).to_csv(f, index=False)
    print(f"  [finetune] {name}: saved {sum(len(r) for r in rows)} test predictions -> {f}")


def pool_val_split(n, val_frac, seed):
    """Random val_frac slice of a pooled (cross-lake) window pool, drawn
    from a local RandomState so the caller's global np.random stream
    (train_pistnn's per-epoch shuffle) is untouched. val_frac<=0 ->
    everything goes to train, val empty."""
    if val_frac <= 0 or n < 2:
        return np.arange(n), np.array([], dtype=int)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    n_val = max(1, int(round(n * val_frac)))
    n_val = min(n_val, n - 1)
    val_idx = np.sort(perm[:n_val])
    train_idx = np.sort(perm[n_val:])
    return train_idx, val_idx


def hide_days(M, dt, positions, chans):
    """--gap-stress: mark window days as missing and redo days-since-last-reading.
    M, dt [B,S,L,C]. dt[l] counts from the last real day before l (see D._compute_delta_t),
    so the first real day after a hidden block carries the full gap length."""
    M2 = M.clone(); dt2 = dt.clone()
    M2[:, :, positions[:, None], chans[None, :]] = 0
    for l in range(1, M.shape[2]):
        dt2[:, :, l, :] = torch.where(M2[:, :, l - 1, :] > 0, torch.ones_like(dt2[:, :, l, :]), dt2[:, :, l - 1, :] + 1)
    return M2, dt2


def random_hide(M, dt, last_mask, lo, hi):
    """--train-hide: hide a random share of window days (all channels) in each sample.
    Same dt rule as hide_days. A hidden forecast day also removes the persistence anchor."""
    B, S, Ln, _ = M.shape
    frac = torch.empty(B, S, 1, device=M.device).uniform_(lo, hi)
    keep = (torch.rand(B, S, Ln, device=M.device) >= frac).to(M.dtype)
    M2 = M * keep.unsqueeze(-1); dt2 = dt.clone()
    for l in range(1, Ln):
        dt2[:, :, l, :] = torch.where(M2[:, :, l - 1, :] > 0, torch.ones_like(dt2[:, :, l, :]), dt2[:, :, l - 1, :] + 1)
    return M2, dt2, last_mask * keep[:, :, -1].to(last_mask.dtype)


def run_gap_stress(args, name, w, test_idx, tensors, predict, clean_pred):
    """--gap-stress: re-score the trained model with real test-window readings hidden.
    trailing K = last K window days (today included); interior K = K days ending
    yesterday (today kept). scope do = DO only; all = every channel (sensor outage).
    Scored on the normal test cells. Writes <run dir>/gapstress/<stem>_<target>.csv.gz."""
    L = tensors[0].shape[2]; C = tensors[0].shape[3]
    do_i = D.DYN_COLS.index("do")
    Xraw = w["X"][test_idx]
    M0 = tensors[1]; dt0 = tensors[2]

    def score(M2, dt2):
        last, last_m, _ = D.last_real_anchor(Xraw, M2.numpy(), do_i, D.ANCHOR_MAX_AGE)
        return predict(M2, dt2, torch.from_numpy(last), torch.from_numpy(last_m))

    none = torch.zeros(0, dtype=torch.long)
    M_chk, dt_chk = hide_days(M0, dt0, none, torch.arange(C))
    if not torch.equal(M_chk, M0):
        raise SystemExit("gap-stress: empty hide changed the mask")
    diff = float(np.abs(predict(M0, dt0, tensors[18], tensors[19]) - clean_pred).max())
    if diff > 1e-4:
        raise SystemExit(f"gap-stress: clean re-run differs from test forward by {diff}")
    conds = [("clean", "none", 0, none)]
    conds += [("trailing", sc, k, torch.arange(L - k, L)) for sc in ("do", "all") for k in (3, 7, L)]
    conds += [("interior", sc, k, torch.arange(L - 1 - k, L - 1)) for sc in ("do", "all") for k in (3, 7, L - 1)]
    dates = pd.DatetimeIndex(w["dates"])[test_idx]
    y = w["y_do"][test_idx]; m = w["m_do"][test_idx]
    frames = []
    for place, scope, k, pos in conds:
        chans = torch.tensor([do_i]) if scope == "do" else torch.arange(C)
        pred = score(*hide_days(M0, dt0, pos, chans))
        for hi, H in enumerate(args.horizons_list):
            b, st = np.nonzero(m[:, :, hi] > 0)
            yt = y[b, st, hi]; yp = pred[b, st, hi]
            r2 = 1 - np.sum((yt - yp) ** 2) / np.sum((yt - yt.mean()) ** 2)
            print(f"    {name} GAPSTRESS {place} {scope} K={k} H={H}d: R2={r2:.4f} N={len(yt)}")
            frames.append(pd.DataFrame({
                "target": name, "seed": args.seed, "place": place, "scope": scope, "K": k, "H": H,
                "forecast_day": dates[b].date, "station": np.asarray(w["stations"])[st],
                "do_obs": np.round(yt, 3), "do_pred": np.round(yp, 3)}))
    out = (OUT_DIR or REPO_ROOT / "results" / ("v3_smoke" if args.smoke else "v3_rerun")) / "gapstress"
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.out_name).stem if args.out_name else f"run_s{args.seed}"
    pd.concat(frames, ignore_index=True).to_csv(out / f"{stem}_{name}.csv.gz", index=False)


class _UnitGain:
    """Stand-in model with gain=1 so apply_persist_skip returns z_last itself."""
    def __init__(self, n):
        self.persist_gain = torch.ones(n)

def apply_persist_skip(model, do_hat, last_obs, last_mask, sat_base, sy_do, do_target):
    """--persist-skip: do_hat (scaled target space, [B,S,H]) += gain_h * z_last,
    where z_last is the last REAL lookback DO expressed in the SAME scaled target
    space (anomaly vs the horizon's baseline, or log1p for absolute). With gain=1
    the raw forecast is exactly last_obs + learned change. Cells whose last DO is
    not real get no skip. No-op when the model has no persist_gain."""
    gain = getattr(model, "persist_gain", None)
    if gain is None:
        return do_hat
    last = last_obs.unsqueeze(-1).expand_as(do_hat)
    if do_target == "absolute":
        raw_t = torch.log1p(torch.clamp(last, min=0.0))
    else:
        raw_t = last - sat_base
    mean = torch.as_tensor(sy_do.mean_, dtype=do_hat.dtype, device=do_hat.device)
    scale = torch.as_tensor(sy_do.scale_, dtype=do_hat.dtype, device=do_hat.device)
    z = (raw_t - mean) / scale
    z = z * last_mask.unsqueeze(-1)
    return do_hat + gain.to(do_hat.device).view(1, 1, -1) * z


def _eval_data_loss(model, val_batch, edge_feats_t, sy_do, sy_chla, val_cond_t,
                     val_node_idx=None, val_graph_day_sin=None, val_graph_day_cos=None,
                     val_raf_context=None, val_raf_mask=None):
    """Validation criterion for early stopping: the DATA loss term only
    (masked_weighted_huber on do [+ head_balance_loss with chla if the
    model has a chla head]) -- deliberately excludes the physics penalty
    so the stopping criterion is comparable across --lambda arms (fixed/
    adaptive/off would otherwise weight physics differently).

    val_node_idx/val_graph_day_sin/val_graph_day_cos (additive, default
    None): `--spatial hybridgraph` passthrough to model()'s node_idx/
    graph_day_sin/graph_day_cos kwargs -- every other arm ignores them."""
    (X, M, dt, clim, day_sin, day_cos, station_mask, y_do_log, m_do, y_chla_log, m_chla,
     phys_T, phys_TN, phys_TP, phys_S, m_T, m_TN, m_TP, do_last_obs, do_last_mask,
     do_sat_baseline, chla_baseline) = val_batch
    was_training = model.training
    model.eval()
    with torch.no_grad():
        do_hat, chla_hat, _, _ = model(
            X.to(DEVICE), M.to(DEVICE), dt.to(DEVICE), clim.to(DEVICE),
            day_sin.to(DEVICE), day_cos.to(DEVICE), edge_feats_t,
            station_mask=station_mask.to(DEVICE),
            cond_vec=val_cond_t.to(DEVICE) if val_cond_t is not None else None,
            node_idx=val_node_idx.to(DEVICE) if val_node_idx is not None else None,
            graph_day_sin=val_graph_day_sin.to(DEVICE) if val_graph_day_sin is not None else None,
            graph_day_cos=val_graph_day_cos.to(DEVICE) if val_graph_day_cos is not None else None,
            raf_context=val_raf_context.to(DEVICE) if val_raf_context is not None else None,
            raf_mask=val_raf_mask.to(DEVICE) if val_raf_mask is not None else None)
        do_hat = apply_persist_skip(model, do_hat, do_last_obs.to(DEVICE), do_last_mask.to(DEVICE),
                                    do_sat_baseline.to(DEVICE), sy_do, DO_TARGET_MODE)
        mask_do = (m_do.to(DEVICE) > 0).float()
        l_do = L.masked_weighted_huber(do_hat, y_do_log.to(DEVICE), mask_do, m_do.to(DEVICE))
        if chla_hat is not None:
            mask_chla = (m_chla.to(DEVICE) > 0).float()
            l_chla = L.masked_weighted_huber(chla_hat, y_chla_log.to(DEVICE), mask_chla, m_chla.to(DEVICE))
            l_data = L.head_balance_loss(l_do, l_chla)
        else:
            l_data = l_do
    if was_training:
        model.train()
    return float(l_data.item())


# ---------------------------------------------------------------------
# GA edge-asset alignment check (standalone diagnostic, always run --
# reports "loaded cleanly vs fallback and why" per the handoff spec,
# independent of whether GA is part of this run's --smoke target list).
# ---------------------------------------------------------------------
def check_ga_edge_alignment():
    print("\n--- GA edge-asset alignment check ---")
    ga_path = DATA_DIR / "GA_stations_daily_wq_v3.csv"
    if not ga_path.exists():
        print("  GA_stations_daily_wq_v3.csv not found -- skipping check.")
        return
    ga = pd.read_csv(ga_path, usecols=["site_no", "lat", "lon"])
    ga["site_no"] = ga["site_no"].astype(str)
    stations = sorted(ga["site_no"].unique())  # full 24-station roster, per coordinator correction
    coords = D.coords_from_columns(ga.rename(columns={"site_no": "_s"}), "_s", "lat", "lon")
    edge, status = D.build_edge_features_ga(stations, GA_FLOWPATH_XLSX, GA_ADJACENCY_XLSX, coords,
                                            link_mtx_xlsx=D.link_mtx_path("GA"))
    print(f"  GA roster: {len(stations)} stations (23362095 included, per coordinator correction 2026-08-19)")
    print(f"  GA edge-asset load status: {status!r}")
    if status == "directed":
        print("  Directed: link matrix loaded (assets/GA_link_mtx_phy.xlsx); real one-way "
              "channel links carry connectivity + direction + along-channel distance.")
    elif status == "full":
        print("  Loaded cleanly: xlsx station-id set == panel roster exactly.")
    elif status == "partial":
        print("  Partial: covered pairs use flow-path distance/direction; the uncovered "
              "station's pairs fall back to haversine (see WARNING above for the exact id).")
    else:
        print("  Fallback: no usable link matrix; all pairs use haversine, direction=0.")
    return status


# ---------------------------------------------------------------------
# Target registry
# ---------------------------------------------------------------------
def load_mendota(dd):
    if MENDOTA_DAY == "lst":
        return _load_mendota_lst(dd), None, None
    if MENDOTA_SOURCE == "hf":   # LakeBeD-matched: buoy only (DO at 1 m), no profile-median LF rows
        df = D.parse_datetime(pd.read_csv(Path(dd) / "ME_HF_wq_v3.csv", low_memory=False))
        for c in D.DYN_COLS:
            if c not in df.columns:
                df[c] = np.nan
        df = df.sort_values("datetime").reset_index(drop=True)
        print(f"  [mendota-source hf] Mendota DO from the 1 m buoy file only: {int(df['do'].notna().sum())} DO days, "
              f"{df['datetime'].min().date()} .. {df['datetime'].max().date()} (manual profile samples left out, as in LakeBeD-US)")
        return df, None, None
    df = D.load_lake_v3(dd, "ME")
    return df, None, None  # station_col=None (S=1), no coords needed


def _load_mendota_lst(dd):
    """--mendota-day lst: same merge as D.load_lake_v3(dd, "ME") (LF + HF, one row per
    calendar day, keep the row with fewer NaNs), but the HF file is ME_HF_wq_v3_lst.csv
    (daily medians on UTC-6 days, data_build/build_mendota_hf_lst_v3.py). LF unchanged."""
    dd = Path(dd)
    f_lf, f_hf = dd / "ME_LF_wq_v3.csv", dd / "ME_HF_wq_v3_lst.csv"
    for f in (f_lf, f_hf):
        if not f.exists() or f.stat().st_size == 0:
            raise SystemExit(f"--mendota-day lst: missing or empty {f}")
    frames = [D.parse_datetime(pd.read_csv(f, low_memory=False)) for f in (f_lf, f_hf)]
    for c in D.DYN_COLS:
        for fr in frames:
            if c not in fr.columns:
                fr[c] = np.nan
    m = pd.concat(frames, ignore_index=True, sort=False).sort_values("datetime").reset_index(drop=True)
    m["_d"] = m["datetime"].dt.date
    m["_n"] = m[[c for c in D.DYN_COLS if c in m.columns]].isna().sum(axis=1)
    m = m.sort_values(["_d", "_n"]).drop_duplicates(subset=["_d"], keep="first")
    print(f"  [Mendota] --mendota-day lst: HF from {f_hf.name}")
    return m.drop(columns=["_d", "_n"]).sort_values("datetime").reset_index(drop=True)


def add_input_channels(df, key, station_col, train_end=None, diel=True):
    """--diel-features / --components-input: extra input channels appended to D.DYN_COLS (main).
    diel: merge data/diel_features_v1/<key>.csv (LST-day DO/temp max, min, range; built by
      data_build/build_diel_features_v1.py) on (station, date). DO features are kept only on days whose
      daily DO is present in df, so DO hidden by --target-keep / --zero-shot / history never re-enters
      through them. No file (e.g. Tolo) -> NaN (mask 0).
    components: msaug.causal_components of the DO/DOsat ratio per station: annual harmonics fit on
      days <= train_end (None = whole series, pool sites), trailing means only -> day t uses data <= t."""
    df = df.copy()
    norm = lambda s: str(s).strip().lstrip("0")
    st = df[station_col].map(norm) if station_col else pd.Series("SITE0", index=df.index)
    if DIEL_ON and diel:
        f = DIEL_DIR / f"{key}.csv"
        if f.exists() and f.stat().st_size > 0:
            feat = pd.read_csv(f, dtype={"station": str})
            feat["station"] = feat["station"].map(norm)
            feat["date"] = pd.to_datetime(feat["date"]).dt.date
            left = pd.DataFrame({"date": df["datetime"].dt.date.values, "station": st.values})
            m = left.merge(feat, on=["date", "station"], how="left")
            for c in DIEL_FEATS:
                df[c] = m[c].to_numpy()
            for c in ("do_max", "do_min", "do_range"):
                df.loc[df["do"].isna(), c] = np.nan
        else:
            for c in DIEL_FEATS:
                df[c] = np.nan
    if COMP_ON:
        import msaug as MS
        sal = df["salinity"] if "salinity" in df.columns else pd.Series(0.0, index=df.index)
        r = df["do"].to_numpy(float) / D.do_sat_np(df["temp"].to_numpy(float), sal.fillna(0.0).to_numpy(float))
        for c in COMP_COLS:
            df[c] = np.nan
        for s in st.unique():
            idx = np.where((st == s).to_numpy())[0]
            idx = idx[np.argsort(df["datetime"].to_numpy()[idx])]
            dts = pd.DatetimeIndex(df["datetime"].to_numpy()[idx])
            dts = dts.tz_localize(None) if dts.tz is not None else dts
            x = r[idx]
            if np.isfinite(x).sum() < 30:
                continue
            te = dts.max() if train_end is None else pd.Timestamp(train_end)
            if np.isfinite(x[dts <= te]).sum() < 30:
                continue
            comp = MS.causal_components(dts, x, te)
            for c, k in zip(COMP_COLS, ("trend", "seasonal", "synoptic")):
                df.loc[df.index[idx], c] = comp[k]
            df.loc[df.index[idx[~np.isfinite(x)]], COMP_COLS] = np.nan  # no component on a day without DO
    return df


def test_period_bounds(df, station_col, args, test_days):
    """First test anchor and the --test-days cutoff for this target, from the same panel/window
    builder the fine-tune uses (build_station_panel_v3 + make_windows_v3 + apply_test_period).
    The earliest input day of any test window is first_anchor - (LOOKBACK - 1)."""
    panel = D.build_station_panel_v3(df, station_col, train_frac=0.9, impute=args.impute)
    if args.missing == "ffill":
        panel = D.panel_to_ffill_compat(panel)
    w = D.make_windows_v3(panel, D.LOOKBACK, args.horizons_list, window_mode=args.window,
                          target_mode=getattr(args, "target_mode", "point"), phys_params=D.get_phys_dict(df))
    wd = pd.DatetimeIndex(w["dates"])
    n_cut, _ = apply_test_period(w, args.horizons_list, test_days)
    return wd[n_cut], wd.max() - pd.Timedelta(days=test_days)


def _as_df_tz(ts, df):
    ts = pd.Timestamp(ts)
    tz = df["datetime"].dt.tz
    if tz is None:
        return ts.tz_localize(None) if ts.tz else ts
    return ts.tz_convert(tz) if ts.tz else ts.tz_localize(tz)


def zero_shot_blank(df, first_test_anchor, lookback):
    """--zero-shot: hide every target DO reading before the earliest input day of any test window
    (first_test_anchor - (lookback - 1)). Returns (df copy, cut, n_hidden)."""
    cut = _as_df_tz(first_test_anchor, df) - pd.Timedelta(days=lookback - 1)
    hide = (df["datetime"] < cut) & df["do"].notna()
    out = df.copy()
    out.loc[hide, "do"] = np.nan
    return out, cut, int(hide.sum())


def history_keep(df, cutoff, lookback, n_days):
    """--target-history-days N: keep target rows from (cutoff - N - lookback) on. Pre-test window
    targets end at the --test-days cutoff (embargo), so DO labels cover the last N days before it and
    the first `lookback` days serve only as inputs."""
    start = _as_df_tz(cutoff, df) - pd.Timedelta(days=n_days + lookback)
    return df[df["datetime"] >= start].reset_index(drop=True), start


def load_tolo(dd):
    """Tolo, SURFACE WATER ONLY.

    B3 fix A1 (2026-08-21): the raw file carries three rows per
    (station, date) -- 'Surface Water', 'Middle Water', 'Bottom Water'.
    Nothing filtered them, and build_station_panel_v3's one-row-per-day
    dedup (data.py:265-266) keeps whichever row sorts first under pandas'
    UNSTABLE quicksort, so the surviving row was effectively arbitrary.
    Measured over the 360 (station, date) cells, the surviving chlorophyll
    value was Surface in 132, Bottom in 116, Middle in 86, ambiguous in 26
    -- i.e. ~56 % of the labels the model trained on and was scored against
    were mid- or bottom-water. TM3's surface median is 12.0 ug/L vs a bottom
    median of 5.10, so this injected a large, non-seasonal, essentially
    random variance component into the target.

    Every one of the 120 dates x 3 stations has a Surface Water row, so
    filtering loses NO observations (count stays 120/station) while making
    the series one physically coherent depth. It also matches the published
    Tolo baselines, which model TM3 SURFACE chlorophyll (Xiuli 2015, Li 2014).
    """
    f = dd / "Tolo_1997_2004_wq_v3.csv"
    df = D.parse_datetime(pd.read_csv(f, low_memory=False))
    if "Depth" in df.columns:
        n_before = len(df)
        df = df[df["Depth"].astype(str).str.strip() == "Surface Water"].copy()
        print(f"  [Tolo] surface-water filter: {n_before} -> {len(df)} rows "
              f"({df['Station'].nunique()} stations, "
              f"{df['datetime'].dt.date.nunique()} dates)")
    return df, "Station", "tolo"


def load_ga(dd):
    f = dd / "GA_stations_daily_wq_v3.csv"
    df = D.parse_datetime(pd.read_csv(f, low_memory=False))
    df["site_no"] = df["site_no"].astype(str)
    return df, "site_no", "ga"


def load_ohio(dd):
    f = dd / "Ohio_wq_v3.csv"
    df = D.parse_datetime(pd.read_csv(f, low_memory=False))
    df["station_id"] = df["station_id"].astype(str)
    return df, "station_id", "ohio"


def load_cahaba(dd):
    f = REPO_ROOT / "data" / f"cahaba_{CAHABA_PANEL}" / "Cahaba_wq_v3.csv"
    df = D.parse_datetime(pd.read_csv(f, low_memory=False))
    df["station_id"] = df["station_id"].astype(str)
    return df, "station_id", "cahaba"


def _load_neon(site, ver="neon_v1"):
    """NEON Forecasting Challenge lake (data/neon_v1/<site>_wq.csv, data_build/build_neon_v1.py): daily mean surface
    DO and water temperature, one site (S=1). Other dynamic channels absent (NaN), as for Mendota's buoy-only file."""
    def _f(dd):
        df = D.parse_datetime(pd.read_csv(REPO_ROOT / "data" / ver / f"{site}_wq.csv"))
        for c in D.DYN_COLS:
            if c not in df.columns:
                df[c] = np.nan
        df = df.sort_values("datetime").reset_index(drop=True)
        print(f"  [neon] {site}: {int(df['do'].notna().sum())} DO days, {df['datetime'].min().date()} .. "
              f"{df['datetime'].max().date()} (NEON challenge targets, data/{ver})")
        return df, None, None
    return _f


TARGET_LOADERS = {"Mendota": load_mendota, "Tolo": load_tolo, "GA": load_ga, "Ohio": load_ohio, "Cahaba": load_cahaba,
                  "LIRO": _load_neon("LIRO"), "PRPO": _load_neon("PRPO"),
                  # later test years (data_build/build_neon_v2v3.py): same lakes, file cut so the test year is 2024 / 2025
                  "LIRO24": _load_neon("LIRO", "neon_v2"), "PRPO24": _load_neon("PRPO", "neon_v2"),
                  "LIRO25": _load_neon("LIRO", "neon_v3"), "PRPO25": _load_neon("PRPO", "neon_v3")}
# Body type for targets that have no row in site_descriptors_v3 (added 2026-12-11). Used ONLY by --target-aug to pick
# the donor cell; edge features keep their previous behaviour. Before this, Cahaba resolved to '' and target-aug drew
# from the all-pool cell (project-memory/STATUS_2026-12-10.md, "DEFECT: Cahaba body type unresolved").
TARGET_BODY_FALLBACK = {"Cahaba": "river", "LIRO": "lake", "PRPO": "lake",
                        "LIRO24": "lake", "PRPO24": "lake", "LIRO25": "lake", "PRPO25": "lake"}
TARGET_COND_ID = {
    "Mendota": lambda station: "ME",
    "Tolo": lambda station: f"Tolo_{station}",
    "GA": lambda station: f"GA_{station}",
    "Ohio": lambda station: f"OH_{station}",
    "Cahaba": lambda station: f"CA_{station}",
    "LIRO": lambda station: "NE_LIRO",
    "PRPO": lambda station: "NE_PRPO",
    "LIRO24": lambda station: "NE_LIRO", "PRPO24": lambda station: "NE_PRPO",
    "LIRO25": lambda station: "NE_LIRO", "PRPO25": lambda station: "NE_PRPO",
}


def resolve_body_type(name, stations, desc_df):
    """Body type (lake / river / estuary) for a target, from site_descriptors_v3
    (the single source of truth). Looks up the target's stations via
    TARGET_COND_ID; returns the majority body_type, or None if not found."""
    if desc_df is None or name not in TARGET_COND_ID or "body_type" not in getattr(desc_df, "columns", []):
        return None
    id_fn = TARGET_COND_ID[name]
    bts = []
    for s in stations:
        sid = id_fn(s)
        if sid in desc_df.index:
            bts.append(str(desc_df.loc[sid, "body_type"]).strip().lower())
    if not bts:
        return None
    # majority vote (targets are homogeneous in practice)
    return max(set(bts), key=bts.count)


def build_edge_feats_for_target(name, df, station_col, stations, coords, desc_df=None,
                                 body_type=None):
    """Geometry-general edge dispatch by body_type (lake / river / estuary),
    resolved from site_descriptors_v3 -- NOT by hardcoded target name. A new
    target is handled by data (body_type + coords + optional per-target link
    matrix + descriptor row), no code branch needed.

    Returns (edge_array [S,S,edge_dim], status, edge_dim). Degradation ladder for
    targets with little/no edge info is honest: it never fabricates structure it
    lacks (see the `river` sub-select and the coords/identity fallbacks below).
    The four existing targets reproduce their prior output exactly:
      Mendota lake -> (S,S,2)/trivial · Tolo estuary -> (S,S,3)/tolo_haversine ·
      GA river -> (S,S,4)/directed · Ohio river -> (S,S,4)/ohio_chains.
    """
    if body_type is None:
        body_type = resolve_body_type(name, stations, desc_df)

    # ---- lake: proximity/self-loop graph (trivial at S=1). 2 edge channels. ----
    if body_type == "lake":
        # coords=None reproduces Mendota's prior "trivial" (all-zero distance).
        return D.build_edge_features_haversine(stations, coords), "trivial", 2

    # ---- estuary: 1-D transect (haversine + transect proxy). 3 edge channels. --
    if body_type == "estuary":
        coords_csv = DATA_DIR / "tolo_station_coords_v3.csv"
        per_target = ASSETS_DIR / f"{name}_coords.csv"      # future targets: own coords file
        if per_target.exists():
            coords_csv = per_target
        return D.build_edge_features_tolo(stations, coords_csv), "tolo_haversine", 3

    # ---- river: directed link matrix > drainage chains > proximity. 4 channels. -
    if body_type == "river":
        # 1) per-target directed link matrix (GA, or any river that supplies one)
        link_path = D.link_mtx_path(name)
        if link_path.exists():
            edge, status = D.build_edge_features_ga(
                stations, GA_FLOWPATH_XLSX, GA_ADJACENCY_XLSX, coords,
                link_mtx_xlsx=link_path)
            return edge, status, 4
        # 2) drainage chains + drain-area ratio (Ohio)
        if "drain_area_sqmi" in df.columns:
            drain_area_by_station = (df.groupby(station_col)["drain_area_sqmi"]
                                       .first().astype(float).to_dict())
            return D.build_edge_features_ohio(stations, coords, drain_area_by_station), "ohio_chains", 4
        # 3) proximity only (coords, no flow): haversine padded to 4 channels
        S = len(stations)
        base = D.build_edge_features_haversine(stations, coords)  # [S,S,2]
        z = np.zeros((S, S), np.float32)
        warnings.warn(f"river target {name!r} has no link matrix or drain_area; "
                      "using haversine proximity only (no flow/direction).")
        return (np.stack([base[:, :, 0], z, z, base[:, :, 1]], axis=-1).astype(np.float32),
                "river_haversine", 4)

    # ---- unknown/absent geometry: honest degradation, never fabricate structure --
    # coords present -> proximity distance graph; else identity (self-loop only),
    # each station modelled independently, spatial term contributes nothing.
    status = "haversine_default" if coords else "identity"
    return D.build_edge_features_haversine(stations, coords), status, 2


def str_or_float(x):
    try:
        return float(x)
    except Exception:
        return None


# ---------------------------------------------------------------------
# B2 round-2 fix 4 (reviewer point D11): --pretrain-horizons.
# "task" is the DEFAULT and matches round 1's ACTUAL behavior byte-for-
# byte (round 1's pretrain() already called make_windows_v3(panel,
# D.LOOKBACK, D.HORIZONS) -- i.e. [7,14] -- the same horizons as
# fine-tune; it never used horizon=1 anywhere despite the handoff plan's
# "1 = current" framing, which describes model_v2/the original paper, not
# this script -- see DESIGN_DELTA.md for this discrepancy). "1" pretrains
# at the original paper's single day-ahead horizon; "both" is multi-task
# {1,7,14}, with the h=1 head slot dropped at fine-tune load time (see
# remap_head_for_finetune below).
# ---------------------------------------------------------------------
PRETRAIN_HORIZONS = {"1": [1], "task": list(D.HORIZONS), "both": [1] + list(D.HORIZONS)}


def remap_head_for_finetune(state_dict, pretrain_horizons, finetune_horizons=None):
    if finetune_horizons is None:
        finetune_horizons = tuple(D.HORIZONS)
    """Slice do_head/chla_head weight ROWS from the pretrained
    `pretrain_horizons`-shaped head down to the fine-tune model's
    `finetune_horizons`-shaped head (B2 round-2 fix 4 weight-loading rule,
    documented in DESIGN_DELTA.md):
      - pretrain_horizons == finetune_horizons (mode "task", the default):
        identity -- returns state_dict unchanged, exactly round 1's
        behavior (do_head/chla_head transfer directly, same as every
        other shared-encoder parameter).
      - pretrain_horizons is a SUPERSET whose order contains every
        finetune horizon (mode "both", e.g. [1,7,14] -> [7,14]): keeps
        only the rows for 7 and 14 (dropping the h=1 row/"third head
        slot"), remapped into finetune_horizons' order.
      - no usable overlap at all (mode "1", pretrain_horizons=[1]): drops
        do_head/chla_head from the loaded state dict entirely, so
        model.load_state_dict(..., strict=False) leaves them at the
        fine-tune model's own fresh nn.Linear init -- encoder-only
        transfer, since a 1-day-ahead head has nothing horizon-comparable
        to hand to a 7/14-day head.
    Returns a shallow-copied dict; never mutates the caller's state_dict
    (base["state_dict"] is reused across every fine-tune target).
    """
    sd = dict(state_dict)
    ph = list(pretrain_horizons)
    fh = list(finetune_horizons)
    if ph == fh:
        return sd
    idx = [ph.index(h) for h in fh if h in ph]
    if "persist_gain" in sd:
        if len(idx) == len(fh):
            sd["persist_gain"] = sd["persist_gain"][idx].clone()
        else:
            sd.pop("persist_gain", None)
    for head_name in ("do_head", "chla_head"):
        wk, bk = f"{head_name}.weight", f"{head_name}.bias"
        if wk not in sd:
            continue
        if len(idx) == len(fh):
            sd[wk] = sd[wk][idx, :].clone()
            sd[bk] = sd[bk][idx].clone()
        else:
            sd.pop(wk, None); sd.pop(bk, None)
    return sd


# ---------------------------------------------------------------------
# Masked physics-term computation (coordinator clarification 2026-08-19):
# L_fd / L_sat evaluated ONLY where the anchoring quantities (T, and for G:
# TN/TP/chla) are REAL observations -- never at decay-imputed/climatology
# values. Cites fPINNs (Pang, Lu & Karniadakis, arXiv:1811.08967 sect. 1).
# ---------------------------------------------------------------------
def compute_physics_terms(do_hat_raw, do_last_obs_raw, do_last_mask, chla_for_phys, chla_valid_mask,
                           phys_T, phys_TN, phys_TP, phys_S, m_T, m_TN, m_TP, H_tensor,
                           k_a_module, alpha, beta, Kn, Kp, Tref):
    """Returns (l_fd_mean, l_sat_mean, frac_fd, frac_sat, frac_G, resid, fd_valid,
    raw_sat_resid). resid/fd_valid and raw_sat_resid are the per-element
    (unreduced) FD/sat residual tensors and the FD validity mask -- exposed
    (B2 round-2 fix 1) so train_pistnn can compute each term's batch RMS for
    the adaptive-lambda normalization without recomputing do_sat_torch/
    fd_do_budget a second time. phys_S (B2 round-2 fix 2): salinity at t+H,
    threaded into DOsat via fd_do_budget/do_sat_torch -- see losses.py."""
    fd_valid = do_last_mask.unsqueeze(-1).expand_as(phys_T) * m_T  # need real DO_last AND real T
    G_valid = m_TN * m_TP * chla_valid_mask
    chla_masked = chla_for_phys * G_valid  # zero out G contribution where invalid (not a fabricated fill)

    resid = L.fd_do_budget(do_hat_raw, do_last_obs_raw.unsqueeze(-1).expand_as(phys_T),
                            phys_T, phys_TN, phys_TP, chla_masked, H_tensor,
                            k_a_module, alpha, beta, Kn, Kp, Tref, S_raw=phys_S)
    denom = fd_valid.sum()
    l_fd = (resid * fd_valid).sum() / denom if denom.item() > 0 else (resid * fd_valid).sum()

    sat = L.do_sat_torch(phys_T, phys_S) * SAT_CAP
    raw_sat_resid = do_hat_raw - sat  # signed, UNCLAMPED -- the term's own "residual" (fix 1)
    sat_pen = torch.relu(raw_sat_resid) ** 2
    sdenom = m_T.sum()
    l_sat = (sat_pen * m_T).sum() / sdenom if sdenom.item() > 0 else (sat_pen * m_T).sum()

    frac_fd = float(fd_valid.mean().item())
    frac_sat = float(m_T.mean().item())
    frac_G = float(G_valid.mean().item())
    return l_fd, l_sat, frac_fd, frac_sat, frac_G, resid, fd_valid, raw_sat_resid


# ---------------------------------------------------------------------
# --do-target vs_saturation/vs_saturation_seasonal baseline (D. above builds
# the leak-free covariates; this just evaluates DOsat on them, torch-side,
# reused both at scaler-fit time (numpy in/out via the caller) and inside
# the train loop's per-batch reconstruction).
#
# LEAK RULE: seasonal_temp/median_salinity MUST be climatological/per-site-
# median values (data.make_windows_v3's seasonal_temp_at_horizon /
# median_salinity_at_horizon) -- NEVER phys_T/phys_S (the true future value
# at t+H), which would leak the target into its own baseline. phys_T/phys_S
# stay exclusively in the physics loss (compute_physics_terms), untouched.
# ---------------------------------------------------------------------
def compute_do_saturation_baseline(mode, seasonal_temp, median_salinity, seasonal_departure):
    """mode in {"vs_saturation", "vs_saturation_seasonal"} (never called for
    "absolute"). Args are torch tensors of matching shape; returns a torch
    tensor of do_saturation_baseline (raw mg/L)."""
    do_saturation_baseline = L.do_sat_torch(seasonal_temp, median_salinity)
    if mode == "vs_saturation_seasonal":
        do_saturation_baseline = do_saturation_baseline + seasonal_departure
    return do_saturation_baseline


# ---------------------------------------------------------------------
# --chla-target vs_seasonal/vs_monod baseline (mirrors compute_do_saturation_
# baseline above). LEAK RULE: seasonal_temp/seasonal_tn/seasonal_tp MUST be
# climatological values (data.make_windows_v3's seasonal_temp_at_horizon /
# seasonal_tn_at_horizon / seasonal_tp_at_horizon) -- NEVER phys_T/phys_TN/
# phys_TP (the true future value at t+H), which would leak the target into
# its own baseline. phys_T/phys_TN/phys_TP stay exclusively in the physics
# loss (compute_physics_terms), untouched.
# ---------------------------------------------------------------------
def compute_chla_baseline(mode, seasonal_chla, seasonal_tn, seasonal_tp, seasonal_temp, phys_params,
                           harmonic_chla_baseline=None, monod_site_scale=None):
    """mode in {"vs_seasonal", "vs_monod", "vs_seasonal_harmonic", "vs_monod_scaled"}
    (never called for "absolute"). seasonal_chla/seasonal_tn/seasonal_tp/
    seasonal_temp are torch tensors of matching shape; phys_params is the
    per-target dict from D.get_phys_dict (Kn, Kp, Tref, a). Returns a torch
    tensor of chla_baseline (raw ug/L).
    vs_seasonal: the site month climatology of Chl-a itself. vs_monod: the
    manuscript's ChlMonod = a * monod_limitation(T,TN,TP,Kn,Kp,Tref) * 12
    (losses.monod_limitation is the EXACT Monod-Eppley form used by the
    physics loss's growth_term, minus the chla factor -- see losses.py).
    vs_seasonal_harmonic (additive): a smoother per-site harmonic/Fourier
    fit of the Chl-a climatology (data.make_windows_v3's harmonic_chla_
    baseline -- see data._fit_harmonic_chla_climatology), passed in
    verbatim; required (KeyError-shaped AssertionError below) when this
    mode is selected.
    vs_monod_scaled (additive): the same vs_monod curve, evaluated at the
    SAME leak-free climatological seasonal_temp/tn/tp inputs, scaled by
    monod_site_scale (data.make_windows_v3's per-site least-squares-
    through-origin fit -- see data._fit_monod_site_scale). Required when
    this mode is selected."""
    if mode == "vs_seasonal":
        return seasonal_chla
    if mode == "vs_monod":
        a = phys_params["a"]; Kn = phys_params["Kn"]; Kp = phys_params["Kp"]; Tref = phys_params["Tref"]
        monod = L.monod_limitation(seasonal_temp, seasonal_tn, seasonal_tp, Kn, Kp, Tref)
        return a * monod * 12.0
    if mode == "vs_seasonal_harmonic":
        assert harmonic_chla_baseline is not None, "vs_seasonal_harmonic requires harmonic_chla_baseline"
        return harmonic_chla_baseline
    if mode == "vs_monod_scaled":
        assert monod_site_scale is not None, "vs_monod_scaled requires monod_site_scale"
        a = phys_params["a"]; Kn = phys_params["Kn"]; Kp = phys_params["Kp"]; Tref = phys_params["Tref"]
        monod = L.monod_limitation(seasonal_temp, seasonal_tn, seasonal_tp, Kn, Kp, Tref)
        return monod_site_scale * (a * monod * 12.0)
    raise ValueError(f"unknown chla_target mode {mode!r}")


# ---------------------------------------------------------------------
# Core train loop
# ---------------------------------------------------------------------
def train_pistnn(model, batch, edge_feats_t, sy_do, sy_chla, phys_params, epochs, lr, phase,
                  cond_t, lambda_mode, chla_mode, log_prefix="", horizons=None,
                  val_batch=None, val_cond_t=None, early_stop=True, patience=20,
                  spatial_lr=None, min_epochs=0, val_smooth=0.0, conv_tol=0.0, conv_window=5,
                  do_target="absolute", chla_target="absolute",
                  node_idx_t=None, graph_day_sin_t=None, graph_day_cos_t=None,
                  val_node_idx=None, val_graph_day_sin=None, val_graph_day_cos=None,
                  raf_context_t=None, raf_mask_t=None, val_raf_context=None, val_raf_mask=None):
    """`epochs` is the CEILING when early_stop is on (max-epochs-pN) and the
    EXACT fixed epoch count when early_stop is off (epochs-pN) -- the
    caller picks which one to pass. Early stopping requires val_batch (a
    non-empty validation tuple in the same layout as `batch`); if
    early_stop is True but val_batch is None/empty, training silently
    falls back to fixed-epoch behavior for `epochs` epochs (no crash --
    this happens for degenerate/tiny targets where the val carve-out
    would leave no data).

    Returns (model, violation_history, lambda_history, stop_info) where
    stop_info = {"early_stop": bool actually used, "stopping_epoch": int
    (1-indexed, epochs actually run), "best_epoch": int or None,
    "best_val_loss": float or None}.

    node_idx_t/graph_day_sin_t/graph_day_cos_t (additive, default None):
    `--spatial hybridgraph` passthrough, same [n, ...] length/indexing as
    `cond_t` (sliced by the same `bidx` each minibatch) -- every other arm
    leaves these None and model() ignores them entirely.

    raf_context_t/raf_mask_t/val_raf_context/val_raf_mask (additive, default
    None): `--raf` passthrough, same [n, S, L, C] indexing as X (sliced by the
    same `bidx`); None -> model() degrades gracefully (zeros).
    """
    (X, M, dt, clim, day_sin, day_cos, station_mask, y_do_log, m_do, y_chla_log, m_chla,
     phys_T, phys_TN, phys_TP, phys_S, m_T, m_TN, m_TP, do_last_obs, do_last_mask,
     do_sat_baseline, chla_baseline_all) = batch
    n = X.shape[0]
    model = model.to(DEVICE).float(); model.train()
    model.enc_chunk = BATCH_SIZE  # encoder memory cap in sequences (see model._encode_chunked)
    # S1 escalation: give the (few) spatial params their own, larger LR so they
    # actually move during the short fine-tune. Default (spatial_lr=None) -> one
    # group at `lr`, byte-identical to before. Phase-1 has model.attn=None, so
    # this branch never fires there regardless.
    if spatial_lr is not None and getattr(model, "attn", None) is not None:
        sp_ids = {id(p) for p in model.attn.parameters()}
        sp_params = [p for p in model.parameters() if id(p) in sp_ids]
        other_params = [p for p in model.parameters() if id(p) not in sp_ids]
        opt = torch.optim.Adam(
            [{"params": other_params, "lr": lr},
             {"params": sp_params, "lr": spatial_lr}], weight_decay=1e-4)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    k_a_module = L.ReaerationRate().to(DEVICE)
    opt_ka = torch.optim.Adam(k_a_module.parameters(), lr=lr)
    edge_feats_t = edge_feats_t.to(DEVICE)
    Kn, Kp, Tref = phys_params["Kn"], phys_params["Kp"], phys_params["Tref"]
    horizons = D.HORIZONS if horizons is None else horizons  # B2 round-2 fix 4: caller-supplied horizons
    horizons_t = torch.tensor([float(h) for h in horizons]).view(1, 1, -1)

    if getattr(model, "persist_gain", None) is not None and PERSIST_GAIN_MODE == "fixed1":
        model.persist_gain.data.fill_(1.0)
        model.persist_gain.requires_grad_(False)
        print(f"    {log_prefix}[phase {phase}] persist_gain fixed at 1 (pure change-from-anchor)")
    elif getattr(model, "persist_gain", None) is not None:
        # Data-derived gain init: per-horizon least-squares slope of the scaled
        # target on the scaled last real DO, over THIS phase's training windows
        # only (cells where both are real). ~1 when today predicts day H, ~0
        # when it does not -- no hand-set value, same rule for every site.
        with torch.no_grad():
            z = apply_persist_skip(_UnitGain(len(horizons)), torch.zeros_like(y_do_log), do_last_obs,
                                   do_last_mask, do_sat_baseline, sy_do, do_target)
            ok = (m_do > 0) & (do_last_mask.unsqueeze(-1) > 0)
            g = []
            for hi in range(z.shape[-1]):
                zz = z[..., hi][ok[..., hi]].double(); yy = y_do_log[..., hi][ok[..., hi]].double()
                if zz.numel() < 2 or float(zz.var()) < 1e-12:
                    g.append(0.0); continue
                zc = zz - zz.mean(); yc = yy - yy.mean()
                g.append(float((zc * yc).sum() / (zc * zc).sum()))
            model.persist_gain.data = torch.tensor(g, dtype=model.persist_gain.dtype,
                                                   device=model.persist_gain.device)
        print(f"    {log_prefix}[phase {phase}] persist_gain init (LS slope, train only): "
              + " ".join(f"H{h}={v:.3f}" for h, v in zip(horizons, g)))

    do_early_stop = bool(early_stop) and val_batch is not None and val_batch[0].shape[0] > 0
    best_val = float("inf"); best_state = None; best_epoch = None; epochs_since_improve = 0
    stopping_epoch = epochs
    # Noise-floor fix (2026-08-25): (a) min-epoch floor -- do not capture
    # best_state or count patience until epoch >= min_epochs, so a lucky low
    # val at epoch 3-13 on a noisy single-station val set cannot win and
    # freeze undertrained weights. (b) val_smooth>0 -> compare an EMA of
    # val_loss (momentum=val_smooth) instead of the raw per-epoch value.
    # Defaults (min_epochs=0, val_smooth=0.0) reproduce prior runs EXACTLY.
    val_ema = None
    # (c) DATA-DERIVED convergence floor (2026-08-25): on degenerate targets
    # (Mendota S=1) the val signal is pure noise (no trend), so it bottoms at a
    # lucky early epoch while TRAIN loss is still dropping. No val criterion can
    # fix that. Instead: do not accept a val-best until the TARGET'S OWN train
    # loss has plateaued -- floor epoch is chosen by the data, not a constant
    # (honors "no tunable epoch number"). conv_tol<=0 -> disabled (old behaviour:
    # converged from the start, floor never blocks). Otherwise train has
    # "converged" the first epoch where the smoothed-train relative improvement
    # over the last conv_window epochs falls below conv_tol.
    train_hist = []
    conv_reached = not (conv_tol > 0.0)
    conv_floor_epoch = None

    lam_fd, lam_sat = L.LAMBDA_ADAPTIVE_INIT, L.LAMBDA_ADAPTIVE_INIT
    # B2 round-2 fix 1 (root cause 1): running RMS-of-residual normalizers,
    # one per physics term, adaptive mode ONLY (fixed mode is byte-identical
    # to round 1 -- raw-unit terms, no normalization). None = "not yet
    # initialized"; seeded by the first batch that has any valid element.
    rms_ema_fd, rms_ema_sat = None, None
    violation_history, lambda_history = [], []
    step = 0
    idx_all = np.arange(n)
    for epoch in range(epochs):
        np.random.shuffle(idx_all)
        ep_loss = 0.0; viol_epoch = []; nb = 0; align_epoch = []
        for bstart in range(0, n, min(BATCH_SIZE, n)):
            bidx = idx_all[bstart:bstart + min(BATCH_SIZE, n)]
            bX = X[bidx].to(DEVICE); bM = M[bidx].to(DEVICE); bdt = dt[bidx].to(DEVICE)
            bclim = clim[bidx].to(DEVICE); bsin = day_sin[bidx].to(DEVICE); bcos = day_cos[bidx].to(DEVICE)
            bmask = station_mask[bidx].to(DEVICE)
            by_do = y_do_log[bidx].to(DEVICE); bm_do = m_do[bidx].to(DEVICE)
            by_chla = y_chla_log[bidx].to(DEVICE); bm_chla = m_chla[bidx].to(DEVICE)
            bT = phys_T[bidx].to(DEVICE); bTN = phys_TN[bidx].to(DEVICE); bTP = phys_TP[bidx].to(DEVICE)
            bS = phys_S[bidx].to(DEVICE)
            bmT = m_T[bidx].to(DEVICE); bmTN = m_TN[bidx].to(DEVICE); bmTP = m_TP[bidx].to(DEVICE)
            b_last = do_last_obs[bidx].to(DEVICE); b_last_mask = do_last_mask[bidx].to(DEVICE)
            if TRAIN_HIDE is not None:
                bM, bdt, b_last_mask = random_hide(bM, bdt, b_last_mask, *TRAIN_HIDE)
            b_do_sat_baseline = do_sat_baseline[bidx].to(DEVICE)
            b_chla_baseline = chla_baseline_all[bidx].to(DEVICE)
            bcond = cond_t[bidx].to(DEVICE) if cond_t is not None else None
            b_node_idx = node_idx_t[bidx].to(DEVICE) if node_idx_t is not None else None
            b_gsin = graph_day_sin_t[bidx].to(DEVICE) if graph_day_sin_t is not None else None
            b_gcos = graph_day_cos_t[bidx].to(DEVICE) if graph_day_cos_t is not None else None
            b_raf = raf_context_t[bidx].to(DEVICE) if raf_context_t is not None else None
            b_raf_m = raf_mask_t[bidx].to(DEVICE) if raf_mask_t is not None else None

            opt.zero_grad(); opt_ka.zero_grad()
            if CONTRASTIVE_LAMBDA > 0.0:
                do_hat, chla_hat, _, gate, z = model(bX, bM, bdt, bclim, bsin, bcos, edge_feats_t,
                                                      station_mask=bmask, cond_vec=bcond,
                                                      node_idx=b_node_idx, graph_day_sin=b_gsin,
                                                      graph_day_cos=b_gcos,
                                                      raf_context=b_raf, raf_mask=b_raf_m, return_h=True)
                # Co-TSFA: random augmentation mode per batch; aug forward only
                # feeds the alignment term (z_aug), not the data loss.
                aug_mode = "input_only" if torch.rand(1).item() < 0.5 else "input_output"
                bX_aug, by_aug = L.augment_window(bX, by_do, mode=aug_mode)
                _, _, _, _, z_aug = model(bX_aug, bM, bdt, bclim, bsin, bcos, edge_feats_t,
                                          station_mask=bmask, cond_vec=bcond,
                                          node_idx=b_node_idx, graph_day_sin=b_gsin,
                                          graph_day_cos=b_gcos,
                                          raf_context=b_raf, raf_mask=b_raf_m, return_h=True)
                l_align = L.alignment_loss(z, z_aug, by_do, by_aug)
            else:
                do_hat, chla_hat, _, gate = model(bX, bM, bdt, bclim, bsin, bcos, edge_feats_t,
                                                   station_mask=bmask, cond_vec=bcond,
                                                   node_idx=b_node_idx, graph_day_sin=b_gsin,
                                                   graph_day_cos=b_gcos,
                                                   raf_context=b_raf, raf_mask=b_raf_m)

            do_hat = apply_persist_skip(model, do_hat, b_last, b_last_mask, b_do_sat_baseline, sy_do, do_target)
            mask_do = (bm_do > 0).float()
            l_do = L.masked_weighted_huber(do_hat, by_do, mask_do, bm_do)
            if chla_hat is not None:
                mask_chla = (bm_chla > 0).float()
                l_chla = L.masked_weighted_huber(chla_hat, by_chla, mask_chla, bm_chla)
                l_data = L.head_balance_loss(l_do, l_chla)
            else:
                l_chla = torch.tensor(0.0)
                l_data = l_do

            if do_target == "absolute":
                do_hat_raw = torch.expm1(sy_do.inverse_transform_torch(do_hat))
            else:
                do_hat_raw = sy_do.inverse_transform_torch(do_hat) + b_do_sat_baseline
            if chla_hat is not None:
                if chla_target == "absolute":
                    chla_hat_raw = torch.expm1(sy_chla.inverse_transform_torch(chla_hat))
                else:
                    chla_hat_raw = sy_chla.inverse_transform_torch(chla_hat) + b_chla_baseline
                chla_for_phys = chla_hat_raw
                chla_valid = torch.ones_like(bmTN)  # predicted, always "available"
            else:
                # --chla off: G uses OBSERVED chla_ugl where available (mask-weighted),
                # else the G term is dropped for that sample (D7 spec).
                chla_for_phys = by_chla * 0.0  # placeholder value; zeroed by chla_valid below anyway
                chla_valid = bm_chla

            alpha, beta = model.coupling.alpha(), model.coupling.beta()
            H_tensor = horizons_t.to(DEVICE).expand_as(bT)

            l_fd, l_sat, frac_fd, frac_sat, frac_G, resid_fd, fd_valid, raw_sat_resid = compute_physics_terms(
                do_hat_raw, b_last, b_last_mask, chla_for_phys, chla_valid,
                bT, bTN, bTP, bS, bmT, bmTN, bmTP, H_tensor, k_a_module, alpha, beta, Kn, Kp, Tref)

            l_fd_for_loss, l_sat_for_loss = l_fd, l_sat  # fixed-mode default: raw-unit terms, unchanged

            if lambda_mode == "off":
                # B2 round-3: physics OFF (lambda = 0) -- the indispensability
                # arm for the "physics-guided" claim. Data loss only.
                lam_fd_use = 0.0
                lam_sat_use = 0.0
            elif lambda_mode == "fixed":
                lam_fd_use = L.lambda_schedule_fixed(phase, epoch, epochs)
                lam_sat_use = lam_fd_use
            else:
                # Adaptive (D7, Wang/Teng/Perdikaris), ROUND 2 (B2 fix 1):
                # normalize each term by a detached running RMS of its OWN
                # residual BEFORE the Wang ratio / lambda EMA sees it, so
                # L_data and the physics terms live on comparable scales
                # (round 1 found both lambdas pinned at the old clamp
                # ceiling because the raw-unit physics terms dwarfed the
                # z-scored L_data gradient). rms_ema updates every batch
                # (momentum 0.99); the lambda EMA itself still updates only
                # every LAMBDA_UPDATE_EVERY steps, exactly as round 1.
                batch_rms_fd = L.masked_rms(resid_fd, fd_valid)
                batch_rms_sat = L.masked_rms(raw_sat_resid, bmT)
                rms_ema_fd = L.rms_ema_update(rms_ema_fd, batch_rms_fd)
                rms_ema_sat = L.rms_ema_update(rms_ema_sat, batch_rms_sat)
                rms_fd_use = rms_ema_fd if rms_ema_fd is not None else 1.0
                rms_sat_use = rms_ema_sat if rms_ema_sat is not None else 1.0
                l_fd_norm = l_fd / (rms_fd_use + 1e-8)
                l_sat_norm = l_sat / (rms_sat_use + 1e-8)

                # use torch.autograd.grad (NOT .backward(), which frees the
                # graph) to get gradient norms of L_data and each NORMALIZED
                # physics term w.r.t. the SHARED encoder+do_head parameters,
                # all off the SAME forward graph -- then do exactly one real
                # loss.backward() below for the optimizer step.
                if step % L.LAMBDA_UPDATE_EVERY == 0:
                    shared_params = [p for p in list(model.encoder.parameters()) + list(model.do_head.parameters())
                                      if p.requires_grad]
                    grads_data = torch.autograd.grad(l_data, shared_params, retain_graph=True, allow_unused=True)
                    grads_fd = torch.autograd.grad(l_fd_norm, shared_params, retain_graph=True, allow_unused=True)
                    grads_sat = torch.autograd.grad(l_sat_norm, shared_params, retain_graph=True, allow_unused=True)
                    grad_data_max = max((g.abs().max().item() for g in grads_data if g is not None), default=0.0)
                    if lambda_mode == "balanced":  # mean/mean: match gradient magnitudes, so lambda can fall below 1
                        grad_data_max = float(np.mean([g.abs().mean().item() for g in grads_data if g is not None])) \
                            if any(g is not None for g in grads_data) else 0.0
                    grad_fd_mean = float(np.mean([g.abs().mean().item() for g in grads_fd if g is not None])) \
                        if any(g is not None for g in grads_fd) else 0.0
                    grad_sat_mean = float(np.mean([g.abs().mean().item() for g in grads_sat if g is not None])) \
                        if any(g is not None for g in grads_sat) else 0.0
                    lam_fd = L.adaptive_lambda_update(lam_fd, grad_data_max, grad_fd_mean)
                    lam_sat = L.adaptive_lambda_update(lam_sat, grad_data_max, grad_sat_mean)
                lam_fd_use, lam_sat_use = lam_fd, lam_sat
                if lambda_mode == "sat_only":  # FD (DO budget) term off, saturation term adaptive
                    lam_fd_use = 0.0
                if lambda_mode == "fd_only":  # saturation term off, FD term adaptive
                    lam_sat_use = 0.0
                l_fd_for_loss, l_sat_for_loss = l_fd_norm, l_sat_norm

            if LAMBDA_SCALE != 1.0:
                lam_fd_use, lam_sat_use = lam_fd_use * LAMBDA_SCALE, lam_sat_use * LAMBDA_SCALE
            loss = l_data + lam_fd_use * l_fd_for_loss + lam_sat_use * l_sat_for_loss
            if CONTRASTIVE_LAMBDA > 0.0:
                loss = loss + CONTRASTIVE_LAMBDA * l_align
                align_epoch.append(float(l_align.item()))
            loss.backward()

            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step(); opt_ka.step()
            ep_loss += loss.item(); nb += 1
            viol_epoch.append(L.violation_rate(do_hat_raw, bT, bS))
            step += 1

        v = float(np.mean(viol_epoch)) if viol_epoch else float("nan")
        violation_history.append(v)
        lambda_history.append((lam_fd_use, lam_sat_use))
        rms_fd_log = rms_ema_fd if rms_ema_fd is not None else float("nan")
        rms_sat_log = rms_ema_sat if rms_ema_sat is not None else float("nan")
        # (c) DATA-DERIVED convergence floor: mark train "converged" the first
        # epoch its own smoothed relative improvement over the last conv_window
        # epochs drops below conv_tol. The floor EPOCH is chosen by the data.
        tr_loss = ep_loss / max(nb, 1)
        train_hist.append(tr_loss)
        if (not conv_reached) and len(train_hist) > conv_window:
            prev = train_hist[-conv_window - 1]
            rel = (prev - tr_loss) / (abs(prev) + 1e-8)
            if rel < conv_tol:
                conv_reached = True; conv_floor_epoch = epoch
        align_str = f"  L_align={float(np.mean(align_epoch)):.4f}" if align_epoch else ""
        val_str = ""
        if do_early_stop:
            val_loss = _eval_data_loss(model, val_batch, edge_feats_t, sy_do, sy_chla, val_cond_t,
                                        val_node_idx=val_node_idx, val_graph_day_sin=val_graph_day_sin,
                                        val_graph_day_cos=val_graph_day_cos,
                                        val_raf_context=val_raf_context, val_raf_mask=val_raf_mask)
            # (b) smoothed criterion: raw val_loss when val_smooth<=0 (exact old
            # behaviour), else an EMA so one lucky-low epoch cannot become best.
            if val_smooth > 0.0:
                val_ema = val_loss if val_ema is None else val_smooth * val_ema + (1.0 - val_smooth) * val_loss
                crit = val_ema
            else:
                crit = val_loss
            # Floor = below the fixed min_epochs OR before train has converged:
            # never capture best_state / never count patience. Both default-off.
            if epoch < min_epochs or not conv_reached:
                tag = f"min {epoch+1}/{min_epochs}" if epoch < min_epochs else "train-not-converged"
                val_str = (f"  val_loss={val_loss:.4f}  crit={crit:.4f}  [floor: {tag}]")
            else:
                improved = crit < best_val - 1e-6
                if improved:
                    best_val = crit; best_epoch = epoch; epochs_since_improve = 0
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    epochs_since_improve += 1
                val_str = f"  val_loss={val_loss:.4f}  best_val={best_val:.4f}  patience={epochs_since_improve}/{patience}"

        print(f"    {log_prefix}[phase {phase}] epoch {epoch+1}/{epochs}  loss={ep_loss/max(nb,1):.4f}  "
              f"lambda_fd={lam_fd_use:.5f}  lambda_sat={lam_sat_use:.5f}  "
              f"rms_ema_fd={rms_fd_log:.5f}  rms_ema_sat={rms_sat_log:.5f}  "
              f"DOsat_violation_rate={v:.4f}  frac_fd={frac_fd:.3f}  frac_sat={frac_sat:.3f}  frac_G={frac_G:.3f}"
              f"{align_str}{val_str}")

        if do_early_stop and epochs_since_improve >= patience:
            stopping_epoch = epoch + 1
            print(f"    {log_prefix}[phase {phase}] EARLY STOP at epoch {stopping_epoch} "
                  f"(no val improvement for {patience} epochs; best epoch {best_epoch+1}, "
                  f"best_val_loss={best_val:.4f})")
            break
    else:
        stopping_epoch = epochs  # loop ran to completion without breaking

    if do_early_stop and best_state is not None:
        model.load_state_dict(best_state)
        print(f"    {log_prefix}[phase {phase}] restored best weights from epoch {best_epoch+1} "
              f"(val_loss={best_val:.4f}); ran {stopping_epoch} epoch(s) total")

    stop_info = {
        "early_stop": do_early_stop,
        "stopping_epoch": stopping_epoch,
        "best_epoch": (best_epoch + 1) if best_epoch is not None else None,
        "best_val_loss": best_val if do_early_stop and best_state is not None else None,
    }
    return model, violation_history, lambda_history, stop_info


# ---------------------------------------------------------------------
# --pool-multistation JOINT training (additive, new): ONE model, ONE
# optimizer, ONE loop, training the S=1 pool group AND every S>1 NERRS
# reserve group TOGETHER as per-group minibatches (design: per-group
# batches in one loop, no padding -- variable S per batch, since S1
# forward already handles any S via edge_feats/station_mask shape).
#
# This function is ONLY reached from the --pool-multistation ON branch of
# _pretrain_group; the flag-off path still calls train_pistnn exactly as
# before and never executes any code here. The per-batch data+physics
# loss below is a faithful line-for-line replication of train_pistnn's
# per-batch block (same masked huber / physics / adaptive-lambda /
# clip-grad / optimizer-step logic) -- kept as a literal copy rather than
# a shared extraction so the frozen flag-off path is provably untouched
# by this addition.
#
# RNG NOTE: train_pistnn's S=1 path shuffles indices via the GLOBAL
# np.random stream (np.random.shuffle) -- that is frozen behavior and is
# NOT touched here. This function is reached only under --pool-multistation,
# so it uses its own LOCAL np.random.RandomState(seed) to build each
# epoch's cross-group minibatch schedule, leaving the global stream
# undisturbed for any code path that still relies on it.
# ---------------------------------------------------------------------
def train_pistnn_multigroup(model, groups, sy_do, sy_chla, epochs, lr, phase,
                             lambda_mode, chla_mode, log_prefix="", horizons=None,
                             early_stop=True, patience=20, seed=1337,
                             do_target="absolute", chla_target="absolute"):
    """groups: list of dicts, each with keys
         "name", "edge_feats" (torch [S,S,edge_dim]), "phys_params" (dict),
         "train": tuple in the SAME 22-field layout as train_pistnn's `batch`
                  arg (X..chla_baseline, see to_tensors/train_pistnn unpack),
         "train_cond_t": tensor or None,
         "val": same-layout tuple or None (empty val -> no early-stop contribution),
         "val_cond_t": tensor or None.
    Mirrors train_pistnn's per-batch step (see docstring there) but forms
    ONE shuffled cross-group minibatch schedule per epoch from a LOCAL RNG
    (see module note above -- never touches the global np.random stream),
    and does ONE optimizer step per minibatch regardless of which group it
    came from. Validation: combined val loss = sum over groups of each
    group's masked val data-loss (same _eval_data_loss criterion train_pistnn
    uses), early-stopped with the same patience mechanism. Returns
    (model, violation_history, lambda_history, stop_info) -- same contract
    as train_pistnn.
    """
    model = model.to(DEVICE).float(); model.train()
    model.enc_chunk = BATCH_SIZE  # encoder memory cap in sequences (see model._encode_chunked)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    k_a_module = L.ReaerationRate().to(DEVICE)
    opt_ka = torch.optim.Adam(k_a_module.parameters(), lr=lr)
    horizons = D.HORIZONS if horizons is None else horizons
    horizons_t = torch.tensor([float(h) for h in horizons]).view(1, 1, -1)

    rng = np.random.RandomState(seed)

    for g in groups:
        g["edge_feats"] = g["edge_feats"].to(DEVICE)
        n_g = g["train"][0].shape[0]
        print(f"{log_prefix}[multigroup] group={g['name']} S={g['train'][6].shape[-1]} "
              f"n_train={n_g}")

    any_val = any(g.get("val") is not None and g["val"][0].shape[0] > 0 for g in groups)
    do_early_stop = bool(early_stop) and any_val
    best_val = float("inf"); best_state = None; best_epoch = None; epochs_since_improve = 0
    stopping_epoch = epochs

    lam_fd, lam_sat = L.LAMBDA_ADAPTIVE_INIT, L.LAMBDA_ADAPTIVE_INIT
    rms_ema_fd, rms_ema_sat = None, None
    violation_history, lambda_history = [], []
    step = 0

    for epoch in range(epochs):
        # Build this epoch's cross-group minibatch schedule: for each
        # group, chunk its (locally shuffled) indices into BATCH_SIZE
        # pieces, then shuffle the resulting (group_idx, batch_indices)
        # list across groups. Local RNG only (see module note above).
        schedule = []
        for gi, g in enumerate(groups):
            n_g = g["train"][0].shape[0]
            idx_g = np.arange(n_g)
            rng.shuffle(idx_g)
            step_g = min(BATCH_SIZE, n_g) if n_g > 0 else BATCH_SIZE
            for bstart in range(0, n_g, step_g):
                schedule.append((gi, idx_g[bstart:bstart + step_g]))
        rng.shuffle(schedule)

        ep_loss = 0.0; viol_epoch = []; nb = 0; group_counts = {g["name"]: 0 for g in groups}
        for gi, bidx in schedule:
            g = groups[gi]
            group_counts[g["name"]] += 1
            (X, M, dt, clim, day_sin, day_cos, station_mask, y_do_log, m_do, y_chla_log, m_chla,
             phys_T, phys_TN, phys_TP, phys_S, m_T, m_TN, m_TP, do_last_obs, do_last_mask,
             do_sat_baseline, chla_baseline_all) = g["train"]
            edge_feats_t = g["edge_feats"]
            phys_params = g["phys_params"]
            cond_t = g["train_cond_t"]
            Kn, Kp, Tref = phys_params["Kn"], phys_params["Kp"], phys_params["Tref"]

            bX = X[bidx].to(DEVICE); bM = M[bidx].to(DEVICE); bdt = dt[bidx].to(DEVICE)
            bclim = clim[bidx].to(DEVICE); bsin = day_sin[bidx].to(DEVICE); bcos = day_cos[bidx].to(DEVICE)
            bmask = station_mask[bidx].to(DEVICE)
            by_do = y_do_log[bidx].to(DEVICE); bm_do = m_do[bidx].to(DEVICE)
            by_chla = y_chla_log[bidx].to(DEVICE); bm_chla = m_chla[bidx].to(DEVICE)
            bT = phys_T[bidx].to(DEVICE); bTN = phys_TN[bidx].to(DEVICE); bTP = phys_TP[bidx].to(DEVICE)
            bS = phys_S[bidx].to(DEVICE)
            bmT = m_T[bidx].to(DEVICE); bmTN = m_TN[bidx].to(DEVICE); bmTP = m_TP[bidx].to(DEVICE)
            b_last = do_last_obs[bidx].to(DEVICE); b_last_mask = do_last_mask[bidx].to(DEVICE)
            b_do_sat_baseline = do_sat_baseline[bidx].to(DEVICE)
            b_chla_baseline = chla_baseline_all[bidx].to(DEVICE)
            bcond = cond_t[bidx].to(DEVICE) if cond_t is not None else None

            opt.zero_grad(); opt_ka.zero_grad()
            do_hat, chla_hat, _, gate = model(bX, bM, bdt, bclim, bsin, bcos, edge_feats_t,
                                               station_mask=bmask, cond_vec=bcond)

            mask_do = (bm_do > 0).float()
            l_do = L.masked_weighted_huber(do_hat, by_do, mask_do, bm_do)
            if chla_hat is not None:
                mask_chla = (bm_chla > 0).float()
                l_chla = L.masked_weighted_huber(chla_hat, by_chla, mask_chla, bm_chla)
                l_data = L.head_balance_loss(l_do, l_chla)
            else:
                l_chla = torch.tensor(0.0)
                l_data = l_do

            if do_target == "absolute":
                do_hat_raw = torch.expm1(sy_do.inverse_transform_torch(do_hat))
            else:
                do_hat_raw = sy_do.inverse_transform_torch(do_hat) + b_do_sat_baseline
            if chla_hat is not None:
                if chla_target == "absolute":
                    chla_hat_raw = torch.expm1(sy_chla.inverse_transform_torch(chla_hat))
                else:
                    chla_hat_raw = sy_chla.inverse_transform_torch(chla_hat) + b_chla_baseline
                chla_for_phys = chla_hat_raw
                chla_valid = torch.ones_like(bmTN)
            else:
                chla_for_phys = by_chla * 0.0
                chla_valid = bm_chla

            alpha, beta = model.coupling.alpha(), model.coupling.beta()
            H_tensor = horizons_t.to(DEVICE).expand_as(bT)

            l_fd, l_sat, frac_fd, frac_sat, frac_G, resid_fd, fd_valid, raw_sat_resid = compute_physics_terms(
                do_hat_raw, b_last, b_last_mask, chla_for_phys, chla_valid,
                bT, bTN, bTP, bS, bmT, bmTN, bmTP, H_tensor, k_a_module, alpha, beta, Kn, Kp, Tref)

            l_fd_for_loss, l_sat_for_loss = l_fd, l_sat

            if lambda_mode == "off":
                lam_fd_use = 0.0
                lam_sat_use = 0.0
            elif lambda_mode == "fixed":
                lam_fd_use = L.lambda_schedule_fixed(phase, epoch, epochs)
                lam_sat_use = lam_fd_use
            else:
                batch_rms_fd = L.masked_rms(resid_fd, fd_valid)
                batch_rms_sat = L.masked_rms(raw_sat_resid, bmT)
                rms_ema_fd = L.rms_ema_update(rms_ema_fd, batch_rms_fd)
                rms_ema_sat = L.rms_ema_update(rms_ema_sat, batch_rms_sat)
                rms_fd_use = rms_ema_fd if rms_ema_fd is not None else 1.0
                rms_sat_use = rms_ema_sat if rms_ema_sat is not None else 1.0
                l_fd_norm = l_fd / (rms_fd_use + 1e-8)
                l_sat_norm = l_sat / (rms_sat_use + 1e-8)

                if step % L.LAMBDA_UPDATE_EVERY == 0:
                    shared_params = [p for p in list(model.encoder.parameters()) + list(model.do_head.parameters())
                                      if p.requires_grad]
                    grads_data = torch.autograd.grad(l_data, shared_params, retain_graph=True, allow_unused=True)
                    grads_fd = torch.autograd.grad(l_fd_norm, shared_params, retain_graph=True, allow_unused=True)
                    grads_sat = torch.autograd.grad(l_sat_norm, shared_params, retain_graph=True, allow_unused=True)
                    grad_data_max = max((g_.abs().max().item() for g_ in grads_data if g_ is not None), default=0.0)
                    if lambda_mode == "balanced":  # mean/mean: match gradient magnitudes, so lambda can fall below 1
                        grad_data_max = float(np.mean([g_.abs().mean().item() for g_ in grads_data if g_ is not None])) \
                            if any(g_ is not None for g_ in grads_data) else 0.0
                    grad_fd_mean = float(np.mean([g_.abs().mean().item() for g_ in grads_fd if g_ is not None])) \
                        if any(g_ is not None for g_ in grads_fd) else 0.0
                    grad_sat_mean = float(np.mean([g_.abs().mean().item() for g_ in grads_sat if g_ is not None])) \
                        if any(g_ is not None for g_ in grads_sat) else 0.0
                    lam_fd = L.adaptive_lambda_update(lam_fd, grad_data_max, grad_fd_mean)
                    lam_sat = L.adaptive_lambda_update(lam_sat, grad_data_max, grad_sat_mean)
                lam_fd_use, lam_sat_use = lam_fd, lam_sat
                if lambda_mode == "sat_only":  # FD (DO budget) term off, saturation term adaptive
                    lam_fd_use = 0.0
                if lambda_mode == "fd_only":  # saturation term off, FD term adaptive
                    lam_sat_use = 0.0
                l_fd_for_loss, l_sat_for_loss = l_fd_norm, l_sat_norm

            if LAMBDA_SCALE != 1.0:
                lam_fd_use, lam_sat_use = lam_fd_use * LAMBDA_SCALE, lam_sat_use * LAMBDA_SCALE
            loss = l_data + lam_fd_use * l_fd_for_loss + lam_sat_use * l_sat_for_loss
            loss.backward()

            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step(); opt_ka.step()
            ep_loss += loss.item(); nb += 1
            viol_epoch.append(L.violation_rate(do_hat_raw, bT, bS))
            step += 1

        v = float(np.mean(viol_epoch)) if viol_epoch else float("nan")
        violation_history.append(v)
        lambda_history.append((lam_fd_use, lam_sat_use))
        rms_fd_log = rms_ema_fd if rms_ema_fd is not None else float("nan")
        rms_sat_log = rms_ema_sat if rms_ema_sat is not None else float("nan")

        val_str = ""
        if do_early_stop:
            val_losses = []
            for g in groups:
                if g.get("val") is not None and g["val"][0].shape[0] > 0:
                    val_losses.append(_eval_data_loss(model, g["val"], g["edge_feats"], sy_do, sy_chla,
                                                        g.get("val_cond_t")))
            val_loss = float(np.sum(val_losses)) if val_losses else float("nan")
            crit = val_loss
            improved = crit < best_val - 1e-6
            if improved:
                best_val = crit; best_epoch = epoch; epochs_since_improve = 0
                best_state = {k: v_.detach().clone() for k, v_ in model.state_dict().items()}
            else:
                epochs_since_improve += 1
            val_str = f"  val_loss={val_loss:.4f}  best_val={best_val:.4f}  patience={epochs_since_improve}/{patience}"

        print(f"    {log_prefix}[multigroup][phase {phase}] epoch {epoch+1}/{epochs}  "
              f"loss={ep_loss/max(nb,1):.4f}  batches={nb}  group_batches={group_counts}  "
              f"lambda_fd={lam_fd_use:.5f}  lambda_sat={lam_sat_use:.5f}  "
              f"rms_ema_fd={rms_fd_log:.5f}  rms_ema_sat={rms_sat_log:.5f}  "
              f"DOsat_violation_rate={v:.4f}{val_str}")

        if do_early_stop and epochs_since_improve >= patience:
            stopping_epoch = epoch + 1
            print(f"    {log_prefix}[multigroup][phase {phase}] EARLY STOP at epoch {stopping_epoch} "
                  f"(no val improvement for {patience} epochs; best epoch {best_epoch+1}, "
                  f"best_val_loss={best_val:.4f})")
            break
    else:
        stopping_epoch = epochs

    if do_early_stop and best_state is not None:
        model.load_state_dict(best_state)
        print(f"    {log_prefix}[multigroup][phase {phase}] restored best weights from epoch "
              f"{best_epoch+1} (val_loss={best_val:.4f}); ran {stopping_epoch} epoch(s) total")

    stop_info = {
        "early_stop": do_early_stop,
        "stopping_epoch": stopping_epoch,
        "best_epoch": (best_epoch + 1) if best_epoch is not None else None,
        "best_val_loss": best_val if do_early_stop and best_state is not None else None,
    }
    return model, violation_history, lambda_history, stop_info


def _scale_raf(ctx, msk, sG):
    """--raf: put the retrieved context in the same scaled space as X_all_s
    (same Scaler sG), zeroing positions the mask marks as not real."""
    flat = ctx.reshape(-1, ctx.shape[-1])
    ctx_s = sG.transform(flat).reshape(ctx.shape).astype(np.float32) * msk
    return torch.from_numpy(ctx_s).float(), torch.from_numpy(msk).float()


def to_tensors(w, edge_dim):
    return (
        torch.from_numpy(w["X"]).float(), torch.from_numpy(w["M"]).float(),
        torch.from_numpy(w["dt"]).float(), torch.from_numpy(w["clim"]).float(),
        torch.from_numpy(w["day_sin"]).float(), torch.from_numpy(w["day_cos"]).float(),
        torch.from_numpy(w["station_mask"]).bool(),
        torch.from_numpy(w["y_do_log_s"]).float(), torch.from_numpy(w["m_do"]).float(),
        torch.from_numpy(w["y_chla_log_s"]).float(), torch.from_numpy(w["m_chla"]).float(),
        torch.from_numpy(w["phys_T"]).float(), torch.from_numpy(w["phys_TN"]).float(),
        torch.from_numpy(w["phys_TP"]).float(), torch.from_numpy(w["phys_S"]).float(),
        torch.from_numpy(w["m_T"]).float(), torch.from_numpy(w["m_TN"]).float(),
        torch.from_numpy(w["m_TP"]).float(),
        torch.from_numpy(w["do_last_obs"]).float(), torch.from_numpy(w["do_last_mask"]).float(),
        torch.from_numpy(w["do_saturation_baseline"]).float(),
        torch.from_numpy(w["chla_baseline"]).float(),
    )


# ---------------------------------------------------------------------
# --pool-multistation (additive, flag-guarded): group each NERRS estuary
# reserve's harmonized single-station pool files into ONE S>1 panel, so
# --spatial phys (PhysAdvectiveDiffusion) has real neighbor structure to
# operate on during phase-1 pretraining instead of the S=1-per-source
# pooling every other pool source keeps unchanged. GLOS obs_* sites are
# DIFFERENT rivers and stay single-station (not listed here). Coordinates
# come from the raw NOAA NERRS sampling_stations.csv (latin-1 encoded);
# station codes there match the pool site_id with the "nerrs_" prefix
# stripped (e.g. site_id "nerrs_gtmpcwq" -> station code "gtmpcwq").
# ---------------------------------------------------------------------
NERRS_RESERVES = {
    "GTM": ["nerrs_gtmfmwq", "nerrs_gtmpcwq", "nerrs_gtmpiwq", "nerrs_gtmsswq"],
    "MAR": ["nerrs_marabwq", "nerrs_marcewq", "nerrs_marcwwq", "nerrs_marmbwq", "nerrs_marscwq"],
    "HEE": ["nerrs_heekkwq", "nerrs_heephwq", "nerrs_heer9wq", "nerrs_heew2wq"],
}
NERRS_STATIONS_CSV = POOL_DIR / "raw" / "nerrs" / "noaa-nerrs" / "sampling_stations.csv"


def load_nerrs_station_coords(stations_csv=NERRS_STATIONS_CSV):
    """station code (e.g. "gtmpcwq", the site_id minus its "nerrs_" prefix)
    -> (lat, lon), read from the raw NOAA NERRS sampling_stations.csv
    (latin-1 encoded -- see plan). Returns {} if the file is unreadable
    (graceful degradation, matching build_edge_features_haversine's
    coords=None fallback)."""
    try:
        df = pd.read_csv(stations_csv, encoding="latin-1")
    except Exception as e:
        warnings.warn(f"NERRS sampling_stations.csv unreadable ({e}); reserve panels will use "
                       "trivial (all-zero-distance) edge features.")
        return {}
    df.columns = [c.strip() for c in df.columns]
    df["Station Code"] = df["Station Code"].astype(str).str.strip()
    return {r["Station Code"]: (float(r["Latitude"]), float(r["Longitude"]))
            for _, r in df.iterrows()}


def build_nerrs_reserve_panel(pool_dir, reserve_site_ids, args, log_prefix):
    """Load + concatenate a NERRS reserve's harmonized per-station CSVs into
    ONE dataframe with a `station` column, then build_station_panel_v3 with
    station_col="station" (S = number of stations that actually loaded).
    Returns (panel, edge_feats [S,S,2], stations) or None if fewer than 2
    of the reserve's stations loaded (no S>1 structure to build)."""
    frames = []
    for sid in reserve_site_ids:
        df = D.load_pool_site_v3(pool_dir, sid)
        if df is None or len(df) < 20:
            continue
        df = df.copy()
        df["station"] = sid.replace("nerrs_", "")
        frames.append(df)
    if len(frames) < 2:
        return None
    df_all = pd.concat(frames, ignore_index=True, sort=False)
    # --impute retrieval is not wired into the NERRS multistation reserve
    # path (no retrieval archive is threaded here, same "not implemented"
    # carve-out already documented above for --pool-multistation +
    # --spatial hybridgraph) -- falls back to "none" so this niche
    # combination degrades gracefully instead of raising.
    reserve_impute = args.impute if args.impute != "retrieval" else "none"
    panel = D.build_station_panel_v3(df_all, station_col="station", train_frac=0.9,
                                      impute=reserve_impute)
    if args.missing == "ffill":
        panel = D.panel_to_ffill_compat(panel)
    stations = panel["stations"]
    coords = load_nerrs_station_coords()
    edge_feats = D.build_edge_features_haversine(stations, coords)
    print(f"{log_prefix}NERRS reserve panel: S={len(stations)} stations={stations}")
    return panel, edge_feats, stations


# ---------------------------------------------------------------------
# Phase 1: pretrain (D8 arms)
# ---------------------------------------------------------------------
def pretrain(dd, lakes, args, desc_df, cond_stats, pool_mode=False, partition_map=None, morph_stats=None):
    return _pretrain_group(dd, lakes, args, desc_df, cond_stats, log_prefix="[pretrain-global] ",
                            pool_mode=pool_mode, partition_map=partition_map, morph_stats=morph_stats)


# D8 partition arm (real per-bucket pretraining, porting model_v2's bucket
# machinery -- BUCKETS/get_bucket, ported verbatim into model_v3/data.py --
# and model_v2/run_pretrain_finetune.py's pretrain()'s per-bucket pooling
# loop). One call to _pretrain_group per non-empty bucket, using only that
# bucket's member lakes (intersected with the `lakes` list the caller
# passed in, so --smoke's restricted lake roster still narrows each
# bucket's pool exactly as it narrows the global arm's pool). FiLM is
# disabled here the same way it already is for every non-global_cond arm
# -- _pretrain_group sets use_film=(args.cond == "global_cond"), and this
# function is only ever called with args.cond == "partition".
def pretrain_partition(dd, lakes, args, desc_df, cond_stats):
    lib = {}
    for bn, bucket_lakes in D.BUCKETS.items():
        group = [lk for lk in bucket_lakes if lk in lakes]
        if not group:
            continue
        print(f"\n  [pretrain-bucket {bn}] lakes={group}")
        lib[bn] = _pretrain_group(dd, group, args, desc_df, cond_stats,
                                   log_prefix=f"[pretrain-bucket {bn}] ")
    if not lib:
        raise RuntimeError("pretrain_partition: no bucket produced a model from the given lakes")
    return lib


# Explicit per-window array keys used by cat()/the oversample balancer below.
# Kept as one list so both places stay in sync.
_CAT_KEYS = ["X", "M", "dt", "clim", "day_sin", "day_cos", "station_mask",
             "y_do", "m_do", "y_chla", "m_chla",
             "phys_T", "phys_TN", "phys_TP", "phys_S", "m_T", "m_TN", "m_TP",
             "do_last_obs", "do_last_mask",
             "seasonal_temp_at_horizon", "median_salinity_at_horizon",
             "seasonal_departure_climatology",
             "seasonal_chla_at_horizon", "seasonal_tn_at_horizon", "seasonal_tp_at_horizon",
             "harmonic_chla_baseline", "monod_site_scale"]


# Binary/mask per-window keys (0/1 "is this entry real" indicators). A
# SMOTE-synthesized window's mask must be the elementwise AND of its two
# parents (real ONLY where BOTH parents are real) -- never fabricate a
# "real" flag by interpolating a mask value to something in (0, 1).
_MASK_KEYS = {"M", "m_do", "m_chla", "m_T", "m_TN", "m_TP", "station_mask", "do_last_mask"}


def balance_pool_windows(all_w, partition_map, seed, log_prefix="[pretrain-global] ", mode="median"):
    """Resample (LOCAL RandomState only -- never the global np.random stream)
    so every partition cell (partition_map[lid]) contributes an equal TOTAL
    window count = the MEDIAN cell size: cells above it are SUBSAMPLED down
    (identical for every mode); cells below are OVERSAMPLED up.

    mode="median" (default, byte-identical to pre-flag behavior): oversample
    by copying real windows with replacement.

    mode="smote": oversample by SYNTHESIZING new windows via SMOTE-style kNN
    interpolation between two real windows of the same cell (TSER,
    arXiv:2404.18537), instead of duplicating real ones. Falls back to the
    copy path for any cell with fewer than 2 real windows (can't interpolate
    a single window).

    mode="off" is handled by the caller (this function is simply not called).

    Mutates each w in all_w in place (per-window arrays in _CAT_KEYS); logs
    per-cell counts before/after. No-op if all_w is empty.
    """
    from collections import defaultdict
    cells = defaultdict(list)
    for w in all_w:
        cells[partition_map.get(w["lake_id"], "unknown")].append(w)
    counts_before = {c: sum(w["X"].shape[0] for w in ws) for c, ws in cells.items()}
    print(f"{log_prefix}pool balance -- per-cell window counts BEFORE: {counts_before}")
    if not counts_before:
        return
    target = BALANCE_TARGET or int(np.median(list(counts_before.values())))   # --balance-target (0 = median)
    rng_bal = np.random.RandomState(seed)
    for cell, ws in cells.items():
        sizes = [w["X"].shape[0] for w in ws]
        offsets = np.cumsum([0] + sizes)
        pool_n = int(offsets[-1])
        if pool_n == 0:
            continue
        if mode == "smote" and target > pool_n:
            n_synth = target - pool_n
            _smote_oversample_cell(ws, offsets, pool_n, n_synth, rng_bal,
                                    cell, log_prefix)
            continue
        # draw exactly `target` rows across this cell's sites (replace when
        # target > pool_n = oversample; else subsample without replacement),
        # then REBUILD each site's arrays to only its selected rows.
        picks = rng_bal.choice(pool_n, size=target, replace=(target > pool_n))
        site_of_pick = np.searchsorted(offsets, picks, side="right") - 1
        for si, w in enumerate(ws):
            row_local = picks[site_of_pick == si] - offsets[si]
            for key in _CAT_KEYS:
                if key in w:
                    w[key] = w[key][row_local]
    counts_after = {c: sum(w["X"].shape[0] for w in ws) for c, ws in cells.items()}
    print(f"{log_prefix}pool balance -- per-cell window counts AFTER:  {counts_after}")


def _smote_oversample_cell(ws, offsets, pool_n, n_synth, rng_bal, cell, log_prefix):
    """In-place: append `n_synth` SMOTE-interpolated windows across this
    cell's sites `ws` (flat pool index space defined by `offsets`). Each
    synthesized window is appended to its BASE window's own site (the site
    that owns parent `a`), since `lake_id` is per-site metadata used to tile
    the FiLM cond vector for that site's whole window array -- a synthesized
    row must live under its base window's lake_id, not an arbitrary site's.
    Falls back to copy-with-replacement if pool_n < 2 (can't interpolate a
    single window).
    """
    if pool_n < 2:
        picks = rng_bal.choice(pool_n, size=n_synth, replace=True)
        site_of_pick = np.searchsorted(offsets, picks, side="right") - 1
        for si, w in enumerate(ws):
            row_local = picks[site_of_pick == si] - offsets[si]
            if row_local.size == 0:
                continue
            for key in _CAT_KEYS:
                if key in w:
                    w[key] = np.concatenate([w[key], w[key][row_local]], axis=0)
        print(f"{log_prefix}  [smote] cell={cell}: pool_n={pool_n} < 2, "
              f"fell back to copy-with-replacement for {n_synth} synthetic window(s)")
        return

    from sklearn.neighbors import NearestNeighbors
    # Build a flat feature matrix (one row per pooled window) for kNN, using
    # each window's flattened X array (nan_to_num'd) -- shape [pool_n, S*L*C].
    keys_present = [k for k in _CAT_KEYS if k in ws[0]]
    feat = np.concatenate([np.nan_to_num(w["X"], nan=0.0).reshape(w["X"].shape[0], -1)
                            for w in ws], axis=0)
    k = min(5, pool_n - 1)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(feat)  # +1: includes self
    _, nbr_idx = nn.kneighbors(feat)

    def get_row(flat_idx, key):
        si = int(np.searchsorted(offsets, flat_idx, side="right") - 1)
        return ws[si][key][flat_idx - offsets[si]]

    # Bucket synthesized rows by the base window's OWNING SITE index, so each
    # row is appended to the site array that carries its base window's
    # lake_id (needed for correct FiLM cond-vector tiling downstream).
    synth_by_site = {si: {k_: [] for k_ in keys_present} for si in range(len(ws))}
    for _ in range(n_synth):
        a = int(rng_bal.randint(0, pool_n))
        # neighbours of a, excluding a itself
        cand = [j for j in nbr_idx[a] if j != a]
        if not cand:
            cand = [j for j in range(pool_n) if j != a]
        b = int(cand[rng_bal.randint(0, len(cand))])
        gap = float(rng_bal.uniform(0.0, 1.0))
        a_site = int(np.searchsorted(offsets, a, side="right") - 1)
        for key in keys_present:
            va = get_row(a, key)
            vb = get_row(b, key)
            if key in _MASK_KEYS:
                synth_by_site[a_site][key].append(np.minimum(va, vb))
            else:
                synth_by_site[a_site][key].append(va + gap * (vb - va))

    for si, w in enumerate(ws):
        rows = synth_by_site[si]
        if not rows[keys_present[0]]:
            continue
        for key in keys_present:
            new_rows = np.stack(rows[key], axis=0).astype(w[key].dtype)
            w[key] = np.concatenate([w[key], new_rows], axis=0)
    n_real = pool_n
    print(f"{log_prefix}  [smote] cell={cell}: n_real={n_real}, n_synth={n_synth}, "
          f"k={k} (min(5, pool_n-1))")


def _add_msaug_sites(args, real_pool_dfs, partition_map, desc_df, phorizons, pool_impute, log_prefix):
    """--msaug: build synthetic pool sites (model_v3/msaug.py) and window them like real pool sites
    (w["synthetic"] = True). Returns (partition_map, desc_df, synthetic windows). partition_map gives each
    synthetic site its PARENT's partition (no synthetic-only cells; user decision 2026-11-20); the
    recomputed thermal class is only logged. desc_df rows = parent row with temp_mean / temp_seasonal_amp
    recomputed (decision 6). The windows are NOT balanced: the caller balances the real windows exactly as
    without --msaug and then adds these on top up to --msaug-share (_cap_msaug_windows).
    Writes the per-site decomposition log next to the result CSV."""
    import msaug as MS
    lo_hi = lambda s: tuple(float(v) for v in s.split(","))
    body = {s: (str(desc_df.loc[s, "body_type"]) if s in desc_df.index else "") for s in real_pool_dfs}
    if args.msaug_decomp == "har":
        # --msaug-decomp har (model_v3/haraug.py): hierarchical anomaly-AR synthetic copies, temporal mode only
        if args.msaug != "temporal":
            raise SystemExit("--msaug-decomp har supports --msaug temporal only")
        import haraug as HA
        synth, site_log = HA.make_synthetic_sites(
            real_pool_dfs, partition_map or {}, body, copies=args.msaug_copies, seed=args.seed,
            log=lambda m: print(f"{log_prefix}{m.strip()}"),
            cells=set(filter(None, args.msaug_cells.split(","))) or None)
    else:
      synth, site_log = MS.make_synthetic_sites(
        real_pool_dfs, partition_map or {}, body, args.msaug, decomp=args.msaug_decomp, copies=args.msaug_copies,
        alpha_seasonal=lo_hi(args.msaug_alpha_seasonal), alpha_synoptic=lo_hi(args.msaug_alpha_synoptic),
        dT=lo_hi(args.msaug_dt), seed=args.seed, log=lambda m: print(f"{log_prefix}{m.strip()}"),
        max_gap=args.msaug_gap_fill, cells=set(filter(None, args.msaug_cells.split(","))) or None)
    partition_map = dict(partition_map or {})
    desc_df = desc_df.copy()
    new_w = []
    for s in synth:
        sid = s["site_id"]
        if COMP_ON:
            s["df"] = add_input_channels(s["df"], sid, None, diel=False)
        panel = D.build_station_panel_v3(s["df"], station_col=None, train_frac=0.9, impute=pool_impute)
        if args.missing == "ffill":
            panel = D.panel_to_ffill_compat(panel)
        site_phys = D.get_phys_dict(s["df"])
        w = D.make_windows_v3(panel, D.LOOKBACK, phorizons, window_mode=args.window,
                              target_mode=getattr(args, "target_mode", "point"), phys_params=site_phys)
        if w is None:
            print(f"{log_prefix}[msaug] {sid}: <10 windows, skipped"); continue
        w["lake_id"], w["phys_params"], w["synthetic"] = sid, site_phys, True
        new_w.append(w)
        partition_map[sid] = partition_map.get(s["parent"], "unknown")
        row = desc_df.loc[s["parent"]].copy()
        row["temp_mean"] = s["descriptors"]["temp_mean"]
        row["temp_seasonal_amp"] = s["descriptors"]["temp_seasonal_amp"]
        desc_df.loc[sid] = row
        print(f"{log_prefix}[msaug] {sid}: {w['X'].shape[0]} windows, balancing cell {partition_map[sid]} (parent), "
              f"recomputed class {s['partition']}, {s['kind']}")
    out = OUT_DIR or REPO_ROOT / "results" / ("v3_smoke" if args.smoke else "v3_rerun")
    stem = Path(args.out_name).stem if args.out_name else f"run_s{args.seed}"
    (out / "msaug_logs").mkdir(parents=True, exist_ok=True)
    site_log.to_csv(out / "msaug_logs" / f"{stem}_decomposition.csv", index=False)
    pd.DataFrame([dict(site_id=s["site_id"], parent=s["parent"], partition=s["partition"], kind=s["kind"],
                       **s["descriptors"]) for s in synth]).to_csv(out / "msaug_logs" / f"{stem}_synthetic_sites.csv", index=False)
    return partition_map, desc_df, new_w


def _cap_msaug_windows(args, all_w, synth_w, log_prefix, partition_map=None):
    """Add synthetic windows on top of the (already balanced) real windows. --msaug-share s > 0 keeps at
    most s / (1 - s) x (balanced real windows) synthetic windows (uniform draw, local RandomState);
    s = 0 adds all of them. --msaug-cell-share c > 0 first caps, per balancing cell (partition_map of the
    parent), the synthetic windows at c / (1 - c) x that cell's real windows; the global cap then applies."""
    cshare = getattr(args, "msaug_cell_share", 0.0)
    if cshare > 0 and synth_w:
        pm = partition_map or {}
        rng_c = np.random.RandomState(args.seed + 31337)
        kept = []
        for c in sorted({pm[w["lake_id"]] for w in synth_w}):
            n_real_c = sum(w["X"].shape[0] for w in all_w if pm.get(w["lake_id"]) == c)
            cap_c = int(cshare / (1.0 - cshare) * n_real_c)
            ws = [w for w in synth_w if pm[w["lake_id"]] == c]
            n_c = sum(w["X"].shape[0] for w in ws)
            if n_c > cap_c:
                keep = np.zeros(n_c, bool)
                keep[rng_c.choice(n_c, size=cap_c, replace=False)] = True
                off = 0
                for w in ws:
                    k = keep[off: off + w["X"].shape[0]]
                    off += w["X"].shape[0]
                    for key in _CAT_KEYS:
                        if key in w:
                            w[key] = w[key][k]
            n_after = sum(w["X"].shape[0] for w in ws)
            print(f"{log_prefix}[msaug] cell {c}: real {n_real_c}, synthetic {n_c} -> {n_after} (cell cap {cshare})")
            kept += [w for w in ws if w["X"].shape[0] > 0]
        synth_w = kept
    n_real = sum(w["X"].shape[0] for w in all_w)
    n_syn = sum(w["X"].shape[0] for w in synth_w)
    share = getattr(args, "msaug_share", 0.0)
    if share > 0 and n_syn > 0:
        cap = int(share / (1.0 - share) * n_real)
        if n_syn > cap:
            rng = np.random.RandomState(args.seed + 31337)
            keep = np.zeros(n_syn, bool)
            keep[rng.choice(n_syn, size=cap, replace=False)] = True
            off = 0
            for w in synth_w:
                k = keep[off: off + w["X"].shape[0]]
                off += w["X"].shape[0]
                for key in _CAT_KEYS:
                    if key in w:
                        w[key] = w[key][k]
            synth_w = [w for w in synth_w if w["X"].shape[0] > 0]
            n_syn = sum(w["X"].shape[0] for w in synth_w)
    all_w.extend(synth_w)
    print(f"{log_prefix}[msaug] mode={args.msaug} decomp={args.msaug_decomp}: {len(synth_w)} synthetic sites, "
          f"{n_syn} synthetic windows added on top of {n_real} balanced real windows "
          f"({100 * n_syn / max(n_real + n_syn, 1):.1f}% synthetic, cap {share}; gap-fill {getattr(args, 'msaug_gap_fill', 0)}, "
          f"cells '{getattr(args, 'msaug_cells', '')}', cell-share {cshare})")


def _pretrain_group(dd, lakes, args, desc_df, cond_stats, log_prefix="[pretrain-global] ",
                     pool_mode=False, partition_map=None, morph_stats=None):
    # B2 round-2 fix 4: --pretrain-horizons picks the horizon set pretrain
    # windows/heads are built at. Default "task" == round-1's ACTUAL
    # behavior (pretrain already used D.HORIZONS=[7,14], same as fine-tune)
    # -- see DESIGN_DELTA.md for the discrepancy this resolves against the
    # handoff plan's "1 = current" framing (that describes model_v2/the
    # original paper, not this script's round-1 code, which never used
    # horizon=1 anywhere).
    # Compute phorizons from args.horizons_list (overridden from --horizons flag)
    _hz = list(getattr(args, 'horizons_list', [7, 14]))
    _ph_map = {"1": [1], "task": _hz, "both": [1] + _hz}
    phorizons = _ph_map[args.pretrain_horizons]
    # --pool-multistation (additive, flag-guarded): NERRS reserve site_ids
    # present in `lakes` are pulled OUT of the single-station S=1 loop below
    # and instead grouped into per-reserve S>1 panels (built after the main
    # loop, see the block following the S=1 model training below). Flag-off
    # (or non-pool_mode) path: multistation_site_ids stays empty, every
    # site_id flows through the S=1 loop exactly as before -- byte-identical.
    multistation_site_ids = set()
    if pool_mode and getattr(args, "pool_multistation", False):
        for reserve_ids in NERRS_RESERVES.values():
            multistation_site_ids.update(sid for sid in reserve_ids if sid in lakes)
    all_w = []
    # `--spatial hybridgraph` (additive): captured only under this flag so
    # every other arm's memory footprint/behavior is untouched. Each entry
    # is the full-panel dict for a pool site that produced windows, used
    # below to fit its harmonic node-feature block (build_roster_node_features
    # needs the site's own time series, not just its windowed output).
    site_panels_for_graph = {} if args.spatial == "hybridgraph" else None
    # --impute retrieval (additive): the pool sites ARE the retrieval
    # archive's candidate bank -- they are loaded RAW here (impute="none")
    # regardless of --impute, and the archive is built from them once the
    # loop below finishes (handoff-plan.md Piece 2: "archive ONCE from
    # pool panels, at the point where pool windows are assembled"). Every
    # OTHER --impute mode (ffill/linear/climatology) applies uniformly to
    # the pool panels too, same as it does to the target at finetune time.
    # --raf also needs the archive (candidate bank for the retrieved context).
    raf_mode = getattr(args, "raf", "off")
    pool_panels_for_retrieval = {} if (args.impute == "retrieval" or raf_mode != "off") else None
    pool_impute = "none" if args.impute == "retrieval" else args.impute
    msaug_on = pool_mode and getattr(args, "msaug", "off") != "off"
    real_pool_dfs = {} if msaug_on else None  # --msaug: observed pool frames that seed synthetic sites
    for lid in lakes:
        if lid in multistation_site_ids:
            continue
        # --pretrain-pool (additive): source pool sites load from the
        # harmonized pool dir instead of all_wq_v3 LF/HF files. Flag-off
        # path (pool_mode False) is unchanged.
        df = D.load_pool_site_v3(POOL_DIR, lid) if pool_mode else D.load_lake_v3(dd, lid)
        if df is None or len(df) < 20:
            print(f"  [pretrain] {lid}: no/short data, skipped"); continue
        if DIEL_ON or COMP_ON:
            df = add_input_channels(df, lid, None)
        if real_pool_dfs is not None:
            real_pool_dfs[lid] = df
        panel = D.build_station_panel_v3(df, station_col=None, train_frac=0.9, impute=pool_impute)
        if args.missing == "ffill":
            panel = D.panel_to_ffill_compat(panel)
        if site_panels_for_graph is not None:
            site_panels_for_graph[lid] = panel
        if pool_panels_for_retrieval is not None:
            pool_panels_for_retrieval[lid] = panel
        # phys_params (Kn/Kp/Tref/a) computed here, BEFORE make_windows_v3,
        # only so --chla-target vs_monod_scaled can fit this site's
        # monod_site_scale inside make_windows_v3 (data._fit_monod_site_
        # scale needs Kn/Kp/Tref/a). Passed through unconditionally (cheap,
        # scalar dict); make_windows_v3 only uses it when chla_i is present,
        # and every other --chla-target mode ignores the resulting
        # monod_site_scale array entirely (all-ones no-op otherwise).
        site_phys_params = D.get_phys_dict(df)
        w = D.make_windows_v3(panel, D.LOOKBACK, phorizons, window_mode=args.window, target_mode=getattr(args, 'target_mode', 'point'),
                               phys_params=site_phys_params)
        if w is None:
            print(f"  [pretrain] {lid}: <10 windows, skipped"); continue
        w["lake_id"] = lid
        w["phys_params"] = site_phys_params
        all_w.append(w)
        print(f"  [pretrain] {lid}: {w['X'].shape[0]} windows")
    if not all_w:
        raise RuntimeError("pretrain: no source lakes produced windows")

    if msaug_on:
        # --msaug (Step 2, model_v3/msaug.py): synthetic pool sites, built from observed pool readings
        # only, windowed exactly like real pool sites. Never added to the hybridgraph roster or the
        # retrieval archive (those dicts are filled in the real-site loop above only); NOT balanced --
        # added on top of the balanced real windows (_cap_msaug_windows); excluded from every scaler fit.
        partition_map, desc_df, msaug_w = _add_msaug_sites(args, real_pool_dfs, partition_map, desc_df,
                                                           phorizons, pool_impute, log_prefix)

    # --impute retrieval: build the candidate archive once, from every pool
    # site's own RAW panel (handoff-plan.md Piece 2). Stashed into the
    # returned dict below so finetune_and_evaluate can extend it per-target.
    retrieval_archive = None
    if pool_panels_for_retrieval is not None:
        retrieval_archive = D.build_retrieval_archive(pool_panels_for_retrieval, None, D.DYN_COLS)
        print(f"{log_prefix}[impute retrieval] archive built: "
              f"{len(retrieval_archive['segments'])} candidate segments from "
              f"{len(pool_panels_for_retrieval)} pool sites")
        print(f"{log_prefix}RAF mode: {raf_mode}, archive size: {len(retrieval_archive['segments'])}")

    if pool_mode and getattr(args, "balance", "median") in ("median", "smote"):
        # D8-style balance: oversample so every body_type|thermal partition
        # cell contributes an equal TOTAL window count, instead of letting
        # e.g. estuary|Hot (18521 raw windows) swamp river|Cool (371 raw
        # windows). Local RandomState only -- the global np.random stream
        # is untouched.
        # --balance off (additive): skip this step, leaving the pooled
        # windows imbalanced (uniform draw across all raw windows). Default
        # "median" reproduces the pre-flag behavior byte-identically.
        # --balance smote (additive): same big-cell subsample; thin-cell
        # oversample synthesizes new windows via kNN interpolation instead
        # of copying real ones with replacement.
        balance_pool_windows(all_w, partition_map or {}, args.seed, log_prefix,
                              mode=getattr(args, "balance", "median"))
    if msaug_on:
        _cap_msaug_windows(args, all_w, msaug_w, log_prefix, partition_map)

    # --raf: attach the retrieved cross-site context to each pooled site's
    # windows (after balancing, so SMOTE rows get their own retrieval).
    if raf_mode != "off":
        _raf_stats = D.attach_raf_context({w["lake_id"]: w for w in all_w}, retrieval_archive, D.DYN_COLS,
                                           k=1, mode=raf_mode)
        _tot = sum(a for a, b in _raf_stats.values()); _hit = sum(b for a, b in _raf_stats.values())
        print(f"{log_prefix}[raf] pretrain windows with retrieved context: {_hit}/{_tot}")

    # Pool across lakes (S=1 each) into one batch for the global model.
    def cat(key):
        return np.concatenate([w[key] for w in all_w], axis=0)

    X_all = cat("X"); M_all = cat("M"); dt_all = cat("dt"); clim_all = cat("clim")
    sin_all = cat("day_sin"); cos_all = cat("day_cos"); mask_all = cat("station_mask")
    y_do_all = cat("y_do"); m_do_all = cat("m_do"); y_chla_all = cat("y_chla"); m_chla_all = cat("m_chla")
    phys_T_all = cat("phys_T"); phys_TN_all = cat("phys_TN"); phys_TP_all = cat("phys_TP")
    phys_S_all = cat("phys_S")
    m_T_all = cat("m_T"); m_TN_all = cat("m_TN"); m_TP_all = cat("m_TP")
    last_all = cat("do_last_obs"); last_mask_all = cat("do_last_mask")
    seasonal_temp_all = cat("seasonal_temp_at_horizon")
    median_sal_all = cat("median_salinity_at_horizon")
    departure_all = cat("seasonal_departure_climatology")
    seasonal_chla_all = cat("seasonal_chla_at_horizon")
    seasonal_tn_all = cat("seasonal_tn_at_horizon")
    seasonal_tp_all = cat("seasonal_tp_at_horizon")
    harmonic_chla_all = cat("harmonic_chla_baseline")
    monod_scale_all = cat("monod_site_scale")

    # phys_params_pooled (Kn/Kp/Tref/a) is needed here already when
    # --chla-target vs_monod (to build chla_monod_baseline before the scaler
    # fit below), so it is computed earlier than the train_pistnn call that
    # also consumes it further down.
    _load_fn = (lambda lk: D.load_pool_site_v3(POOL_DIR, lk)) if pool_mode else (lambda lk: D.load_lake_v3(dd, lk))
    phys_params_pooled = D.get_phys_dict(pd.concat([_load_fn(lk) for lk in lakes
                                                      if _load_fn(lk) is not None],
                                                     ignore_index=True, sort=False))

    sG = Scaler().fit(X_all.reshape(-1, X_all.shape[-1])[~np.isnan(X_all.reshape(-1, X_all.shape[-1])).any(1)])
    # NaNs already handled: DecayInput consumes raw X with NaN->0 upstream; scaling is applied only
    # to the RAW dynamic channels the decay module reads BEFORE the model (matching v2's practice of
    # scaling GRU_COLS). We scale X in-place (NaN->0 first, matching v2's zero-fill-then-scale order).
    X_all_f = np.nan_to_num(X_all, nan=0.0)
    flat = X_all_f.reshape(-1, X_all_f.shape[-1])
    real_rows = None
    if msaug_on:
        # --msaug: scalers see real windows only (decision 5)
        real_rows = np.concatenate([np.full(w["X"].shape[0], not w.get("synthetic", False)) for w in all_w])
        sG = Scaler().fit(X_all_f[real_rows].reshape(-1, X_all_f.shape[-1]))
    else:
        sG = Scaler().fit(flat)
    X_all_s = sG.transform(flat).reshape(X_all_f.shape).astype(np.float32)
    _rr = (lambda a: a[real_rows]) if real_rows is not None else (lambda a: a)

    # --do-target: "absolute" (default) keeps the original log1p-DO scaler
    # path byte-identical. "vs_saturation"/"vs_saturation_seasonal" instead
    # fit the scaler on the SIGNED anomaly DO_raw - do_saturation_baseline
    # (no log1p -- Scaler() directly on the signed value, per plan).
    if args.do_target == "absolute":
        y_do_log = np.log1p(np.clip(y_do_all, 0, None))
        sy_do = fit_target_scaler(_rr(y_do_log), _rr(m_do_all))
        y_do_log_s = sy_do.transform(y_do_log.reshape(-1, 1)).reshape(y_do_log.shape).astype(np.float32)
        do_sat_baseline_all = np.zeros_like(y_do_all, dtype=np.float32)
    else:
        do_sat_baseline_all = compute_do_saturation_baseline(
            args.do_target,
            torch.from_numpy(seasonal_temp_all).float(),
            torch.from_numpy(median_sal_all).float(),
            torch.from_numpy(departure_all).float()).numpy().astype(np.float32)
        y_do_anomaly = y_do_all - do_sat_baseline_all
        sy_do = fit_target_scaler(_rr(y_do_anomaly), _rr(m_do_all))
        y_do_log_s = sy_do.transform(y_do_anomaly.reshape(-1, 1)).reshape(y_do_anomaly.shape).astype(np.float32)
    # --chla-target: "absolute" (default) keeps the original log1p-Chla
    # scaler path byte-identical. "vs_seasonal"/"vs_monod"/"vs_seasonal_
    # harmonic"/"vs_monod_scaled" instead fit the scaler on the SIGNED
    # anomaly Chla_raw - chla_baseline (no log1p), mirroring the --do-target
    # branch above. No-op when --chla off (the chla head doesn't exist, so
    # this scaler/baseline is unused downstream).
    if args.chla_target == "absolute":
        y_chla_log = np.log1p(np.clip(y_chla_all, 0, None))
        sy_chla = fit_target_scaler(_rr(y_chla_log), _rr(m_chla_all))
        y_chla_log_s = sy_chla.transform(y_chla_log.reshape(-1, 1)).reshape(y_chla_log.shape).astype(np.float32)
        chla_baseline_all = np.zeros_like(y_chla_all, dtype=np.float32)
    else:
        chla_baseline_all = compute_chla_baseline(
            args.chla_target,
            torch.from_numpy(seasonal_chla_all).float(),
            torch.from_numpy(seasonal_tn_all).float(),
            torch.from_numpy(seasonal_tp_all).float(),
            torch.from_numpy(seasonal_temp_all).float(),
            phys_params_pooled,
            harmonic_chla_baseline=torch.from_numpy(harmonic_chla_all).float(),
            monod_site_scale=torch.from_numpy(monod_scale_all).float()).numpy().astype(np.float32)
        y_chla_anomaly = y_chla_all - chla_baseline_all
        sy_chla = fit_target_scaler(_rr(y_chla_anomaly), _rr(m_chla_all))
        y_chla_log_s = sy_chla.transform(y_chla_anomaly.reshape(-1, 1)).reshape(y_chla_anomaly.shape).astype(np.float32)

    cond_vecs = None
    if args.cond in ("global_cond", "archetype", "archetype_input"):
        cond_list = []
        for w in all_w:
            if args.cond in ("archetype", "archetype_input"):
                cv = D.cond_vector_for_site_archetype(desc_df, w["lake_id"], cond_stats, morph_stats)
            else:
                cv = D.cond_vector_for_site(desc_df, w["lake_id"], cond_stats)
            cond_list.append(np.tile(cv[None, None, :], (w["X"].shape[0], 1, 1)))
        cond_vecs = np.concatenate(cond_list, axis=0).astype(np.float32)

    edge_feats = D.build_edge_features_haversine(["SITE0"])  # S=1, trivial self-loop for pretrain

    packed = {"X": X_all_s, "M": M_all, "dt": dt_all, "clim": clim_all, "day_sin": sin_all, "day_cos": cos_all,
              "station_mask": mask_all, "y_do_log_s": y_do_log_s, "m_do": m_do_all,
              "y_chla_log_s": y_chla_log_s, "m_chla": m_chla_all,
              "phys_T": phys_T_all, "phys_TN": phys_TN_all, "phys_TP": phys_TP_all, "phys_S": phys_S_all,
              "m_T": m_T_all, "m_TN": m_TN_all, "m_TP": m_TP_all,
              "do_last_obs": last_all, "do_last_mask": last_mask_all,
              "do_saturation_baseline": do_sat_baseline_all, "chla_baseline": chla_baseline_all}
    tensors = to_tensors(packed, edge_dim=2)
    cond_t = torch.from_numpy(cond_vecs).float() if cond_vecs is not None else None
    raf_ctx_t = raf_msk_t = None
    if raf_mode != "off":
        raf_ctx_t, raf_msk_t = _scale_raf(cat("raf_context"), cat("raf_mask"), sG)

    # `--spatial hybridgraph` (additive, reviewer Point 3): build the
    # PRETRAIN roster -- source pool sites ONLY, no target (leakage rule,
    # handoff-plan.md decision 8). node_feats/A_phys/A_sim/roster_index are
    # returned in this function's dict so finetune_and_evaluate can extend
    # the SAME roster with one target's node(s) later. See
    # data.build_roster_node_features/build_roster_adjacency and
    # model.HybridGraphContext.
    graph_roster = None
    node_idx_all = graph_sin_all = graph_cos_all = None
    if args.spatial == "hybridgraph":
        graph_site_ids = [w["lake_id"] for w in all_w]
        geo_harm_raw = np.zeros((len(graph_site_ids), len(D.NODE_GEO_COLS) + len(D.NODE_HARMONIC_COLS)),
                                 dtype=np.float32)
        geo_harm_raw[:] = np.nan
        for i, sid in enumerate(graph_site_ids):
            row = desc_df.loc[sid] if sid in desc_df.index else None
            lat = float(row["lat"]) if (row is not None and "lat" in desc_df.columns and pd.notna(row.get("lat"))) else None
            lon = float(row["lon"]) if (row is not None and "lon" in desc_df.columns and pd.notna(row.get("lon"))) else None
            geo_harm_raw[i, 0] = D.coast_distance_km_proxy(lat, lon)
            geo_harm_raw[i, 1] = D.climate_zone_proxy(lat)
            harm = D.fit_node_harmonic_features(site_panels_for_graph[sid], D.DYN_COLS, 0.9,
                                                 site_panels_for_graph[sid]["stations"])
            geo_harm_raw[i, 2:] = harm[0]  # S=1 pool panel -> one row
        source_mask = np.ones(len(graph_site_ids), dtype=bool)  # every pretrain node IS source
        geo_harm_stats = D.fit_roster_geo_harmonic_stats(geo_harm_raw, source_mask)
        node_feats_np = D.build_roster_node_features(desc_df, graph_site_ids, cond_stats, morph_stats,
                                                      geo_harm_raw, geo_harm_stats)
        # Round-2 fix (archetype-restricted kNN, HYBRIDGRAPH_CLAIM_VERDICT_
        # 2026-09-09.md addendum): archetype per pool node, the SAME lookup
        # --cond archetype uses for the FiLM one-hot (desc_df's own
        # body_type column -- unaffected/untouched otherwise).
        archetype_of_node = []
        for sid in graph_site_ids:
            row = desc_df.loc[sid] if sid in desc_df.index else None
            bt = row["body_type"] if (row is not None and "body_type" in desc_df.columns) else None
            archetype_of_node.append(D.body_type_to_archetype(bt))
        sim_mask = D.sim_feature_index()
        valid_mask_np = D.build_roster_valid_mask(desc_df, graph_site_ids, cond_stats, morph_stats, geo_harm_raw)
        # A_phys: pool sites are each their own single-station "source" (no
        # cross-site physical edges known between unrelated pool lakes/
        # reserves) -- phys_edge_lookup=None -> A_phys all-zero, A_sim (kNN
        # similarity, k=3, symmetrized, masked cosine + archetype-restricted
        # cross-source candidates -- round-2 fix) carries every node's
        # neighbours. graph_site_ids doubles as source_of_node here: every
        # pool site id is unique, so it is already its own trivial
        # single-node "source" -- the cross-source restriction is
        # automatically satisfied for every pair.
        A_phys_np, A_sim_np = D.build_roster_adjacency(node_feats_np, graph_site_ids, phys_edge_lookup=None, k=3,
                                                        archetype_of_node=archetype_of_node,
                                                        sim_mask=sim_mask, valid_mask=valid_mask_np)
        roster_index = {sid: i for i, sid in enumerate(graph_site_ids)}
        node_idx_all = np.array([roster_index[w["lake_id"]] for w in all_w for _ in range(w["X"].shape[0])],
                                 dtype=np.int64)
        graph_sin_all = sin_all[:, 0, -1].astype(np.float32)   # S=1 pool windows: station 0, last lookback day
        graph_cos_all = cos_all[:, 0, -1].astype(np.float32)
        graph_roster = {"site_ids": graph_site_ids, "roster_index": roster_index,
                         "node_feats": node_feats_np, "A_phys": A_phys_np, "A_sim": A_sim_np,
                         "geo_harm_stats": geo_harm_stats, "valid_mask": valid_mask_np,
                         "archetype_of_node": archetype_of_node}
        max_degree = int(A_sim_np.sum(axis=1).max()) if len(graph_site_ids) else 0
        print(f"{log_prefix}[hybridgraph] pretrain roster: N={len(graph_site_ids)} nodes "
              f"(source pool only, no target -- leakage rule) k=3 max_degree={max_degree} "
              f"F={node_feats_np.shape[1]} (ARCHETYPE_COND_DIM={D.ARCHETYPE_COND_DIM} + "
              f"geo/harmonic={node_feats_np.shape[1] - D.ARCHETYPE_COND_DIM})")

    # Early-stop validation split: random val_frac slice of the pooled
    # window pool (no chronological meaning across concatenated lakes).
    # --no-early-stop -> val_frac forced to 0 -> pool_val_split returns
    # everything as train, val empty -- byte-identical to pre-early-
    # stopping pretrain (tensors used whole, nothing held out).
    n_pool = tensors[0].shape[0]
    eff_val_frac = args.val_frac if args.early_stop else 0.0
    tr_idx, va_idx = pool_val_split(n_pool, eff_val_frac, args.seed)
    train_tensors = tuple(t[tr_idx] for t in tensors)
    train_cond_t = cond_t[tr_idx] if cond_t is not None else None
    val_tensors = tuple(t[va_idx] for t in tensors) if len(va_idx) > 0 else None
    val_cond_t = cond_t[va_idx] if (cond_t is not None and len(va_idx) > 0) else None
    train_raf_ctx = train_raf_msk = val_raf_ctx = val_raf_msk = None
    if raf_ctx_t is not None:
        train_raf_ctx = raf_ctx_t[tr_idx]; train_raf_msk = raf_msk_t[tr_idx]
        if len(va_idx) > 0:
            val_raf_ctx = raf_ctx_t[va_idx]; val_raf_msk = raf_msk_t[va_idx]
    train_node_idx_t = train_gsin_t = train_gcos_t = val_node_idx_t = val_gsin_t = val_gcos_t = None
    if node_idx_all is not None:
        node_idx_t_full = torch.from_numpy(node_idx_all).long()
        gsin_t_full = torch.from_numpy(graph_sin_all).float()
        gcos_t_full = torch.from_numpy(graph_cos_all).float()
        train_node_idx_t = node_idx_t_full[tr_idx]; train_gsin_t = gsin_t_full[tr_idx]; train_gcos_t = gcos_t_full[tr_idx]
        if len(va_idx) > 0:
            val_node_idx_t = node_idx_t_full[va_idx]; val_gsin_t = gsin_t_full[va_idx]; val_gcos_t = gcos_t_full[va_idx]

    set_seed(args.seed)
    heads = "dual" if args.chla == "on" else "do_only"
    epochs_p1 = args.max_epochs_p1 if args.early_stop else args.epochs_p1
    do_multistation = pool_mode and getattr(args, "pool_multistation", False) and args.spatial != "off"

    # --pool-multistation (additive, flag-guarded): JOINT training. ONE
    # model (spatial=args.spatial, ACTIVE), ONE optimizer, ONE loop, in
    # which the S=1 pool group AND each NERRS reserve's S>1 group are
    # trained TOGETHER as per-group minibatches (see train_pistnn_multigroup
    # above; design = per-group batches in one loop, no padding). This
    # REPLACES the old decoupled "train S=1 pooled model, then continue on
    # each reserve, then merge state_dicts" pass. Flag-off path below
    # (do_multistation False) is completely untouched -- same model
    # construct + train_pistnn call as before, byte-identical.
    if do_multistation:
        groups = [{
            "name": "pool_S1",
            "edge_feats": torch.from_numpy(edge_feats).float(),
            "phys_params": phys_params_pooled,
            "train": train_tensors,
            "train_cond_t": train_cond_t,
            "val": val_tensors,
            "val_cond_t": val_cond_t,
        }]
        for reserve_name, reserve_ids in NERRS_RESERVES.items():
            ids_here = [sid for sid in reserve_ids if sid in lakes]
            if not ids_here:
                continue
            built = build_nerrs_reserve_panel(POOL_DIR, ids_here, args, log_prefix)
            if built is None:
                print(f"{log_prefix}NERRS reserve {reserve_name}: <2 stations loaded, "
                      f"skipped (no S>1 structure)")
                continue
            panel_r, edge_feats_r, stations_r = built
            w_r = D.make_windows_v3(panel_r, D.LOOKBACK, phorizons, window_mode=args.window, target_mode=getattr(args, 'target_mode', 'point'))
            if w_r is None:
                print(f"{log_prefix}NERRS reserve {reserve_name}: <10 windows, skipped")
                continue
            phys_params_r = D.get_phys_dict(
                pd.concat([D.load_pool_site_v3(POOL_DIR, sid) for sid in ids_here
                           if D.load_pool_site_v3(POOL_DIR, sid) is not None],
                          ignore_index=True, sort=False))

            X_r_f = np.nan_to_num(w_r["X"], nan=0.0)
            # Apply the S=1 pool's ALREADY-FITTED scaler (sG) to the reserve
            # group -- fit ONLY on the pool (no leakage of reserve stats into
            # the pool fit), consistent scale across every group.
            X_r_s = sG.transform(X_r_f.reshape(-1, X_r_f.shape[-1])).reshape(X_r_f.shape).astype(np.float32)

            if args.do_target == "absolute":
                y_do_log_r = np.log1p(np.clip(w_r["y_do"], 0, None))
                y_do_log_s_r = sy_do.transform(y_do_log_r.reshape(-1, 1)).reshape(y_do_log_r.shape).astype(np.float32)
                do_sat_baseline_r = np.zeros_like(w_r["y_do"], dtype=np.float32)
            else:
                do_sat_baseline_r = compute_do_saturation_baseline(
                    args.do_target,
                    torch.from_numpy(w_r["seasonal_temp_at_horizon"]).float(),
                    torch.from_numpy(w_r["median_salinity_at_horizon"]).float(),
                    torch.from_numpy(w_r["seasonal_departure_climatology"]).float()).numpy().astype(np.float32)
                y_do_anomaly_r = w_r["y_do"] - do_sat_baseline_r
                y_do_log_s_r = sy_do.transform(y_do_anomaly_r.reshape(-1, 1)).reshape(y_do_anomaly_r.shape).astype(np.float32)
            if args.chla_target == "absolute":
                y_chla_log_r = np.log1p(np.clip(w_r["y_chla"], 0, None))
                y_chla_log_s_r = sy_chla.transform(y_chla_log_r.reshape(-1, 1)).reshape(y_chla_log_r.shape).astype(np.float32)
                chla_baseline_r = np.zeros_like(w_r["y_chla"], dtype=np.float32)
            else:
                chla_baseline_r = compute_chla_baseline(
                    args.chla_target,
                    torch.from_numpy(w_r["seasonal_chla_at_horizon"]).float(),
                    torch.from_numpy(w_r["seasonal_tn_at_horizon"]).float(),
                    torch.from_numpy(w_r["seasonal_tp_at_horizon"]).float(),
                    torch.from_numpy(w_r["seasonal_temp_at_horizon"]).float(),
                    phys_params_r).numpy().astype(np.float32)
                y_chla_anomaly_r = w_r["y_chla"] - chla_baseline_r
                y_chla_log_s_r = sy_chla.transform(y_chla_anomaly_r.reshape(-1, 1)).reshape(y_chla_anomaly_r.shape).astype(np.float32)

            cond_t_r = None
            if args.cond in ("global_cond", "archetype", "archetype_input"):
                # Per-station cond vector (each reserve station is its own
                # site_id/row in desc_df, same as the S=1 pool loop above --
                # NOT one vector broadcast across all stations).
                stat_to_sid = {sid.replace("nerrs_", ""): sid for sid in ids_here}
                if args.cond in ("archetype", "archetype_input"):
                    cond_per_station = np.stack(
                        [D.cond_vector_for_site_archetype(desc_df, stat_to_sid.get(s, s), cond_stats, morph_stats)
                         for s in stations_r], axis=0).astype(np.float32)  # [S, cond_dim]
                else:
                    cond_per_station = np.stack(
                        [D.cond_vector_for_site(desc_df, stat_to_sid.get(s, s), cond_stats) for s in stations_r],
                        axis=0).astype(np.float32)  # [S, cond_dim]
                cond_arr_r = np.tile(cond_per_station[None, :, :], (w_r["X"].shape[0], 1, 1)).astype(np.float32)
                cond_t_r = torch.from_numpy(cond_arr_r).float()

            packed_r = {"X": X_r_s, "M": w_r["M"], "dt": w_r["dt"], "clim": w_r["clim"],
                        "day_sin": w_r["day_sin"], "day_cos": w_r["day_cos"], "station_mask": w_r["station_mask"],
                        "y_do_log_s": y_do_log_s_r, "m_do": w_r["m_do"],
                        "y_chla_log_s": y_chla_log_s_r, "m_chla": w_r["m_chla"],
                        "phys_T": w_r["phys_T"], "phys_TN": w_r["phys_TN"], "phys_TP": w_r["phys_TP"],
                        "phys_S": w_r["phys_S"], "m_T": w_r["m_T"], "m_TN": w_r["m_TN"], "m_TP": w_r["m_TP"],
                        "do_last_obs": w_r["do_last_obs"], "do_last_mask": w_r["do_last_mask"],
                        "do_saturation_baseline": do_sat_baseline_r, "chla_baseline": chla_baseline_r}
            tensors_r = to_tensors(packed_r, edge_dim=2)
            n_r = tensors_r[0].shape[0]
            eff_val_frac_r = args.val_frac if args.early_stop else 0.0
            tr_idx_r, va_idx_r = pool_val_split(n_r, eff_val_frac_r, args.seed)
            train_tensors_r = tuple(t[tr_idx_r] for t in tensors_r)
            train_cond_t_r = cond_t_r[tr_idx_r] if cond_t_r is not None else None
            val_tensors_r = tuple(t[va_idx_r] for t in tensors_r) if len(va_idx_r) > 0 else None
            val_cond_t_r = cond_t_r[va_idx_r] if (cond_t_r is not None and len(va_idx_r) > 0) else None

            groups.append({
                "name": f"NERRS_{reserve_name}",
                "edge_feats": torch.from_numpy(edge_feats_r).float(),
                "phys_params": phys_params_r,
                "train": train_tensors_r,
                "train_cond_t": train_cond_t_r,
                "val": val_tensors_r,
                "val_cond_t": val_cond_t_r,
            })

        # ONE model, spatial ACTIVE (args.spatial), covering every group.
        # body_type="estuary" matches the reserve groups' geometry (the
        # spatial op's body_type only changes which edge channels it reads
        # -- e.g. direction dropped for tidal estuaries -- and is harmless
        # at S=1, where PhysAdvectiveDiffusion is exact identity regardless
        # of body_type, see test_phys_arm/test_pool_multistation_panel).
        model = PISTNN_ST_v3(n_dyn_channels=D.N_DYN,
                              cond_dim=(D.ARCHETYPE_COND_DIM if args.cond in ("archetype", "archetype_input") else D.COND_DIM),
                              edge_dim=2, spatial=args.spatial,
                              use_film=(args.cond in ("global_cond", "archetype")), cond_as_input=(args.cond == "archetype_input"), heads=heads,
                              n_horizons=len(phorizons), dt_cap=args.dt_cap, body_type="estuary",
                          hidden=getattr(args, 'hidden', 64), n_gru_layers=getattr(args, 'n_gru_layers', 2), dropout=getattr(args, 'dropout', 0.0),
                          raf_mode=getattr(args, 'raf', 'off'),
                          encoder_type=getattr(args, 'encoder', 'gru'), patch_size=getattr(args, 'patch_size', 7), persist_skip=(getattr(args, 'persist_skip', 'off') == 'on'), input_mode=('interp' if getattr(args, 'missing', 'd9') == 'interp' else 'd9'))
        model.set_gate_frozen(len(groups) <= 1)
        model, viol_hist, lam_hist, stop_info = train_pistnn_multigroup(
            model, groups, sy_do, sy_chla, epochs_p1, LR_PRETRAIN, phase=1,
            lambda_mode=args.lam, chla_mode=args.chla, log_prefix=log_prefix, horizons=phorizons,
            early_stop=args.early_stop, patience=args.patience, seed=args.seed,
            do_target=args.do_target, chla_target=args.chla_target)
        # NOTE: --pool-multistation + --spatial hybridgraph together is NOT
        # implemented (graph_roster stays None) -- see run.py module notes;
        # every other --pool-multistation combination is untouched.
        return {"state_dict": model.state_dict(), "sG": sG, "sy_do": sy_do, "sy_chla": sy_chla,
                "heads": heads, "viol_hist": viol_hist, "lam_hist": lam_hist, "pretrain_horizons": phorizons,
                "stop_info": stop_info, "graph_roster": None, "retrieval_archive": retrieval_archive}

    # `--spatial hybridgraph` (additive, reviewer Point 3): UNLIKE every
    # other spatial arm, hybridgraph is a CONTEXT module (feeds FiLM), not
    # an S-dimension coupling operator, and the whole point of this design
    # (handoff-plan.md) is that it trains AT PRETRAINING -- every source-
    # pool node has kNN similarity neighbours there, unlike the S=1
    # per-source panels that starved every other spatial arm of gradient.
    # So D4's "phase 1 has no spatial structure" is deliberately NOT
    # applied to this one arm; every other value of --spatial still forces
    # spatial="off" below, byte-identical to before.
    pretrain_spatial = "hybridgraph" if args.spatial == "hybridgraph" else "off"
    model = PISTNN_ST_v3(n_dyn_channels=D.N_DYN,
                          cond_dim=(D.ARCHETYPE_COND_DIM if args.cond in ("archetype", "archetype_input") else D.COND_DIM),
                          edge_dim=2, spatial=pretrain_spatial,
                          use_film=(args.cond in ("global_cond", "archetype")), cond_as_input=(args.cond == "archetype_input"), heads=heads,
                          n_horizons=len(phorizons), dt_cap=args.dt_cap,
                          graph_node_features=(graph_roster["node_feats"].shape[1] if graph_roster else 1),
                          graph_ctx_init=args.graph_ctx_init, graph_ctx_norm=args.graph_ctx_norm,
                          hidden=getattr(args, 'hidden', 64), n_gru_layers=getattr(args, 'n_gru_layers', 2), dropout=getattr(args, 'dropout', 0.0),
                          raf_mode=getattr(args, 'raf', 'off'),
                          encoder_type=getattr(args, 'encoder', 'gru'), patch_size=getattr(args, 'patch_size', 7), persist_skip=(getattr(args, 'persist_skip', 'off') == 'on'), input_mode=('interp' if getattr(args, 'missing', 'd9') == 'interp' else 'd9'))
    # Phase 1 has NO spatial structure by design (D4: "Phase 1 learns the
    # temporal, site-agnostic process") -- spatial is always off in pretrain
    # regardless of --spatial, which governs phase 2 only. This already
    # satisfies F1(a) (D10 follow-up): with spatial="off" there is no
    # StationAttentionGated module at all (model.attn is None), so
    # pretraining is structurally, unconditionally spatial-free -- no gate
    # parameter exists to freeze. (hybridgraph is the one documented
    # exception, see comment above.)
    # (phys_params_pooled/_load_fn computed earlier, alongside the chla
    # baseline -- reused here unchanged.)
    if graph_roster is not None:
        model.graph.set_roster(torch.from_numpy(graph_roster["node_feats"]).float(),
                                torch.from_numpy(graph_roster["A_phys"]).float(),
                                torch.from_numpy(graph_roster["A_sim"]).float())
        alpha_val = torch.sigmoid(model.graph.alpha).item()
        print(f"{log_prefix}[hybridgraph] alpha(sigmoid)={alpha_val:.4f}  "
              f"N={model.graph.n_nodes}  k=3  d_ctx={model.graph.d_ctx}")
    model, viol_hist, lam_hist, stop_info = train_pistnn(
        model, train_tensors, torch.from_numpy(edge_feats).float(), sy_do, sy_chla, phys_params_pooled,
        epochs_p1, LR_PRETRAIN, phase=1, cond_t=train_cond_t, lambda_mode=args.lam, chla_mode=args.chla,
        log_prefix=log_prefix, horizons=phorizons,
        val_batch=val_tensors, val_cond_t=val_cond_t, early_stop=args.early_stop, patience=args.patience,
        do_target=args.do_target, chla_target=args.chla_target,
        node_idx_t=train_node_idx_t, graph_day_sin_t=train_gsin_t, graph_day_cos_t=train_gcos_t,
        val_node_idx=val_node_idx_t, val_graph_day_sin=val_gsin_t, val_graph_day_cos=val_gcos_t,
        raf_context_t=train_raf_ctx, raf_mask_t=train_raf_msk,
        val_raf_context=val_raf_ctx, val_raf_mask=val_raf_msk)

    if graph_roster is not None:
        alpha_val = torch.sigmoid(model.graph.alpha).item()
        _cs = getattr(model.graph, "ctx_scale", None)
        _cs_txt = f"  post-train ctx_scale={float(_cs.item()):.4f}" if _cs is not None else ""
        print(f"{log_prefix}[hybridgraph] post-train alpha(sigmoid)={alpha_val:.4f}{_cs_txt}")

    out = {"state_dict": model.state_dict(), "sG": sG, "sy_do": sy_do, "sy_chla": sy_chla,
           "heads": heads, "viol_hist": viol_hist, "lam_hist": lam_hist, "pretrain_horizons": phorizons,
           "stop_info": stop_info, "graph_roster": graph_roster, "retrieval_archive": retrieval_archive}
    return out


# ---------------------------------------------------------------------
# Phase 2: fine-tune per target
# ---------------------------------------------------------------------
_TA_CACHE = {}   # --target-aug: pool cell fits, computed once per run


def _target_aug_cell_fits(desc_df, log_prefix):
    """HAR-aug cell fits (haraug.fit_cells) from every pool site's harmonized file under POOL_DIR; cached."""
    key = str(POOL_DIR)
    if key not in _TA_CACHE:
        import haraug as HA
        ids, pmap = D.load_pool_roster(POOL_DIR)
        site_z, cell_of = {}, {}
        for sid in ids:
            df = D.load_pool_site_v3(POOL_DIR, sid)
            if df is None:
                continue
            bt = str(desc_df.loc[sid, "body_type"]).lower() if sid in desc_df.index else ""
            a = HA.anomaly(df, bt == "estuary")
            if a is not None:
                site_z[sid], cell_of[sid] = a["z"], pmap.get(sid, "unknown")
        _TA_CACHE[key] = HA.fit_cells(site_z, cell_of, log=lambda m: print(f"{log_prefix}{m.strip()}"))
    return _TA_CACHE[key]


def _target_aug_fit(name, df, station_col, args, desc_df, dd):
    """--target-aug step 1: per-station HAR parameters from TRAIN rows only (datetime < the --sat-cap cut), on the df
    AFTER --target-keep / --target-history-days / --zero-shot. Returns dict(cut, fits, skeys, tp, body, cells)."""
    import haraug as HA
    pre = f"  [target-aug {name}] "
    cut = df["datetime"].max() - pd.Timedelta(days=args.test_days + D.LOOKBACK + max(args.horizons_list))
    fits = _target_aug_cell_fits(desc_df, pre)
    skeys = df[station_col].astype(str) if station_col else pd.Series("SITE0", index=df.index)
    stations = sorted(skeys.unique())
    body = resolve_body_type(name, stations, desc_df)
    if body is None and (Path(dd) / "site_descriptors_v3.csv").exists():
        body = resolve_body_type(name, stations, D.load_site_descriptors(Path(dd) / "site_descriptors_v3.csv"))
    if body is None and name in TARGET_BODY_FALLBACK:
        body = TARGET_BODY_FALLBACK[name]
        print(f"{pre}{name} has no row in site_descriptors_v3; body type '{body}' from TARGET_BODY_FALLBACK, so the "
              f"synthetic dynamics come from the {body} cells of the pool")
    tp = {}
    for st in stations:
        rows = df[(skeys == st).to_numpy() & (df["datetime"] < cut).to_numpy()]
        tp[st] = HA.target_params(rows, body == "estuary", fits, body_type=body,
                                  log=lambda m: print(f"{pre}{m.strip()}"), label=f"{name}/{st}")
    return dict(cut=cut, fits=fits, skeys=skeys, tp=tp, body=body)


def _target_aug_windows(name, df, station_col, ta, args, clim_frac, phys_params, sG, sy_do, sy_chla, edge_dim,
                        real_dates, train_idx, stations):
    """--target-aug step 2: K synthetic copies of the target frame (DO on days < cut replaced by re-dressed HAR
    simulations, NaN on later days; dates / temperature / other channels unchanged), windowed with the same code as the
    real frame, scaled with the REAL scalers, restricted to windows anchored on or before the last real train window.
    Returns (tuple of tensors like to_tensors, n windows)."""
    import haraug as HA
    rng = np.random.default_rng(args.seed + 86028121)
    last_tr = real_dates.values[train_idx[-1]]
    cutoff = (real_dates.max() - pd.Timedelta(days=args.test_days)).to_datetime64()
    parts = []
    for k in range(args.target_aug):
        do = np.full(len(df), np.nan)
        for st, tp in ta["tp"].items():
            if tp is None:
                continue
            m = (ta["skeys"] == st).to_numpy()
            do[m] = HA.synth_target_do(df[m], tp, ta["fits"], ta["cut"], rng)
        dfc = df.copy()
        dfc["do"] = do
        panel_c = D.build_station_panel_v3(dfc, station_col, train_frac=clim_frac, impute=args.impute)
        if args.missing == "ffill":
            panel_c = D.panel_to_ffill_compat(panel_c)
        w_c = D.make_windows_v3(panel_c, D.LOOKBACK, args.horizons_list, window_mode=args.window,
                                target_mode=getattr(args, 'target_mode', 'point'), phys_params=phys_params)
        if w_c is None:
            continue
        assert w_c["stations"] == stations, (w_c["stations"], stations)
        n_keep = int(np.searchsorted(pd.DatetimeIndex(w_c["dates"]).values, last_tr, side="right"))
        if n_keep == 0:
            continue
        embargo_targets(w_c, args.horizons_list, n_keep, cutoff)   # same rule as apply_test_period
        sl = slice(0, n_keep)
        Xf = np.nan_to_num(w_c["X"][sl], nan=0.0)
        Xs = sG.transform(Xf.reshape(-1, Xf.shape[-1])).reshape(Xf.shape).astype(np.float32)
        y_do = w_c["y_do"][sl]
        if args.do_target == "absolute":
            y_log = np.log1p(np.clip(y_do, 0, None))
            y_do_s = sy_do.transform(y_log.reshape(-1, 1)).reshape(y_log.shape).astype(np.float32)
            do_base = np.zeros_like(y_do, dtype=np.float32)
        else:
            do_base = compute_do_saturation_baseline(
                args.do_target, torch.from_numpy(w_c["seasonal_temp_at_horizon"][sl]).float(),
                torch.from_numpy(w_c["median_salinity_at_horizon"][sl]).float(),
                torch.from_numpy(w_c["seasonal_departure_climatology"][sl]).float()).numpy().astype(np.float32)
            y_an = y_do - do_base
            y_do_s = sy_do.transform(y_an.reshape(-1, 1)).reshape(y_an.shape).astype(np.float32)
        y_chla = w_c["y_chla"][sl]
        if args.chla_target == "absolute":
            yc_log = np.log1p(np.clip(y_chla, 0, None))
            y_chla_s = sy_chla.transform(yc_log.reshape(-1, 1)).reshape(yc_log.shape).astype(np.float32)
            chla_base = np.zeros_like(y_chla, dtype=np.float32)
        else:
            chla_base = compute_chla_baseline(
                args.chla_target, torch.from_numpy(w_c["seasonal_chla_at_horizon"][sl]).float(),
                torch.from_numpy(w_c["seasonal_tn_at_horizon"][sl]).float(),
                torch.from_numpy(w_c["seasonal_tp_at_horizon"][sl]).float(),
                torch.from_numpy(w_c["seasonal_temp_at_horizon"][sl]).float(), phys_params,
                harmonic_chla_baseline=torch.from_numpy(w_c["harmonic_chla_baseline"][sl]).float(),
                monod_site_scale=torch.from_numpy(w_c["monod_site_scale"][sl]).float()).numpy().astype(np.float32)
            yc_an = y_chla - chla_base
            y_chla_s = sy_chla.transform(yc_an.reshape(-1, 1)).reshape(yc_an.shape).astype(np.float32)
        packed = {key: w_c[key][sl] for key in ("M", "dt", "clim", "day_sin", "day_cos", "station_mask", "m_do", "m_chla",
                                                  "phys_T", "phys_TN", "phys_TP", "phys_S", "m_T", "m_TN", "m_TP",
                                                  "do_last_obs", "do_last_mask")}
        packed.update({"X": Xs, "y_do_log_s": y_do_s, "y_chla_log_s": y_chla_s,
                       "do_saturation_baseline": do_base, "chla_baseline": chla_base})
        parts.append(to_tensors(packed, edge_dim))
    if not parts:
        return None, 0
    cat = tuple(torch.cat([p_[i] for p_ in parts], 0) for i in range(len(parts[0])))
    return cat, int(cat[0].shape[0])


def _restrict_target_stations(name, df, station_col, ids, args):
    """--target-stations: keep only the listed stations of a target (ids compared without leading zeros), and say which
    ones are scored in the test year (the last --test-days days) and why a station is input-only."""
    norm = lambda x: str(x).strip().lstrip("0")
    want = [norm(i) for i in ids]
    have = {norm(x) for x in df[station_col].astype(str)}
    missing = [i for i in want if i not in have]
    if missing:
        raise SystemExit(f"--target-stations {name}: stations {missing} not in the panel (have {sorted(have)})")
    df = df[df[station_col].astype(str).map(norm).isin(want)].reset_index(drop=True)
    test_days = getattr(args, "test_days", 0)
    last = df["datetime"].max()
    cut = last - pd.Timedelta(days=test_days)
    print(f"  [target-stations] {name}: this run uses {len(want)} stations ({', '.join(want)}); "
          f"the other stations of the panel are dropped before windowing.")
    scored = []
    for st in want:
        d = df[df[station_col].astype(str).map(norm) == st]
        do = d[d["do"].notna()]
        n_te = int((do["datetime"] > cut).sum())
        if n_te:
            scored.append(st)
            print(f"  [target-stations] {name} {st}: {len(do)} DO days in total, {n_te} in the test year "
                  f"(last {test_days} d of the panel, {cut.date()} to {last.date()}) -> scored.")
        else:
            why = (f"its last DO reading is {do['datetime'].max().date()}, before the test year starts ({cut.date()})"
                   if len(do) else "it has no DO readings")
            print(f"  [target-stations] {name} {st}: {len(do)} DO days in total, 0 in the test year -> NOT scored "
                  f"(input only): {why}.")
    print(f"  [target-stations] {name}: {len(scored)} of {len(want)} stations are scored ({', '.join(scored) or 'none'}); "
          f"every scored number below is the pooled score over those {len(scored)} stations.")
    return df


def _print_target_summary(name, rows):
    """End-of-target table (only with --target-stations): per horizon, model vs persistence on the same cells."""
    print(f"  [summary] {name}: DO test-year scores, pooled over scored stations (R2 = NSE; persistence = last real DO in the lookback, "
          f"scored on the cells where it exists).")
    print(f"  [summary] {'H':>4} {'N cells':>8} {'RMSE mg/L':>10} {'R2=NSE':>8} {'KGE':>8} | {'N pers':>7} {'pers RMSE':>10} {'pers R2':>8} {'model R2 same':>14}")
    beats = []
    for H, r in rows.items():
        print(f"  [summary] {H:>4} {r['N']:>8} {r['rmse']:>10.4f} {r['r2']:>8.4f} {r['kge']:>8.4f} | "
              f"{r.get('Np', 0):>7} {r.get('rmse_p', float('nan')):>10.4f} {r.get('r2_p', float('nan')):>8.4f} {r.get('r2_m', float('nan')):>14.4f}")
        if 'rmse_p' in r:
            beats.append((H, r['r2_m'] > r['r2_p']))
    if beats:
        wins = [H for H, b in beats if b]
        print(f"  [summary] {name}: the model beats persistence (R2 on the same cells) at {len(wins)} of {len(beats)} horizons"
              f"{' (H=' + ','.join(map(str, wins)) + ')' if wins else ''}.")


def finetune_and_evaluate(dd, base, args, target_names, desc_df, cond_stats, ohio_drain_stats=None,
                           bucket_lib=None, morph_stats=None):
    rows = []
    window_notes = []  # B2 round-2 fix 3: per-target obs-tolerance, for the results-CSV header
    for name in target_names:
        loader = TARGET_LOADERS.get(name)
        if loader is None:
            print(f"  [finetune] {name}: no loader, skipped"); continue
        df, station_col, kind = loader(dd)
        if name in TARGET_STATIONS:
            df = _restrict_target_stations(name, df, station_col, TARGET_STATIONS[name], args)
        t_start = TARGET_START.get(name)
        if t_start is not None:
            df = df[df["datetime"] >= pd.Timestamp(t_start, tz=df["datetime"].dt.tz)].reset_index(drop=True)
            print(f"  [finetune] {name}: --target-start {t_start}, {len(df)} rows kept")
        test_days = getattr(args, "test_days", 0)
        if (ZERO_SHOT or TARGET_HISTORY_DAYS is not None) and test_days <= 0:
            raise SystemExit("--zero-shot / --target-history-days need --test-days")
        if ZERO_SHOT or TARGET_HISTORY_DAYS is not None:
            zs_first, zs_cutoff = test_period_bounds(df, station_col, args, test_days)
        if TARGET_HISTORY_DAYS is not None:
            n0 = len(df)
            df, h_start = history_keep(df, zs_cutoff, D.LOOKBACK, TARGET_HISTORY_DAYS)
            print(f"  [finetune] {name}: --target-history-days {TARGET_HISTORY_DAYS}: kept rows from "
                  f"{h_start.date()} ({len(df)} of {n0}); DO readings up to the cutoff {zs_cutoff.date()}: "
                  f"{int(df.loc[df['datetime'] <= _as_df_tz(zs_cutoff, df), 'do'].notna().sum())} "
                  f"(first {D.LOOKBACK} d are inputs only)")
        if ZERO_SHOT:
            df, zs_cut, n_hidden = zero_shot_blank(df, zs_first, D.LOOKBACK)
            assert df.loc[df["datetime"] < zs_cut, "do"].notna().sum() == 0
            print(f"  [finetune] {name}: --zero-shot: hid {n_hidden} DO readings before {zs_cut.date()}; "
                  f"0 target DO readings remain before the test inputs")
        if TARGET_KEEP is not None:
            # --target-keep: hide a random share of the target's DO readings, only on days before
            # the test period and its lookback, so test inputs and labels are untouched. Draw depends on seed.
            if test_days <= 0:
                raise SystemExit("--target-keep needs --test-days")
            cut = df["datetime"].max() - pd.Timedelta(days=test_days + D.LOOKBACK + max(args.horizons_list))
            idx = df.index[(df["datetime"] < cut) & df["do"].notna()]
            n_drop = int(round(len(idx) * (1 - TARGET_KEEP)))
            drop = np.random.default_rng(args.seed + 7919).choice(idx, size=n_drop, replace=False)
            df = df.copy()
            df.loc[drop, "do"] = np.nan
            print(f"  [finetune] {name}: --target-keep {TARGET_KEEP}: hid {n_drop} of {len(idx)} DO readings before {cut.date()}")
        if SAT_CAP_Q is not None and ZERO_SHOT:
            # --sat-cap only bounds the fine-tune saturation PENALTY (physics loss); zero-shot never trains
            globals()["SAT_CAP"] = 1.0
            print(f"  [finetune] {name}: --sat-cap {SAT_CAP_Q}: not used (--zero-shot, no fine-tuning); bound x1.0")
        elif SAT_CAP_Q is not None:
            # --sat-cap: productive lakes are supersaturated on real days, so bound the penalty at the
            # target's own train-period DO/DOsat quantile (never below 1). Uses rows before the test cut only.
            if test_days <= 0:
                raise SystemExit("--sat-cap needs --test-days")
            cut = df["datetime"].max() - pd.Timedelta(days=test_days + D.LOOKBACK + max(args.horizons_list))
            tr = df[(df["datetime"] < cut) & df["do"].notna() & df["temp"].notna()]
            ratio = tr["do"].to_numpy() / D.do_sat_np(tr["temp"].to_numpy())
            globals()["SAT_CAP"] = max(1.0, float(np.quantile(ratio, SAT_CAP_Q))) if len(ratio) else 1.0
            print(f"  [finetune] {name}: --sat-cap {SAT_CAP_Q}: DOsat bound x{SAT_CAP:.3f} "
                  f"(from {len(ratio)} train days; {100 * (ratio > 1).mean():.1f}% above DOsat)")
        ta = None
        if args.target_aug > 0:
            # --target-aug (haraug.py): parameters from train rows (< the --sat-cap cut) of the df as it stands now,
            # i.e. after --target-keep / --target-history-days, so hidden DO never reaches the fit
            ta = _target_aug_fit(name, df, station_col, args, desc_df, dd)
        if DIEL_ON or COMP_ON:
            # after --target-keep / --zero-shot / history, so hidden DO never reaches these channels
            tr_end = None
            if COMP_ON:
                if test_days <= 0:
                    raise SystemExit("--components-input needs --test-days")
                _first, _ = test_period_bounds(df, station_col, args, test_days)
                _first = pd.Timestamp(_first)
                _first = _first.tz_localize(None) if _first.tz is not None else _first
                tr_end = _first - pd.Timedelta(days=D.LOOKBACK)  # last day before any test input
            df = add_input_channels(df, name, station_col, train_end=tr_end)
            print(f"  [finetune] {name}: extra input channels "
                  f"{(DIEL_FEATS if DIEL_ON else []) + (COMP_COLS if COMP_ON else [])}"
                  + (f", component harmonics fit on days <= {tr_end.date()}" if COMP_ON else ""))
        clim_frac = 0.9
        if test_days > 0:
            d0, d1 = df["datetime"].min(), df["datetime"].max()
            span = (d1 - d0).days
            clim_frac = max(0.05, (span - test_days - max(args.horizons_list)) / span) if span > 0 else 0.9

        # D8 partition arm (v2's bucket-matching rule): pick the target's
        # bucket via D.get_bucket on its already-column-mapped df (loaders
        # all route through D.parse_datetime/robust_map_v3, so canonical
        # do/temp/tp columns are already present -- same precondition
        # model_v2/run_pretrain_finetune.py's finetune_and_evaluate relies
        # on), then fine-tune from that bucket's pretrained model. No
        # match (bucket had no member lakes in this run, e.g. --smoke's
        # narrowed roster) -> skip this target, exactly like v2's
        # "no bucket model for '{bn}', skipped".
        if args.cond == "partition":
            bn = D.get_bucket(df)
            tgt_base = (bucket_lib or {}).get(bn)
            if tgt_base is None:
                print(f"  [finetune] {name}: no bucket model for '{bn}', skipped"); continue
        else:
            tgt_base = base

        if args.impute == "retrieval":
            # --impute retrieval at finetune time (handoff-plan.md Piece 2):
            # build the RAW target panel first (impute="none" -- needed both
            # as the thing that gets filled and, truncated to its own
            # train-split calendar, as the archive addition), extend a
            # per-target COPY of the pretrain archive with that train-split
            # slice (never the test tail -- leakage rule), then retrieval-
            # fill the raw panel against that extended archive, excluding
            # this target's own site_key from scoring so it can never
            # retrieve itself.
            panel = D.build_station_panel_v3(df, station_col, train_frac=0.9, impute="none")
            T_raw = panel["X"].shape[1]
            cut = int(round(T_raw * 0.9))
            target_train_panel = {"X": panel["X"][:, :cut, :], "M": panel["M"][:, :cut, :],
                                   "stations": panel["stations"]}
            archive_t = {"segments": list((tgt_base.get("retrieval_archive") or {}).get("segments", []))}
            D.extend_retrieval_archive(archive_t, name, target_train_panel, D.DYN_COLS)
            X_imp, impute_log = D.impute_panel_retrieval(panel["X"], panel["M"], panel["dates"],
                                                           archive_t, D.DYN_COLS, k=args.impute_k,
                                                           exclude_site=name)
            panel["X"] = X_imp
            panel["impute_log"] = impute_log
            if impute_log:
                src_counts = Counter(e["source_site"] for e in impute_log)
                print(f"  [finetune] {name}: [impute retrieval] filled {len(impute_log)} windows "
                      f"from sites: {dict(src_counts)}")
            else:
                print(f"  [finetune] {name}: [impute retrieval] no windows filled "
                      f"(no fillable gaps or no scoring candidates)")
        else:
            panel = D.build_station_panel_v3(df, station_col, train_frac=clim_frac, impute=args.impute)
        if args.missing == "ffill":
            panel = D.panel_to_ffill_compat(panel)
        # phys_params (Kn/Kp/Tref/a) computed here, BEFORE make_windows_v3
        # (moved up from its old post-window position below), only so
        # --chla-target vs_monod_scaled can fit this target's per-site
        # monod_site_scale inside make_windows_v3 (data._fit_monod_site_
        # scale needs Kn/Kp/Tref/a). Reused unchanged at the train_pistnn
        # call further down, exactly as before.
        phys_params = D.get_phys_dict(df)
        w = D.make_windows_v3(panel, D.LOOKBACK, args.horizons_list, window_mode=args.window, target_mode=getattr(args, 'target_mode', 'point'),
                               phys_params=phys_params)
        if w is None:
            print(f"  [finetune] {name}: <10 windows, skipped"); continue
        if args.window == "obs":
            note = (f"{name}: obs_tolerance_days={w['obs_tolerance_days']} "
                    f"obs_median_spacing_days={w['obs_median_spacing_days']:.2f}")
            window_notes.append(note)
            print(f"  [finetune] {name}: window_mode=obs {note}")
        n = w["X"].shape[0]
        ratio = getattr(args, "split_ratio_list", None)
        if ratio is not None:
            # Climatology must stop where training+validation stops: refit it at that date.
            n_tr_r, n_cut_r = ratio_split_points(n, ratio)
            naive = lambda t: pd.Timestamp(t).tz_localize(None) if pd.Timestamp(t).tz else pd.Timestamp(t)
            last_pre_test = naive(pd.DatetimeIndex(w["dates"])[n_cut_r - 1])
            d0, d1 = naive(df["datetime"].min()), naive(df["datetime"].max())
            clim_frac = max(0.05, (last_pre_test - d0).days / max((d1 - d0).days, 1))
            panel = D.build_station_panel_v3(df, station_col, train_frac=clim_frac, impute=args.impute)
            if args.missing == "ffill":
                panel = D.panel_to_ffill_compat(panel)
            w = D.make_windows_v3(panel, D.LOOKBACK, args.horizons_list, window_mode=args.window,
                                  target_mode=getattr(args, 'target_mode', 'point'), phys_params=phys_params)
            assert w["X"].shape[0] == n, "window count changed after climatology refit"
        stations = w["stations"]
        print(f"  [finetune] {name}: S={len(stations)} stations, {n} windows")

        if station_col:
            coords = D.coords_from_columns(df, station_col, "lat", "lon") if "lat" in df.columns else None
        else:
            coords = None
        edge_feats, edge_status, edge_dim = build_edge_feats_for_target(
            name, df, station_col, stations, coords, desc_df=desc_df)

        # Chronological split: test_idx is the last 10% (unchanged from
        # before early stopping). val_idx (early-stop only) is carved from
        # the tail of the remaining train portion, immediately before
        # test_idx -- never touches test_idx. --no-early-stop forces
        # val_frac=0 so train_idx covers the full pre-test range exactly
        # as it did before this feature existed.
        eff_val_frac = args.val_frac if args.early_stop else 0.0
        n_cut = None
        if ratio is not None:
            wd = pd.DatetimeIndex(w["dates"])
            n_tr_r, n_cut = ratio_split_points(n, ratio)
            n_emb_te = embargo_targets(w, args.horizons_list, n_cut, wd.values[n_cut - 1])
            n_emb_va = embargo_targets(w, args.horizons_list, n_tr_r, wd.values[n_tr_r - 1])
            eff_val_frac = (n_cut - n_tr_r) / n_cut if args.early_stop else 0.0
            print(f"  [finetune] {name}: --split-ratio {'/'.join(str(x) for x in ratio)}: "
                  f"train {wd[0].date()}..{wd[n_tr_r - 1].date()} ({n_tr_r}), "
                  f"val ..{wd[n_cut - 1].date()} ({n_cut - n_tr_r}), test ..{wd[-1].date()} ({n - n_cut}); "
                  f"embargoed {n_emb_te} (test) + {n_emb_va} (val) window-horizons, clim_frac={clim_frac:.3f}")
        elif test_days > 0:
            wd = pd.DatetimeIndex(w["dates"])
            n_cut, n_emb = apply_test_period(w, args.horizons_list, test_days)
            if ZERO_SHOT or TARGET_HISTORY_DAYS is not None:
                # blanking / truncation must not move the test period
                assert n_cut < n and wd[n_cut] == zs_first, (name, wd[n_cut] if n_cut < n else None, zs_first)
            print(f"  [finetune] {name}: --test-days {test_days}: test {wd[n_cut].date() if n_cut < n else 'none'}"
                  f"..{wd.max().date()} ({n - n_cut} windows), embargoed "
                  f"{n_emb} pre-test window-horizons, clim_frac={clim_frac:.3f}")
        train_idx, val_idx, test_idx = chronological_split(n, val_frac=eff_val_frac, test_frac=0.1,
                                                           n_train_full=n_cut)
        n_train = int(round(n * 0.9)) if n_cut is None else n_cut  # scaler-fit range: train+val, not test
        if len(test_idx) < 5:
            print(f"  [finetune] {name}: test split too small ({len(test_idx)}), skipped"); continue
        if len(train_idx) < 5:
            print(f"  [finetune] {name}: train split too small after val carve-out "
                  f"({len(train_idx)}), skipped"); continue

        # Scalers are still fit on the full pre-test 90% (train+val
        # combined, i.e. `trainval_idx`) -- unaffected by the val
        # carve-out, unchanged from before early stopping existed, and
        # never touching test_idx either way.
        trainval_idx = np.arange(0, n_train)
        X_f = np.nan_to_num(w["X"], nan=0.0)
        Xtr = X_f[trainval_idx]; Xte = X_f[test_idx]
        if ZERO_SHOT:
            # --zero-shot: input scaler from pretraining (no statistic of the target's own data)
            sG = tgt_base["sG"]
        else:
            sG = Scaler().fit(Xtr.reshape(-1, Xtr.shape[-1]))
        Xtr_s = sG.transform(Xtr.reshape(-1, Xtr.shape[-1])).reshape(Xtr.shape).astype(np.float32)
        if getattr(args, "scale_mode", "train_only") == "per_split":
            sG_test = Scaler().fit(Xte.reshape(-1, Xte.shape[-1]))
            Xte_s = sG_test.transform(Xte.reshape(-1, Xte.shape[-1])).reshape(Xte.shape).astype(np.float32)
        else:
            Xte_s = sG.transform(Xte.reshape(-1, Xte.shape[-1])).reshape(Xte.shape).astype(np.float32)
        X_all_s = np.concatenate([Xtr_s, Xte_s], axis=0)

        # (phys_params computed earlier, right before make_windows_v3 --
        # reused here unchanged.)

        # --do-target: "absolute" (default) keeps the original log1p-DO
        # scaler path byte-identical. "vs_saturation"/"vs_saturation_seasonal"
        # instead fit the scaler on the SIGNED anomaly DO_raw -
        # do_saturation_baseline (no log1p), same trainval_idx-only fit
        # discipline as the existing X/target scalers.
        if args.do_target == "absolute":
            y_do_log = np.log1p(np.clip(w["y_do"], 0, None))
            sy_do = tgt_base["sy_do"] if ZERO_SHOT else fit_target_scaler(y_do_log[trainval_idx], w["m_do"][trainval_idx])
            y_do_log_s = sy_do.transform(y_do_log.reshape(-1, 1)).reshape(y_do_log.shape).astype(np.float32)
            do_sat_baseline_all = np.zeros_like(w["y_do"], dtype=np.float32)
        else:
            if ZERO_SHOT:
                # monthly DO-DOsat departure is fit on target DO; zero-shot uses DOsat(seasonal temp) alone
                w["seasonal_departure_climatology"][:] = 0.0
            do_sat_baseline_all = compute_do_saturation_baseline(
                args.do_target,
                torch.from_numpy(w["seasonal_temp_at_horizon"]).float(),
                torch.from_numpy(w["median_salinity_at_horizon"]).float(),
                torch.from_numpy(w["seasonal_departure_climatology"]).float()).numpy().astype(np.float32)
            y_do_anomaly = w["y_do"] - do_sat_baseline_all
            sy_do = tgt_base["sy_do"] if ZERO_SHOT else fit_target_scaler(y_do_anomaly[trainval_idx], w["m_do"][trainval_idx])
            y_do_log_s = sy_do.transform(y_do_anomaly.reshape(-1, 1)).reshape(y_do_anomaly.shape).astype(np.float32)
        # --chla-target: "absolute" (default) keeps the original log1p-Chla
        # scaler path byte-identical. "vs_seasonal"/"vs_monod"/"vs_seasonal_
        # harmonic"/"vs_monod_scaled" instead fit the scaler on the SIGNED
        # anomaly Chla_raw - chla_baseline (no log1p), same trainval_idx-only
        # fit discipline as the DO branch above. No-op when --chla off
        # (chla head absent, unused downstream).
        if args.chla_target == "absolute":
            y_chla_log = np.log1p(np.clip(w["y_chla"], 0, None))
            sy_chla = fit_target_scaler(y_chla_log[trainval_idx], w["m_chla"][trainval_idx])
            y_chla_log_s = sy_chla.transform(y_chla_log.reshape(-1, 1)).reshape(y_chla_log.shape).astype(np.float32)
            chla_baseline_all = np.zeros_like(w["y_chla"], dtype=np.float32)
        else:
            chla_baseline_all = compute_chla_baseline(
                args.chla_target,
                torch.from_numpy(w["seasonal_chla_at_horizon"]).float(),
                torch.from_numpy(w["seasonal_tn_at_horizon"]).float(),
                torch.from_numpy(w["seasonal_tp_at_horizon"]).float(),
                torch.from_numpy(w["seasonal_temp_at_horizon"]).float(),
                phys_params,
                harmonic_chla_baseline=torch.from_numpy(w["harmonic_chla_baseline"]).float(),
                monod_site_scale=torch.from_numpy(w["monod_site_scale"]).float()).numpy().astype(np.float32)
            y_chla_anomaly = w["y_chla"] - chla_baseline_all
            sy_chla = fit_target_scaler(y_chla_anomaly[trainval_idx], w["m_chla"][trainval_idx])
            y_chla_log_s = sy_chla.transform(y_chla_anomaly.reshape(-1, 1)).reshape(y_chla_anomaly.shape).astype(np.float32)

        cond_t = None
        if args.cond in ("global_cond", "archetype", "archetype_input"):
            cond_id_fn = TARGET_COND_ID.get(name, lambda s: None)
            drain_by_station = None
            if name == "Ohio":
                drain_by_station = df.groupby(station_col)["drain_area_sqmi"].first().to_dict()
            cond_dim_here = D.ARCHETYPE_COND_DIM if args.cond in ("archetype", "archetype_input") else D.COND_DIM
            cond_arr = np.zeros((len(stations), cond_dim_here), dtype=np.float32)
            for si, s in enumerate(stations):
                site_id = cond_id_fn(s)
                da = drain_by_station.get(s) if drain_by_station else None
                if args.cond in ("archetype", "archetype_input"):
                    cond_arr[si] = D.cond_vector_for_site_archetype(
                        desc_df, site_id, cond_stats, morph_stats,
                        drain_area_sqmi=da, drain_area_stats=ohio_drain_stats)
                else:
                    cond_arr[si] = D.cond_vector_for_site(desc_df, site_id, cond_stats,
                                                            drain_area_sqmi=da, drain_area_stats=ohio_drain_stats)
            cond_t_full = torch.from_numpy(np.tile(cond_arr[None, :, :], (n, 1, 1))).float()
        else:
            cond_t_full = None

        packed = {"X": X_all_s, "M": w["M"], "dt": w["dt"], "clim": w["clim"],
                  "day_sin": w["day_sin"], "day_cos": w["day_cos"], "station_mask": w["station_mask"],
                  "y_do_log_s": y_do_log_s, "m_do": w["m_do"], "y_chla_log_s": y_chla_log_s, "m_chla": w["m_chla"],
                  "phys_T": w["phys_T"], "phys_TN": w["phys_TN"], "phys_TP": w["phys_TP"], "phys_S": w["phys_S"],
                  "m_T": w["m_T"], "m_TN": w["m_TN"], "m_TP": w["m_TP"],
                  "do_last_obs": w["do_last_obs"], "do_last_mask": w["do_last_mask"],
                  "do_saturation_baseline": do_sat_baseline_all, "chla_baseline": chla_baseline_all}
        tensors_all = to_tensors(packed, edge_dim)

        def sub(idx):
            return tuple(t[idx] for t in tensors_all)

        # --raf (finetune): retrieve from the pretrain archive extended with
        # THIS target's train-split-only panel (never the test tail). Windows
        # are cross-site only, so the target's own segments are never picked.
        raf_mode = getattr(args, "raf", "off")
        raf_ctx_full = raf_msk_full = None
        if raf_mode != "off":
            T_raw_r = panel["X"].shape[1]
            cut_r = int(round(T_raw_r * 0.9))
            archive_raf = {"segments": list((tgt_base.get("retrieval_archive") or {}).get("segments", []))}
            D.extend_retrieval_archive(archive_raf, name, {"X": panel["X"][:, :cut_r, :], "M": panel["M"][:, :cut_r, :],
                                                           "stations": panel["stations"]}, D.DYN_COLS)
            print(f"  [finetune] {name}: RAF mode: {raf_mode}, archive size: {len(archive_raf['segments'])}")
            _st = D.attach_raf_context({name: w}, archive_raf, D.DYN_COLS, k=1, mode=raf_mode)
            print(f"  [finetune] {name}: [raf] windows*stations with retrieved context: {_st[name][1]}/{_st[name][0]}")
            raf_ctx_full, raf_msk_full = _scale_raf(w["raf_context"], w["raf_mask"], sG)

        # `--spatial hybridgraph` (additive, reviewer Point 3): fine-tune
        # roster = pretrain's source pool + THIS ONE target's node(s)
        # (leakage rule -- targets never share a graph; source rows frozen
        # below). Built from tgt_base["graph_roster"] (None for --cond
        # partition's per-bucket bases and for --pool-multistation combined
        # with hybridgraph -- neither is implemented; hybridgraph silently
        # falls back to no graph context there, same as if --spatial were
        # "off", rather than crashing).
        ft_graph = None
        pretrain_roster = tgt_base.get("graph_roster")
        if args.spatial == "hybridgraph" and pretrain_roster is not None:
            cond_id_fn = TARGET_COND_ID.get(name, lambda s: None)
            tgt_site_ids = [cond_id_fn(s) or f"{name}_{s}" for s in stations]
            geo_harm_raw_t = np.zeros((len(stations), len(D.NODE_GEO_COLS) + len(D.NODE_HARMONIC_COLS)),
                                       dtype=np.float32)
            for si, s in enumerate(stations):
                latlon = coords.get(s) if coords else None
                lat, lon = (latlon if latlon is not None else (None, None))
                geo_harm_raw_t[si, 0] = D.coast_distance_km_proxy(lat, lon)
                geo_harm_raw_t[si, 1] = D.climate_zone_proxy(lat)
            geo_harm_raw_t[:, 2:] = D.fit_node_harmonic_features(panel, D.DYN_COLS, 0.9, stations)
            # Round-2 fix (fetch Mendota + lake morphology, plan item 4):
            # desc_df_graph is desc_df with target_station_morphology.csv's
            # MORPH_COLS merged in (new rows for target ids desc_df doesn't
            # already have -- e.g. every id when --pretrain-pool is set).
            # Used ONLY for this node-feature build, never for the FiLM
            # cond_vec (cond_arr above) or resolve_body_type -- desc_df
            # itself is untouched, so the FiLM/--spatial off paths stay
            # byte-identical (see data.merge_target_morphology's docstring).
            morph_csv = POOL_DIR / "target_station_morphology.csv"
            desc_df_graph = D.merge_target_morphology(desc_df, D.load_target_morphology(morph_csv)) \
                if morph_csv.exists() else desc_df
            node_feats_t = D.build_roster_node_features(
                desc_df_graph, tgt_site_ids, cond_stats, morph_stats, geo_harm_raw_t,
                pretrain_roster["geo_harm_stats"])  # SOURCE stats (decision 8), not re-fit
            node_feats_full = np.concatenate([pretrain_roster["node_feats"], node_feats_t], axis=0)
            source_of_node_full = list(pretrain_roster["site_ids"]) + [f"__target_{name}"] * len(stations)

            # Round-2 fix (archetype-restricted kNN): archetype per node,
            # the SAME lookup --cond archetype uses -- pool nodes' archetype
            # was already computed and stored on pretrain_roster; this
            # target's single archetype (resolve_body_type's majority vote,
            # exactly what the FiLM one-hot for this target already uses)
            # repeated once per station.
            target_body_type = resolve_body_type(name, stations, desc_df)
            if target_body_type is None:
                # Review fix (2026-09-09): under --pretrain-pool, desc_df is the
                # POOL descriptor (no target rows) so the lookup above returns
                # None and the archetype restriction silently switched off for
                # every target. site_descriptors_v3 is the single source of
                # truth for target body types (same file build_edge_feats_for_
                # target uses); consult it as the fallback.
                _v3 = DATA_DIR / "site_descriptors_v3.csv"
                if _v3.exists():
                    target_body_type = resolve_body_type(name, stations, D.load_site_descriptors(_v3))
            target_archetype = D.body_type_to_archetype(target_body_type)
            archetype_of_node_full = list(pretrain_roster.get("archetype_of_node", [])) \
                + [target_archetype] * len(stations)
            sim_mask = D.sim_feature_index()
            valid_mask_t = D.build_roster_valid_mask(desc_df_graph, tgt_site_ids, cond_stats, morph_stats,
                                                      geo_harm_raw_t)
            valid_mask_full = np.concatenate([pretrain_roster["valid_mask"], valid_mask_t], axis=0) \
                if "valid_mask" in pretrain_roster else None

            def _phys_lookup(src, idxs, _edge_feats=edge_feats):
                if src != f"__target_{name}" or len(idxs) < 2:
                    return None
                return _edge_feats[:, :, 0]  # this target's own distance channel, within-target only

            # source_of_node_full already groups this target's stations
            # under ONE source id (f"__target_{name}") -- the cross-source
            # candidate rule therefore excludes this target's own siblings
            # automatically (they are A_phys's job via _phys_lookup above).
            A_phys_full, A_sim_full = D.build_roster_adjacency(
                node_feats_full, source_of_node_full, phys_edge_lookup=_phys_lookup, k=3,
                archetype_of_node=(archetype_of_node_full if len(archetype_of_node_full) == len(source_of_node_full)
                                    else None),
                sim_mask=sim_mask, valid_mask=valid_mask_full)
            n_pool_nodes = len(pretrain_roster["site_ids"])
            roster_index_ft = {sid: i for i, sid in enumerate(pretrain_roster["site_ids"] + tgt_site_ids)}
            frozen_mask = np.zeros(len(roster_index_ft), dtype=bool)
            frozen_mask[:n_pool_nodes] = True  # source rows frozen; target rows trainable
            node_idx_row = np.array([roster_index_ft[sid] for sid in tgt_site_ids], dtype=np.int64)  # [S]
            ft_graph = {"node_feats": node_feats_full, "A_phys": A_phys_full, "A_sim": A_sim_full,
                        "frozen_mask": frozen_mask, "node_idx_row": node_idx_row,
                        "n_features": node_feats_full.shape[1],
                        "site_ids": pretrain_roster["site_ids"] + tgt_site_ids}
            max_degree_ft = int(A_sim_full.sum(axis=1).max()) if A_sim_full.shape[0] else 0
            print(f"  [finetune-{name}] [hybridgraph] max_degree={max_degree_ft} "
                  f"target_archetype={target_archetype}")
            nbr_rows = A_sim_full[n_pool_nodes: n_pool_nodes + len(stations)]
            for si, sid in enumerate(tgt_site_ids):
                nbr_idx = np.where(nbr_rows[si] > 0)[0]
                nbr_names = [ft_graph["site_ids"][j] for j in nbr_idx]
                print(f"  [finetune-{name}] [hybridgraph] {sid} similarity neighbours: {nbr_names}")

        set_seed(args.seed)
        heads = tgt_base["heads"]
        model = PISTNN_ST_v3(n_dyn_channels=D.N_DYN,
                              cond_dim=(D.ARCHETYPE_COND_DIM if args.cond in ("archetype", "archetype_input") else D.COND_DIM),
                              edge_dim=edge_dim, spatial=args.spatial,
                              use_film=(args.cond in ("global_cond", "archetype")), cond_as_input=(args.cond == "archetype_input"), heads=heads, dt_cap=args.dt_cap,
                              body_type=resolve_body_type(name, stations, desc_df),
                              spatial_gate_init=args.spatial_gate_init,
                              graph_node_features=(ft_graph["n_features"] if ft_graph else 1),
                              graph_ctx_init=args.graph_ctx_init, graph_ctx_norm=args.graph_ctx_norm,
                          hidden=getattr(args, 'hidden', 64), n_gru_layers=getattr(args, 'n_gru_layers', 2), dropout=getattr(args, 'dropout', 0.0),
                          raf_mode=getattr(args, 'raf', 'off'),
                          encoder_type=getattr(args, 'encoder', 'gru'), patch_size=getattr(args, 'patch_size', 7), persist_skip=(getattr(args, 'persist_skip', 'off') == 'on'), input_mode=('interp' if getattr(args, 'missing', 'd9') == 'interp' else 'd9'),
                          n_horizons=len(args.horizons_list))
        # Load the pretrained encoder/heads (strict=False: the fine-tune
        # model may add a StationAttentionGated/FiLM module the pretrain
        # model never had -- D4/D5's whole point is that phase 2 starts
        # from EXACTLY the pretrained temporal model, with any new spatial
        # module initialized to its own identity, not loaded from phase 1).
        # B2 round-2 fix 4: remap the pretrained do_head/chla_head rows to
        # the fine-tune model's [7,14] horizon order first (identity when
        # --pretrain-horizons task, the default -- see remap_head_for_finetune).
        pretrain_sd = remap_head_for_finetune(tgt_base["state_dict"], tgt_base["pretrain_horizons"])
        if getattr(args, "no_transfer", False):
            # B2 round-3: TRANSFER OFF -- the indispensability arm for the
            # "transfer" claim. Skip loading phase-1 weights entirely; the
            # target trains from random init on its own data alone. Phase 1
            # still runs (cheap relative to the campaign, and keeps the scaler
            # and descriptor statistics identical so ONLY transfer differs).
            print(f"  [finetune] {name}: --no-transfer, training from scratch "
                  f"(phase-1 weights discarded)")
        else:
            missing, unexpected = model.load_state_dict(pretrain_sd, strict=False)
        # F1 (D10 follow-up): hard-freeze the gate at 0 for S==1 fine-tune
        # targets (Mendota) -- self-attention across one station is a
        # meaningless extra residual block (B2_ROUND2_FINDINGS.md D5/D10).
        # Re-enable (still at its 0.0 construction-time init) for S>1
        # targets -- see model.set_gate_frozen's docstring for why calling
        # this after load_state_dict is safe (pretrain checkpoints never
        # carry an attn.gate key).
        model.set_gate_frozen(len(stations) == 1)

        if ft_graph is not None:
            model.graph.set_roster(torch.from_numpy(ft_graph["node_feats"]).float(),
                                    torch.from_numpy(ft_graph["A_phys"]).float(),
                                    torch.from_numpy(ft_graph["A_sim"]).float(),
                                    frozen_mask=ft_graph["frozen_mask"])
            alpha_val = torch.sigmoid(model.graph.alpha).item()
            print(f"  [finetune-{name}] [hybridgraph] alpha(sigmoid)={alpha_val:.4f}  "
                  f"N={model.graph.n_nodes}  k=3  d_ctx={model.graph.d_ctx}")

        node_idx_full = gsin_full = gcos_full = None
        if ft_graph is not None:
            node_idx_full = torch.from_numpy(np.tile(ft_graph["node_idx_row"][None, :], (n, 1))).long()
            gsin_full = torch.from_numpy(w["day_sin"][:, :, -1]).float()
            gcos_full = torch.from_numpy(w["day_cos"][:, :, -1]).float()

        train_tensors = sub(train_idx)
        cond_train = cond_t_full[train_idx] if cond_t_full is not None else None
        if ta is not None:
            # --target-aug: synthetic copies join the TRAINING windows only, after every scaler was fit on real data
            ta_t, ta_n = _target_aug_windows(name, df, station_col, ta, args, clim_frac, phys_params, sG, sy_do, sy_chla,
                                             edge_dim, pd.DatetimeIndex(w["dates"]), train_idx, stations)
            if ta_n > 0:
                train_tensors = tuple(torch.cat([a_, b_], 0) for a_, b_ in zip(train_tensors, ta_t))
                if cond_train is not None:
                    cond_train = torch.cat([cond_train, cond_t_full[:1].expand(ta_n, -1, -1)], 0)
            _ps = [(st, t_) for st, t_ in ta["tp"].items() if t_ is not None]
            _wtxt = ", ".join(f"{st}:w={t_['sp']['w']:.3f}/{t_['sp']['mode']}" for st, t_ in _ps[:6]) + \
                (f", ... ({len(_ps)} stations, w min/median/max "
                 f"{min(t_['sp']['w'] for _, t_ in _ps):.3f}/{np.median([t_['sp']['w'] for _, t_ in _ps]):.3f}/"
                 f"{max(t_['sp']['w'] for _, t_ in _ps):.3f})" if len(_ps) > 6 else "")
            print(f"  [finetune] {name}: --target-aug K={args.target_aug}: {ta_n} synthetic train windows, "
                  f"{len(train_idx)} real train windows, cell(s) {sorted({t_['cell'] for _, t_ in _ps})}, "
                  f"p={sorted({t_['p'] for _, t_ in _ps})}, body_type={ta['body']}, w: {_wtxt or 'no station augmented'}")
        val_tensors = sub(val_idx) if len(val_idx) > 0 else None
        cond_val = cond_t_full[val_idx] if (cond_t_full is not None and len(val_idx) > 0) else None
        train_raf = raf_ctx_full[train_idx] if raf_ctx_full is not None else None
        train_raf_m = raf_msk_full[train_idx] if raf_msk_full is not None else None
        val_raf = raf_ctx_full[val_idx] if (raf_ctx_full is not None and len(val_idx) > 0) else None
        val_raf_m = raf_msk_full[val_idx] if (raf_msk_full is not None and len(val_idx) > 0) else None
        train_node_idx = node_idx_full[train_idx] if node_idx_full is not None else None
        train_gsin = gsin_full[train_idx] if gsin_full is not None else None
        train_gcos = gcos_full[train_idx] if gcos_full is not None else None
        val_node_idx_ = node_idx_full[val_idx] if (node_idx_full is not None and len(val_idx) > 0) else None
        val_gsin_ = gsin_full[val_idx] if (gsin_full is not None and len(val_idx) > 0) else None
        val_gcos_ = gcos_full[val_idx] if (gcos_full is not None and len(val_idx) > 0) else None
        # (phys_params computed earlier, alongside the chla baseline --
        # reused here unchanged.)
        epochs_p2 = args.max_epochs_p2 if args.early_stop else args.epochs_p2
        if ZERO_SHOT:
            # --zero-shot: phase 2 skipped. No target DO reaches any fitted quantity: DO before the
            # test inputs is NaN (zero_shot_blank), sG / sy_do are the pretraining scalers, the DO
            # departure climatology is zeroed, and no optimizer step is taken on the target.
            print(f"  [finetune] {name}: --zero-shot: phase 2 skipped, pretrained weights used as is")
            model = model.to(DEVICE).float()  # train_pistnn does this on every training path; zero-shot skips it
            viol_hist, lam_hist = [], []
            stop_info = {"early_stop": False, "stopping_epoch": 0, "best_epoch": 0, "best_val_loss": float("nan")}
        else:
            model, viol_hist, lam_hist, stop_info = train_pistnn(
              model, train_tensors, torch.from_numpy(edge_feats).float(), sy_do, sy_chla, phys_params,
              epochs_p2, LR_FINETUNE, phase=2, cond_t=cond_train, lambda_mode=args.lam,
              chla_mode=args.chla, log_prefix=f"[finetune-{name}] ", horizons=args.horizons_list,
              val_batch=val_tensors, val_cond_t=cond_val, early_stop=args.early_stop, patience=args.patience,
              spatial_lr=args.spatial_lr, min_epochs=args.min_epochs, val_smooth=args.val_smooth,
              conv_tol=args.conv_tol, conv_window=args.conv_window, do_target=args.do_target,
              chla_target=args.chla_target,
              node_idx_t=train_node_idx, graph_day_sin_t=train_gsin, graph_day_cos_t=train_gcos,
              val_node_idx=val_node_idx_, val_graph_day_sin=val_gsin_, val_graph_day_cos=val_gcos_,
              raf_context_t=train_raf, raf_mask_t=train_raf_m, val_raf_context=val_raf, val_raf_mask=val_raf_m)

        model.eval()
        assert next(model.parameters()).device.type == DEVICE.type, \
            f"model on {next(model.parameters()).device}, test inputs go to {DEVICE}"
        test_tensors = sub(test_idx)
        cond_test = cond_t_full[test_idx] if cond_t_full is not None else None
        test_node_idx = node_idx_full[test_idx] if node_idx_full is not None else None
        test_gsin = gsin_full[test_idx] if gsin_full is not None else None
        test_gcos = gcos_full[test_idx] if gcos_full is not None else None
        with torch.no_grad():
            # Device fix (2026-09-09): DEVICE was hardcoded cpu until now, so this
            # final forward never ran on CUDA. Inputs -> DEVICE for the call; the
            # two outputs come straight back to cpu so the numpy post-processing
            # below is unchanged.
            _dv = lambda t: t.to(DEVICE) if t is not None else None
            do_hat, chla_hat, _, _ = model(_dv(test_tensors[0]), _dv(test_tensors[1]), _dv(test_tensors[2]),
                                            _dv(test_tensors[3]), _dv(test_tensors[4]), _dv(test_tensors[5]),
                                            torch.from_numpy(edge_feats).float().to(DEVICE),
                                            station_mask=_dv(test_tensors[6]), cond_vec=_dv(cond_test),
                                            node_idx=_dv(test_node_idx), graph_day_sin=_dv(test_gsin),
                                            graph_day_cos=_dv(test_gcos),
                                            raf_context=_dv(raf_ctx_full[test_idx]) if raf_ctx_full is not None else None,
                                            raf_mask=_dv(raf_msk_full[test_idx]) if raf_msk_full is not None else None)
            do_hat = apply_persist_skip(model, do_hat, _dv(test_tensors[18]), _dv(test_tensors[19]),
                                        _dv(test_tensors[20]), sy_do, args.do_target)
            do_hat = do_hat.cpu()
            chla_hat = chla_hat.cpu() if chla_hat is not None else None
            # to_tensors' last two positions are (do_saturation_baseline,
            # chla_baseline) -- test_tensors[-2]/[-1] respectively.
            if args.do_target == "absolute":
                do_hat_raw = torch.expm1(sy_do.inverse_transform_torch(do_hat)).numpy()
            else:
                do_hat_raw = (sy_do.inverse_transform_torch(do_hat) + test_tensors[-2]).numpy()
            if chla_hat is not None:
                if args.chla_target == "absolute":
                    chla_hat_raw = torch.expm1(sy_chla.inverse_transform_torch(chla_hat)).numpy()
                else:
                    chla_hat_raw = (sy_chla.inverse_transform_torch(chla_hat) + test_tensors[-1]).numpy()

        if getattr(args, "gap_stress", False):
            def _gs_predict(M2, dt2, last, last_m):
                with torch.no_grad():
                    h, _, _, _ = model(_dv(test_tensors[0]), _dv(M2), _dv(dt2), _dv(test_tensors[3]),
                                       _dv(test_tensors[4]), _dv(test_tensors[5]),
                                       torch.from_numpy(edge_feats).float().to(DEVICE),
                                       station_mask=_dv(test_tensors[6]), cond_vec=_dv(cond_test),
                                       node_idx=_dv(test_node_idx), graph_day_sin=_dv(test_gsin),
                                       graph_day_cos=_dv(test_gcos))
                    h = apply_persist_skip(model, h, _dv(last), _dv(last_m), _dv(test_tensors[20]), sy_do, args.do_target)
                    return (sy_do.inverse_transform_torch(h.cpu()) + test_tensors[-2]).numpy()
            run_gap_stress(args, name, w, test_idx, test_tensors, _gs_predict, do_hat_raw)

        # --chla-target ACC (Build 3, additive, CHLA rows only): Pearson
        # correlation between the predicted Chl-a anomaly and the observed
        # Chl-a anomaly, BOTH relative to a FIXED climatology reference --
        # the site's RAW seasonal Chl-a climatology at the test windows'
        # target dates (w["seasonal_chla_at_horizon"], the same
        # panel["clim"]-derived covariate the existing vs_seasonal/vs_monod
        # modes already emit -- see data.make_windows_v3). This reference is
        # fixed across every --chla-target mode (absolute, vs_seasonal,
        # vs_monod, vs_seasonal_harmonic, vs_monod_scaled), so ACC values
        # are comparable across modes even though each mode's own
        # reconstruction baseline differs.
        clim_ref_all = w.get("seasonal_chla_at_horizon")

        final_viol = viol_hist[-1] if viol_hist else float("nan")
        _tsum = {}   # per-H summary, printed only with --target-stations
        for var, y_true_all, y_hat, m_all in [
            ("DO", w["y_do"], do_hat_raw, w["m_do"]),
        ] + ([("CHLA", w["y_chla"], chla_hat_raw, w["m_chla"])] if chla_hat is not None else []):
            y_true_te = y_true_all[test_idx]; m_te = m_all[test_idx]
            if var == "DO" and getattr(args, "save_preds", False):
                save_test_predictions(args, name, w, test_idx, y_true_te, y_hat, m_te)
            clim_ref_te = clim_ref_all[test_idx] if (var == "CHLA" and clim_ref_all is not None) else None
            for hi, H in enumerate(args.horizons_list):
                valid = m_te[:, :, hi] > 0
                yt = y_true_te[:, :, hi][valid]; yp = y_hat[:, :, hi][valid]
                if len(yt) < 2:
                    continue
                mae = float(np.mean(np.abs(yt - yp)))
                rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
                ss_res = float(np.sum((yt - yp) ** 2)); ss_tot = float(np.sum((yt - yt.mean()) ** 2))
                r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
                row = {"Target": name, "Variable": var, "Horizon_d": H, "Seed": args.seed,
                       "R2": round(r2, 4), "RMSE": round(rmse, 4), "MAE": round(mae, 4),
                       "N_test": int(len(yt)), "DOsat_violation_rate": round(final_viol, 4),
                       "edge_status": edge_status, "spatial": args.spatial, "cond": args.cond,
                       "lambda_mode": args.lam, "chla_mode": args.chla, "missing_mode": args.missing,
                       "p2_early_stop": stop_info["early_stop"],
                       "p2_stopping_epoch": stop_info["stopping_epoch"],
                       "p2_best_epoch": stop_info["best_epoch"],
                       "p2_best_val_loss": stop_info["best_val_loss"]}
                acc_str = ""
                if var == "CHLA":
                    acc = float("nan")
                    if clim_ref_te is not None:
                        cr = clim_ref_te[:, :, hi][valid]
                        pred_anom = yp - cr; obs_anom = yt - cr
                        if len(obs_anom) >= 2 and np.std(pred_anom) > 0 and np.std(obs_anom) > 0:
                            acc = float(np.corrcoef(pred_anom, obs_anom)[0, 1])
                    row["ACC"] = round(acc, 4) if not np.isnan(acc) else float("nan")
                    acc_str = f" ACC={row['ACC']:.4f}" if not np.isnan(acc) else " ACC=nan"
                if var == "DO" and name in TARGET_STATIONS:
                    _o, _p = yt, yp
                    _r = np.corrcoef(_o, _p)[0, 1] if _o.std() > 0 and _p.std() > 0 else float("nan")
                    _tsum[H] = dict(N=int(len(yt)), rmse=rmse, r2=r2, kge=float(1 - np.sqrt(
                        (_r - 1) ** 2 + (_p.std() / _o.std() - 1) ** 2 + (_p.mean() / _o.mean() - 1) ** 2)) if _o.std() > 0 else float("nan"))
                if var == "DO":
                    # Persistence baseline (diagnostic only): forecast = last REAL
                    # DO in the lookback, scored on the same test cells where that
                    # last value is real.
                    lo = w.get("do_today_obs", w["do_last_obs"])[test_idx]
                    lm = w.get("do_today_mask", w["do_last_mask"])[test_idx] > 0
                    pv = valid & lm
                    if pv.sum() >= 2:
                        yt_p = y_true_te[:, :, hi][pv]; yp_p = lo[pv]; ym_p = y_hat[:, :, hi][pv]
                        sst = float(np.sum((yt_p - yt_p.mean()) ** 2))
                        r2_p = float(1 - np.sum((yt_p - yp_p) ** 2) / sst) if sst > 0 else float("nan")
                        r2_m = float(1 - np.sum((yt_p - ym_p) ** 2) / sst) if sst > 0 else float("nan")
                        rmse_p = float(np.sqrt(np.mean((yt_p - yp_p) ** 2)))
                        row["R2_persist"] = round(r2_p, 4); row["R2_model_same_cells"] = round(r2_m, 4)
                        row["RMSE_persist"] = round(rmse_p, 4)
                        print(f"    {name} {var} H={H}d: PERSIST R2={r2_p:.4f} RMSE={rmse_p:.4f} vs MODEL R2={r2_m:.4f} "
                              f"on N={int(pv.sum())} cells with real last obs")
                        if H in _tsum:
                            _tsum[H].update(Np=int(pv.sum()), rmse_p=rmse_p, r2_p=r2_p, r2_m=r2_m)
                rows.append(row)
                print(f"    {name} {var} H={H}d: R2={r2:.4f} RMSE={rmse:.4f} N={len(yt)} "
                      f"violation_rate={final_viol:.4f}{acc_str}")
        if _tsum:
            _print_target_summary(name, _tsum)
    return rows, window_notes


def _git_rev():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spatial", choices=["off", "gated", "flow", "flowfree", "phys", "hybridgraph"],
                    default="gated")
    ap.add_argument("--cond", choices=["partition", "global", "global_cond", "archetype", "archetype_input"], default="global_cond")
    # archetype_input (2026-09-11, FiLM-redundancy ablation): the SAME 19-dim archetype
    # descriptor as --cond archetype, but appended as constant extra input channels on
    # every lookback day instead of driving FiLM. Third arm of: global (no site info)
    # vs archetype_input (type as plain input) vs archetype (FiLM).
    # "off" = lambda 0, the physics indispensability arm (B2 round-3).
    ap.add_argument("--lambda", dest="lam", choices=["fixed", "adaptive", "balanced", "sat_only", "fd_only", "off"], default="adaptive")
    # Transfer indispensability arm: discard phase-1 weights, train each
    # target from random init on its own data alone.
    ap.add_argument("--no-transfer", action="store_true")
    # B3: decouple the staleness cap from the look-back length. Default None
    # = cap at lookback (14 d), i.e. exactly the pre-B3 behaviour. Raise it
    # for sparsely sampled targets (Tolo median gap 23 d saturates a 14 d cap).
    ap.add_argument("--dt-cap", type=float, default=None)
    ap.add_argument("--chla", choices=["on", "off"], default="on")
    ap.add_argument("--missing", choices=["d9", "ffill", "interp"], default="d9",
                    help="d9 = mask + days-since-obs (default); ffill = old no-mask shim; "
                         "interp = window-local linear interpolation, no gap marker, no days-since-obs")
    # --impute (additive, handoff-plan.md "retrieval-augmented gap-filling +
    # classical interpolation comparison"): an OPTIONAL gap-filling front-end
    # on the daily panel, applied inside build_station_panel_v3 AFTER M/dt/
    # clim are fixed from the raw calendar -- unlike --missing ffill (which
    # destroys M/dt), these modes keep M/dt describing the true observation
    # calendar. Default "none" is byte-identical to pre-flag behavior.
    # "retrieval" additionally requires the archive built in the pretrain
    # pool loop (see build_retrieval_archive/extend_retrieval_archive calls
    # below) -- MI-scored episode retrieval across the pool + the target's
    # own train split, the paper's cross-water-body spatial-transfer claim.
    # 2026-10-01: put back window-mean target and per-split scaling (defensible,
    # reviewers did not object to these specifically; recovering R² without
    # reintroducing interpolation or physics imputation).
    ap.add_argument("--target-mode", choices=["point", "window_mean"], default="point",
                    help="point = value at t+H (current default). window_mean = mean of "
                         "values from t+1 to t+H (the rejected manuscript's method).")
    ap.add_argument("--scale-mode", choices=["train_only", "per_split"], default="train_only",
                    help="train_only = fit scaler on train+val, apply to test (current default). "
                         "per_split = fit separate scalers on train+val and test (rejected manuscript's method).")

    ap.add_argument("--impute", choices=["none", "ffill", "linear", "climatology", "retrieval"],
                     default="none")
    ap.add_argument("--impute-k", dest="impute_k", type=int, default=3)
    # DO anomaly-vs-baseline reparam (additive; default "absolute" is the
    # unmodified paper-reproduction log-DO path, byte-identical). "vs_saturation"
    # (V1) and "vs_saturation_seasonal" (V2) predict DO_raw - do_saturation_baseline
    # instead, where the baseline is built ONLY from climatological/leak-free
    # covariates (seasonal_temp_at_horizon, median_salinity_at_horizon,
    # seasonal_departure_climatology -- see data.make_windows_v3 and
    # compute_do_saturation_baseline below). NEVER uses phys_T/phys_S (the true
    # future value) -- that stays exclusively in the physics loss.
    ap.add_argument("--do-target", dest="do_target",
                     choices=["absolute", "vs_saturation", "vs_saturation_seasonal"],
                     default="absolute")
    # Chl-a anomaly-vs-baseline reparam (additive; default "absolute" is the
    # unmodified paper-reproduction log-Chla path, byte-identical). "vs_seasonal"
    # predicts Chla_raw - chla_seasonal_baseline (the site month climatology of
    # Chl-a itself); "vs_monod" predicts Chla_raw - chla_monod_baseline, the
    # manuscript's ChlMonod = a*monod_limitation(T,TN,TP,Kn,Kp,Tref)*12
    # evaluated at CLIMATOLOGICAL temp/TN/TP (seasonal_temp_at_horizon,
    # seasonal_tn_at_horizon, seasonal_tp_at_horizon -- see data.make_windows_v3
    # and compute_chla_baseline below). NEVER uses phys_T/phys_TN/phys_TP (the
    # true future value) -- that stays exclusively in the physics loss.
    # "vs_seasonal_harmonic" (additive): same idea as vs_seasonal but the
    # baseline is a per-site harmonic/Fourier (K=3) fit of the Chl-a
    # climatology instead of panel["clim"]'s noisy 12-raw-monthly-means
    # (data._fit_harmonic_chla_climatology / harmonic_chla_baseline).
    # "vs_monod_scaled" (additive): same vs_monod curve, scaled per-site by
    # a least-squares-through-origin fit to that site's own train-split
    # Chl-a magnitude (data._fit_monod_site_scale / monod_site_scale) --
    # calibrates vs_monod's previously off-scale (a=10*12 fixed) baseline.
    # Independent of --do-target; a no-op when --chla off (no chla head).
    ap.add_argument("--chla-target", dest="chla_target",
                     choices=["absolute", "vs_seasonal", "vs_monod",
                              "vs_seasonal_harmonic", "vs_monod_scaled"],
                     default="absolute")
    # B2 round-2 fix 3: window construction mode. "days" (default) is
    # BYTE-IDENTICAL to round 1 (handoff-plan-B2fix.md requirement).
    # "hybrid" (F2, B2_ROUND2_FINDINGS.md follow-up): days-mode
    # anchors/targets (unchanged, keeps Tolo's 234 windows) + last-K-real-
    # obs ENCODER INPUT (see data._make_windows_v3_hybrid).
    ap.add_argument("--window", choices=["days", "obs", "hybrid"], default="days")
    # B2 round-2 fix 4 (D11): pretrain horizon set. "task" (default)
    # reproduces round 1's actual behavior exactly -- see PRETRAIN_HORIZONS
    # / DESIGN_DELTA.md for why this, not "1", is the byte-identical default.
    ap.add_argument("--pretrain-horizons", dest="pretrain_horizons",
                     choices=["1", "task", "both"], default="task")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--epochs-p1", type=int, default=80)
    ap.add_argument("--epochs-p2", type=int, default=100)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-name", default=None)
    # S1 escalation (2026-08-24): make the spatial block actually learn instead of
    # sitting inert at the zero-init gate. --spatial-gate-init > 0 warm-starts the
    # gate so the block is active from the first fine-tune step (S=1 targets still
    # freeze it to 0); --spatial-lr sets a dedicated (larger) LR for the few
    # spatial params. Defaults (0.0 / None) reproduce the un-escalated behavior.
    ap.add_argument("--spatial-gate-init", dest="spatial_gate_init", type=float, default=0.0)
    ap.add_argument("--spatial-lr", dest="spatial_lr", type=float, default=None)
    # hybridgraph mechanism test (2026-09-09): bound the graph context before FiLM.
    # --graph-ctx-init F -> learnable scalar multiplier on the context, init F (small
    # NON-zero, e.g. 0.1); --graph-ctx-norm -> LayerNorm the context. Defaults (None /
    # off) reproduce the round-2 build exactly. See HYBRIDGRAPH_CLAIM_VERDICT_2026-09-09.md.
    ap.add_argument("--graph-ctx-init", dest="graph_ctx_init", type=float, default=None)
    ap.add_argument("--graph-ctx-norm", dest="graph_ctx_norm", action="store_true")
    # B2 round-3: v2-inherited batch/LR were mismatched to v3's window counts.
    # Removing the ~20x padding windows (D9) cut gradient steps ~20x at the
    # same epoch count -- GA (810 windows) got ONE batch/epoch = 100 steps
    # total, and losses were still descending at epoch 100. These expose the
    # knobs so the fix is a flag, not an edit.
    ap.add_argument("--raf", choices=["off", "channels", "prepend", "dual"], default="off",
                    help="retrieval-augmented forecasting: attach a top-1 cross-site retrieved episode "
                         "(cosine, data.attach_raf_context) as extra channels / prepended steps / a second "
                         "encoder. off = byte-identical to pre-flag.")
    ap.add_argument("--dropout", type=float, default=0.0,
                    help="Dropout rate for GRU layers (default 0.0 = no dropout)")
    ap.add_argument("--hidden", type=int, default=64,
                    help="GRU hidden dim (default 64; try 128 or 256 for more capacity)")
    ap.add_argument("--horizons", type=str, default="7,14",
                    help="Comma-separated forecast horizons in days (default 7,14)")
    ap.add_argument("--encoder", choices=["gru", "transformer", "patchtst"], default="gru",
                    help="Temporal encoder (default gru). transformer/patchtst: --hidden IS d_model "
                         "(GRU d_model = 2*hidden); depth = --n-gru-layers")
    ap.add_argument("--persist-skip", dest="persist_skip", choices=["off", "on"], default="off",
                    help="Anchor DO forecast on the last real observation: do_hat += gain_h * last_obs "
                         "(gain init 1, learned). Default off = byte-identical.")
    ap.add_argument("--contrastive", choices=["off", "on"], default="off",
                    help="Co-TSFA latent/output alignment loss (arXiv:2512.11526); default off = no extra forward/loss")
    ap.add_argument("--lambda-scale", dest="lambda_scale", type=float, default=1.0,
                    help="multiply both physics-loss weights by this value (sensitivity; default 1.0 = unchanged)")
    ap.add_argument("--contrastive-lambda", dest="contrastive_lambda", type=float, default=0.1,
                    help="Weight of L_align when --contrastive on (default 0.1)")
    ap.add_argument("--patch-size", dest="patch_size", type=int, default=7,
                    help="Patch length for --encoder patchtst (default 7)")
    ap.add_argument("--n-gru-layers", dest="n_gru_layers", type=int, default=2,
                    help="Number of GRU layers (default 2)")

    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--lr-p1", type=float, default=LR_PRETRAIN)
    ap.add_argument("--lr-p2", type=float, default=LR_FINETUNE)
    # Early stopping (methodology fix: epoch count stops being an arbitrary
    # tuned number). Default ON. --epochs-p1/-p2 above become the ceiling's
    # fallback ONLY when --no-early-stop is passed (then behavior is EXACTLY
    # fixed-epoch training, unchanged from before this flag existed);
    # --max-epochs-p1/-p2 are the ceiling used when early stopping is on.
    ap.add_argument("--early-stop", dest="early_stop", action="store_true", default=True)
    ap.add_argument("--no-early-stop", dest="early_stop", action="store_false")
    ap.add_argument("--patience", type=int, default=20)
    # Noise-floor fix (2026-08-25), phase-2 fine-tune only. Defaults reproduce
    # prior runs exactly (floor off, raw val criterion).
    ap.add_argument("--min-epochs", dest="min_epochs", type=int, default=0,
                    help="phase-2: no best_state capture / patience until epoch>=this")
    ap.add_argument("--val-smooth", dest="val_smooth", type=float, default=0.0,
                    help="phase-2: EMA momentum for the val criterion (0=raw, e.g. 0.7)")
    # Data-derived convergence floor (phase-2). conv-tol=0 -> disabled (exact old
    # behaviour). >0 -> no val-best accepted until the target's own train loss
    # plateaus (relative improvement over conv-window epochs < conv-tol).
    ap.add_argument("--conv-tol", dest="conv_tol", type=float, default=0.0,
                    help="phase-2: train-plateau tol; val-best blocked until train rel-improve<this")
    ap.add_argument("--conv-window", dest="conv_window", type=int, default=5,
                    help="phase-2: epochs window for the train-convergence test")
    ap.add_argument("--val-frac", dest="val_frac", type=float, default=0.15)
    ap.add_argument("--max-epochs-p1", dest="max_epochs_p1", type=int, default=400)
    ap.add_argument("--max-epochs-p2", dest="max_epochs_p2", type=int, default=400)
    # Additive, guarded: pretrain phase-1 source pool = data/pretrain_pool_v1's
    # harmonized multi-source sites (river/reservoir/estuary/lake), balanced
    # per body_type|thermal partition cell, instead of SOURCE_LAKES/all_wq_v3.
    # Fine-tune targets are unaffected. Default False = byte-identical to
    # the flag-off path.
    ap.add_argument("--pretrain-pool", dest="pretrain_pool", action="store_true", default=False)
    # Additive, guarded: on/off switch for the D8-style median-balance
    # oversample step (balance_pool_windows) applied to --pretrain-pool
    # windows. Default "median" = current behavior, byte-identical.
    # "off" skips the balancer entirely, leaving the pooled windows
    # imbalanced (uniform draw across all raw windows).
    ap.add_argument("--balance", choices=["median", "off", "smote"], default="median")
    # Additive, guarded: group each NERRS estuary reserve's harmonized
    # single-station files into ONE S>1 panel during --pretrain-pool, so
    # the spatial operator (--spatial phys) has real neighbor structure to
    # operate on in phase 1. Default False = every pool source stays S=1,
    # byte-identical to before. No effect without --pretrain-pool.
    ap.add_argument("--pool-multistation", dest="pool_multistation", action="store_true", default=False)
    # per_split (test-fit scaler) and window_mean (H-day mean target) reproduce the
    # rejected manuscript only; refuse them unless explicitly requested.
    ap.add_argument("--allow-rejected-modes", dest="allow_rejected_modes", action="store_true", default=False)
    ap.add_argument("--anchor-max-age", dest="anchor_max_age", type=int, default=0,
                    help="persist-skip anchor = most recent real DO within the last K days of the "
                         "window (0 = window's last day only). Persistence baseline stays 'today'.")
    ap.add_argument("--persist-gain", dest="persist_gain_mode", choices=["ls", "fixed1"], default="ls",
                    help="ls = learnable gain, least-squares init; fixed1 = frozen at 1 (model "
                         "predicts change from the anchor only)")
    ap.add_argument("--blank-channels", dest="blank_channels", default="",
                    help="comma list of input channels forced to missing for every site, "
                         "e.g. phyco,chla_rfu,fdom (Mendota 2019 sensor-scale break)")
    ap.add_argument("--test-days", dest="test_days", type=int, default=0,
                    help="fine-tune test = windows anchored in the last N calendar days (365 = one full "
                         "year); pre-test targets inside the test period are embargoed. 0 = last 10%%.")
    ap.add_argument("--save-preds", dest="save_preds", action="store_true", default=False,
                    help="write every scored DO test prediction to results/.../preds/<out-name>_<target>.csv")
    ap.add_argument("--extra-targets", dest="extra_targets", default="",
                    help="comma list added after the usual targets, e.g. Cahaba")
    ap.add_argument("--train-hide", dest="train_hide", default="",
                    help="lo,hi: hide this share of window days in each training sample, both phases (E4). Empty = off")
    ap.add_argument("--cahaba-panel", dest="cahaba_panel", choices=["v1", "v2"], default="v1",
                    help="Cahaba daily panel: v1 = data/cahaba_v1 (default), v2 = data/cahaba_v2 (adds Helena, West Blocton from IV)")
    ap.add_argument("--target-stations", dest="target_stations", action="append", default=[],
                    help="NAME=id1,id2,... keep only these stations of a target (repeat or separate NAME=... groups with ';'). Default off")
    ap.add_argument("--target-keep", dest="target_keep", type=float, default=None,
                    help="share (0-1] of target DO readings kept before the test period (thinning test). Default all")
    ap.add_argument("--sat-cap", dest="sat_cap", type=float, default=None,
                    help="fine-tune saturation bound = this quantile of target train DO/DOsat (e.g. 0.99)")
    ap.add_argument("--gap-stress", dest="gap_stress", action="store_true", default=False,
                    help="after testing, re-score with real window readings hidden (needs an anomaly --do-target)")
    ap.add_argument("--split-ratio", dest="split_ratio", default="",
                    help="chronological train/val/test percent over windows, e.g. 80,15,5. Embargoes "
                         "targets crossing both boundaries. Overrides --test-days and --val-frac.")
    ap.add_argument("--target-start", dest="target_start", default="",
                    help="per-target first date, e.g. Mendota=2016-01-01,Ohio=2020-01-01")
    ap.add_argument("--mendota-source", dest="mendota_source", choices=["merged", "hf"], default="merged",
                    help="Mendota DO rows: merged = LF+HF files (default), hf = 1 m buoy file only (LakeBeD-US match)")
    ap.add_argument("--lookback", dest="lookback", type=int, default=None,
                    help="input window length in days (default 14 = data.LOOKBACK). 21 = LakeBeD-US match")
    ap.add_argument("--only-targets", dest="only_targets", default="",
                    help="comma list: run only these targets (e.g. Mendota). Default all")
    ap.add_argument("--mendota-day", dest="mendota_day", choices=["utc", "lst"], default="utc",
                    help="Mendota HF day boundary: utc = ME_HF_wq_v3.csv (default), lst = ME_HF_wq_v3_lst.csv (UTC-6)")
    ap.add_argument("--zero-shot", dest="zero_shot", action="store_true", default=False,
                    help="skip phase 2: predict targets with the pretrained model and pretraining scalers; "
                         "target DO before the test inputs is hidden (needs --test-days)")
    ap.add_argument("--target-history-days", dest="target_history_days", type=int, default=None,
                    help="fine-tune each target on only its last N days before the test cut (needs --test-days)")
    ap.add_argument("--msaug", choices=["off", "temporal", "spatial", "both"], default="off",
                    help="Step 2 augmentation of pretraining-pool sites (model_v3/msaug.py); needs --pretrain-pool")
    ap.add_argument("--msaug-decomp", dest="msaug_decomp", choices=["mssa", "harmonic", "har"], default="mssa")
    ap.add_argument("--msaug-copies", dest="msaug_copies", type=int, default=2,
                    help="synthetic copies per eligible site (temporal) / per partition (spatial)")
    ap.add_argument("--msaug-share", dest="msaug_share", type=float, default=0.0,
                    help="cap on synthetic share of pool windows, e.g. 0.4; 0 = no cap")
    ap.add_argument("--msaug-gap-fill", dest="msaug_gap_fill", type=int, default=0,
                    help="max consecutive missing days filled (linear) inside a donor run; 0 = none")
    ap.add_argument("--msaug-cells", dest="msaug_cells", default="",
                    help="comma list of body types eligible as donors, e.g. river,reservoir; empty = all")
    ap.add_argument("--msaug-cell-share", dest="msaug_cell_share", type=float, default=0.0,
                    help="per-cell cap: synthetic <= this share of EACH balancing cell's real windows "
                         "(e.g. 0.4); 0 = off (global --msaug-share only)")
    ap.add_argument("--msaug-alpha-seasonal", dest="msaug_alpha_seasonal", default="0.7,1.3")
    ap.add_argument("--msaug-alpha-synoptic", dest="msaug_alpha_synoptic", default="0.5,1.5")
    ap.add_argument("--msaug-dt", dest="msaug_dt", default="-2,2", help="coupled temperature shift range, degC")
    ap.add_argument("--target-aug", dest="target_aug", type=int, default=0,
                    help="HAR-aug on the TARGET (model_v3/haraug.py): K synthetic copies of the target's train-period DO "
                         "added to the fine-tune training windows only; 0 = off. Needs --pretrain-pool and --test-days")
    ap.add_argument("--diel-features", dest="diel_features", action="store_true", default=False,
                    help="extra inputs: LST-day DO/temp max, min, range (data/diel_features_v1)")
    ap.add_argument("--components-input", dest="components_input", action="store_true", default=False,
                    help="extra inputs: causal trend / seasonal / synoptic components of DO/DOsat (msaug.causal_components)")
    ap.add_argument("--out-dir", dest="out_dir", default="",
                    help="write the result CSV, preds/ and gapstress/ here instead of results/v3_rerun")
    ap.add_argument("--pool-dir", dest="pool_dir", default="",
                    help="pretraining pool directory (repo-relative or absolute); default '' = data/pretrain_pool_v1")
    ap.add_argument("--balance-target", dest="balance_target", type=int, default=0,
                    help="fixed per-cell window count for pool balancing; 0 = median of cells (default)")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    BALANCE_TARGET = args.balance_target
    if args.pool_dir:
        POOL_DIR = REPO_ROOT / args.pool_dir  # absolute --pool-dir overrides REPO_ROOT in the join
        NERRS_STATIONS_CSV = POOL_DIR / "raw" / "nerrs" / "noaa-nerrs" / "sampling_stations.csv"
    args.horizons_list = [int(h) for h in args.horizons.split(",")]
    D.HORIZONS = args.horizons_list
    D.N_HORIZONS = len(args.horizons_list)
    D.ANCHOR_MAX_AGE = args.anchor_max_age
    PERSIST_GAIN_MODE = args.persist_gain_mode
    MENDOTA_DAY = args.mendota_day
    ZERO_SHOT = args.zero_shot
    if args.target_history_days is not None and args.target_history_days < 1:
        raise SystemExit("--target-history-days must be >= 1")
    if ZERO_SHOT and args.target_history_days is not None:
        raise SystemExit("--zero-shot and --target-history-days are exclusive")
    TARGET_HISTORY_DAYS = args.target_history_days
    OUT_DIR = Path(args.out_dir).resolve() if args.out_dir else None
    DIEL_ON, COMP_ON = args.diel_features, args.components_input
    if DIEL_ON or COMP_ON:
        # append (in place: build_station_panel_v3 / make_windows_v3 bind D.DYN_COLS as a default argument)
        D.DYN_COLS.extend((DIEL_FEATS if DIEL_ON else []) + (COMP_COLS if COMP_ON else []))
        D.N_DYN = len(D.DYN_COLS)
        print(f"Input channels: {D.N_DYN} ({', '.join(D.DYN_COLS)})")
    if args.msaug != "off" and not args.pretrain_pool:
        raise SystemExit("--msaug needs --pretrain-pool (it augments pool sites only)")
    if args.msaug_decomp == "har" and args.msaug not in ("off", "temporal"):
        raise SystemExit("--msaug-decomp har supports --msaug temporal only (not spatial / both)")
    if args.target_aug < 0:
        raise SystemExit("--target-aug must be >= 0")
    if args.target_aug > 0:
        if not args.pretrain_pool:
            raise SystemExit("--target-aug needs --pretrain-pool (cell fits come from the pool sites)")
        if args.zero_shot:
            raise SystemExit("--target-aug cannot be combined with --zero-shot (no target train data)")
        if args.test_days <= 0:
            raise SystemExit("--target-aug needs --test-days")
        if args.split_ratio or DIEL_ON or COMP_ON or getattr(args, "raf", "off") != "off" or args.spatial == "hybridgraph" \
                or args.impute == "retrieval" or args.cond == "partition":
            raise SystemExit("--target-aug is not implemented with --split-ratio, --diel-features, --components-input, "
                             "--raf, --spatial hybridgraph, --impute retrieval or --cond partition")
    if not 0.0 <= args.msaug_share < 1.0:
        raise SystemExit("--msaug-share must be in [0, 1)")
    if not 0.0 <= args.msaug_cell_share < 1.0:
        raise SystemExit("--msaug-cell-share must be in [0, 1)")
    for _kv in filter(None, (s.strip() for s in args.target_start.split(","))):
        _k, _, _v = _kv.partition("=")
        try:
            pd.Timestamp(_v)
        except Exception:
            raise SystemExit(f"--target-start: bad entry {_kv!r}, expected Name=YYYY-MM-DD")
        TARGET_START[_k.strip()] = _v.strip()
    if args.test_days < 0:
        raise SystemExit("--test-days must be >= 0")
    args.split_ratio_list = None
    if args.split_ratio:
        try:
            _r = [float(x) for x in args.split_ratio.split(",")]
        except ValueError:
            raise SystemExit(f"--split-ratio: expected three numbers like 80,15,5, got {args.split_ratio!r}")
        if len(_r) != 3 or min(_r) <= 0 or abs(sum(_r) - 100) > 1e-6:
            raise SystemExit("--split-ratio: three positive percents summing to 100, e.g. 80,15,5")
        if args.test_days:
            raise SystemExit("--split-ratio and --test-days are alternatives; pass one")
        args.split_ratio_list = _r
    D.BLANK_CHANNELS = tuple(c.strip() for c in args.blank_channels.split(",") if c.strip())
    _bad = [c for c in D.BLANK_CHANNELS if c not in D.DYN_COLS]
    if _bad:
        raise SystemExit(f"--blank-channels: unknown channel(s) {_bad}; valid: {D.DYN_COLS}")
    if args.anchor_max_age < 0 or args.anchor_max_age >= D.LOOKBACK:
        raise SystemExit(f"--anchor-max-age must be in [0, {D.LOOKBACK - 1}]")
    # Recompute PRETRAIN_HORIZONS after override so pretrain uses the same horizons
    # PRETRAIN_HORIZONS recomputed inline at phorizons assignment
    # B2 round-3: rebind the training-scale globals from the CLI so batch size
    # and learning rates are recorded in the results header like every other
    # knob. Defaults reproduce the round-2 behaviour exactly.
    BATCH_SIZE = args.batch_size
    CONTRASTIVE_LAMBDA = args.contrastive_lambda if args.contrastive == "on" else 0.0
    globals()["CAHABA_PANEL"] = args.cahaba_panel
    globals()["LAMBDA_SCALE"] = args.lambda_scale
    if args.lambda_scale != 1.0:
        print(f"[lambda-scale] Physics-loss weights multiplied by {args.lambda_scale} (sensitivity run).", flush=True)
    globals()["MENDOTA_SOURCE"] = args.mendota_source
    if args.lookback is not None:
        if not 2 <= args.lookback <= 60:
            raise SystemExit("--lookback must be in [2, 60] (encoder positional table has 64 slots)")
        D.LOOKBACK = args.lookback
        print(f"[lookback] Input window = {D.LOOKBACK} days for pretraining and fine-tuning (default 14). "
              f"The decay-input time cap inside the model stays at 14 days (model.py DecayInput default).")
    for grp in (g for a in args.target_stations for g in a.split(";") if g.strip()):
        tname, _, tids = grp.partition("=")
        if not tids:
            raise SystemExit("--target-stations needs NAME=id1,id2,...")
        TARGET_STATIONS[tname.strip()] = [i.strip() for i in tids.split(",") if i.strip()]
    if args.target_keep is not None:
        if not 0 < args.target_keep <= 1:
            raise SystemExit("--target-keep must be in (0, 1]")
        globals()["TARGET_KEEP"] = args.target_keep
    if args.sat_cap is not None:
        if not 0.5 <= args.sat_cap <= 1:
            raise SystemExit("--sat-cap must be a quantile in [0.5, 1]")
        globals()["SAT_CAP_Q"] = args.sat_cap
    if args.train_hide:
        globals()["TRAIN_HIDE"] = tuple(float(v) for v in args.train_hide.split(","))
    DO_TARGET_MODE = args.do_target
    if (args.scale_mode == "per_split" or args.target_mode == "window_mean") and not args.allow_rejected_modes:
        raise SystemExit("--scale-mode per_split / --target-mode window_mean are the rejected manuscript's "
                         "methods (test-fit scaler leak; H-day mean target). Pass --allow-rejected-modes "
                         "only to reproduce old results.")
    if args.persist_skip == "on" and getattr(args, "pool_multistation", False):
        raise SystemExit("--persist-skip is not wired into --pool-multistation training")
    LR_PRETRAIN = args.lr_p1
    LR_FINETUNE = args.lr_p2
    if args.smoke:
        args.epochs_p1 = 2; args.epochs_p2 = 2
        # Cap the early-stopping ceiling too (--smoke's whole point is a
        # fast sanity run) -- only tightens the default (400), never
        # loosens an explicit --max-epochs-pN the caller passed.
        if args.early_stop:
            args.max_epochs_p1 = min(args.max_epochs_p1, 40)
            args.max_epochs_p2 = min(args.max_epochs_p2, 40)
        lakes = SMOKE_LAKES_PARTITION if args.cond == "partition" else SMOKE_LAKES
        targets = ["Mendota", "Tolo"]
        out_dir = REPO_ROOT / "results" / "v3_smoke"
    else:
        lakes = D.SOURCE_LAKES
        targets = ["Mendota", "Tolo", "GA", "Ohio"]
        out_dir = REPO_ROOT / "results" / "v3_rerun"
    if OUT_DIR is not None:
        out_dir = OUT_DIR
    targets += [t for t in args.extra_targets.split(",") if t]
    if args.only_targets:
        keep = [t for t in args.only_targets.split(",") if t]
        targets = [t for t in targets if t in keep]
        print(f"[only-targets] Running targets {targets} only (pretraining unchanged).")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"{'='*70}\nPISTNN-ST v3 run.py  smoke={args.smoke}  spatial={args.spatial}  "
          f"cond={args.cond}  lambda={args.lam}  chla={args.chla}  missing={args.missing}  "
          f"window={args.window}  pretrain_horizons={args.pretrain_horizons}  "
          f"seed={args.seed}\nDevice: {DEVICE}  Data: {DATA_DIR}\n{'='*70}")
    if args.spatial == "hybridgraph" and (getattr(args, "pool_multistation", False) or args.cond == "partition"):
        print("WARNING [hybridgraph]: --pool-multistation and --cond partition are NOT wired to the graph; "
              "this run falls back to NO graph context (equivalent to --spatial off) despite the header. "
              "Do not report it as a hybridgraph result.")

    if getattr(args, "raf", "off") != "off":
        if getattr(args, "pool_multistation", False):
            raise SystemExit("--raf is not implemented with --pool-multistation")
        print(f"RAF mode: {args.raf} (archive is built during pretrain; its size is logged there)")

    check_ga_edge_alignment()

    # --pretrain-pool (additive, guarded): swap the phase-1 source roster,
    # descriptors, and cond-stats to the harmonized multi-source pool.
    # Targets (load_tolo/ga/ohio/mendota) stay on DATA_DIR/all_wq_v3 below,
    # unaffected by this flag.
    pool_partition_map = None
    if args.pretrain_pool:
        if not args.smoke:
            lakes, pool_partition_map = D.load_pool_roster(POOL_DIR)
        else:
            # --smoke restricts the roster the same way it restricts
            # SOURCE_LAKES on the flag-off path; narrow the pool roster
            # to a few sites so --smoke stays fast.
            all_pool_ids, pool_partition_map = D.load_pool_roster(POOL_DIR)
            lakes = all_pool_ids[:3]
            # --pool-multistation smoke (additive): the default 3-site smoke
            # roster (all_pool_ids[:3]) is just the first 3 alphabetical pool
            # ids and may not cover a whole NERRS reserve. Add the GTM
            # reserve's 4 station ids (deduplicated) so the S>1 panel path
            # has something to build and the smoke run actually exercises
            # it. No effect without --pool-multistation.
            if args.pool_multistation:
                for sid in NERRS_RESERVES["GTM"]:
                    if sid not in lakes:
                        lakes.append(sid)
        # --cond archetype (additive): use the enriched pool descriptor
        # (site_descriptors_pool_v1_arch.csv, built by
        # data/pretrain_pool_v1/build_site_descriptors_arch.py; the
        # original site_descriptors_pool_v1.csv is untouched) so the
        # LakeBed sites' morphology columns are available for the FiLM
        # vector. Falls back to the plain pool descriptor for every other
        # --cond value, byte-identical to before.
        pool_desc_name = "site_descriptors_pool_v1_arch.csv" if args.cond in ("archetype", "archetype_input") else "site_descriptors_pool_v1.csv"
        desc_df = D.load_site_descriptors(POOL_DIR / pool_desc_name)
        cond_stats = D.fit_cond_stats(desc_df, lakes)
    else:
        desc_df = D.load_site_descriptors(DATA_DIR / "site_descriptors_v3.csv")
        cond_stats = D.fit_cond_stats(desc_df, D.SOURCE_LAKES)
    ohio_df = pd.read_csv(DATA_DIR / "Ohio_wq_v3.csv", usecols=["station_id", "drain_area_sqmi"])
    ohio_drain_stats = D.fit_drain_area_stats(ohio_df)
    # --cond archetype (additive): morphology z-stats fit on the same
    # source-site roster as cond_stats. None on every other --cond path
    # (unused there).
    morph_stats = D.fit_archetype_cond_stats(desc_df, lakes if args.pretrain_pool else D.SOURCE_LAKES) \
        if args.cond in ("archetype", "archetype_input") else None

    set_seed(args.seed)
    t1 = time.time()
    base, bucket_lib = None, None
    if args.cond == "partition":
        print("\n--- Phase 1: pretrain (per-bucket, D8 partition arm) ---")
        bucket_lib = pretrain_partition(DATA_DIR, lakes, args, desc_df, cond_stats)
    else:
        print("\n--- Phase 1: pretrain ---")
        base = pretrain(DATA_DIR, lakes, args, desc_df, cond_stats,
                         pool_mode=args.pretrain_pool, partition_map=pool_partition_map,
                         morph_stats=morph_stats)
    print(f"Phase 1 wall-clock: {(time.time()-t1)/60:.2f} min")

    t2 = time.time()
    print("\n--- Phase 2: fine-tune + evaluate ---")
    rows, window_notes = finetune_and_evaluate(DATA_DIR, base, args, targets, desc_df, cond_stats, ohio_drain_stats,
                                                bucket_lib=bucket_lib, morph_stats=morph_stats)
    print(f"Phase 2 wall-clock: {(time.time()-t2)/60:.2f} min")

    df_out = pd.DataFrame(rows)
    header = [
        f"# script=model_v3/run.py", f"# seed={args.seed}", f"# data_path={DATA_DIR}",
        f"# date={pd.Timestamp.utcnow().isoformat()}", f"# git_rev={_git_rev()}",
        f"# smoke={args.smoke}", f"# spatial={args.spatial}", f"# cond={args.cond}",
        f"# lambda={args.lam}", f"# chla={args.chla}", f"# missing={args.missing}",
        f"# no_transfer={args.no_transfer}", f"# dt_cap={args.dt_cap}",
        f"# window={args.window}", f"# pretrain_horizons={args.pretrain_horizons}",
        f"# epochs_p1={args.epochs_p1}", f"# epochs_p2={args.epochs_p2}",
        f"# batch_size={args.batch_size}", f"# lr_p1={args.lr_p1}", f"# lr_p2={args.lr_p2}",
        f"# early_stop={args.early_stop}", f"# patience={args.patience}", f"# val_frac={args.val_frac}",
        f"# max_epochs_p1={args.max_epochs_p1}", f"# max_epochs_p2={args.max_epochs_p2}",
    ]
    # Phase-1 stopping epoch(s) -- one line for the global/global_cond arm,
    # one per bucket for the partition arm (each bucket is its own
    # _pretrain_group call with its own early-stopping run).
    if args.cond == "partition":
        for bn, tgt_base in (bucket_lib or {}).items():
            si = tgt_base["stop_info"]
            header.append(f"# p1_stop_bucket_{bn}: stopping_epoch={si['stopping_epoch']} "
                           f"best_epoch={si['best_epoch']} best_val_loss={si['best_val_loss']}")
    elif base is not None:
        si = base["stop_info"]
        header.append(f"# p1_stop: stopping_epoch={si['stopping_epoch']} "
                       f"best_epoch={si['best_epoch']} best_val_loss={si['best_val_loss']}")
    # p2_stopping_epoch/p2_best_epoch/p2_best_val_loss/p2_early_stop are
    # recorded per-row in the CSV body (finetune_and_evaluate) since each
    # target fine-tunes independently.
    # B2 round-2 fix 3: per-target obs-tolerance, recorded in the header
    # ("record the tolerance used per target in the results header").
    for note in window_notes:
        header.append(f"# window_obs_tolerance_{note}")
    out_name = args.out_name or f"v3_{'smoke' if args.smoke else 'rerun'}_{args.spatial}_{args.cond}_{args.lam}_{args.chla}.csv"
    out_csv = out_dir / out_name
    with open(out_csv, "w") as f:
        f.write("\n".join(header) + "\n")
        df_out.to_csv(f, index=False)
    print(f"\nResults CSV: {out_csv}  ({len(df_out)} rows)")
    print(f"\nTotal wall-clock: {(time.time()-t0)/60:.2f} min")
