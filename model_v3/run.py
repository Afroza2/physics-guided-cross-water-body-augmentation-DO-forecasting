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
./raw/codebase/.venv/bin/python model_v3/run.py --smoke \
    --spatial gated --cond global_cond --lambda adaptive --chla on
(run from PISTNN_paper_repro/, or DATA_DIR below will not resolve)
"""
import argparse
import subprocess
import sys
import time
import warnings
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
MAC_ROOT = Path("./raw")  # READ-ONLY, edge-feature assets only
GA_FLOWPATH_XLSX = MAC_ROOT / "GA_station_flowpath_COMID_final.xlsx"
GA_ADJACENCY_XLSX = MAC_ROOT / "GA_adjacency_trueHydroseq_24km_joined.xlsx"

BATCH_SIZE = 1024
LR_PRETRAIN = 0.0004
LR_FINETUNE = 0.0005
DEVICE = torch.device("cpu")  # CPU/CUDA only, matching v2 -- never MPS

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
    edge, status = D.build_edge_features_ga(stations, GA_FLOWPATH_XLSX, GA_ADJACENCY_XLSX, coords)
    print(f"  GA roster: {len(stations)} stations (23362095 included, per coordinator correction 2026-08-19)")
    print(f"  GA edge-asset load status: {status!r}")
    if status == "full":
        print("  Loaded cleanly: xlsx station-id set == panel roster exactly.")
    elif status == "partial":
        print("  Partial: covered pairs use flow-path distance/direction; the uncovered "
              "station's pairs fall back to haversine (see WARNING above for the exact id).")
    else:
        print("  Fallback: xlsx assets unreadable; all pairs use haversine.")
    return status


# ---------------------------------------------------------------------
# Target registry
# ---------------------------------------------------------------------
def load_mendota(dd):
    df = D.load_lake_v3(dd, "ME")
    return df, None, None  # station_col=None (S=1), no coords needed


def load_tolo(dd):
    f = dd / "Tolo_1997_2004_wq_v3.csv"
    df = D.parse_datetime(pd.read_csv(f, low_memory=False))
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


TARGET_LOADERS = {"Mendota": load_mendota, "Tolo": load_tolo, "GA": load_ga, "Ohio": load_ohio}
TARGET_COND_ID = {
    "Mendota": lambda station: "ME",
    "Tolo": lambda station: f"Tolo_{station}",
    "GA": lambda station: f"GA_{station}",
    "Ohio": lambda station: f"OH_{station}",
}


def build_edge_feats_for_target(name, df, station_col, stations, coords):
    if name == "Mendota":
        return D.build_edge_features_haversine(stations), "trivial", 2
    if name == "Tolo":
        coords_csv = DATA_DIR / "tolo_station_coords_v3.csv"
        return D.build_edge_features_tolo(stations, coords_csv), "tolo_haversine", 3
    if name == "GA":
        edge, status = D.build_edge_features_ga(stations, GA_FLOWPATH_XLSX, GA_ADJACENCY_XLSX, coords)
        return edge, status, 4
    if name == "Ohio":
        drain_area_by_station = df.groupby(station_col)["drain_area_sqmi"].first().astype(float).to_dict()
        return D.build_edge_features_ohio(stations, coords, drain_area_by_station), "ohio_chains", 4
    return D.build_edge_features_haversine(stations, coords), "haversine_default", 2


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


def remap_head_for_finetune(state_dict, pretrain_horizons, finetune_horizons=tuple(D.HORIZONS)):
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

    sat = L.do_sat_torch(phys_T, phys_S)
    raw_sat_resid = do_hat_raw - sat  # signed, UNCLAMPED -- the term's own "residual" (fix 1)
    sat_pen = torch.relu(raw_sat_resid) ** 2
    sdenom = m_T.sum()
    l_sat = (sat_pen * m_T).sum() / sdenom if sdenom.item() > 0 else (sat_pen * m_T).sum()

    frac_fd = float(fd_valid.mean().item())
    frac_sat = float(m_T.mean().item())
    frac_G = float(G_valid.mean().item())
    return l_fd, l_sat, frac_fd, frac_sat, frac_G, resid, fd_valid, raw_sat_resid


# ---------------------------------------------------------------------
# Core train loop
# ---------------------------------------------------------------------
def train_pistnn(model, batch, edge_feats_t, sy_do, sy_chla, phys_params, epochs, lr, phase,
                  cond_t, lambda_mode, chla_mode, log_prefix="", horizons=None):
    (X, M, dt, clim, day_sin, day_cos, station_mask, y_do_log, m_do, y_chla_log, m_chla,
     phys_T, phys_TN, phys_TP, phys_S, m_T, m_TN, m_TP, do_last_obs, do_last_mask) = batch
    n = X.shape[0]
    model = model.to(DEVICE).float(); model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    k_a_module = L.ReaerationRate().to(DEVICE)
    opt_ka = torch.optim.Adam(k_a_module.parameters(), lr=lr)
    edge_feats_t = edge_feats_t.to(DEVICE)
    Kn, Kp, Tref = phys_params["Kn"], phys_params["Kp"], phys_params["Tref"]
    horizons = D.HORIZONS if horizons is None else horizons  # B2 round-2 fix 4: caller-supplied horizons
    horizons_t = torch.tensor([float(h) for h in horizons]).view(1, 1, -1)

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
        ep_loss = 0.0; viol_epoch = []; nb = 0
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

            do_hat_raw = torch.expm1(sy_do.inverse_transform_torch(do_hat))
            if chla_hat is not None:
                chla_hat_raw = torch.expm1(sy_chla.inverse_transform_torch(chla_hat))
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

            if lambda_mode == "fixed":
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
                    grad_fd_mean = float(np.mean([g.abs().mean().item() for g in grads_fd if g is not None])) \
                        if any(g is not None for g in grads_fd) else 0.0
                    grad_sat_mean = float(np.mean([g.abs().mean().item() for g in grads_sat if g is not None])) \
                        if any(g is not None for g in grads_sat) else 0.0
                    lam_fd = L.adaptive_lambda_update(lam_fd, grad_data_max, grad_fd_mean)
                    lam_sat = L.adaptive_lambda_update(lam_sat, grad_data_max, grad_sat_mean)
                lam_fd_use, lam_sat_use = lam_fd, lam_sat
                l_fd_for_loss, l_sat_for_loss = l_fd_norm, l_sat_norm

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
        print(f"    {log_prefix}[phase {phase}] epoch {epoch+1}/{epochs}  loss={ep_loss/max(nb,1):.4f}  "
              f"lambda_fd={lam_fd_use:.5f}  lambda_sat={lam_sat_use:.5f}  "
              f"rms_ema_fd={rms_fd_log:.5f}  rms_ema_sat={rms_sat_log:.5f}  "
              f"DOsat_violation_rate={v:.4f}  frac_fd={frac_fd:.3f}  frac_sat={frac_sat:.3f}  frac_G={frac_G:.3f}")
    return model, violation_history, lambda_history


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
    )


# ---------------------------------------------------------------------
# Phase 1: pretrain (D8 arms)
# ---------------------------------------------------------------------
def pretrain(dd, lakes, args, desc_df, cond_stats):
    return _pretrain_group(dd, lakes, args, desc_df, cond_stats, log_prefix="[pretrain-global] ")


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


def _pretrain_group(dd, lakes, args, desc_df, cond_stats, log_prefix="[pretrain-global] "):
    # B2 round-2 fix 4: --pretrain-horizons picks the horizon set pretrain
    # windows/heads are built at. Default "task" == round-1's ACTUAL
    # behavior (pretrain already used D.HORIZONS=[7,14], same as fine-tune)
    # -- see DESIGN_DELTA.md for the discrepancy this resolves against the
    # handoff plan's "1 = current" framing (that describes model_v2/the
    # original paper, not this script's round-1 code, which never used
    # horizon=1 anywhere).
    phorizons = PRETRAIN_HORIZONS[args.pretrain_horizons]
    all_w = []
    for lid in lakes:
        df = D.load_lake_v3(dd, lid)
        if df is None or len(df) < 20:
            print(f"  [pretrain] {lid}: no/short data, skipped"); continue
        panel = D.build_station_panel_v3(df, station_col=None, train_frac=0.9)
        if args.missing == "ffill":
            panel = D.panel_to_ffill_compat(panel)
        w = D.make_windows_v3(panel, D.LOOKBACK, phorizons, window_mode=args.window)
        if w is None:
            print(f"  [pretrain] {lid}: <10 windows, skipped"); continue
        w["lake_id"] = lid
        w["phys_params"] = D.get_phys_dict(df)
        all_w.append(w)
        print(f"  [pretrain] {lid}: {w['X'].shape[0]} windows")
    if not all_w:
        raise RuntimeError("pretrain: no source lakes produced windows")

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

    sG = Scaler().fit(X_all.reshape(-1, X_all.shape[-1])[~np.isnan(X_all.reshape(-1, X_all.shape[-1])).any(1)])
    # NaNs already handled: DecayInput consumes raw X with NaN->0 upstream; scaling is applied only
    # to the RAW dynamic channels the decay module reads BEFORE the model (matching v2's practice of
    # scaling GRU_COLS). We scale X in-place (NaN->0 first, matching v2's zero-fill-then-scale order).
    X_all_f = np.nan_to_num(X_all, nan=0.0)
    flat = X_all_f.reshape(-1, X_all_f.shape[-1])
    sG = Scaler().fit(flat)
    X_all_s = sG.transform(flat).reshape(X_all_f.shape).astype(np.float32)

    y_do_log = np.log1p(np.clip(y_do_all, 0, None))
    y_chla_log = np.log1p(np.clip(y_chla_all, 0, None))
    sy_do = fit_target_scaler(y_do_log, m_do_all)
    sy_chla = fit_target_scaler(y_chla_log, m_chla_all)
    y_do_log_s = sy_do.transform(y_do_log.reshape(-1, 1)).reshape(y_do_log.shape).astype(np.float32)
    y_chla_log_s = sy_chla.transform(y_chla_log.reshape(-1, 1)).reshape(y_chla_log.shape).astype(np.float32)

    cond_vecs = None
    if args.cond == "global_cond":
        cond_list = []
        for w in all_w:
            cv = D.cond_vector_for_site(desc_df, w["lake_id"], cond_stats)
            cond_list.append(np.tile(cv[None, None, :], (w["X"].shape[0], 1, 1)))
        cond_vecs = np.concatenate(cond_list, axis=0).astype(np.float32)

    edge_feats = D.build_edge_features_haversine(["SITE0"])  # S=1, trivial self-loop for pretrain

    packed = {"X": X_all_s, "M": M_all, "dt": dt_all, "clim": clim_all, "day_sin": sin_all, "day_cos": cos_all,
              "station_mask": mask_all, "y_do_log_s": y_do_log_s, "m_do": m_do_all,
              "y_chla_log_s": y_chla_log_s, "m_chla": m_chla_all,
              "phys_T": phys_T_all, "phys_TN": phys_TN_all, "phys_TP": phys_TP_all, "phys_S": phys_S_all,
              "m_T": m_T_all, "m_TN": m_TN_all, "m_TP": m_TP_all,
              "do_last_obs": last_all, "do_last_mask": last_mask_all}
    tensors = to_tensors(packed, edge_dim=2)
    cond_t = torch.from_numpy(cond_vecs).float() if cond_vecs is not None else None

    set_seed(args.seed)
    heads = "dual" if args.chla == "on" else "do_only"
    model = PISTNN_ST_v3(n_dyn_channels=D.N_DYN, cond_dim=D.COND_DIM, edge_dim=2,
                          spatial="off", use_film=(args.cond == "global_cond"), heads=heads,
                          n_horizons=len(phorizons))
    # Phase 1 has NO spatial structure by design (D4: "Phase 1 learns the
    # temporal, site-agnostic process") -- spatial is always off in pretrain
    # regardless of --spatial, which governs phase 2 only. This already
    # satisfies F1(a) (D10 follow-up): with spatial="off" there is no
    # StationAttentionGated module at all (model.attn is None), so
    # pretraining is structurally, unconditionally spatial-free -- no gate
    # parameter exists to freeze.
    phys_params_pooled = D.get_phys_dict(pd.concat([D.load_lake_v3(dd, lk) for lk in lakes
                                                      if D.load_lake_v3(dd, lk) is not None],
                                                     ignore_index=True, sort=False))
    model, viol_hist, lam_hist = train_pistnn(
        model, tensors, torch.from_numpy(edge_feats).float(), sy_do, sy_chla, phys_params_pooled,
        args.epochs_p1, LR_PRETRAIN, phase=1, cond_t=cond_t, lambda_mode=args.lam, chla_mode=args.chla,
        log_prefix=log_prefix, horizons=phorizons)
    return {"state_dict": model.state_dict(), "sG": sG, "sy_do": sy_do, "sy_chla": sy_chla,
            "heads": heads, "viol_hist": viol_hist, "lam_hist": lam_hist, "pretrain_horizons": phorizons}


# ---------------------------------------------------------------------
# Phase 2: fine-tune per target
# ---------------------------------------------------------------------
def finetune_and_evaluate(dd, base, args, target_names, desc_df, cond_stats, ohio_drain_stats=None,
                           bucket_lib=None):
    rows = []
    window_notes = []  # B2 round-2 fix 3: per-target obs-tolerance, for the results-CSV header
    for name in target_names:
        loader = TARGET_LOADERS.get(name)
        if loader is None:
            print(f"  [finetune] {name}: no loader, skipped"); continue
        df, station_col, kind = loader(dd)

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

        panel = D.build_station_panel_v3(df, station_col, train_frac=0.9)
        if args.missing == "ffill":
            panel = D.panel_to_ffill_compat(panel)
        w = D.make_windows_v3(panel, D.LOOKBACK, D.HORIZONS, window_mode=args.window)
        if w is None:
            print(f"  [finetune] {name}: <10 windows, skipped"); continue
        if args.window == "obs":
            note = (f"{name}: obs_tolerance_days={w['obs_tolerance_days']} "
                    f"obs_median_spacing_days={w['obs_median_spacing_days']:.2f}")
            window_notes.append(note)
            print(f"  [finetune] {name}: window_mode=obs {note}")
        n = w["X"].shape[0]
        stations = w["stations"]
        print(f"  [finetune] {name}: S={len(stations)} stations, {n} windows")

        if station_col:
            coords = D.coords_from_columns(df, station_col, "lat", "lon") if "lat" in df.columns else None
        else:
            coords = None
        edge_feats, edge_status, edge_dim = build_edge_feats_for_target(name, df, station_col, stations, coords)

        n_train = int(round(n * 0.9))
        train_idx = np.arange(0, n_train)
        test_idx = np.arange(n_train, n)
        if len(test_idx) < 5:
            print(f"  [finetune] {name}: test split too small ({len(test_idx)}), skipped"); continue

        X_f = np.nan_to_num(w["X"], nan=0.0)
        Xtr = X_f[train_idx]; Xte = X_f[test_idx]
        sG = Scaler().fit(Xtr.reshape(-1, Xtr.shape[-1]))
        Xtr_s = sG.transform(Xtr.reshape(-1, Xtr.shape[-1])).reshape(Xtr.shape).astype(np.float32)
        Xte_s = sG.transform(Xte.reshape(-1, Xte.shape[-1])).reshape(Xte.shape).astype(np.float32)
        X_all_s = np.concatenate([Xtr_s, Xte_s], axis=0)

        y_do_log = np.log1p(np.clip(w["y_do"], 0, None))
        y_chla_log = np.log1p(np.clip(w["y_chla"], 0, None))
        sy_do = fit_target_scaler(y_do_log[train_idx], w["m_do"][train_idx])
        sy_chla = fit_target_scaler(y_chla_log[train_idx], w["m_chla"][train_idx])
        y_do_log_s = sy_do.transform(y_do_log.reshape(-1, 1)).reshape(y_do_log.shape).astype(np.float32)
        y_chla_log_s = sy_chla.transform(y_chla_log.reshape(-1, 1)).reshape(y_chla_log.shape).astype(np.float32)

        cond_t = None
        if args.cond == "global_cond":
            cond_id_fn = TARGET_COND_ID.get(name, lambda s: None)
            drain_by_station = None
            if name == "Ohio":
                drain_by_station = df.groupby(station_col)["drain_area_sqmi"].first().to_dict()
            cond_arr = np.zeros((len(stations), D.COND_DIM), dtype=np.float32)
            for si, s in enumerate(stations):
                site_id = cond_id_fn(s)
                da = drain_by_station.get(s) if drain_by_station else None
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
                  "do_last_obs": w["do_last_obs"], "do_last_mask": w["do_last_mask"]}
        tensors_all = to_tensors(packed, edge_dim)

        def sub(idx):
            return tuple(t[idx] for t in tensors_all)

        set_seed(args.seed)
        heads = tgt_base["heads"]
        model = PISTNN_ST_v3(n_dyn_channels=D.N_DYN, cond_dim=D.COND_DIM, edge_dim=edge_dim,
                              spatial=args.spatial, use_film=(args.cond == "global_cond"), heads=heads)
        # Load the pretrained encoder/heads (strict=False: the fine-tune
        # model may add a StationAttentionGated/FiLM module the pretrain
        # model never had -- D4/D5's whole point is that phase 2 starts
        # from EXACTLY the pretrained temporal model, with any new spatial
        # module initialized to its own identity, not loaded from phase 1).
        # B2 round-2 fix 4: remap the pretrained do_head/chla_head rows to
        # the fine-tune model's [7,14] horizon order first (identity when
        # --pretrain-horizons task, the default -- see remap_head_for_finetune).
        pretrain_sd = remap_head_for_finetune(tgt_base["state_dict"], tgt_base["pretrain_horizons"])
        missing, unexpected = model.load_state_dict(pretrain_sd, strict=False)
        # F1 (D10 follow-up): hard-freeze the gate at 0 for S==1 fine-tune
        # targets (Mendota) -- self-attention across one station is a
        # meaningless extra residual block (B2_ROUND2_FINDINGS.md D5/D10).
        # Re-enable (still at its 0.0 construction-time init) for S>1
        # targets -- see model.set_gate_frozen's docstring for why calling
        # this after load_state_dict is safe (pretrain checkpoints never
        # carry an attn.gate key).
        model.set_gate_frozen(len(stations) == 1)

        train_tensors = sub(train_idx)
        cond_train = cond_t_full[train_idx] if cond_t_full is not None else None
        phys_params = D.get_phys_dict(df)
        model, viol_hist, lam_hist = train_pistnn(
            model, train_tensors, torch.from_numpy(edge_feats).float(), sy_do, sy_chla, phys_params,
            args.epochs_p2, LR_FINETUNE, phase=2, cond_t=cond_train, lambda_mode=args.lam,
            chla_mode=args.chla, log_prefix=f"[finetune-{name}] ", horizons=D.HORIZONS)

        model.eval()
        test_tensors = sub(test_idx)
        cond_test = cond_t_full[test_idx] if cond_t_full is not None else None
        with torch.no_grad():
            do_hat, chla_hat, _, _ = model(test_tensors[0], test_tensors[1], test_tensors[2],
                                            test_tensors[3], test_tensors[4], test_tensors[5],
                                            torch.from_numpy(edge_feats).float(),
                                            station_mask=test_tensors[6], cond_vec=cond_test)
            do_hat_raw = torch.expm1(sy_do.inverse_transform_torch(do_hat)).numpy()
            if chla_hat is not None:
                chla_hat_raw = torch.expm1(sy_chla.inverse_transform_torch(chla_hat)).numpy()

        final_viol = viol_hist[-1] if viol_hist else float("nan")
        for var, y_true_all, y_hat, m_all in [
            ("DO", w["y_do"], do_hat_raw, w["m_do"]),
        ] + ([("CHLA", w["y_chla"], chla_hat_raw, w["m_chla"])] if chla_hat is not None else []):
            y_true_te = y_true_all[test_idx]; m_te = m_all[test_idx]
            for hi, H in enumerate(D.HORIZONS):
                valid = m_te[:, :, hi] > 0
                yt = y_true_te[:, :, hi][valid]; yp = y_hat[:, :, hi][valid]
                if len(yt) < 2:
                    continue
                mae = float(np.mean(np.abs(yt - yp)))
                rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
                ss_res = float(np.sum((yt - yp) ** 2)); ss_tot = float(np.sum((yt - yt.mean()) ** 2))
                r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
                rows.append({"Target": name, "Variable": var, "Horizon_d": H, "Seed": args.seed,
                             "R2": round(r2, 4), "RMSE": round(rmse, 4), "MAE": round(mae, 4),
                             "N_test": int(len(yt)), "DOsat_violation_rate": round(final_viol, 4),
                             "edge_status": edge_status, "spatial": args.spatial, "cond": args.cond,
                             "lambda_mode": args.lam, "chla_mode": args.chla, "missing_mode": args.missing})
                print(f"    {name} {var} H={H}d: R2={r2:.4f} RMSE={rmse:.4f} N={len(yt)} "
                      f"violation_rate={final_viol:.4f}")
    return rows, window_notes


def _git_rev():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spatial", choices=["off", "gated"], default="gated")
    ap.add_argument("--cond", choices=["partition", "global", "global_cond"], default="global_cond")
    ap.add_argument("--lambda", dest="lam", choices=["fixed", "adaptive"], default="adaptive")
    ap.add_argument("--chla", choices=["on", "off"], default="on")
    ap.add_argument("--missing", choices=["d9", "ffill"], default="d9")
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
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.smoke:
        args.epochs_p1 = 2; args.epochs_p2 = 2
        lakes = SMOKE_LAKES_PARTITION if args.cond == "partition" else SMOKE_LAKES
        targets = ["Mendota", "Tolo"]
        out_dir = REPO_ROOT / "results" / "v3_smoke"
    else:
        lakes = D.SOURCE_LAKES
        targets = ["Mendota", "Tolo", "GA", "Ohio"]
        out_dir = REPO_ROOT / "results" / "v3_rerun"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"{'='*70}\nPISTNN-ST v3 run.py  smoke={args.smoke}  spatial={args.spatial}  "
          f"cond={args.cond}  lambda={args.lam}  chla={args.chla}  missing={args.missing}  "
          f"window={args.window}  pretrain_horizons={args.pretrain_horizons}  "
          f"seed={args.seed}\nDevice: {DEVICE}  Data: {DATA_DIR}\n{'='*70}")

    check_ga_edge_alignment()

    desc_df = D.load_site_descriptors(DATA_DIR / "site_descriptors_v3.csv")
    cond_stats = D.fit_cond_stats(desc_df, D.SOURCE_LAKES)
    ohio_df = pd.read_csv(DATA_DIR / "Ohio_wq_v3.csv", usecols=["station_id", "drain_area_sqmi"])
    ohio_drain_stats = D.fit_drain_area_stats(ohio_df)

    set_seed(args.seed)
    t1 = time.time()
    base, bucket_lib = None, None
    if args.cond == "partition":
        print("\n--- Phase 1: pretrain (per-bucket, D8 partition arm) ---")
        bucket_lib = pretrain_partition(DATA_DIR, lakes, args, desc_df, cond_stats)
    else:
        print("\n--- Phase 1: pretrain ---")
        base = pretrain(DATA_DIR, lakes, args, desc_df, cond_stats)
    print(f"Phase 1 wall-clock: {(time.time()-t1)/60:.2f} min")

    t2 = time.time()
    print("\n--- Phase 2: fine-tune + evaluate ---")
    rows, window_notes = finetune_and_evaluate(DATA_DIR, base, args, targets, desc_df, cond_stats, ohio_drain_stats,
                                                bucket_lib=bucket_lib)
    print(f"Phase 2 wall-clock: {(time.time()-t2)/60:.2f} min")

    df_out = pd.DataFrame(rows)
    header = [
        f"# script=model_v3/run.py", f"# seed={args.seed}", f"# data_path={DATA_DIR}",
        f"# date={pd.Timestamp.utcnow().isoformat()}", f"# git_rev={_git_rev()}",
        f"# smoke={args.smoke}", f"# spatial={args.spatial}", f"# cond={args.cond}",
        f"# lambda={args.lam}", f"# chla={args.chla}", f"# missing={args.missing}",
        f"# window={args.window}", f"# pretrain_horizons={args.pretrain_horizons}",
        f"# epochs_p1={args.epochs_p1}", f"# epochs_p2={args.epochs_p2}",
    ]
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
