"""
model_v3/losses.py
=====================
Losses for PISTNN-ST v3: masked weighted Huber (kept from model_v2), a
re-derived DOsat (D7 -- unit-tested, see tests_smoke.py test_dosat_sanity),
the finite-difference DO budget replacing v2's coupling_penalty (D7), and
adaptive-lambda annealing (Wang et al. 2020) alongside the kept fixed
schedule.

CRITICAL invariant (same as model_v2): every physics term here expects RAW
units (mg/L DO, deg C temp, the source unit for TN/TP/chla_ugl). Predictions
must be inverse-transformed out of the training scaler space before being
passed in -- run.py does this, tests_smoke.py has a dedicated raw-vs-scaled
unit test carried over from v2's test_physics_raw_units_matter.

D7 DOsat re-derivation, ROUND 2 (B2_ROUND1_FINDINGS.md addendum, root cause
2): round-1's APHA cubic polynomial ignored salinity entirely (v2 also
never implemented it despite its own DESIGN.md claiming DOsat(T,S)). Tolo
is ~32 psu, where true saturation runs ~20% below the freshwater value the
FD reaeration term was using. v3 round 2 replaces the cubic with the
Benson-Krause (1984) exponential form used by USGS DOTABLES, parameterized
by T (deg C) and salinity S (psu); S=0 reproduces the freshwater values
(still verified against 14.6/9.1/7.6 mg/L at 0/20/30 C in
tests_smoke.py's test_dosat_sanity, unchanged) and DOsat(20 C, S=35) comes
out ~7.4 mg/L, strictly below DOsat(20 C, 0) -- verified in the new
test_dosat_salinity:
  Tk = T + 273.15
  ln C* = -139.34411 + 1.575701e5/Tk - 6.642308e7/Tk^2 + 1.243800e10/Tk^3
          - 8.621949e11/Tk^4 - S*(0.017674 - 10.754/Tk + 2140.7/Tk^2)
  DOsat(T,S) = exp(ln C*)                                        (mg/L)
S defaults to 0 (freshwater) everywhere it is not explicitly plumbed in,
so every call site that predates this fix keeps its old freshwater
behavior unless it now passes S_raw explicitly (run.py's compute_physics_terms
does, using data.py's per-window phys_S salinity covariate).

D7 round-1 note (superseded numerically but rationale still applies):
model_v2's do_sat_torch (14.652*exp(-0.022*T)) undershoots the standard
20 deg C freshwater DOsat value (9.09 mg/L) by ~0.34 mg/L -- outside this
package's +/-0.3 mg/L smoke-test tolerance, and the old codebase's
do_henry has a sign error that goes negative above ~20 C (known
defect). The Benson-Krause form above has no such pathology
over the physically relevant range and is monotonically decreasing in T
(checked in test_dosat_sanity same as round 1).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- constants -----------------------------------------------------
HUBER_DELTA = 0.5
DO_VIOLATION_MARGIN = 0.5
EPS = 1e-6

# Benson-Krause (1984) DOsat coefficients (see module docstring, D7 round 2).
BK_C0 = -139.34411
BK_C1 = 1.575701e5
BK_C2 = -6.642308e7
BK_C3 = 1.243800e10
BK_C4 = -8.621949e11
BK_S1 = 0.017674
BK_S2 = -10.754
BK_S3 = 2140.7

MONOD_TEMP_COEF = 0.0633
THETA_RESP = 1.047

K20_INIT = 0.4  # /day, per plan "k20 = softplus(learnable), init ~= 0.4/day"


# ---------------------------------------------------------------------
# Masked, weighted Huber loss -- unchanged from model_v2
# ---------------------------------------------------------------------
def masked_weighted_huber(pred, target, mask, weight, delta=HUBER_DELTA):
    r = pred - target
    ar = torch.abs(r)
    huber = torch.where(ar <= delta, 0.5 * r ** 2, delta * (ar - 0.5 * delta))
    w = mask * weight
    denom = w.sum()
    if denom.item() <= 0:
        return (huber * w).sum()
    return (huber * w).sum() / denom


def head_balance_loss(l_do, l_chla, w_chla=1.0):
    return l_do + w_chla * l_chla


# ---------------------------------------------------------------------
# Physics terms (RAW units only)
# ---------------------------------------------------------------------
def do_sat_torch(T_raw, S_raw=None):
    """DOsat(T, S), T in raw degrees C, S in raw psu (practical salinity
    units). Benson-Krause (1984) form -- see module docstring for the D7
    round-2 re-derivation rationale. S_raw=None (default) is freshwater
    (S=0), preserving every pre-existing call site's behavior."""
    if S_raw is None:
        S_raw = torch.zeros_like(T_raw)
    Tk = T_raw + 273.15
    lnC = (BK_C0 + BK_C1 / Tk + BK_C2 / Tk ** 2 + BK_C3 / Tk ** 3 + BK_C4 / Tk ** 4
           - S_raw * (BK_S1 + BK_S2 / Tk + BK_S3 / Tk ** 2))
    return torch.exp(lnC)


def monod_limitation(T_raw, TN_raw, TP_raw, Kn, Kp, Tref):
    return (TN_raw / (TN_raw + Kn + EPS)) * (TP_raw / (TP_raw + Kp + EPS)) \
        * torch.exp(MONOD_TEMP_COEF * (T_raw - Tref))


def growth_term(chla_raw, T_raw, TN_raw, TP_raw, Kn, Kp, Tref):
    """G(chla, T, TN, TP): photosynthetic O2-production proxy. chla_raw may
    be the model's predicted chla_hat_raw OR, when --chla off, an observed
    chla_ugl value passed in directly by the caller (see run.py)."""
    return torch.clamp(chla_raw, min=0.0) * monod_limitation(T_raw, TN_raw, TP_raw, Kn, Kp, Tref)


def respiration_term(T_raw, theta=THETA_RESP):
    return torch.pow(torch.as_tensor(theta, dtype=T_raw.dtype, device=T_raw.device), T_raw - 20.0)


def saturation_penalty(do_hat_raw, T_raw, S_raw=None):
    sat = do_sat_torch(T_raw, S_raw)
    return torch.mean(torch.relu(do_hat_raw - sat) ** 2)


def violation_rate(do_hat_raw, T_raw, S_raw=None, margin=DO_VIOLATION_MARGIN):
    sat = do_sat_torch(T_raw, S_raw)
    with torch.no_grad():
        return (do_hat_raw > sat + margin).float().mean().item()


class ReaerationRate(nn.Module):
    """k_a(T) = k20 * 1.024^(T-20), k20 = softplus(learnable), init ~=0.4/day
    (D7). One shared scalar (not per-channel/site -- matches CouplingParams'
    treatment of alpha/beta as globally-learned physics constants)."""

    def __init__(self, k20_init=K20_INIT):
        super().__init__()
        import math
        self.k20_raw = nn.Parameter(torch.tensor(math.log(math.expm1(k20_init))))

    def k20(self):
        return torch.nn.functional.softplus(self.k20_raw)

    def forward(self, T_raw):
        return self.k20() * torch.pow(torch.tensor(1.024, dtype=T_raw.dtype, device=T_raw.device),
                                       T_raw - 20.0)


def fd_do_budget(do_hat_raw, do_last_obs_raw, T_raw, TN_raw, TP_raw, chla_raw,
                  H, k_a_module, alpha, beta, Kn, Kp, Tref, S_raw=None):
    """D7 finite-difference DO budget, replacing v2's coupling_penalty:

      L_fd = | (DO_hat_{t+H} - DO_last_obs) -
               H * [k_a(T)*(DOsat(T,S) - DO_last_obs) + alpha*G(chla,T,TN,TP) - beta*R(T)] |

    All tensors [B,S] or [B,S,1]-broadcastable, RAW units, T/TN/TP/chla
    evaluated at t+H (the target horizon step, matching how the physics
    covariates are already extracted in data.py's make_windows_v3). H is a
    python scalar (the horizon in days) or a tensor broadcastable to the
    other args. S_raw is the raw salinity (psu) at t+H, None/omitted =
    freshwater (D7 round 2, B2_ROUND1_FINDINGS.md root cause 2). Returns
    the per-element absolute residual (caller reduces, e.g. .mean() over
    the mask-weighted valid entries -- masking happens in run.py,
    mirroring how masked_weighted_huber handles L_data).
    """
    k_a = k_a_module(T_raw)
    sat_term = k_a * (do_sat_torch(T_raw, S_raw) - do_last_obs_raw)
    G = growth_term(chla_raw, T_raw, TN_raw, TP_raw, Kn, Kp, Tref)
    R = respiration_term(T_raw)
    phys_change = H * (sat_term + alpha * G - beta * R)
    pred_change = do_hat_raw - do_last_obs_raw
    return torch.abs(pred_change - phys_change)


# ---------------------------------------------------------------------
# Fixed lambda schedule -- kept from v2 (phase 1 constant 0.01, phase 2
# linear decay 0.01 -> 0.001).
# ---------------------------------------------------------------------
LAMBDA_PHASE1 = 0.01
LAMBDA_PHASE2_START = 0.01
LAMBDA_PHASE2_END = 0.001


def lambda_schedule_fixed(phase, epoch=0, total_epochs=1):
    if phase == 1:
        return LAMBDA_PHASE1
    if total_epochs <= 1:
        return LAMBDA_PHASE2_START
    frac = min(max(epoch / (total_epochs - 1), 0.0), 1.0)
    return LAMBDA_PHASE2_START + frac * (LAMBDA_PHASE2_END - LAMBDA_PHASE2_START)


# ---------------------------------------------------------------------
# Adaptive lambda (D7, Wang/Teng/Perdikaris gradient-norm annealing,
# gradient-pinn.pdf Algorithm 1 -- verified against the paper text,
# coordinator refinement 2026-08-19).
#
# Paper recipe: lam_hat = max_theta|grad_theta L_data| /
#   (mean_theta|grad_theta L_phys_term| + eps), EMA update
#   lam <- (1-alpha)*lam + alpha*lam_hat with alpha=0.9 (paper-recommended;
#   accuracy insensitive for alpha in [0.5, 0.9]), every 10 gradient steps,
#   lam initialized to 1.0. Gradients are taken over the SHARED
#   encoder+head parameters (everything both L_data and the physics term
#   backprop through).
#
# v3 gives EACH physics term (FD DO budget, saturation penalty) its OWN
# adaptive lambda -- lambda_fd and lambda_sat -- each computed with L_data
# (the Huber data loss) as the fixed reference/numerator. The paper always
# designates one reference term as the numerator; using L_data as that
# reference for both physics terms is OUR documented adaptation, not
# verbatim from the paper (see DESIGN_DELTA.md).
#
# The [LAMBDA_MIN, LAMBDA_MAX] clamp is OUR safety rail (not in the paper)
# to keep either lambda from exploding/collapsing on a noisy single
# gradient-norm estimate during short smoke runs.
#
# ROUND 2 FIX (B2_ROUND1_FINDINGS.md root cause 1): round 1 found BOTH
# lambda_fd and lambda_sat pinned at the clamp ceiling (10.0) from the
# first 10-step update onward, because the physics terms live in RAW mg/L
# units while L_data is on z-scored targets -- the Wang gradient ratio
# over-amplified the already-large-unit physics terms, so the optimizer
# minimized physics residual instead of forecast error (pretrain loss fell
# 76->15 while test R^2 stayed negative). Fix: normalize each physics
# term by a DETACHED running RMS of its own residual (EMA momentum 0.99,
# per-batch, see rms_ema_update/masked_rms below) BEFORE the Wang ratio /
# lambda EMA sees it -- both the gradient-ratio computation AND the final
# loss weighting operate on the normalized term. LAMBDA_MAX is lowered
# 10.0 -> 1.0 as an additional safety rail now that the terms entering the
# ratio are unit-comparable to L_data. `--lambda fixed` is UNCHANGED (still
# operates on RAW-unit terms, v2-compatible, for round-1 comparability).
# ---------------------------------------------------------------------
LAMBDA_ADAPTIVE_INIT = 1.0
LAMBDA_MIN = 1e-4
LAMBDA_MAX = 1.0
LAMBDA_EMA_ALPHA = 0.9
LAMBDA_UPDATE_EVERY = 10

# EMA momentum for the per-term RMS-normalization denominator (round 2,
# root cause 1 fix) -- updated every batch (not gated to the 10-step
# lambda-update cadence), initialized to the first batch's own RMS.
RMS_EMA_MOMENTUM = 0.99


def masked_rms(resid, mask):
    """Batch RMS of `resid` over positions where `mask` > 0, DETACHED (the
    normalization denominator must not carry gradient back through the
    residual it is normalizing). Returns None if no position is valid this
    batch (caller should then leave the running EMA unchanged)."""
    valid = (mask > 0).float()
    denom = valid.sum()
    if denom.item() <= 0:
        return None
    return torch.sqrt((resid.detach() ** 2 * valid).sum() / denom)


def rms_ema_update(rms_ema_prev, batch_rms, momentum=RMS_EMA_MOMENTUM):
    """One EMA step for a physics term's running RMS normalizer.
    batch_rms: a scalar tensor (from masked_rms) or None (skip -> keep
    rms_ema_prev unchanged). rms_ema_prev=None means "not yet initialized"
    -> the first real batch_rms seeds it directly (no partial-momentum
    blend on step 1, matching the plan's "initialized on the first
    batch"). Returns a plain python float."""
    if batch_rms is None:
        return rms_ema_prev
    b = float(batch_rms.item())
    if rms_ema_prev is None:
        return b
    return momentum * rms_ema_prev + (1.0 - momentum) * b


def adaptive_lambda_update(lam_prev, grad_data_max_abs, grad_term_mean_abs, a=LAMBDA_EMA_ALPHA):
    """One EMA step for ONE physics term's adaptive lambda (call once for
    lambda_fd with grad_term_mean_abs = mean|grad L_fd|, once for
    lambda_sat with grad_term_mean_abs = mean|grad L_sat|, both against the
    same grad_data_max_abs = max|grad L_data|, per epoch/10-step schedule).
    lam_hat = grad_data_max_abs / (grad_term_mean_abs + eps); lam <-
    (1-a)*lam + a*lam_hat; clamp to [LAMBDA_MIN, LAMBDA_MAX] (ours, see
    module docstring)."""
    lam_hat = grad_data_max_abs / (grad_term_mean_abs + 1e-8)
    lam_new = (1 - a) * lam_prev + a * lam_hat
    return float(min(max(lam_new, LAMBDA_MIN), LAMBDA_MAX))


# ---------------------------------------------------------------------
# Co-TSFA contrastive alignment (arXiv:2512.11526). Additive, off by default
# (run.py --contrastive on). Perturb a window, then penalise the gap between
# latent-space similarity and output-space similarity of (original, augmented).
# ---------------------------------------------------------------------
def augment_window(X, y, mode="input_only", noise_std=0.1, scale_range=0.1, rng=None):
    """Return (X', y'). rng: optional torch.Generator (None -> global torch RNG).
    input_only : X' = X + N(0, noise_std^2), y' = y  (latent should NOT move)
    input_output: X' = s*X, y' = s*y with s ~ U[1-scale_range, 1+scale_range]
                  drawn per window (latent SHOULD move with the output)."""
    if mode == "input_only":
        noise = torch.randn(X.shape, generator=rng, device=X.device, dtype=X.dtype) * noise_std
        return X + noise, y
    if mode == "input_output":
        u = torch.rand(X.shape[0], generator=rng, device=X.device, dtype=X.dtype)
        s = 1.0 - scale_range + 2.0 * scale_range * u
        return X * s.view(-1, *([1] * (X.dim() - 1))), y * s.view(-1, *([1] * (y.dim() - 1)))
    raise ValueError(f"unknown augment mode {mode!r}")


def batch_softmax_similarity(a, b, temperature=0.1):
    """InfoNCE-style: L2-normalise a,b [B,D]; logits_ij = a_i . b_j / T;
    score_i = softmax_j(logits_i)[i] (the pair's share of the batch).
    Returns the batch mean of score(a,b) divided by the same score for the
    unperturbed pair (a,a), so identical inputs give exactly 1.0 in ANY space
    (latent or output) and alignment_loss is 0 when nothing is perturbed.
    Scalar, finite."""
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    pair = torch.softmax(a @ b.t() / temperature, dim=-1).diagonal().mean()
    self_ = torch.softmax(a @ a.t() / temperature, dim=-1).diagonal().mean()
    return pair / (self_ + 1e-8)


def alignment_loss(z, z_aug, y, y_aug, temperature=0.1):
    """L_align = |sim_z(z, z') - sim_y(y, y')| (scalar)."""
    B = z.shape[0]
    z, z_aug = z.reshape(B, -1), z_aug.reshape(B, -1)
    y, y_aug = y.reshape(B, -1), y_aug.reshape(B, -1)
    return (batch_softmax_similarity(z, z_aug, temperature)
            - batch_softmax_similarity(y, y_aug, temperature)).abs()
