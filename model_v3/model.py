"""
model_v3/model.py
====================
PISTNN-ST v3: GRU-D-lite decay input (D9) + gated pre-norm station
attention (D5) + FiLM conditioning (D8), on top of the same 2-layer
bidirectional GRU temporal encoder as model_v2 (read-only reference;
untouched).

Divergences from model_v2/pistnn_st.py, tagged by decision number (full
rationale in DESIGN_DELTA.md):
  - D9: a DecayInput module runs BEFORE the GRU. For each of the C dynamic
    channels: x_in = m*x + (1-m)*(gamma*x_last + (1-gamma)*x_clim),
    gamma = exp(-softplus(w_c)*dt), one learnable rate w_c per channel.
    Mask and (capped, scaled) delta_t are ALSO appended as extra input
    channels, tripling the encoder's input width plus day_sin/day_cos.
  - D5: StationAttention is replaced by StationAttentionGated:
    h' = h + g * MHA(LayerNorm(h), edge_feats), g a scalar nn.Parameter
    initialized to 0.0. No post-attention LayerNorm on the residual path
    (v2 had `LayerNorm(h + Attention(h))`, which is why Mendota V1 != V0 at
    init even with S=1 -- the q/k/v/out projections and the post-LN still
    transform the signal). With g=0 at init this block is EXACTLY the
    identity for any S, not just architecturally residual-shaped.
  - D8: FiLMConditioning -- a small zero-init linear layer maps the static
    per-site conditioning vector (+ missing bits) to a per-site
    (scale, shift) pair applied to the encoder output: scale = 1+tanh(Ws),
    shift = Wb. Zero-initialized so this is also an identity at init.
  - `--cond partition` reproduces v2's bucket-model-per-partition behavior
    at the run.py level (no FiLM, no attention needed at all-model level);
    `--cond global` is one shared model with no descriptors, no FiLM;
    `--cond global_cond` is one shared model + FiLM. All three use the same
    PISTNN_ST_v3 class; the difference is purely which flags run.py passes
    at construction time (use_film / cond_vec).
  - Heads unchanged in shape from v2 (dual DO/Chl-a, horizons [7,14]);
    `--chla off` (heads="do_only") disables the chla head entirely.
"""
import math

import torch
import torch.nn as nn
import torch.utils.checkpoint
import torch.nn.functional as F

HIDDEN_DIM = 64
D_MODEL = HIDDEN_DIM * 2
N_HEADS = 4
EDGE_HIDDEN = 16
N_HORIZONS = 2

_SOFTPLUS_INV_0_1 = math.log(math.expm1(0.1))
_SOFTPLUS_INV_DECAY_INIT = math.log(math.expm1(0.1))  # gamma decay rate init ~0.1/day, per plan
LOOKBACK_DEFAULT = 14


def window_interp_nomask(x, m, clim):
    """--missing interp: standard 'fill the gaps, no gap marker' input.
    Linear interpolation between real values INSIDE each lookback window only
    (all window days are <= the anchor, so nothing from the forecast period is
    used). Leading gaps take the first real value, trailing gaps the last real
    value, an all-missing channel takes climatology. Returns
    concat([x_filled, ones, zeros]) so the width matches DecayInput's output
    but the model is told every value is real and fresh."""
    B, S, L, C = x.shape
    idx = torch.arange(L, device=x.device, dtype=x.dtype).view(1, 1, L, 1).expand(B, S, L, C)
    real = m > 0
    prev_i, _ = torch.cummax(torch.where(real, idx, torch.full_like(idx, -1.0)), dim=2)
    nxt_rev, _ = torch.cummin(torch.flip(torch.where(real, idx, torch.full_like(idx, float(L))), dims=[2]), dim=2)
    next_i = torch.flip(nxt_rev, dims=[2])
    has_prev = prev_i >= 0; has_next = next_i < L
    xp = torch.gather(x, 2, prev_i.clamp(min=0).long())
    xn = torch.gather(x, 2, next_i.clamp(max=L - 1).long())
    span = (next_i - prev_i).clamp(min=1.0)
    w = (idx - prev_i) / span
    both = xp + w * (xn - xp)
    filled = torch.where(has_prev & has_next, both,
             torch.where(has_prev, xp, torch.where(has_next, xn, clim)))
    filled = torch.where(real, x, filled)
    return torch.cat([filled, torch.ones_like(m), torch.zeros_like(m)], dim=-1)


class DecayInput(nn.Module):
    """GRU-D-lite input estimation (D9).

    Input per window: x [B,S,L,C] (NaN already replaced by 0 upstream),
    m [B,S,L,C] in {0,1}, dt_raw [B,S,L,C] (days since last real obs,
    UNCAPPED), clim [B,S,L,C] (site/channel climatology).

    x_last[b,s,l,c] = last real x at or before position l in THIS window
    (forward-fill within the window using m), else clim at that position
    (per plan: "x_last = last real value within the window (else
    climatology)").

    gamma[c] = exp(-softplus(w_c) * dt_capped), dt_capped = clip(dt_raw, 0,
    LOOKBACK) -- w_c is one learnable raw rate per channel, initialized to
    softplus^-1(0.1) so gamma starts around exp(-0.1*dt).

    x_in = m*x + (1-m)*(gamma*x_last + (1-gamma)*clim)

    Output: concat([x_in, m, dt_capped/LOOKBACK], dim=-1) -> [B,S,L,3C]
    (masks and delta-t are ALSO appended as input channels, per plan --
    "the model sees what is real").
    """

    def __init__(self, n_channels, lookback=LOOKBACK_DEFAULT, dt_cap=None):
        super().__init__()
        self.C = n_channels
        self.lookback = lookback
        # B3 (2026-08-21): the staleness cap used to be hard-tied to the
        # look-back length (14 d). On sparsely sampled sites that SATURATES:
        # Tolo's median gap is 23 d, so nearly every gap hit the cap, the
        # model could not tell 20 days stale from 60, gamma sat permanently
        # at maximum decay, and its inputs were effectively always
        # climatology. dt_cap decouples the two; None keeps the old
        # behaviour (cap = lookback) so existing runs reproduce exactly.
        self.dt_cap = float(lookback if dt_cap is None else dt_cap)
        self.w_raw = nn.Parameter(torch.full((n_channels,), _SOFTPLUS_INV_DECAY_INIT))

    def forward(self, x, m, dt_raw, clim):
        dt_capped = torch.clamp(dt_raw, min=0.0, max=self.dt_cap)

        # x_last: forward-fill x within the window using m, via cummax on a
        # per-position "last index where m==1" trick (vectorized over the L
        # axis, L is small -- LOOKBACK=14).
        B, S, L, C = x.shape
        idx = torch.arange(L, device=x.device).view(1, 1, L, 1).expand(B, S, L, C).float()
        masked_idx = torch.where(m > 0, idx, torch.full_like(idx, -1.0))
        run_max_idx, _ = torch.cummax(masked_idx, dim=2)  # [B,S,L,C], -1 if never seen yet
        have_seen = run_max_idx >= 0
        gather_idx = run_max_idx.clamp(min=0).long()
        x_last = torch.gather(x, dim=2, index=gather_idx)
        x_last = torch.where(have_seen, x_last, clim)

        gamma = torch.exp(-F.softplus(self.w_raw).view(1, 1, 1, C) * dt_capped)
        x_decay = gamma * x_last + (1.0 - gamma) * clim
        x_in = m * x + (1.0 - m) * x_decay

        dt_scaled = dt_capped / self.dt_cap
        return torch.cat([x_in, m, dt_scaled], dim=-1)  # [B,S,L,3C]


class TemporalEncoder(nn.Module):
    """2-layer bidirectional GRU -> concatenated final hidden state ->
    LayerNorm. Same as model_v2.pistnn_st.TemporalEncoder except d_in is
    the D9-widened input (3C + 2 for day_sin/day_cos), passed in by the
    caller.
    """

    def __init__(self, d_in, hidden=HIDDEN_DIM, n_layers=2, dropout=0.0):
        super().__init__()
        self.gru = nn.GRU(d_in, hidden, num_layers=n_layers, batch_first=True, bidirectional=True,
                          dropout=dropout if n_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout) if dropout > 0 else None
        self.ln = nn.LayerNorm(hidden * 2)

    def forward(self, x):
        self.gru.flatten_parameters()
        _, h = self.gru(x)
        out = torch.cat((h[-2], h[-1]), dim=1)
        out = self.ln(out)
        if self.drop is not None:
            out = self.drop(out)
        return out

    def forward_tail(self, x, tail):
        """--raf prepend: run the GRU over the full (prepended) sequence but
        read the state off the LAST `tail` steps only. Forward half = output
        at the final step (has seen context + window); backward half = output
        at the first of the last `tail` steps (its backward pass has seen the
        window only). With tail == x.shape[1] this equals forward() exactly."""
        self.gru.flatten_parameters()
        out, _ = self.gru(x)
        out = out[:, -tail:, :]
        hs = self.gru.hidden_size
        h = self.ln(torch.cat((out[:, -1, :hs], out[:, 0, hs:]), dim=1))
        if self.drop is not None:
            h = self.drop(h)
        return h


class TransformerTemporalEncoder(nn.Module):
    """Self-attention temporal encoder (--encoder transformer). Same contract as
    TemporalEncoder: [B*S, L, d_in] -> [B*S, d_model]. Learned positional
    embedding, pre-norm TransformerEncoder, mean-pool over time, LayerNorm."""

    def __init__(self, d_in, d_model=256, n_layers=4, nhead=4, dropout=0.0, max_len=64):
        super().__init__()
        self.d_model = d_model
        self.input_proj = nn.Linear(d_in, d_model)
        self.pos_enc = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=d_model * 4, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout) if dropout > 0 else None

    def _encode(self, x):
        T = x.shape[1]
        pos = torch.arange(T, device=x.device)
        return self.transformer(self.input_proj(x) + self.pos_enc(pos).unsqueeze(0))

    def _finish(self, h):
        h = self.ln(h)
        if self.drop is not None:
            h = self.drop(h)
        return h

    def forward(self, x):
        return self._finish(self._encode(x).mean(dim=1))

    def forward_tail(self, x, tail):
        """--raf prepend: encode the full sequence, pool the LAST `tail` steps."""
        return self._finish(self._encode(x)[:, -tail:, :].mean(dim=1))


class PatchTSTEncoder(nn.Module):
    """PatchTST-style encoder (Nie et al., ICLR 2023; --encoder patchtst).
    Non-overlapping patches of `patch_size` steps (flattened over channels) ->
    Linear -> learned patch positions -> TransformerEncoder -> mean-pool ->
    LayerNorm. If T is not divisible by patch_size the OLDEST remainder steps
    are dropped. Contract: [B*S, T, d_in] -> [B*S, d_model]."""

    def __init__(self, d_in, d_model=256, patch_size=7, n_layers=4, nhead=4, dropout=0.0, max_patches=16):
        super().__init__()
        self.d_model = d_model
        self.patch_size = patch_size
        self.patch_proj = nn.Linear(patch_size * d_in, d_model)
        self.pos_enc = nn.Embedding(max_patches, d_model)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=d_model * 4, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout) if dropout > 0 else None

    def _encode(self, x):
        N, T, D = x.shape
        P = self.patch_size
        n_p = T // P
        assert n_p >= 1, f"input length {T} < patch_size {P}"
        x = x[:, T - n_p * P:, :].reshape(N, n_p, P * D)
        pos = torch.arange(n_p, device=x.device)
        return self.transformer(self.patch_proj(x) + self.pos_enc(pos).unsqueeze(0))

    def _finish(self, h):
        h = self.ln(h)
        if self.drop is not None:
            h = self.drop(h)
        return h

    def forward(self, x):
        return self._finish(self._encode(x).mean(dim=1))

    def forward_tail(self, x, tail):
        """--raf prepend: patch the full sequence, pool the last ceil(tail/P) patches."""
        out = self._encode(x)
        k = min(out.shape[1], -(-tail // self.patch_size))
        return self._finish(out[:, -k:, :].mean(dim=1))


class StationAttentionGated(nn.Module):
    """D5 fix: h' = h + g * MHA(LayerNorm(h), edge_feats), g a scalar
    nn.Parameter initialized to 0.0. Pre-norm, NO post-attention LayerNorm
    on the residual path (unlike v2's StationAttention, which wrapped the
    whole residual in a further LayerNorm -- that is exactly why Mendota
    V1 != V0 at init, even at S=1: LayerNorm(h + out_proj(v_proj(h))) is
    not h even when attention degenerates to weight-1.0-on-self, because
    the out_proj/v_proj compositions and the final LN still transform h).
    With g initialized to 0.0, this module is bit-exact identity for any S
    at init (tests_smoke.py test_identity_at_init checks this directly).
    """

    def __init__(self, d_model=D_MODEL, n_heads=N_HEADS, edge_dim=2, edge_hidden=EDGE_HIDDEN):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.ln = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_dim, edge_hidden), nn.ReLU(),
            nn.Linear(edge_hidden, n_heads),
        )
        self.gate = nn.Parameter(torch.tensor(0.0))  # D5 zero-init gate

    def forward(self, h, edge_feats, station_mask=None):
        B, S, D = h.shape
        hn = self.ln(h)
        q = self.q_proj(hn).view(B, S, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(hn).view(B, S, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(hn).view(B, S, self.n_heads, self.d_head).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        bias = self.edge_mlp(edge_feats)                 # [S,S,n_heads]
        bias = bias.permute(2, 0, 1).unsqueeze(0)         # [1,n_heads,S,S]
        logits = logits + bias

        if station_mask is not None:
            key_valid = station_mask[:, None, None, :]
            logits = logits.masked_fill(~key_valid, float("-inf"))

        attn = torch.softmax(logits, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, S, D)
        out = self.out_proj(out)

        h_new = h + self.gate * out
        return h_new, attn


class DirectedFlowMixing(nn.Module):
    """S1 `--spatial flow` (NEXT_STEPS 2026-08-24 B): scalar-parameterized
    directed mixing over the river graph. ~4 learnable scalars (vs the 66,453
    dead params of StationAttentionGated), so it can actually fine-tune from the
    ~620 target windows where the attention block got zero pretraining gradient.

        logit_ij = -alpha*dist_ij + beta*dir_ij + gamma*(h_i . h_j)/sqrt(d)
        w        = softmax_j(logit)              (masked to connected u self for river)
        h'_i     = h_i + g * sum_j w_ij * h_j

    Scalars: alpha (softplus, init ~0.1 -> distance-decay prior), beta (direction,
    init 0), gamma (content, init 0), gate g (init 0). Scalar-only; a shared value
    projection V is a documented follow-up if this underfits.

    body_type-aware: 'river' uses the direction channel and restricts mixing to
    real channel links (connected==1) plus self; 'estuary' drops the direction
    term (tidal flow reverses) and mixes distance-weighted over all stations;
    otherwise distance-only. Channel indices come from edge_dim/body_type; an
    absent channel's term is skipped.

    Edge channel layout (river, edge_dim=4): dist(0), connected(1), direction(2),
    self-loop(3). estuary (edge_dim=3): dist(0), self-loop(1), transect(2) -- no
    direction/connected. lake (edge_dim=2): dist(0), self-loop(1).

    g=0 at init -> EXACT identity for any S (tests_smoke checks this), same
    zero-init-gate property as StationAttentionGated; exposes self.gate so
    set_gate_frozen / gate reporting work unchanged.
    """

    def __init__(self, d_model=D_MODEL, edge_dim=2, body_type=None, gate_init=0.0):
        super().__init__()
        self.d_model = d_model
        self.body_type = body_type
        self.use_direction = (body_type == "river") and edge_dim >= 4
        self.use_connectivity = (body_type == "river") and edge_dim >= 4
        self.dist_idx = 0                       # channel 0 is always distance
        self.dir_idx = 2 if self.use_direction else None
        self.conn_idx = 1 if self.use_connectivity else None

        self.alpha_raw = nn.Parameter(torch.tensor(_SOFTPLUS_INV_0_1))  # softplus->~0.1
        self.beta = nn.Parameter(torch.tensor(0.0))
        self.gamma = nn.Parameter(torch.tensor(0.0))
        # gate_init=0.0 -> identity at init (default, preserves smoke tests).
        # S1 escalation: gate_init>0 makes the block active from the first
        # fine-tune step so the gate/scalars actually receive gradient (the
        # zero-init gate otherwise never escapes 0 under the single-station
        # pretraining regime). S=1 targets still get the gate frozen to 0 by
        # set_gate_frozen, so warm-start only affects S>1 (GA/Ohio/Tolo).
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, h, edge_feats, station_mask=None):
        B, S, D = h.shape
        dist = edge_feats[:, :, self.dist_idx]                     # [S,S]
        alpha = F.softplus(self.alpha_raw)
        logit = (-alpha * dist).unsqueeze(0).expand(B, S, S).clone()  # [B,S,S]

        if self.dir_idx is not None:
            logit = logit + self.beta * edge_feats[:, :, self.dir_idx].unsqueeze(0)

        # content term (h_i . h_j)/sqrt(d)
        content = torch.matmul(h, h.transpose(1, 2)) / math.sqrt(D)   # [B,S,S]
        logit = logit + self.gamma * content

        # river: mix only along real channel links (connected==1) plus self.
        if self.conn_idx is not None:
            conn = edge_feats[:, :, self.conn_idx]                    # [S,S]
            eye = torch.eye(S, device=h.device, dtype=conn.dtype)
            allowed = ((conn + eye) > 0).unsqueeze(0)                 # [1,S,S]
            logit = logit.masked_fill(~allowed, float("-inf"))

        if station_mask is not None:
            key_valid = station_mask[:, None, :]                      # [B,1,S]
            logit = logit.masked_fill(~key_valid, float("-inf"))

        w = torch.softmax(logit, dim=-1)
        w = torch.nan_to_num(w, nan=0.0)                             # all -inf row -> 0
        agg = torch.matmul(w, h)                                     # [B,S,D]
        h_new = h + self.gate * agg
        return h_new, w


class DirectedFlowPropagation(nn.Module):
    """S1 `--spatial flowfree` (pinn-gnn / L1 spirit): a FIXED (non-learned)
    directed graph operator with only a learned output gate -- ~1 param. The
    graph structure does the work, so there is nothing for phase-1's absent
    spatial gradient to starve.

        w_ij = connected_ij * (dir_ij == +1)     (upstream -> downstream)
        w    = row-normalize(w)                   (rows summing to 0 stay 0)
        h'_i = h_i + g * sum_j w_ij * h_j         (g init 0 -> identity at init)

    body_type: 'river' uses the directed (+1) adjacency; 'estuary'/no-direction
    uses symmetric connectivity if present, else a distance kernel; lake/S=1 ->
    identity. Only learnable parameter is self.gate (so set_gate_frozen / gate
    reporting / identity-at-init all work).
    """

    def __init__(self, d_model=D_MODEL, edge_dim=2, body_type=None, gate_init=0.0):
        super().__init__()
        self.d_model = d_model
        self.body_type = body_type
        self.edge_dim = edge_dim
        self.has_direction = (body_type == "river") and edge_dim >= 4
        # gate_init: see DirectedFlowMixing (0.0 identity default; >0 warm-start).
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

    def _fixed_weights(self, edge_feats, S, device):
        # Build a non-learned [S,S] aggregation matrix from the edge tensor.
        if self.has_direction:
            conn = edge_feats[:, :, 1]
            direction = edge_feats[:, :, 2]
            w = (conn > 0).to(edge_feats.dtype) * (direction > 0).to(edge_feats.dtype)
        elif self.edge_dim >= 4:  # connectivity present but not directional
            w = (edge_feats[:, :, 1] > 0).to(edge_feats.dtype)
        else:
            # distance kernel: exp(-dist), zero self (self added back via residual)
            dist = edge_feats[:, :, 0]
            w = torch.exp(-dist)
            w = w - torch.diag(torch.diagonal(w))
        row = w.sum(dim=-1, keepdim=True)
        w = torch.where(row > 0, w / row.clamp(min=1e-8), torch.zeros_like(w))
        return w  # [S,S]

    def forward(self, h, edge_feats, station_mask=None):
        B, S, D = h.shape
        w = self._fixed_weights(edge_feats, S, h.device).unsqueeze(0)   # [1,S,S]
        if station_mask is not None:
            w = w * station_mask[:, None, :].to(w.dtype)
            row = w.sum(dim=-1, keepdim=True)
            w = torch.where(row > 0, w / row.clamp(min=1e-8), torch.zeros_like(w))
        agg = torch.matmul(w.expand(B, S, S), h)                        # [B,S,D]
        h_new = h + self.gate * agg
        return h_new, w


class PhysAdvectiveDiffusion(nn.Module):
    """S1 `--spatial phys`: PARAMETER-FREE, physics-defined directed propagation
    (physics-as-geometry). Zero nn.Parameter, zero hardcoded constants -- the
    mixing weights and per-node strength are set by the water body's PHYSICS
    (flow direction, discharge, distance), normalized by a data-derived scale.

    Per node i, directed-upstream neighbors j:
      river (edge_dim>=4, discharge present):
        raw_ij = connected_ij * (dir_ij==+1) * Q_j / (dist_ij + eps)   # advective flux
      estuary (edge_dim==3, no direction/discharge):
        raw_ij = connected_ij / (dist_ij + eps)                        # diffusive, symmetric
      lake / S==1: no neighbors -> raw=0 -> identity
      w_ij  = raw_ij / sum_j raw_ij                 (row-normalize; zero rows -> 0)
      g_i   = tanh( flux_i / (kappa + eps) ),  flux_i = sum_j raw_ij,
              kappa = median over nodes-with-neighbors of flux (DATA-DERIVED, per
              forward -- Peclet-like strength; NOT learned, NOT hardcoded)
      h'_i  = h_i + g_i * sum_j w_ij * (h_j - h_i)   (difference form: mass-conserving,
              self-limiting, EXACT identity at S==1 since no j!=i)

    Q_j (upstream discharge) is read from the model input X[:, j, -1, disch_idx]
    (last lookback step) and passed in via forward's `discharge` arg. Rivers only;
    lakes/estuary have no discharge -> distance-only (graceful, same pattern as
    discharge_m3s elsewhere). No learnable parameter -> nothing for phase-1's absent
    spatial gradient to starve, and no optimizer-path confound (unlike `flow`).
    """

    def __init__(self, d_model=D_MODEL, edge_dim=2, body_type=None, disch_idx=5):
        super().__init__()
        self.d_model = d_model
        self.body_type = body_type
        self.edge_dim = edge_dim
        self.disch_idx = disch_idx
        self.use_direction = (body_type == "river") and edge_dim >= 4
        self.eps = 1e-8

    def forward(self, h, edge_feats, station_mask=None, discharge=None):
        B, S, D = h.shape
        dist = edge_feats[:, :, 0]                                   # [S,S] haversine/100
        base = 1.0 / (dist + self.eps)
        eye = torch.eye(S, device=h.device, dtype=h.dtype)
        base = base * (1.0 - eye)                                    # drop self (added via residual)
        if self.use_direction:
            conn = (edge_feats[:, :, 1] > 0).to(h.dtype)
            direction = (edge_feats[:, :, 2] > 0).to(h.dtype)        # j upstream of i
            adj = conn * direction                                   # [S,S] directed
        elif self.edge_dim >= 3:                                     # estuary: connectivity, symmetric
            adj = (edge_feats[:, :, 1] > 0).to(h.dtype)
        else:                                                        # lake / distance-only
            adj = torch.ones_like(base) * (1.0 - eye)
        raw = base * adj                                             # [S,S]
        # discharge weighting (river): scale each edge by upstream discharge Q_j
        if self.use_direction and discharge is not None:
            Q = discharge.clamp(min=0.0)                            # [B,S], Q_j per station
            raw = raw.unsqueeze(0) * Q[:, None, :]                  # [B,S,S], weight col j by Q_j
        else:
            raw = raw.unsqueeze(0).expand(B, S, S)                  # [B,S,S]
        if station_mask is not None:
            raw = raw * station_mask[:, None, :].to(raw.dtype)     # mask absent neighbors
        flux = raw.sum(dim=-1)                                       # [B,S]  per-node total inflow weight
        w = torch.where(flux.unsqueeze(-1) > 0, raw / flux.clamp(min=self.eps).unsqueeze(-1),
                        torch.zeros_like(raw))                       # row-normalized [B,S,S]
        # data-derived Peclet-like strength: normalize flux by its median over
        # nodes that actually have neighbors (per forward; no learned/hardcoded scale)
        with torch.no_grad():
            pos = flux[flux > 0]
            kappa = pos.median() if pos.numel() > 0 else torch.tensor(1.0, device=h.device, dtype=h.dtype)
        g = torch.tanh(flux / (kappa + self.eps)).unsqueeze(-1)     # [B,S,1] in (0,1); 0 where no neighbors
        agg = torch.matmul(w, h) - flux.gt(0).to(h.dtype).unsqueeze(-1) * h  # sum_j w_ij (h_j) - h_i where mixing
        # difference form: sum_j w_ij (h_j - h_i) = (sum_j w_ij h_j) - h_i  (rows sum to 1 where flux>0)
        h_new = h + g * agg
        return h_new, w


HYBRIDGRAPH_N_MAX = 128
HYBRIDGRAPH_D_CTX = 16


class HybridGraphContext(nn.Module):
    """`--spatial hybridgraph` (reviewer Point 3, EAAI rejection: "no
    coordinates, no adjacency matrix, no graph, no station embeddings").
    A cross-SITE similarity graph over site/station NODES -- NOT an
    S-dimension coupling operator like StationAttentionGated/DirectedFlow*
    (those saw a characterized-null neighbour signal, S=1 at pretraining,
    and a zero-init gate that sat inert; see SPATIAL_MODULE_DESIGN.md /
    handoff-plan.md for the full rationale). This module instead builds a
    context vector per site that trains at pretraining (every source-pool
    node has kNN similarity neighbours) and is UNGATED / always active --
    no zero-init gate, the recorded failure mode.

    Node features [N, F] (descriptor + morphology + geo + harmonic annual-
    cycle coefficients, built by data.build_roster_node_features) are
    combined with a learned per-node nn.Embedding(N_max, d_ctx) (N_max is a
    fixed capacity so the SAME module can be state_dict-transferred from
    pretraining -- source pool only -- into fine-tuning -- pool + one
    target's nodes -- without resizing any parameter). The mixing
    adjacency is A = sigmoid(self.alpha) * A_phys + (1 - sigmoid(self.alpha))
    * A_sim, row-normalized with self-loops added; self.alpha is a
    learnable scalar (init 0.0, i.e. alpha=0.5 mix at init) and is
    reported (run.py logs it). A_phys is 0 across two different sources
    (physical edges only make sense within one water body/network) while
    A_sim (kNN cosine, k=3, symmetrized -- data.build_roster_adjacency)
    guarantees every node has neighbours regardless of source, which is
    exactly the fix for the S=1-at-pretraining problem the other spatial
    arms could not escape.

    `n_layers` GCN-style layers (A @ h, then a linear + ReLU) turn the
    per-node representation into ctx_static [N, d_ctx]. A season head then
    concatenates the window's day_sin/day_cos onto the node's static
    context and passes it through a small MLP -> ctx_win, so the SAME
    node's context varies through the year (v1: static A, per-window
    season modulation only -- see the v2 note in run.py on adaptive A_sim,
    NOT built this round).

    `node_idx` may be [B] (one node per window, S=1 pretraining panels) or
    [B, S] (one node PER STATION in a multi-station fine-tune window, e.g.
    GA's 24 stations are 24 distinct graph nodes) -- this generalizes the
    plan's `windows_to_node_idx(...) -> [B]` shorthand to the S>1 case,
    since a GA/Ohio fine-tune window has S different nodes, not one; at
    S=1 the two are numerically identical after the model's own broadcast.
    day_sin/day_cos must be the same shape as node_idx.

    The roster (node_feats/A_phys/A_sim) is injected via `set_roster` after
    construction (run.py builds it once for pretraining -- source pool
    only -- and again for each fine-tune target -- pool + that target's
    nodes, source rows frozen/no-grad -- see run.py). Buffers are
    non-persistent (not saved in state_dict): the roster is a run.py-time
    concern, while the learned node_mlp/embedding/GCN/season-head/alpha
    weights ARE saved and transfer from pretrain into fine-tune exactly
    like every other submodule.
    """

    def __init__(self, n_features, n_nodes_max=HYBRIDGRAPH_N_MAX, d_ctx=HYBRIDGRAPH_D_CTX, n_layers=1,
                 ctx_init=None, ctx_norm=False):
        super().__init__()
        self.n_features = n_features
        self.n_nodes_max = n_nodes_max
        self.d_ctx = d_ctx
        self.node_mlp = nn.Sequential(nn.Linear(n_features, d_ctx), nn.ReLU())
        self.embedding = nn.Embedding(n_nodes_max, d_ctx)
        self.alpha = nn.Parameter(torch.tensor(0.0))  # sigmoid(alpha) mixes A_phys/A_sim; NO zero-init gate
        self.gcn_layers = nn.ModuleList([nn.Linear(d_ctx, d_ctx) for _ in range(n_layers)])
        self.season_head = nn.Sequential(nn.Linear(d_ctx + 2, d_ctx), nn.ReLU(), nn.Linear(d_ctx, d_ctx))
        # Mechanism test (2026-09-09, HYBRIDGRAPH_CLAIM_VERDICT round 2): bound the
        # context's variance/magnitude before it reaches FiLM. ctx_norm -> LayerNorm
        # over d_ctx; ctx_init -> a LEARNABLE scalar multiplier starting at ctx_init
        # (small NON-zero, e.g. 0.1 -- a zero-init gate is the recorded failure mode
        # and is deliberately not offered). Both None/False by default -> this block
        # is absent and the module is byte-identical to the round-2 build.
        self.ctx_norm = nn.LayerNorm(d_ctx) if ctx_norm else None
        self.ctx_scale = nn.Parameter(torch.tensor(float(ctx_init))) if ctx_init is not None else None
        # Roster buffers: sized to n_nodes_max so a fine-tune roster (more
        # nodes than pretrain) never needs to reallocate a parameter --
        # only the ACTIVE n_nodes rows (self.n_nodes) participate; the rest
        # stay at their construction-time zero fill and are never indexed.
        self.register_buffer("node_feats", torch.zeros(n_nodes_max, n_features), persistent=False)
        self.register_buffer("A_phys", torch.zeros(n_nodes_max, n_nodes_max), persistent=False)
        self.register_buffer("A_sim", torch.zeros(n_nodes_max, n_nodes_max), persistent=False)
        self.register_buffer("frozen_mask", torch.zeros(n_nodes_max, dtype=torch.bool), persistent=False)
        self.n_nodes = 0  # set by set_roster; 0 until a roster is loaded

    def set_roster(self, node_feats, A_phys, A_sim, frozen_mask=None):
        """node_feats [N,F], A_phys/A_sim [N,N], N <= n_nodes_max. Called by
        run.py once per phase (pretrain: source pool only; fine-tune: pool
        + this target's nodes -- a FRESH call each fine-tune target, same
        pattern as run.py always constructing a fresh PISTNN_ST_v3).

        frozen_mask [N] bool, optional: leakage rule (handoff-plan.md
        decision 8) -- at fine-tune time, source-pool node ROWS are frozen
        (detached from the graph, see static_context) so a target's labels
        never update the pretrained source context; target row(s) stay
        trainable. None (pretrain; every node is source) -> nothing frozen."""
        n = node_feats.shape[0]
        assert n <= self.n_nodes_max, f"roster has {n} nodes > n_nodes_max={self.n_nodes_max}"
        assert node_feats.shape[1] == self.n_features
        device = self.embedding.weight.device
        self.node_feats.zero_(); self.A_phys.zero_(); self.A_sim.zero_(); self.frozen_mask.zero_()
        self.node_feats[:n] = node_feats.to(device=device, dtype=self.node_feats.dtype)
        self.A_phys[:n, :n] = A_phys.to(device=device, dtype=self.A_phys.dtype)
        self.A_sim[:n, :n] = A_sim.to(device=device, dtype=self.A_sim.dtype)
        if frozen_mask is not None:
            self.frozen_mask[:n] = torch.as_tensor(frozen_mask, dtype=torch.bool, device=device)
        self.n_nodes = n

    def mixed_adjacency(self):
        """A = sigmoid(alpha)*A_phys + (1-sigmoid(alpha))*A_sim, row-
        normalized with self-loops, restricted to the active n_nodes rows.
        Exposed for tests (row-sum-to-1 / alpha checks)."""
        n = self.n_nodes
        a = torch.sigmoid(self.alpha)
        A = a * self.A_phys[:n, :n] + (1.0 - a) * self.A_sim[:n, :n]
        A = A + torch.eye(n, device=A.device, dtype=A.dtype)
        row = A.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        return A / row

    def static_context(self):
        """ctx_static [n_nodes, d_ctx] -- node_mlp(features) + learned
        embedding, propagated through the mixed-adjacency GCN layers."""
        n = self.n_nodes
        node_ids = torch.arange(n, device=self.node_feats.device)
        h = self.node_mlp(self.node_feats[:n]) + self.embedding(node_ids)
        fm = self.frozen_mask[:n]
        if fm.any():
            # Fine-tune leakage rule: frozen (source) rows are detached
            # BEFORE the GCN mixing -- their VALUES still flow forward into
            # a target node's aggregated context (source -> target one-way
            # read), but no gradient flows back into their own embedding/
            # node_mlp parameters, so a target's labels never update the
            # pretrained source context.
            h = torch.where(fm.unsqueeze(-1), h.detach(), h)
        A = self.mixed_adjacency()
        for layer in self.gcn_layers:
            h = torch.relu(layer(A @ h))
        return h

    def forward(self, node_idx, day_sin, day_cos):
        """node_idx/day_sin/day_cos: any matching shape (typically [B] or
        [B,S]). Returns ctx_win with an extra trailing d_ctx dim."""
        ctx_static = self.static_context()          # [n_nodes, d_ctx]
        ctx_node = ctx_static[node_idx]              # [..., d_ctx]
        season_in = torch.cat([ctx_node, day_sin.unsqueeze(-1), day_cos.unsqueeze(-1)], dim=-1)
        out = self.season_head(season_in)             # [..., d_ctx]
        if self.ctx_norm is not None:
            out = self.ctx_norm(out)
        if self.ctx_scale is not None:
            out = out * self.ctx_scale
        return out


class FiLMConditioning(nn.Module):
    """D8: static per-site conditioning vector -> per-site (scale, shift)
    applied to the encoder output h. scale = 1 + tanh(Ws), shift = Wb, both
    linear layers zero-initialized so this is identity at init (tests_smoke
    checks this directly)."""

    def __init__(self, cond_dim, d_model=D_MODEL):
        super().__init__()
        self.scale_lin = nn.Linear(cond_dim, d_model)
        self.shift_lin = nn.Linear(cond_dim, d_model)
        nn.init.zeros_(self.scale_lin.weight); nn.init.zeros_(self.scale_lin.bias)
        nn.init.zeros_(self.shift_lin.weight); nn.init.zeros_(self.shift_lin.bias)

    def forward(self, h, cond_vec):
        """h: [B,S,D], cond_vec: [B,S,cond_dim] (broadcastable)."""
        scale = 1.0 + torch.tanh(self.scale_lin(cond_vec))
        shift = self.shift_lin(cond_vec)
        return h * scale + shift


class CouplingParams(nn.Module):
    """Kept for interface parity with v2 (alpha/beta used by the D7 FD
    budget's growth/respiration terms, not the removed coupling_penalty)."""

    def __init__(self):
        super().__init__()
        self.alpha_raw = nn.Parameter(torch.tensor(_SOFTPLUS_INV_0_1))
        self.beta_raw = nn.Parameter(torch.tensor(_SOFTPLUS_INV_0_1))

    def alpha(self):
        return F.softplus(self.alpha_raw)

    def beta(self):
        return F.softplus(self.beta_raw)


class PISTNN_ST_v3(nn.Module):
    """Full v3 model: DecayInput -> TemporalEncoder -> [StationAttentionGated]
    -> [FiLMConditioning] -> dual regression heads.

    forward(X, M, dt, clim, day_sin, day_cos, edge_feats, station_mask=None,
            cond_vec=None) ->
        (do_hat [B,S,H], chla_hat [B,S,H] or None, attn or None, gate:float)

    spatial: "off" | "gated" | "flow" | "flowfree" -- "off" skips the spatial
      block entirely (temporal encoder output goes straight to FiLM/heads);
      "gated" is D5 StationAttentionGated; "flow" is DirectedFlowMixing (S1,
      scalar directed mixing); "flowfree" is DirectedFlowPropagation (S1, fixed
      directed graph operator + learned gate). All four expose self.attn (None
      for "off") with a zero-init `gate`, so set_gate_frozen and identity-at-init
      hold uniformly.
    body_type: "lake" | "river" | "estuary" | None -- passed to the flow/flowfree
      modules so they use the direction/connectivity channels only where they
      exist (river) and drop direction for estuary (tidal). Ignored by off/gated.
    use_film: bool -- whether FiLMConditioning is present (cond_vec must be
      supplied at forward time if True).
    heads: "dual" | "do_only" (chla_head is None).
    """

    def __init__(self, n_dyn_channels, cond_dim=8, hidden=HIDDEN_DIM, d_model=None,
                 n_heads=N_HEADS, edge_dim=2, edge_hidden=EDGE_HIDDEN, n_horizons=N_HORIZONS,
                 lookback=LOOKBACK_DEFAULT, spatial="gated", use_film=False, heads="dual",
                 dt_cap=None, body_type=None, spatial_gate_init=0.0, n_gru_layers=2, dropout=0.0, graph_node_features=1,
                 graph_ctx_init=None, graph_ctx_norm=False, cond_as_input=False, raf_mode="off",
                 encoder_type="gru", patch_size=7, persist_skip=False, input_mode="d9"):
        super().__init__()
        assert encoder_type in ("gru", "transformer", "patchtst")
        self.encoder_type = encoder_type
        if d_model is None:
            # bidirectional GRU doubles the width; transformer/patchtst: hidden IS d_model
            d_model = hidden * 2 if encoder_type == "gru" else hidden
        assert spatial in ("off", "gated", "flow", "flowfree", "phys", "hybridgraph")
        assert heads in ("dual", "do_only")
        assert raf_mode in ("off", "channels", "prepend", "dual")
        self.raf_mode = raf_mode
        self.spatial = spatial
        self.body_type = body_type
        self.use_film = use_film
        self.heads = heads
        self.n_dyn_channels = n_dyn_channels

        # dt_cap=None -> cap = lookback (pre-B3 behaviour, reproduces exactly)
        self.decay = DecayInput(n_dyn_channels, lookback, dt_cap=dt_cap)
        self.input_mode = input_mode  # "d9" = DecayInput (default); "interp" = window_interp_nomask
        d_in = 3 * n_dyn_channels + 2  # +2 for day_sin, day_cos
        # cond_as_input (2026-09-11 ablation): the static site descriptor is appended to
        # every lookback step as extra input channels (no FiLM). Default False -> d_in unchanged.
        self.cond_as_input = bool(cond_as_input)
        if self.cond_as_input:
            d_in += cond_dim
        self.d_in_base = d_in
        # --raf (retrieval-augmented forecasting). "channels": retrieved
        # episode's C channels are concatenated to every input step.
        # "prepend": retrieved episode is prepended along time (d_in unchanged).
        # "dual": a second encoder reads the episode; heads see [h ; h_raf].
        # "off": nothing added (parameters identical to pre-flag).
        if raf_mode == "channels":
            d_in += n_dyn_channels
        def _mk_enc(d_in_, dropout_):
            if encoder_type == "transformer":
                return TransformerTemporalEncoder(d_in_, d_model, n_layers=n_gru_layers, dropout=dropout_)
            if encoder_type == "patchtst":
                return PatchTSTEncoder(d_in_, d_model, patch_size=patch_size, n_layers=n_gru_layers, dropout=dropout_)
            return TemporalEncoder(d_in_, hidden, n_layers=n_gru_layers, dropout=dropout_)
        self.encoder = _mk_enc(d_in, dropout)
        d_h = d_model
        self.encoder_raf = None
        if raf_mode == "dual":
            self.encoder_raf = _mk_enc(self.d_in_base, 0.0)
            d_h = 2 * d_model
        self.graph = None
        if spatial == "gated":
            self.attn = StationAttentionGated(d_model, n_heads, edge_dim, edge_hidden)
        elif spatial == "flow":
            self.attn = DirectedFlowMixing(d_model, edge_dim, body_type=body_type,
                                           gate_init=spatial_gate_init)
        elif spatial == "flowfree":
            self.attn = DirectedFlowPropagation(d_model, edge_dim, body_type=body_type,
                                                gate_init=spatial_gate_init)
        elif spatial == "phys":
            self.attn = PhysAdvectiveDiffusion(d_model, edge_dim, body_type=body_type)
        elif spatial == "hybridgraph":
            # HybridGraphContext is a CONTEXT module (per-site graph features
            # feeding FiLM), not an S-dimension coupling operator -- self.attn
            # stays None for this arm (D5/S1's attn dispatch is untouched).
            # graph_node_features is set by the caller (run.py) before the
            # first forward -- see PISTNN_ST_v3.graph / set_roster.
            self.attn = None
            self.graph = HybridGraphContext(n_features=graph_node_features,
                                            ctx_init=graph_ctx_init, ctx_norm=graph_ctx_norm)
            # Ungated concat: FiLM sees [cond_vec ; ctx_win], so its input
            # width grows by d_ctx. FiLM is ALWAYS constructed for this arm
            # (even if use_film is False / cond_vec is None at forward time)
            # -- see forward()'s hybridgraph branch, which then feeds ctx_win
            # alone when cond_vec is absent.
            self.film = FiLMConditioning(cond_dim + self.graph.d_ctx, d_h)
            self.do_head = nn.Linear(d_h, n_horizons)
            self.chla_head = nn.Linear(d_h, n_horizons) if heads == "dual" else None
            self.coupling = CouplingParams()
            return
        else:  # "off"
            self.attn = None
        self.film = FiLMConditioning(cond_dim, d_h) if use_film else None
        self.do_head = nn.Linear(d_h, n_horizons)
        self.chla_head = nn.Linear(d_h, n_horizons) if heads == "dual" else None
        self.coupling = CouplingParams()
        # --persist-skip: per-horizon gain on the (scaled) last real DO obs,
        # added to do_head output by run.apply_persist_skip. Init 1 = start
        # from persistence and learn the change. Absent when off.
        self.persist_gain = nn.Parameter(torch.ones(n_horizons)) if persist_skip else None

    def _encode_chunked(self, Xf):
        # Memory-only: a batch of B windows carries B*S station-sequences, so
        # multi-station targets (Ohio S=14) multiply encoder memory by S. When
        # B*S exceeds enc_chunk (set by run.py to the batch size, i.e. never
        # more sequences at once than a single-station batch), the encoder runs
        # chunk by chunk; under grad each chunk is activation-checkpointed and
        # recomputed in backward. Same full-batch loss and one optimizer step,
        # so the training rule is identical for every site. enc_chunk=None or
        # B*S <= enc_chunk -> exactly the old single call.
        n = Xf.shape[0]
        chunk = getattr(self, "enc_chunk", None)
        if chunk is None or n <= chunk:
            return self.encoder(Xf)
        outs = []
        for i in range(0, n, chunk):
            xc = Xf[i:i + chunk]
            if torch.is_grad_enabled():
                outs.append(torch.utils.checkpoint.checkpoint(self.encoder, xc, use_reentrant=False))
            else:
                outs.append(self.encoder(xc))
        return torch.cat(outs, dim=0)

    def forward(self, X, M, dt, clim, day_sin, day_cos, edge_feats, station_mask=None, cond_vec=None,
                node_idx=None, graph_day_sin=None, graph_day_cos=None,
                raf_context=None, raf_mask=None, return_h=False):
        B, S, L, C = X.shape
        if getattr(self, "input_mode", "d9") == "interp":
            x_wide = window_interp_nomask(X, M, clim)
        else:
            x_wide = self.decay(X, M, dt, clim)                          # [B,S,L,3C]
        x_wide = torch.cat([x_wide, day_sin.unsqueeze(-1), day_cos.unsqueeze(-1)], dim=-1)
        if self.cond_as_input:
            if cond_vec is None:
                raise ValueError("cond_as_input=True requires cond_vec at forward time")
            x_wide = torch.cat([x_wide, cond_vec.unsqueeze(2).expand(-1, -1, L, -1)], dim=-1)
        raf_wide = None
        if self.raf_mode in ("prepend", "dual"):
            raf_wide = self._raf_wide(X, raf_context, raf_mask, day_sin, day_cos, cond_vec)
        if self.raf_mode == "channels":
            if raf_context is None:
                rc = torch.zeros_like(X)
            else:
                rc = raf_context if raf_mask is None else raf_context * raf_mask
            x_wide = torch.cat([x_wide, rc], dim=-1)
        if self.raf_mode == "prepend":
            x_wide = torch.cat([raf_wide, x_wide], dim=2)            # [B,S,2L,d_in]
            h = self.encoder.forward_tail(x_wide.reshape(B * S, 2 * L, x_wide.shape[-1]), L).view(B, S, -1)
        else:
            Xf = x_wide.reshape(B * S, L, x_wide.shape[-1])
            h = self._encode_chunked(Xf).view(B, S, -1)

        h_enc = h  # encoder output, exposed via return_h=True (Co-TSFA)
        attn = None
        if self.attn is not None:
            if self.spatial == "phys":
                # physics operator reads upstream discharge from the last lookback
                # step (channel disch_idx of X); rivers only, else graceful (Q absent).
                disch = X[:, :, -1, self.attn.disch_idx]        # [B,S]
                h, attn = self.attn(h, edge_feats, station_mask, discharge=disch)
            else:
                h, attn = self.attn(h, edge_feats, station_mask)

        if self.raf_mode == "dual":
            if raf_context is None:
                h_raf = torch.zeros_like(h)
            else:
                h_raf = self.encoder_raf(raf_wide.reshape(B * S, L, raf_wide.shape[-1])).view(B, S, -1)
            h = torch.cat([h, h_raf], dim=-1)                        # [B,S,2*d_model]

        if self.spatial == "hybridgraph" and self.graph is not None:
            # Season-modulated node context (v1: static A, ungated concat --
            # see HybridGraphContext docstring). node_idx/graph_day_sin/
            # graph_day_cos default to "node 0 / this window's own last-
            # lookback day_sin,cos" when the caller does not supply them (e.g.
            # a standalone forward() call in a test), so this arm is always
            # callable without extra plumbing.
            if node_idx is None:
                # Review fix (2026-09-08): a silent node-0 default would give
                # every window node 0's context with no error. Callers on the
                # hybridgraph path must map windows -> roster nodes
                # (D.windows_to_node_idx); same contract as cond_vec for FiLM.
                raise ValueError("spatial='hybridgraph' requires node_idx at forward time")
            if graph_day_sin is None:
                graph_day_sin = day_sin[:, :, -1]
            if graph_day_cos is None:
                graph_day_cos = day_cos[:, :, -1]
            ctx_win = self.graph(node_idx, graph_day_sin, graph_day_cos)   # [...,d_ctx]
            if ctx_win.dim() == 2:            # [B,d_ctx] -> broadcast over S
                ctx_win = ctx_win.unsqueeze(1).expand(-1, S, -1)
            cond_used = ctx_win if cond_vec is None else torch.cat([cond_vec, ctx_win], dim=-1)
            h = self.film(h, cond_used)
        elif self.film is not None:
            if cond_vec is None:
                raise ValueError("use_film=True requires cond_vec at forward time")
            h = self.film(h, cond_vec)

        do_hat = self.do_head(h)
        chla_hat = self.chla_head(h) if self.chla_head is not None else None
        gate_val = float(self.attn.gate.item()) if (self.attn is not None and hasattr(self.attn, "gate")) else 0.0
        if return_h:
            return do_hat, chla_hat, attn, gate_val, h_enc
        return do_hat, chla_hat, attn, gate_val

    def _raf_wide(self, X, raf_context, raf_mask, day_sin, day_cos, cond_vec):
        """Retrieved episode -> same per-step layout as the main input
        (d_in_base = [x_in, m, dt] + day_sin/cos [+ cond]); dt channel is zero
        (archive episodes carry no gap timers). raf_context None -> all-zero."""
        B, S, L, C = X.shape
        if raf_context is None:
            return torch.zeros(B, S, L, self.d_in_base, dtype=X.dtype, device=X.device)
        m = torch.ones_like(raf_context) if raf_mask is None else raf_mask
        wide = torch.cat([raf_context * m, m, torch.zeros_like(m)], dim=-1)
        wide = torch.cat([wide, day_sin.unsqueeze(-1), day_cos.unsqueeze(-1)], dim=-1)
        if self.cond_as_input:
            wide = torch.cat([wide, cond_vec.unsqueeze(2).expand(-1, -1, L, -1)], dim=-1)
        return wide

    def set_gate_frozen(self, frozen):
        """F1 (D10 follow-up, B2_ROUND2_FINDINGS.md): hard-freeze the
        StationAttentionGated scalar gate at 0.0 whenever the training
        group this model instance is about to see has S==1 stations --
        phase-1 pretraining (sources are always single-site; handled
        structurally there since run.py._pretrain_group always constructs
        with spatial="off", so self.attn is None and this is a no-op) and
        phase-2 fine-tuning of an S==1 target (Mendota).

        frozen=True: zeros the gate value and sets requires_grad=False, so
        it neither moves nor lets gradient reach the attention submodule's
        q/k/v/out projections (gate=0 kills that path entirely, same
        reasoning as D5's zero-init-is-identity property, just pinned
        instead of merely initialized). frozen=False: re-enables the
        gate's gradient (S>1 fine-tunes) via requires_grad_(True), leaving
        its value untouched -- correct because every fine-tune target
        constructs a FRESH PISTNN_ST_v3 instance (run.py never reuses a
        model object across targets), so the gate is always still at its
        own 0.0 construction-time init when this is called; loading
        pretrain weights first is safe too, since the pretrain checkpoint
        (spatial="off") never has an "attn.gate" key, so
        load_state_dict(..., strict=False) never touches it -- this method
        is the only thing that ever writes to attn.gate after construction.
        No-op if spatial="off" (self.attn is None).
        """
        if self.attn is None or not hasattr(self.attn, "gate"):
            return  # no-op for "off" and for parameter-free "phys" (no gate)
        with torch.no_grad():
            if frozen:
                self.attn.gate.zero_()
            self.attn.gate.requires_grad_(not frozen)
