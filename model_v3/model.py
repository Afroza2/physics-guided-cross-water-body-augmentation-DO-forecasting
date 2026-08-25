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
import torch.nn.functional as F

HIDDEN_DIM = 64
D_MODEL = HIDDEN_DIM * 2
N_HEADS = 4
EDGE_HIDDEN = 16
N_HORIZONS = 2

_SOFTPLUS_INV_0_1 = math.log(math.expm1(0.1))
_SOFTPLUS_INV_DECAY_INIT = math.log(math.expm1(0.1))  # gamma decay rate init ~0.1/day, per plan
LOOKBACK_DEFAULT = 14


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

    def __init__(self, d_in, hidden=HIDDEN_DIM):
        super().__init__()
        self.gru = nn.GRU(d_in, hidden, num_layers=2, batch_first=True, bidirectional=True)
        self.ln = nn.LayerNorm(hidden * 2)

    def forward(self, x):
        self.gru.flatten_parameters()
        _, h = self.gru(x)
        out = torch.cat((h[-2], h[-1]), dim=1)
        return self.ln(out)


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

    def __init__(self, n_dyn_channels, cond_dim=8, hidden=HIDDEN_DIM, d_model=D_MODEL,
                 n_heads=N_HEADS, edge_dim=2, edge_hidden=EDGE_HIDDEN, n_horizons=N_HORIZONS,
                 lookback=LOOKBACK_DEFAULT, spatial="gated", use_film=False, heads="dual",
                 dt_cap=None, body_type=None, spatial_gate_init=0.0):
        super().__init__()
        assert spatial in ("off", "gated", "flow", "flowfree", "phys")
        assert heads in ("dual", "do_only")
        self.spatial = spatial
        self.body_type = body_type
        self.use_film = use_film
        self.heads = heads
        self.n_dyn_channels = n_dyn_channels

        # dt_cap=None -> cap = lookback (pre-B3 behaviour, reproduces exactly)
        self.decay = DecayInput(n_dyn_channels, lookback, dt_cap=dt_cap)
        d_in = 3 * n_dyn_channels + 2  # +2 for day_sin, day_cos
        self.encoder = TemporalEncoder(d_in, hidden)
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
        else:  # "off"
            self.attn = None
        self.film = FiLMConditioning(cond_dim, d_model) if use_film else None
        self.do_head = nn.Linear(d_model, n_horizons)
        self.chla_head = nn.Linear(d_model, n_horizons) if heads == "dual" else None
        self.coupling = CouplingParams()

    def forward(self, X, M, dt, clim, day_sin, day_cos, edge_feats, station_mask=None, cond_vec=None):
        B, S, L, C = X.shape
        x_wide = self.decay(X, M, dt, clim)                          # [B,S,L,3C]
        x_wide = torch.cat([x_wide, day_sin.unsqueeze(-1), day_cos.unsqueeze(-1)], dim=-1)
        Xf = x_wide.reshape(B * S, L, x_wide.shape[-1])
        h = self.encoder(Xf).view(B, S, -1)

        attn = None
        if self.attn is not None:
            if self.spatial == "phys":
                # physics operator reads upstream discharge from the last lookback
                # step (channel disch_idx of X); rivers only, else graceful (Q absent).
                disch = X[:, :, -1, self.attn.disch_idx]        # [B,S]
                h, attn = self.attn(h, edge_feats, station_mask, discharge=disch)
            else:
                h, attn = self.attn(h, edge_feats, station_mask)

        if self.film is not None:
            if cond_vec is None:
                raise ValueError("use_film=True requires cond_vec at forward time")
            h = self.film(h, cond_vec)

        do_hat = self.do_head(h)
        chla_hat = self.chla_head(h) if self.chla_head is not None else None
        gate_val = float(self.attn.gate.item()) if (self.attn is not None and hasattr(self.attn, "gate")) else 0.0
        return do_hat, chla_hat, attn, gate_val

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
