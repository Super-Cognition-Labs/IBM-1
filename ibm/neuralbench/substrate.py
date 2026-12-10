"""Shared Implicit Brain Substrate (`ImplicitBrainSubstrate`) for NeuralBench.

ONE parameter set shared across all five NeuralBench modalities (EEG, MEG,
iEEG, fMRI, fNIRS).  Every modality projects its sensor measurements into the
same 84-node canonical MNI brain space (`anatomy.py`), runs this shared
biophysical dynamical substrate, and emits spatio-temporal brain-state tokens
read by NeuralBench's downstream probes (linear, attentive, LoRA, AP-FT).

Structural properties carried directly from IBM-1 (`ibm/circuit.py`,
`ibm/brain/cortex.py`, `ibm/substrate.py`):
  1. **Divisive sparsity inhibition**: excitatory activity is normalized by a
     learned inhibitory partner driven by the population's own mean activity
     rather than unconstrained linear summation.
  2. **Hierarchy-ordered timescales**: sensory parcels integrate rapidly while
     transmodal association parcels integrate slowly (`tau_E(h)`, `tau_a(h)`),
     advanced via bounded exponential-Euler steps (`alpha = 1 - exp(-dt/tau)`).
  3. **Anatomical structural prior + learned cortico-cortical association**:
     every spatial mixing step combines IBM-1's declared structural connectivity
     (cortical distance decay + callosal + thalamo-cortical + BG + limbic loops)
     with learned association kernels and conduction-delay-aware temporal mixing.
  4. **Explicit ablation hook (`bypass_dynamics`)**: allows measuring the exact
     load-bearing contribution of the shared biophysical dynamics on any
     NeuralBench task without changing the sensor projection or probe.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ibm.neuralbench.anatomy import BrainAtlas, build_canonical_atlas


class RMSNorm(nn.Module):
    """Llama-style RMSNorm (matches Universal Brain Model blocks for clean comparison)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    """Gated feed-forward block."""

    def __init__(self, dim: int, hidden_dim: int | None = None, dropout: float = 0.0) -> None:
        super().__init__()
        hidden = hidden_dim or int(dim * 8 / 3)
        hidden = ((hidden + 63) // 64) * 64
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class BiophysicalEIDynamics(nn.Module):
    """Continuous-time E/I population dynamics with divisive inhibition & adaptation.

    Operates on canonical brain state `H` of shape `(B, T, N, D)` where `N = 84`
    canonical anatomical parcels and `T` is the number of time patches.

    Updates follow IBM-1's bounded exponential-Euler scheme:
      - Local + anatomical structural coupling (`W_anat + W_assoc`)
      - Divisive inhibitory normalization driven by regional mean rate
      - Hierarchy-ordered membrane time constant `tau_E(h)` and slow
        spike-frequency adaptation `a(t)` with time constant `tau_a(h)`
      - Conduction-delay-aware causal temporal mixing across adjacent patches
    """

    def __init__(self, atlas: BrainAtlas, d_model: int) -> None:
        super().__init__()
        n_nodes = atlas.n_nodes
        self.n_nodes = n_nodes
        self.d_model = d_model

        self.norm = RMSNorm(d_model)
        # Excitatory synaptic input and divisive inhibitory drive
        self.exc_proj = nn.Linear(d_model, d_model, bias=False)
        self.inh_proj = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # Conduction-delay-aware temporal propagation across patches (depthwise)
        self.delay_conv = nn.Conv1d(
            d_model, d_model, kernel_size=3, padding=1, groups=d_model
        )

        # Fixed anatomical structural prior + learned cortico-cortical association
        self.register_buffer("w_anat", atlas.structural_prior.clone())  # (N, N)
        self.w_assoc = nn.Parameter(torch.zeros(n_nodes, n_nodes))
        self.anat_mix = nn.Parameter(torch.tensor(0.5))

        # Per-node learnable log-timescales initialized from declared hierarchy priors
        # Fast dynamics operate in patch-normalized time; hierarchy h in [0, 1] sets
        # the ratio between fast primary sensory and slow transmodal parcels.
        init_log_tau = torch.log(atlas.tau_e_s / 0.015)  # centered near 0
        init_log_adapt = torch.log(atlas.tau_adapt_s / 0.60)
        self.log_tau = nn.Parameter(init_log_tau)         # (N,)
        self.log_tau_adapt = nn.Parameter(init_log_adapt)  # (N,)
        self.adapt_gain = nn.Parameter(torch.full((n_nodes,), 0.25))
        self.inh_gain = nn.Parameter(torch.full((n_nodes,), 1.0))
        self.res_scale = nn.Parameter(torch.tensor(0.35))

        nn.init.zeros_(self.inh_proj.bias)

    def forward(self, h: torch.Tensor, dt_s: float = 0.5) -> torch.Tensor:
        """Advance biophysical E/I dynamics across time patches.

        Parameters
        ----------
        h : (B, T, N, D)
        dt_s : float
            Duration of one patch step in seconds (0.5 for EEG/MEG/iEEG, 2.0 for fMRI/fNIRS).
        """
        B, T, N, D = h.shape
        x = self.norm(h)

        # Effective anatomical + learned association connectivity (N, N)
        w_eff = (
            torch.sigmoid(self.anat_mix) * self.w_anat.to(x.dtype)
            + (1.0 - torch.sigmoid(self.anat_mix)) * F.softmax(self.w_assoc.to(x.dtype), dim=-1)
        )

        # Spatial coupling along declared tracts + learned association kernel
        coupled = torch.einsum("ij,btjd->btid", w_eff, x)

        # Conduction-delay-aware temporal propagation across patches
        if T > 1:
            c_in = coupled.permute(0, 2, 3, 1).reshape(B * N, D, T)
            c_del = self.delay_conv(c_in).reshape(B, N, D, T).permute(0, 3, 1, 2)
        else:
            c_del = coupled

        # Excitatory drive & divisive inhibitory pool (bounded & strictly positive denom)
        exc = self.exc_proj(x + 0.5 * c_del)
        # Regional inhibitory partner tracks local + global population drive
        pop_mean = x.mean(dim=2, keepdim=True)  # (B, T, 1, D)
        inh = F.softplus(self.inh_proj(0.5 * x + 0.5 * pop_mean))  # >= 0
        g_inh = F.softplus(self.inh_gain).view(1, 1, N, 1).to(x.dtype)
        drive = exc / (1.0 + g_inh * inh)

        # Hierarchy-ordered exponential-Euler integration across T patches
        # Map dt_s to dimensionless patch step so fast (EEG 0.5s) and slow (fMRI 2s)
        # both resolve sensory-vs-association timescale gradients cleanly.
        tau_scale = math.sqrt(max(dt_s, 0.1) / 0.5)
        tau_eff = (0.35 * tau_scale) * torch.exp(self.log_tau.clamp(-2.0, 2.0))
        alpha = (1.0 - torch.exp(-1.0 / tau_eff.clamp(min=0.05))).view(1, N, 1).to(x.dtype)

        tau_a = (2.5 * tau_scale) * torch.exp(self.log_tau_adapt.clamp(-2.0, 2.0))
        alpha_a = (1.0 - torch.exp(-1.0 / tau_a.clamp(min=0.1))).view(1, N, 1).to(x.dtype)
        g_a = (0.5 * torch.sigmoid(self.adapt_gain)).view(1, N, 1).to(x.dtype)

        r = torch.zeros(B, N, D, device=x.device, dtype=x.dtype)
        a = torch.zeros(B, N, D, device=x.device, dtype=x.dtype)
        states = []
        for t in range(T):
            target = F.silu(drive[:, t] - g_a * a)
            r = (1.0 - alpha) * r + alpha * target
            a = (1.0 - alpha_a) * a + alpha_a * r
            states.append(r)
        traj = torch.stack(states, dim=1)  # (B, T, N, D)

        return h + self.res_scale.to(h.dtype) * self.out_proj(traj)


class FactorizedBrainAttention(nn.Module):
    """Anatomical spatial attention (over 84 nodes) + temporal attention (over T patches).

    Uses standard `wq`, `wk`, `wv`, `wo` projection names so NeuralBench's
    `AP-LoRA` preset (`lora_target_modules: [wq, wk, wv, wo]`) attaches cleanly.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        atlas: BrainAtlas,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout_p = dropout

        # Spatial attention across the 84 anatomical brain parcels
        self.norm_s = RMSNorm(d_model)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

        # Per-head learnable scale on anatomical structural & distance bias
        self.register_buffer("dist_m", atlas.distance_m.clone())
        self.register_buffer("log_prior", torch.log(atlas.structural_prior.clamp(min=1e-4)))
        self.dist_slope = nn.Parameter(torch.linspace(2.0, 12.0, n_heads))
        self.prior_weight = nn.Parameter(torch.full((n_heads,), 0.25))

        # Temporal attention across time patches
        self.norm_t = RMSNorm(d_model)
        self.twq = nn.Linear(d_model, d_model, bias=False)
        self.twk = nn.Linear(d_model, d_model, bias=False)
        self.twv = nn.Linear(d_model, d_model, bias=False)
        self.two = nn.Linear(d_model, d_model, bias=False)

    def _spatial_attn(self, x: torch.Tensor) -> torch.Tensor:
        B, T, N, D = x.shape
        h = self.norm_s(x).reshape(B * T, N, D)
        q = self.wq(h).view(B * T, N, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(h).view(B * T, N, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(h).view(B * T, N, self.n_heads, self.head_dim).transpose(1, 2)

        # Anatomical distance & tract-prior attention bias: (1, H, N, N)
        slope = F.softplus(self.dist_slope).view(1, self.n_heads, 1, 1)
        pw = self.prior_weight.view(1, self.n_heads, 1, 1)
        bias = (-slope * self.dist_m.view(1, 1, N, N) + pw * self.log_prior.view(1, 1, N, N)).to(q.dtype)

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=bias,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, N, D)
        return x + self.wo(out)

    def _temporal_attn(self, x: torch.Tensor) -> torch.Tensor:
        B, T, N, D = x.shape
        if T <= 1:
            return x
        h = self.norm_t(x).permute(0, 2, 1, 3).reshape(B * N, T, D)
        q = self.twq(h).view(B * N, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.twk(h).view(B * N, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.twv(h).view(B * N, T, self.n_heads, self.head_dim).transpose(1, 2)

        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, N, T, D).permute(0, 2, 1, 3)
        return x + self.two(out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._spatial_attn(x)
        x = self._temporal_attn(x)
        return x


class BiophysicalSubstrateBlock(nn.Module):
    """One layer of IBM-1's shared implicit brain substrate."""

    def __init__(
        self,
        atlas: BrainAtlas,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.dynamics = BiophysicalEIDynamics(atlas, d_model)
        self.attn = FactorizedBrainAttention(d_model, n_heads, atlas, dropout=dropout)
        self.norm_ffn = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        *,
        dt_s: float = 0.5,
        bypass_dynamics: bool = False,
    ) -> torch.Tensor:
        if not bypass_dynamics:
            x = self.dynamics(x, dt_s=dt_s)
        x = self.attn(x)
        x = x + self.ffn(self.norm_ffn(x))
        return x


class ImplicitBrainSubstrate(nn.Module):
    """The ONE shared implicit brain substrate across all 5 NeuralBench modalities.

    Parameters
    ----------
    d_model : int
        Hidden state dimension per canonical brain node (default 384, matching
        Universal Brain Model `small`; ~20M shared parameters across 6 layers).
    n_layers : int
        Number of biophysical substrate blocks (default 6).
    n_heads : int
        Attention heads per block (default 6).
    dropout : float
        Dropout probability (default 0.05).
    """

    MODALITY_NAMES: tuple[str, ...] = ("eeg", "meg", "ieeg", "fmri", "fnirs")

    def __init__(
        self,
        d_model: int = 384,
        n_layers: int = 6,
        n_heads: int = 6,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.atlas = build_canonical_atlas()
        n_nodes = self.atlas.n_nodes

        # Register canonical MNI geometry & hierarchy as buffers so checkpoints are self-contained
        self.register_buffer("node_positions_m", self.atlas.positions_m.clone())   # (84, 3)
        self.register_buffer("node_hierarchy", self.atlas.hierarchy.clone())       # (84,)
        self.register_buffer("node_is_cortical", self.atlas.is_cortical.clone())   # (84,)

        # Learned anatomical identity + hierarchy embedding per canonical brain parcel
        self.node_emb = nn.Parameter(torch.randn(1, 1, n_nodes, d_model) * 0.02)
        self.hierarchy_mlp = nn.Sequential(
            nn.Linear(4, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        # Modality embedding (observation context: EEG/MEG/iEEG/fMRI/fNIRS)
        self.modality_emb = nn.Embedding(len(self.MODALITY_NAMES), d_model)
        # 4 global neuromodulatory / register tokens (cortical state summary)
        self.n_registers = 4
        self.register_tokens = nn.Parameter(torch.randn(1, self.n_registers, d_model) * 0.02)

        # Shared biophysical dynamical blocks
        self.blocks = nn.ModuleList([
            BiophysicalSubstrateBlock(self.atlas, d_model, n_heads, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.final_norm = RMSNorm(d_model)

    @property
    def n_nodes(self) -> int:
        return int(self.node_positions_m.shape[0])

    def modality_id(self, modality: str) -> int:
        return self.MODALITY_NAMES.index(modality)

    def _sinusoidal_time_emb(
        self,
        t_centers_s: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Sinusoidal temporal embedding of patch center times `(B, T)` -> `(B, T, D)`."""
        half = self.d_model // 2
        freqs = torch.exp(
            -math.log(1000.0) * torch.arange(half, device=t_centers_s.device, dtype=torch.float32) / max(half - 1, 1)
        )
        angles = t_centers_s.float().unsqueeze(-1) * freqs.view(1, 1, half)
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        if emb.shape[-1] < self.d_model:
            emb = F.pad(emb, (0, self.d_model - emb.shape[-1]))
        return emb.to(dtype)

    def forward(
        self,
        brain_drive: torch.Tensor,
        *,
        modality: str,
        t_centers_s: torch.Tensor,
        dt_s: float = 0.5,
        bypass_dynamics: bool = False,
        bypass_substrate: bool = False,
    ) -> torch.Tensor:
        """Evolve canonical 84-node brain state given projected modality drive.

        Parameters
        ----------
        brain_drive : (B, T, 84, D)
            Modality-projected anatomical parcel input at each time patch.
        modality : str
            One of ``'eeg'``, ``'meg'``, ``'ieeg'``, ``'fmri'``, ``'fnirs'``.
        t_centers_s : (B, T)
            Patch center timestamps in seconds.
        dt_s : float
            Patch duration in seconds.
        bypass_dynamics : bool
            If True, skip `BiophysicalEIDynamics` inside each block (controlled
            ablation measuring whether biophysical E/I recurrence is load-bearing).
        bypass_substrate : bool
            If True, skip the entire shared substrate (dynamics-free projection control).

        Returns
        -------
        state : (B, T, 84, D)
            Evolved canonical brain-parcel spatio-temporal representation.
        """
        B, T, N, D = brain_drive.shape
        # Anatomical position + hierarchy features (N, 4) -> (1, 1, N, D)
        geom = torch.cat(
            [self.node_positions_m * 10.0, self.node_hierarchy.unsqueeze(-1)], dim=-1
        ).to(brain_drive.dtype)
        anat_emb = self.node_emb.to(brain_drive.dtype) + self.hierarchy_mlp(geom).view(1, 1, N, D)

        # Temporal & modality context
        time_emb = self._sinusoidal_time_emb(t_centers_s, brain_drive.dtype).unsqueeze(2)  # (B, T, 1, D)
        mod_idx = torch.tensor(self.modality_id(modality), device=brain_drive.device)
        mod_emb = self.modality_emb(mod_idx).to(brain_drive.dtype).view(1, 1, 1, D)

        x = brain_drive + anat_emb + time_emb + mod_emb

        if bypass_substrate:
            return self.final_norm(x)

        for block in self.blocks:
            x = block(x, dt_s=dt_s, bypass_dynamics=bypass_dynamics)

        return self.final_norm(x)
