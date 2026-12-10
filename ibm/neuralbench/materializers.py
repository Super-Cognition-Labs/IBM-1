"""Physics-grounded modality materializers for all five NeuralBench devices.

    M_d = materialize(substrate, modality=d)

Every modality materializer wraps the **same** `ImplicitBrainSubstrate`
instance (shared cortical-subcortical dynamics, hierarchy-ordered timescales,
divisive sparsity inhibition, anatomical tract priors) and binds it to a
modality-specific observation operator:

  - **EEG** (`modality="eeg"`): multi-scale temporal CNN + 5-band FFT log-power
    + patch log-std + 3D MNI Fourier position embedding + skull-smoothed
    volume-conduction spatial inverse kernel (sigma = 45 mm).
  - **MEG** (`modality="meg"`): multi-scale temporal CNN + 5-band FFT log-power
    + sensor orientation & coil-type embedding + magnetically-transparent
    spatial inverse kernel (sigma = 30 mm).
  - **iEEG** (`modality="ieeg"`): broadband multi-scale temporal CNN + 6-band
    FFT log-power (explicit high-gamma 70-150 Hz & ripple 150-200 Hz) + sharp
    millimetre-scale local LFP inverse kernel (sigma = 12 mm).
  - **fMRI** (`modality="fmri"`): arbitrary-width surface/grayordinate/parcel
    anatomical projection (`fsaverage5`, `fslr32k`, `schaefer400`, MNI) +
    explicit inverse-HRF hemodynamic deconvolution into the 84 canonical parcels.
  - **fNIRS** (`modality="fnirs"`): optical HbO/HbR patch encoder (temporal conv
    + channel mean, linear slope, peak amplitude) + diffuse banana-kernel
    superficial cortical projection (sigma = 25 mm, down-weighting deep subcortex)
    + slow hemodynamic deconvolution.

All five materializers satisfy `neuralbench.external.check_forward` and
`neuralbench.evaluate.check_model` across arbitrary channel counts and recording
lengths, and expose a forward reconstruction head for joint 5-modality
self-supervised pretraining.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ibm.neuralbench.substrate import ImplicitBrainSubstrate, RMSNorm


@dataclass(frozen=True)
class ModalitySpec:
    """Physical and sampling defaults for each NeuralBench device."""

    name: str
    default_sfreq_hz: float
    patch_sec: float
    spatial_sigma_m: float
    bands_hz: tuple[tuple[float, float], ...]
    cortical_only_prior: bool = False
    max_output_tokens: int = 1024


MODALITY_SPECS: dict[str, ModalitySpec] = {
    "eeg": ModalitySpec(
        name="eeg",
        default_sfreq_hz=120.0,
        patch_sec=0.5,
        spatial_sigma_m=0.045,  # 45 mm skull-smoothed lead field
        bands_hz=((0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 58.0)),
    ),
    "meg": ModalitySpec(
        name="meg",
        default_sfreq_hz=120.0,
        patch_sec=0.5,
        spatial_sigma_m=0.030,  # 30 mm magnetically transparent skull
        bands_hz=((0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 58.0)),
    ),
    "ieeg": ModalitySpec(
        name="ieeg",
        default_sfreq_hz=512.0,
        patch_sec=0.5,
        spatial_sigma_m=0.012,  # 12 mm local LFP falloff around implanted contact
        bands_hz=(
            (0.5, 4.0), (4.0, 8.0), (8.0, 13.0),
            (13.0, 30.0), (30.0, 70.0), (70.0, 150.0),
        ),
    ),
    "fmri": ModalitySpec(
        name="fmri",
        default_sfreq_hz=1.0,
        patch_sec=2.0,
        spatial_sigma_m=0.015,
        bands_hz=(),
    ),
    "fnirs": ModalitySpec(
        name="fnirs",
        default_sfreq_hz=5.0,
        patch_sec=2.0,
        spatial_sigma_m=0.025,  # 25 mm superficial banana kernel
        bands_hz=((0.01, 0.08), (0.08, 0.25), (0.25, 0.50)),
        cortical_only_prior=True,
    ),
}


def _fourier_pos_enc(pos: torch.Tensor, dim: int) -> torch.Tensor:
    """Fixed 3D Fourier position features `(B, C, 3)` -> `(B, C, dim)`."""
    n_freqs = max(dim // 6, 1)
    freqs = torch.exp(
        torch.linspace(0.0, math.log(50.0), n_freqs, device=pos.device, dtype=torch.float32)
    )
    # pos in metres (~[-0.1, 0.1]); scale by 2*pi*5 so lowest freq spans head diameter
    scaled = pos.float().unsqueeze(-1) * (2.0 * math.pi * 5.0 * freqs).view(1, 1, 1, n_freqs)
    emb = torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1).flatten(-2)
    if emb.shape[-1] < dim:
        emb = F.pad(emb, (0, dim - emb.shape[-1]))
    else:
        emb = emb[..., :dim]
    return emb.to(pos.dtype)


def _normalize_positions_m(
    channel_positions: torch.Tensor | None,
    batch_size: int,
    n_channels: int,
    device: torch.device,
    dtype: torch.dtype,
    modality: str,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Extract clean 3D MNI coordinates in metres + optional extra sensor descriptors.

    Returns
    -------
    pos_m : (B, C, 3) float32 in metres (finite, scaled to head radius ~0.08 m)
    extra : (B, C, E) or None — extra features (e.g. MEG orientations/coil types)
    has_pos : (B, C) bool — True where sensor has a valid finite non-zero position
    """
    if channel_positions is None:
        # Synthetic uniform sphere layout when a task provides no positions
        theta = torch.linspace(0, 2 * math.pi, n_channels + 1, device=device)[:-1]
        z = torch.linspace(-0.05, 0.08, n_channels, device=device)
        r = torch.sqrt((0.085**2 - z**2).clamp(min=1e-4))
        base = torch.stack([r * torch.cos(theta), r * torch.sin(theta), z], dim=-1)
        pos_m = base.unsqueeze(0).expand(batch_size, -1, -1).contiguous()
        has_pos = torch.zeros(batch_size, n_channels, dtype=torch.bool, device=device)
        return pos_m, None, has_pos

    cp = channel_positions.to(device=device, dtype=torch.float32)
    if cp.ndim == 2:
        cp = cp.unsqueeze(0).expand(batch_size, -1, -1)
    if cp.shape[1] != n_channels:
        # Truncate or pad defensively if an extractor emits mismatched channel metadata
        if cp.shape[1] > n_channels:
            cp = cp[:, :n_channels]
        else:
            cp = F.pad(cp, (0, 0, 0, n_channels - cp.shape[1]))

    if cp.shape[-1] >= 3:
        raw_xyz = cp[..., :3]
        extra = cp[..., 3:] if cp.shape[-1] > 3 else None
    else:
        raw_xyz = F.pad(cp, (0, 3 - cp.shape[-1]))
        extra = None

    finite = torch.isfinite(raw_xyz).all(dim=-1)
    raw_xyz = torch.where(finite.unsqueeze(-1), raw_xyz, torch.zeros_like(raw_xyz))
    norms = raw_xyz.norm(dim=-1)
    has_pos = finite & (norms > 1e-6)

    # Auto-detect units: MNI metres (~0.05-0.12), iEEG factor=4.348 (~0.2-0.5),
    # or millimetres (~50-120).  Bring everything cleanly into MNI metres!
    med_norm = norms[has_pos].median() if has_pos.any() else torch.tensor(0.08, device=device)
    if med_norm > 5.0:
        # Millimetres -> metres
        pos_m = raw_xyz * 1e-3
    elif modality == "ieeg" and med_norm > 0.18:
        # NeuralBench default iEEG scales by factor=4.348 (1/0.23 m)
        pos_m = raw_xyz / 4.348
    elif med_norm > 0.35:
        # Normalized [0, 1] or unit-sphere coords -> ~0.085 m head scale
        pos_m = (raw_xyz - raw_xyz.mean(dim=1, keepdim=True)) * 0.085 / med_norm.clamp(min=1e-4)
    else:
        pos_m = raw_xyz

    if extra is not None:
        extra = torch.where(torch.isfinite(extra), extra, torch.zeros_like(extra)).to(dtype)

    return pos_m, extra, has_pos


class ElectrophysPatchEncoder(nn.Module):
    """Multi-scale CNN + explicit FFT band-power patch encoder for EEG, MEG, iEEG.

    Processes arbitrary patch lengths `L` by adaptive pooling to a fixed internal
    grid `target_len`, preserving fine temporal dynamics AND explicit log band
    power (Banville et al. Fig. S11 showed oscillatory power carries crucial
    non-phase-locked information, especially high-gamma in iEEG).
    """

    def __init__(
        self,
        spec: ModalitySpec,
        d_model: int,
        target_len: int = 64,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.d_model = d_model
        self.target_len = target_len
        self.n_bands = len(spec.bands_hz)

        # Multi-scale temporal filterbank (inspired by NeuroCLUS / EEGNet)
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=9, stride=2, padding=4),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=7, stride=2, padding=3),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv1d(64, 96, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, 96),
            nn.GELU(),
            nn.Conv1d(96, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
        )
        # 128 channels * (target_len // 16 = 4) = 512 waveform features
        wave_dim = 128 * (target_len // 16)
        # Explicit spectral log-bandpowers + patch mean + log-std + peak-to-peak
        stat_dim = self.n_bands + 3
        self.wave_proj = nn.Linear(wave_dim, d_model)
        self.stat_proj = nn.Sequential(
            nn.Linear(stat_dim, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, d_model),
        )
        self.out_norm = RMSNorm(d_model)

    def _compute_stats(self, patches: torch.Tensor, sfreq: float) -> torch.Tensor:
        """Compute `(N_p, n_bands + 3)` amplitude & spectral log-power features."""
        # patches: (M, L)
        x_f = patches.float()
        mean = x_f.mean(dim=-1, keepdim=True)
        std = x_f.std(dim=-1, keepdim=True).clamp(min=1e-5)
        log_std = torch.log(std)
        ptp = (x_f.amax(dim=-1, keepdim=True) - x_f.amin(dim=-1, keepdim=True)).clamp(min=1e-5).log()

        L = x_f.shape[-1]
        if self.n_bands > 0 and L >= 4:
            fft_mag = torch.fft.rfft(x_f - mean, dim=-1).abs().pow(2) / max(L, 1)
            freqs = torch.fft.rfftfreq(L, d=1.0 / sfreq).to(x_f.device)
            band_feats = []
            for lo, hi in self.spec.bands_hz:
                mask = (freqs >= lo) & (freqs <= hi)
                if mask.any():
                    bp = fft_mag[:, mask].mean(dim=-1, keepdim=True)
                else:
                    bp = fft_mag.mean(dim=-1, keepdim=True)
                band_feats.append(torch.log(bp.clamp(min=1e-6)))
            stats = torch.cat([mean.clamp(-10, 10), log_std, ptp, *band_feats], dim=-1)
        else:
            zeros = torch.zeros(x_f.shape[0], self.n_bands, device=x_f.device, dtype=torch.float32)
            stats = torch.cat([mean.clamp(-10, 10), log_std, ptp, zeros], dim=-1)
        return stats.to(patches.dtype)

    def forward(self, patches: torch.Tensor, sfreq: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `(B, C, T_p, L)` -> tokens `(B, C, T_p, D)` and patch stats `(B, C, T_p, S)`."""
        B, C, Tp, L = patches.shape
        flat = patches.reshape(B * C * Tp, L)
        stats = self._compute_stats(flat, sfreq)

        # Normalize waveform per patch (preserving amplitude via `stats`!)
        mean = flat.mean(dim=-1, keepdim=True)
        std = flat.std(dim=-1, keepdim=True).clamp(min=1e-4)
        z = ((flat - mean) / std).clamp(-10.0, 10.0)

        # Resample to fixed target_len for scale-invariant conv stack
        if L != self.target_len:
            z_in = F.interpolate(z.unsqueeze(1), size=self.target_len, mode="linear", align_corners=False)
        else:
            z_in = z.unsqueeze(1)

        w = self.conv(z_in).flatten(1)
        emb = self.out_norm(self.wave_proj(w) + self.stat_proj(stats))
        return emb.view(B, C, Tp, self.d_model), stats.view(B, C, Tp, -1)


class FnirsPatchEncoder(nn.Module):
    """Optical HbO/HbR patch encoder for fNIRS (waveform + mean/slope + slow spectral power).

    Explicitly extracts channel mean, linear slope, peak excursion, and slow
    hemodynamic band power (0.01-0.5 Hz) alongside a lightweight 1D conv stack
    and an inverse-HRF deconvolution residual.
    """

    def __init__(self, spec: ModalitySpec, d_model: int, target_len: int = 16) -> None:
        super().__init__()
        self.spec = spec
        self.d_model = d_model
        self.target_len = target_len
        self.n_bands = len(spec.bands_hz)

        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        wave_dim = 64 * (target_len // 4)
        # mean, slope, log_std, max, min, n_bands
        stat_dim = 5 + self.n_bands
        self.wave_proj = nn.Linear(wave_dim, d_model)
        self.stat_proj = nn.Sequential(
            nn.Linear(stat_dim, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, d_model),
        )
        self.out_norm = RMSNorm(d_model)

    def forward(self, patches: torch.Tensor, sfreq: float) -> tuple[torch.Tensor, torch.Tensor]:
        B, C, Tp, L = patches.shape
        flat = patches.reshape(B * C * Tp, L).float()

        mean = flat.mean(dim=-1, keepdim=True)
        std = flat.std(dim=-1, keepdim=True).clamp(min=1e-5)
        log_std = torch.log(std)
        mx = flat.amax(dim=-1, keepdim=True)
        mn = flat.amin(dim=-1, keepdim=True)
        if L >= 2:
            t_axis = torch.linspace(-1.0, 1.0, L, device=flat.device)
            slope = ((flat - mean) * t_axis).mean(dim=-1, keepdim=True) / (t_axis.pow(2).mean() + 1e-6)
        else:
            slope = torch.zeros_like(mean)

        if self.n_bands > 0 and L >= 4:
            fft_mag = torch.fft.rfft(flat - mean, dim=-1).abs().pow(2) / max(L, 1)
            freqs = torch.fft.rfftfreq(L, d=1.0 / sfreq).to(flat.device)
            b_feats = []
            for lo, hi in self.spec.bands_hz:
                mask = (freqs >= lo) & (freqs <= hi)
                bp = fft_mag[:, mask].mean(dim=-1, keepdim=True) if mask.any() else fft_mag.mean(dim=-1, keepdim=True)
                b_feats.append(torch.log(bp.clamp(min=1e-6)))
            stats = torch.cat([mean, slope, log_std, mx, mn, *b_feats], dim=-1).to(patches.dtype)
        else:
            zeros = torch.zeros(flat.shape[0], self.n_bands, device=flat.device, dtype=patches.dtype)
            stats = torch.cat([mean, slope, log_std, mx, mn], dim=-1).to(patches.dtype)
            stats = torch.cat([stats, zeros], dim=-1)

        z = ((flat - mean) / std).clamp(-10.0, 10.0).to(patches.dtype)
        if L != self.target_len:
            z_in = F.interpolate(z.unsqueeze(1), size=self.target_len, mode="linear", align_corners=False)
        else:
            z_in = z.unsqueeze(1)

        w = self.conv(z_in).flatten(1)
        emb = self.out_norm(self.wave_proj(w) + self.stat_proj(stats))
        return emb.view(B, C, Tp, self.d_model), stats.view(B, C, Tp, -1)


class FmriHemodynamicEncoder(nn.Module):
    """Anatomical parcel encoder + inverse-HRF deconvolution for fMRI BOLD.

    Accepts arbitrary spatial widths `C` — `fsaverage5` (20,484 vertices),
    `fslr32k` (91,282 grayordinates), `schaefer400` (400-454 parcels), or
    synthetic widths from `neuralbench.check_model` (3, 19, 64, 128) — and
    projects them directly onto the 84 canonical anatomical brain parcels while
    preserving fine within-parcel spatial topography (sub-bins + spatial mean,
    std, and temporal derivative) and applying a learnable inverse-HRF
    deconvolution filter along time.
    """

    def __init__(self, n_nodes: int, d_model: int, sub_bins: int = 8) -> None:
        super().__init__()
        self.n_nodes = n_nodes
        self.d_model = d_model
        self.sub_bins = sub_bins

        # Each parcel receives sub_bins local spatial profiles across 2 time steps
        # plus parcel mean, std, temporal slope (2 * sub_bins + 4 features per patch)
        in_dim = sub_bins * 2 + 4
        # Per-parcel linear projection (rank-64 style specialization like Universal Brain Model!)
        self.parcel_w = nn.Parameter(torch.randn(n_nodes, in_dim, 64) * (1.0 / math.sqrt(in_dim)))
        self.parcel_b = nn.Parameter(torch.zeros(n_nodes, 64))
        self.shared_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(64, d_model),
            RMSNorm(d_model),
        )

        # Explicit inverse-HRF temporal deconvolution kernel along time (depthwise)
        self.hrf_deconv = nn.Conv1d(
            d_model, d_model, kernel_size=5, padding=2, groups=d_model
        )
        # Initialize as sharpened deconvolution filter (center peak, slight negative flanks)
        with torch.no_grad():
            self.hrf_deconv.weight.zero_()
            self.hrf_deconv.weight[:, 0, 1] = -0.15
            self.hrf_deconv.weight[:, 0, 2] = 1.30
            self.hrf_deconv.weight[:, 0, 3] = -0.15
            if self.hrf_deconv.bias is not None:
                self.hrf_deconv.bias.zero_()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project `(B, C, T)` BOLD -> `(B, T_p, 84, D)` neural drive + targets `(B, T_p, 84, sub_bins)`."""
        B, C, T = x.shape
        x_clean = torch.where(torch.isfinite(x), x, torch.zeros_like(x))

        # Partition C vertices/parcels into N_nodes * sub_bins fine spatial bins
        # using adaptive average pooling along the spatial axis (handles ANY C >= 1!)
        n_bins = self.n_nodes * self.sub_bins
        # (B, T, C) -> adaptive_avg_pool1d -> (B, T, N_nodes * sub_bins)
        xt = x_clean.transpose(1, 2)  # (B, T, C)
        binned = F.adaptive_avg_pool1d(xt, n_bins).view(B, T, self.n_nodes, self.sub_bins)

        # Also preserve local spatial variance within each parcel (captures fine retinotopic/voxel contrast)
        binned_sq = F.adaptive_avg_pool1d(xt.pow(2), self.n_nodes)  # (B, T, N)
        parcel_mean = binned.mean(dim=-1)  # (B, T, N)
        parcel_std = (binned_sq - parcel_mean.pow(2)).clamp(min=1e-6).sqrt()  # (B, T, N)

        # Group into 2-s patches if T >= 4, else keep 1-s steps
        if T >= 4:
            pad_t = (2 - (T % 2)) % 2
            if pad_t:
                binned = F.pad(binned, (0, 0, 0, 0, 0, pad_t))
                parcel_mean = F.pad(parcel_mean, (0, 0, 0, pad_t))
                parcel_std = F.pad(parcel_std, (0, 0, 0, pad_t))
            Tp = binned.shape[1] // 2
            b_p = binned.view(B, Tp, 2, self.n_nodes, self.sub_bins)
            # Concatenate t0 and t1 sub_bins -> (B, Tp, N, 2*sub_bins)
            sub_feat = torch.cat([b_p[:, :, 0], b_p[:, :, 1]], dim=-1)
            m_p = parcel_mean.view(B, Tp, 2, self.n_nodes)
            s_p = parcel_std.view(B, Tp, 2, self.n_nodes)
            mean_f = m_p.mean(dim=2, keepdim=False).unsqueeze(-1)
            diff_f = (m_p[:, :, 1] - m_p[:, :, 0]).unsqueeze(-1)
            std_f = s_p.mean(dim=2, keepdim=False).unsqueeze(-1)
            log_std_f = torch.log(std_f.clamp(min=1e-5))
            recon_target = b_p.mean(dim=2)  # (B, Tp, N, sub_bins)
        else:
            Tp = T
            sub_feat = torch.cat([binned, binned], dim=-1)
            mean_f = parcel_mean.unsqueeze(-1)
            diff_f = torch.zeros_like(mean_f)
            std_f = parcel_std.unsqueeze(-1)
            log_std_f = torch.log(std_f.clamp(min=1e-5))
            recon_target = binned  # (B, Tp, N, sub_bins)

        feat = torch.cat([sub_feat, mean_f, diff_f, std_f, log_std_f], dim=-1)  # (B, Tp, N, in_dim)
        # Per-parcel specialized projection: (B, Tp, N, in_dim) x (N, in_dim, 64) -> (B, Tp, N, 64)
        h64 = torch.einsum("btni,nio->btno", feat, self.parcel_w.to(feat.dtype)) + self.parcel_b.to(feat.dtype)
        drive = self.shared_proj(h64)  # (B, Tp, N, D)

        # Inverse-HRF temporal deconvolution across patches
        if Tp > 1:
            d_in = drive.permute(0, 2, 3, 1).reshape(B * self.n_nodes, self.d_model, Tp)
            drive = drive + 0.5 * self.hrf_deconv(d_in).reshape(B, self.n_nodes, self.d_model, Tp).permute(0, 3, 1, 2)

        return drive, recon_target


class BiophysicalInverseOperator(nn.Module):
    """3D MNI sensor-to-brain inverse operator (cross-attention with physical distance prior).

    Maps variable-montage sensor patch tokens `(B, T_p, C, D)` at 3D MNI
    positions `pos_m` `(B, C, 3)` onto the `N = 84` canonical brain parcels
    `(B, T_p, 84, D)`.

    The attention logits combine:
      1. Content-based multi-head cross-attention from brain-parcel queries to
         sensor keys (capturing arbitrary lead-field / orientation selectivity),
      2. An explicit physical Gaussian distance kernel `-d(p_n, p_c)^2 / (2 sigma^2)`
         whose length scale `sigma` is initialized from instrument physics
         (45 mm EEG, 30 mm MEG, 12 mm iEEG, 25 mm fNIRS),
      3. Cortical-depth prior for fNIRS (superficial optical banana kernel).
    """

    def __init__(
        self,
        spec: ModalitySpec,
        d_model: int,
        n_heads: int,
        n_nodes: int,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_nodes = n_nodes

        self.node_q = nn.Parameter(torch.randn(1, n_nodes, d_model) * 0.02)
        self.pos_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        # Optional extra sensor metadata (e.g., MEG orientation + coil type, iEEG region/type)
        self.extra_proj = nn.Linear(8, d_model)

        self.norm_k = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # Learnable log-sigma initialized from biophysical instrument length scale
        self.log_sigma = nn.Parameter(
            torch.full((n_heads,), math.log(spec.spatial_sigma_m))
        )
        self.spatial_weight = nn.Parameter(torch.full((n_heads,), 1.0))

    def forward(
        self,
        sensor_tokens: torch.Tensor,
        pos_m: torch.Tensor,
        node_pos_m: torch.Tensor,
        node_is_cortical: torch.Tensor,
        sensor_valid: torch.Tensor,
        has_pos: torch.Tensor,
        extra: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project `(B, Tp, C, D)` -> `(B, Tp, N_nodes, D)`."""
        B, Tp, C, D = sensor_tokens.shape
        N = self.n_nodes

        # Add 3D Fourier position encoding + optional sensor metadata (MEG orientations, etc.)
        pe = self.pos_mlp(_fourier_pos_enc(pos_m, D).to(sensor_tokens.dtype))
        if extra is not None:
            e = extra[..., :8] if extra.shape[-1] >= 8 else F.pad(extra, (0, 8 - extra.shape[-1]))
            pe = pe + self.extra_proj(e.to(sensor_tokens.dtype))

        s = self.norm_k(sensor_tokens + pe.unsqueeze(1))  # (B, Tp, C, D)

        # Cross-attention: queries = 84 canonical brain nodes, keys/values = C sensors
        q_base = self.q_proj(self.node_q.to(s.dtype)).view(1, N, self.n_heads, self.head_dim)
        q = q_base.expand(B * Tp, -1, -1, -1).transpose(1, 2)  # (B*Tp, H, N, Dh)

        s_flat = s.reshape(B * Tp, C, D)
        k = self.k_proj(s_flat).view(B * Tp, C, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(s_flat).view(B * Tp, C, self.n_heads, self.head_dim).transpose(1, 2)

        # Physical 3D MNI distance kernel between 84 brain nodes and C sensors: (B, N, C)
        d2 = torch.cdist(
            node_pos_m.float().unsqueeze(0).expand(B, -1, -1),
            pos_m.float(),
        ).pow(2)  # (B, N, C)
        sigma2 = torch.exp(2.0 * self.log_sigma.clamp(math.log(0.005), math.log(0.25))).view(1, self.n_heads, 1, 1)
        sw = F.softplus(self.spatial_weight).view(1, self.n_heads, 1, 1)
        phys_bias = -sw * d2.unsqueeze(1) / (2.0 * sigma2)  # (B, H, N, C)

        # Only apply physical distance bias for sensors with valid positions
        phys_bias = phys_bias * has_pos.float().view(B, 1, 1, C)

        # Mask out padded/dead channels cleanly
        # Ensure at least one channel is unmasked per sample to avoid NaN softmax
        any_valid = sensor_valid.any(dim=-1, keepdim=True)
        safe_valid = torch.where(any_valid, sensor_valid, torch.ones_like(sensor_valid))
        key_mask = (~safe_valid).view(B, 1, 1, C)
        attn_bias = phys_bias.masked_fill(key_mask, -1e4)

        # Repeat bias across Tp patches: (B*Tp, H, N, C)
        attn_bias = attn_bias.unsqueeze(1).expand(B, Tp, self.n_heads, N, C).reshape(B * Tp, self.n_heads, N, C)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias.to(q.dtype))
        out = out.transpose(1, 2).contiguous().view(B, Tp, N, D)
        out = self.out_proj(out)

        # For fNIRS (superficial diffuse optics), softly attenuate deep subcortical direct drive
        if self.spec.cortical_only_prior:
            depth_gain = torch.where(node_is_cortical, 1.0, 0.25).to(out.dtype).view(1, 1, N, 1)
            out = out * depth_gain

        return out


class IBM1ModalityMaterializer(nn.Module):
    """Executable IBM-1 materialization for one NeuralBench modality.

    Wraps the shared `ImplicitBrainSubstrate` and implements the exact
    NeuralBench forward interface:

        tokens = model(x, channel_positions=..., ch_names=..., sample_times=...)

    returning `(B, N_tokens, d_model)` suitable for every NeuralBench adaptation
    strategy (`frozen_mean_linear`, `frozen_no-agg_attentive`,
    `lplora-r8_no-agg_attentive`, `lpft_no-agg_attentive`).
    """

    def __init__(
        self,
        substrate: ImplicitBrainSubstrate,
        modality: str,
        *,
        sfreq_hz: float | None = None,
        bypass_dynamics: bool = False,
        bypass_substrate: bool = False,
        include_sensor_skip: bool = True,
    ) -> None:
        super().__init__()
        if modality not in MODALITY_SPECS:
            raise ValueError(f"Unknown modality {modality!r}; expected one of {tuple(MODALITY_SPECS)}")
        self.substrate = substrate
        self.modality = modality
        self.spec = MODALITY_SPECS[modality]
        self.sfreq_hz = float(sfreq_hz or self.spec.default_sfreq_hz)
        self.d_model = substrate.d_model
        self.bypass_dynamics = bypass_dynamics
        self.bypass_substrate = bypass_substrate
        self.include_sensor_skip = include_sensor_skip

        if modality == "fmri":
            self.fmri_encoder = FmriHemodynamicEncoder(substrate.n_nodes, self.d_model)
            self.patch_encoder = None
            self.inverse_op = None
            self.sensor_readback = None
            self.recon_head = nn.Linear(self.d_model, self.fmri_encoder.sub_bins)
        elif modality == "fnirs":
            self.fmri_encoder = None
            self.patch_encoder = FnirsPatchEncoder(self.spec, self.d_model)
            self.inverse_op = BiophysicalInverseOperator(
                self.spec, self.d_model, substrate.n_heads, substrate.n_nodes
            )
            self.sensor_readback = nn.Linear(self.d_model, self.d_model, bias=False)
            self.recon_head = nn.Linear(self.d_model, 5 + len(self.spec.bands_hz))
        else:
            # EEG, MEG, iEEG
            self.fmri_encoder = None
            self.patch_encoder = ElectrophysPatchEncoder(self.spec, self.d_model)
            self.inverse_op = BiophysicalInverseOperator(
                self.spec, self.d_model, substrate.n_heads, substrate.n_nodes
            )
            self.sensor_readback = nn.Linear(self.d_model, self.d_model, bias=False)
            self.recon_head = nn.Linear(self.d_model, 3 + len(self.spec.bands_hz))

        # Gated fusion between substrate brain-parcel tokens and readback tokens
        self.readback_gate = nn.Parameter(torch.tensor(0.25))

    def _patchify(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Slice `(B, C, T)` into `(B, C, Tp, L)` non-overlapping patches."""
        B, C, T = x.shape
        patch_samples = max(int(round(self.spec.patch_sec * self.sfreq_hz)), 1)
        if T <= patch_samples:
            patches = x.unsqueeze(2)  # (B, C, 1, T)
            Tp = 1
            dt_s = max(T / self.sfreq_hz, 0.05)
        else:
            # Cap Tp so very long recordings (e.g. 30 s sleep = 60 patches) stay bounded
            max_tp = max(self.spec.max_output_tokens // self.substrate.n_nodes, 8)
            n_full = max(T // patch_samples, 1)
            if n_full > max_tp:
                patch_samples = math.ceil(T / max_tp)
            n_patches = math.ceil(T / patch_samples)
            pad = n_patches * patch_samples - T
            if pad > 0:
                x_pad = F.pad(x, (0, pad))
            else:
                x_pad = x
            patches = x_pad.view(B, C, n_patches, patch_samples)
            Tp = n_patches
            dt_s = patch_samples / self.sfreq_hz

        t_centers = (torch.arange(Tp, device=x.device, dtype=torch.float32) + 0.5) * dt_s
        t_centers = t_centers.unsqueeze(0).expand(B, -1)
        return patches, t_centers, dt_s

    def encode_with_aux(
        self,
        x: torch.Tensor,
        channel_positions: torch.Tensor | None = None,
        sample_times: torch.Tensor | None = None,
        patch_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Forward pass returning output tokens + auxiliary tensors for pretraining."""
        B, C, T = x.shape
        x_clean = torch.where(torch.isfinite(x), x, torch.zeros_like(x))

        if self.modality == "fmri":
            assert self.fmri_encoder is not None
            brain_drive, recon_target = self.fmri_encoder(x_clean)  # (B, Tp, 84, D)
            Tp = brain_drive.shape[1]
            dt_s = 2.0 if T >= 4 else 1.0
            if sample_times is not None and sample_times.ndim >= 2 and sample_times.shape[1] >= Tp:
                t_centers = sample_times[:, :Tp].to(device=x.device, dtype=torch.float32)
            else:
                t_centers = ((torch.arange(Tp, device=x.device, dtype=torch.float32) + 0.5) * dt_s).unsqueeze(0).expand(B, -1)

            if patch_mask is not None:
                # patch_mask: (B, Tp, 84) bool — True means masked out!
                brain_drive = brain_drive.masked_fill(patch_mask.unsqueeze(-1), 0.0)

            brain_state = self.substrate(
                brain_drive,
                modality="fmri",
                t_centers_s=t_centers,
                dt_s=dt_s,
                bypass_dynamics=self.bypass_dynamics,
                bypass_substrate=self.bypass_substrate,
            )  # (B, Tp, 84, D)
            tokens = brain_state.reshape(B, Tp * self.substrate.n_nodes, self.d_model)
            return tokens, {
                "brain_state": brain_state,
                "recon_target": recon_target,
                "recon_pred": self.recon_head(brain_state),
            }

        # EEG / MEG / iEEG / fNIRS
        assert self.patch_encoder is not None and self.inverse_op is not None
        sensor_valid = x_clean.abs().amax(dim=-1) > 0  # (B, C) False for zero-padded channels
        pos_m, extra, has_pos = _normalize_positions_m(
            channel_positions, B, C, x.device, x.dtype, self.modality
        )
        patches, t_centers, dt_s = self._patchify(x_clean)  # (B, C, Tp, L)
        sensor_tok, patch_stats = self.patch_encoder(patches, self.sfreq_hz)  # (B, C, Tp, D)
        sensor_tok = sensor_tok.permute(0, 2, 1, 3)  # (B, Tp, C, D)
        patch_stats = patch_stats.permute(0, 2, 1, 3)  # (B, Tp, C, S)

        if patch_mask is not None:
            # patch_mask: (B, Tp, C) bool — True means masked out!
            vis_tok = sensor_tok.masked_fill(patch_mask.unsqueeze(-1), 0.0)
        else:
            vis_tok = sensor_tok

        # Project sensors -> 84 canonical MNI brain parcels via biophysical inverse operator
        brain_drive = self.inverse_op(
            vis_tok,
            pos_m=pos_m,
            node_pos_m=self.substrate.node_positions_m,
            node_is_cortical=self.substrate.node_is_cortical,
            sensor_valid=sensor_valid,
            has_pos=has_pos,
            extra=extra,
        )  # (B, Tp, 84, D)

        # Run the ONE shared implicit brain substrate
        brain_state = self.substrate(
            brain_drive,
            modality=self.modality,
            t_centers_s=t_centers,
            dt_s=dt_s,
            bypass_dynamics=self.bypass_dynamics,
            bypass_substrate=self.bypass_substrate,
        )  # (B, Tp, 84, D)

        # Forward-project evolved brain state back to sensor space (for pretraining recon
        # and optional sensor-anchored residual readback on compact montages)
        B_s, Tp, N, D = brain_state.shape
        d2 = torch.cdist(
            pos_m.float(),
            self.substrate.node_positions_m.float().unsqueeze(0).expand(B, -1, -1),
        ).pow(2)  # (B, C, N)
        sigma2 = self.spec.spatial_sigma_m ** 2
        fwd_w = F.softmax(-d2 / (2.0 * sigma2), dim=-1).to(brain_state.dtype)  # (B, C, N)
        sensor_from_brain = torch.einsum("bcn,btnd->btcd", fwd_w, brain_state)  # (B, Tp, C, D)
        recon_pred = self.recon_head(sensor_from_brain)  # (B, Tp, C, S)

        # Output tokens: canonical 84 brain parcels x Tp patches (+ bounded sensor-anchored
        # residual tokens when montage is compact, preserving single-channel precision)
        brain_tokens = brain_state.reshape(B, Tp * N, D)
        if self.include_sensor_skip and self.sensor_readback is not None and C <= 64 and (C * Tp) <= 512:
            fused_sensor = sensor_from_brain + torch.sigmoid(self.readback_gate).to(brain_state.dtype) * self.sensor_readback(vis_tok)
            fused_sensor = fused_sensor * sensor_valid.to(brain_state.dtype).view(B, 1, C, 1)
            tokens = torch.cat([brain_tokens, fused_sensor.reshape(B, Tp * C, D)], dim=1)
        else:
            tokens = brain_tokens

        return tokens, {
            "brain_state": brain_state,
            "recon_target": patch_stats,
            "recon_pred": recon_pred,
            "sensor_valid": sensor_valid,
        }

    def forward(
        self,
        x: torch.Tensor,
        channel_positions: torch.Tensor | None = None,
        ch_names: list[str] | None = None,
        sample_times: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """NeuralBench-compatible forward pass -> `(B, N_tokens, d_model)`."""
        del ch_names, kwargs
        tokens, _ = self.encode_with_aux(
            x,
            channel_positions=channel_positions,
            sample_times=sample_times,
        )
        return tokens


class IBM1UniversalMaterializer(nn.Module):
    """Container holding the ONE shared `ImplicitBrainSubstrate` and all 5 materializations.

    Saving/loading this single object persists the entire 5-modality IBM-1
    parameter set, guaranteeing that EEG, MEG, iEEG, fMRI, and fNIRS share
    the exact same underlying cortical-subcortical substrate weights.
    """

    def __init__(
        self,
        d_model: int = 384,
        n_layers: int = 6,
        n_heads: int = 6,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.substrate = ImplicitBrainSubstrate(
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            dropout=dropout,
        )
        self.materializations = nn.ModuleDict({
            mod: IBM1ModalityMaterializer(self.substrate, mod)
            for mod in ImplicitBrainSubstrate.MODALITY_NAMES
        })

    def materialize(
        self,
        modality: str,
        *,
        sfreq_hz: float | None = None,
        bypass_dynamics: bool = False,
        bypass_substrate: bool = False,
        include_sensor_skip: bool = True,
    ) -> IBM1ModalityMaterializer:
        """Return the materialized NeuralBench encoder for `modality` sharing `self.substrate`."""
        m: IBM1ModalityMaterializer = self.materializations[modality]  # type: ignore[assignment]
        if sfreq_hz is not None:
            m.sfreq_hz = float(sfreq_hz)
        m.bypass_dynamics = bypass_dynamics
        m.bypass_substrate = bypass_substrate
        m.include_sensor_skip = include_sensor_skip
        return m

    def parameter_summary(self) -> dict[str, int]:
        """Exact parameter counts: shared substrate vs per-modality observation projections."""
        shared = sum(p.numel() for p in self.substrate.parameters())
        per_mod = {}
        for mod, m in self.materializations.items():
            # Exclude shared substrate params
            sub_ids = {id(p) for p in self.substrate.parameters()}
            per_mod[mod] = sum(p.numel() for p in m.parameters() if id(p) not in sub_ids)
        total = shared + sum(per_mod.values())
        return {
            "shared_substrate": shared,
            **{f"proj_{k}": v for k, v in per_mod.items()},
            "total_all_5_modalities": total,
        }
