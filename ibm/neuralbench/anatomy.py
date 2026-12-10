"""Canonical 84-node MNI305 brain atlas and biophysical priors for IBM-1 NeuralBench.

Every NeuralBench modality (EEG, MEG, iEEG, fMRI, fNIRS) projects its sensor
measurements into this single shared 3D MNI anatomical coordinate frame:
  - 68 bilateral Desikan-Killiany cortical parcels (34 LH + 34 RH)
  - 16 subcortical structures (bilateral thalamus, hippocampus, amygdala,
    caudate, putamen, pallidum, accumbens, cerebellum; plus brainstem and
    hypothalamus)

Coordinates are standard fsaverage / MNI305 parcel centroids in **metres**
(matching NeuralBench's MNI coordinate units).  Hierarchy values `h in [0, 1]`
and biophysical time-constant priors are imported directly from `ibm.substrate`
so there is one declared hierarchy table in the repository.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ibm.substrate import HIERARCHY

#: 34 Desikan-Killiany cortical gyri with canonical LH MNI305 centroids in mm
#: (RH mirrors x -> -x).  Coordinates follow FreeSurfer fsaverage aparc centroids.
_DK_LH_MM: tuple[tuple[str, float, float, float, str], ...] = (
    # Primary sensory & motor
    ("pericalcarine", -11.0, -82.0, 5.0, "occipital"),
    ("cuneus", -8.0, -80.0, 22.0, "occipital"),
    ("lingual", -15.0, -68.0, -5.0, "occipital"),
    ("lateraloccipital", -34.0, -84.0, 2.0, "occipital"),
    ("fusiform", -36.0, -48.0, -18.0, "temporal"),
    ("transversetemporal", -44.0, -22.0, 10.0, "temporal"),
    ("superiortemporal", -55.0, -18.0, 2.0, "temporal"),
    ("bankssts", -52.0, -42.0, 8.0, "temporal"),
    ("middletemporal", -58.0, -30.0, -12.0, "temporal"),
    ("inferiortemporal", -50.0, -34.0, -24.0, "temporal"),
    ("temporalpole", -34.0, 14.0, -34.0, "temporal"),
    ("entorhinal", -25.0, -8.0, -30.0, "limbic"),
    ("parahippocampal", -26.0, -32.0, -18.0, "limbic"),
    ("postcentral", -42.0, -26.0, 48.0, "parietal"),
    ("precentral", -38.0, -10.0, 48.0, "frontal"),
    ("paracentral", -8.0, -28.0, 58.0, "frontal"),
    ("superiorparietal", -24.0, -62.0, 52.0, "parietal"),
    ("inferiorparietal", -44.0, -64.0, 32.0, "parietal"),
    ("supramarginal", -54.0, -38.0, 34.0, "parietal"),
    ("precuneus", -10.0, -58.0, 36.0, "parietal"),
    ("superiorfrontal", -14.0, 24.0, 46.0, "frontal"),
    ("rostralmiddlefrontal", -34.0, 42.0, 22.0, "frontal"),
    ("caudalmiddlefrontal", -36.0, 14.0, 44.0, "frontal"),
    ("parsopercularis", -48.0, 14.0, 16.0, "frontal"),
    ("parstriangularis", -48.0, 30.0, 10.0, "frontal"),
    ("parsorbitalis", -44.0, 38.0, -8.0, "frontal"),
    ("lateralorbitofrontal", -28.0, 32.0, -14.0, "frontal"),
    ("medialorbitofrontal", -8.0, 38.0, -14.0, "frontal"),
    ("frontalpole", -10.0, 62.0, -4.0, "frontal"),
    ("rostralanteriorcingulate", -7.0, 38.0, 6.0, "cingulate"),
    ("caudalanteriorcingulate", -7.0, 16.0, 30.0, "cingulate"),
    ("posteriorcingulate", -7.0, -20.0, 36.0, "cingulate"),
    ("isthmuscingulate", -8.0, -44.0, 20.0, "cingulate"),
    ("insula", -36.0, 2.0, 2.0, "insula"),
)

#: 16 subcortical structures (7 bilateral pairs + brainstem + hypothalamus) in mm.
_SUBCORTEX_MM: tuple[tuple[str, float, float, float, float, str], ...] = (
    ("lh.thalamus", -12.0, -18.0, 8.0, 0.30, "thalamus"),
    ("rh.thalamus", 12.0, -18.0, 8.0, 0.30, "thalamus"),
    ("lh.hippocampus", -26.0, -22.0, -14.0, 0.75, "hippocampus"),
    ("rh.hippocampus", 26.0, -22.0, -14.0, 0.75, "hippocampus"),
    ("lh.amygdala", -22.0, -4.0, -18.0, 0.65, "amygdala"),
    ("rh.amygdala", 22.0, -4.0, -18.0, 0.65, "amygdala"),
    ("lh.caudate", -14.0, 10.0, 10.0, 0.60, "basal_ganglia"),
    ("rh.caudate", 14.0, 10.0, 10.0, 0.60, "basal_ganglia"),
    ("lh.putamen", -26.0, 2.0, 2.0, 0.45, "basal_ganglia"),
    ("rh.putamen", 26.0, 2.0, 2.0, 0.45, "basal_ganglia"),
    ("lh.pallidum", -18.0, -2.0, 0.0, 0.40, "basal_ganglia"),
    ("rh.pallidum", 18.0, -2.0, 0.0, 0.40, "basal_ganglia"),
    ("lh.accumbens", -10.0, 12.0, -8.0, 0.70, "basal_ganglia"),
    ("rh.accumbens", 10.0, 12.0, -8.0, 0.70, "basal_ganglia"),
    ("cerebellum", 0.0, -62.0, -34.0, 0.35, "cerebellum"),
    ("brainstem", 0.0, -28.0, -30.0, 0.20, "brainstem"),
)


@dataclass(frozen=True)
class BrainAtlas:
    """Canonical 84-node anatomical substrate layout in MNI305 metres."""

    names: tuple[str, ...]
    systems: tuple[str, ...]
    is_cortical: torch.Tensor       # (N,) bool
    positions_m: torch.Tensor       # (N, 3) float32 in MNI metres
    hierarchy: torch.Tensor         # (N,) float32 in [0, 1]
    structural_prior: torch.Tensor  # (N, N) float32 row-normalized adjacency
    distance_m: torch.Tensor        # (N, N) float32 Euclidean distance in metres
    delay_s: torch.Tensor           # (N, N) float32 conduction delay in seconds
    tau_e_s: torch.Tensor           # (N,) float32 E population time constant (s)
    tau_adapt_s: torch.Tensor       # (N,) float32 adaptation time constant (s)
    target_sparsity: torch.Tensor   # (N,) float32 declared sparsity target

    @property
    def n_nodes(self) -> int:
        return len(self.names)

    @property
    def n_cortical(self) -> int:
        return int(self.is_cortical.sum().item())


def build_canonical_atlas(
    lambda_local_m: float = 0.035,
    velocity_m_s: float = 8.0,
) -> BrainAtlas:
    """Construct the 84-node canonical anatomical atlas + biophysical priors.

    Coupling priors reflect IBM-1's declared anatomical topologies:
      1. Intra-hemispheric cortical exponential distance decay exp(-d / lambda).
      2. Homotopic inter-hemispheric callosal coupling (LH <-> RH pairs).
      3. Thalamo-cortical reciprocal relay loops (ipsilateral thalamus <-> cortex).
      4. Basal-ganglia-thalamo-cortical loops (cortex -> striatum -> pallidum -> thalamus).
      5. Hippocampo-entorhinal / parahippocampal / limbic memory loops.
      6. Cerebello-thalamo-motor and brainstem arousal projections.
    """
    names: list[str] = []
    systems: list[str] = []
    coords_mm: list[tuple[float, float, float]] = []
    hier: list[float] = []
    is_ctx: list[bool] = []
    hemi: list[int] = []  # -1 LH, +1 RH, 0 midline

    # 34 LH + 34 RH cortical parcels
    for side, sign in (("lh", 1.0), ("rh", -1.0)):
        for gyrus, x, y, z, lobe in _DK_LH_MM:
            names.append(f"{side}.{gyrus}")
            systems.append(lobe)
            coords_mm.append((sign * x, y, z))
            hier.append(float(HIERARCHY.get(gyrus, 0.5)))
            is_ctx.append(True)
            hemi.append(-1 if side == "lh" else 1)

    # 16 subcortical structures
    for name, x, y, z, h, sys_name in _SUBCORTEX_MM:
        names.append(name)
        systems.append(sys_name)
        coords_mm.append((x, y, z))
        hier.append(h)
        is_ctx.append(False)
        hemi.append(-1 if name.startswith("lh.") else (1 if name.startswith("rh.") else 0))

    n = len(names)
    pos_m = torch.tensor(coords_mm, dtype=torch.float32) * 1e-3  # mm -> m
    dist_m = torch.cdist(pos_m, pos_m)
    delay_s = dist_m / velocity_m_s

    # Build structural connectivity prior W (N, N)
    W = torch.zeros(n, n, dtype=torch.float32)
    idx_of = {nm: i for i, nm in enumerate(names)}
    n_dk = len(_DK_LH_MM)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            # 1. Local intra-hemispheric cortical distance decay
            if is_ctx[i] and is_ctx[j] and hemi[i] == hemi[j]:
                W[i, j] += math.exp(-float(dist_m[i, j]) / lambda_local_m)

    # 2. Homotopic callosal connections (LH <-> RH)
    for k in range(n_dk):
        W[k, k + n_dk] += 0.65
        W[k + n_dk, k] += 0.65

    # 3. Thalamo-cortical reciprocal loops (ipsilateral)
    for side, offset in (("lh", 0), ("rh", n_dk)):
        th = idx_of[f"{side}.thalamus"]
        for k in range(offset, offset + n_dk):
            # Stronger relay to primary sensory/motor, present across all cortex
            w_tc = 0.55 - 0.20 * hier[k]
            W[th, k] += w_tc
            W[k, th] += w_tc

    # 4. Basal ganglia - thalamo - cortical loops
    for side, offset in (("lh", 0), ("rh", n_dk)):
        caud = idx_of[f"{side}.caudate"]
        put = idx_of[f"{side}.putamen"]
        pal = idx_of[f"{side}.pallidum"]
        nacc = idx_of[f"{side}.accumbens"]
        th = idx_of[f"{side}.thalamus"]
        for k in range(offset, offset + n_dk):
            if systems[k] in ("frontal", "parietal"):
                W[k, caud] += 0.30
                W[k, put] += 0.25
            if systems[k] in ("cingulate", "insula", "limbic"):
                W[k, nacc] += 0.35
        W[caud, pal] += 0.70
        W[put, pal] += 0.70
        W[nacc, pal] += 0.60
        W[pal, th] += 0.80

    # 5. Hippocampal-entorhinal-amygdala memory / affective loops
    for side in ("lh", "rh"):
        hpc = idx_of[f"{side}.hippocampus"]
        amyg = idx_of[f"{side}.amygdala"]
        for area in ("entorhinal", "parahippocampal", "posteriorcingulate", "precuneus"):
            j = idx_of[f"{side}.{area}"]
            W[hpc, j] += 0.55
            W[j, hpc] += 0.55
        for area in ("insula", "rostralanteriorcingulate", "medialorbitofrontal", "temporalpole"):
            j = idx_of[f"{side}.{area}"]
            W[amyg, j] += 0.50
            W[j, amyg] += 0.50
        W[hpc, amyg] += 0.45
        W[amyg, hpc] += 0.45

    # 6. Cerebellar-thalamo-motor & brainstem ascending neuromodulatory arousal
    cb = idx_of["cerebellum"]
    bs = idx_of["brainstem"]
    for side in ("lh", "rh"):
        th = idx_of[f"{side}.thalamus"]
        W[cb, th] += 0.60
        W[th, cb] += 0.45
        for area in ("precentral", "postcentral", "paracentral", "caudalmiddlefrontal"):
            j = idx_of[f"{side}.{area}"]
            W[j, cb] += 0.35
    # Diffuse ascending neuromodulatory arousal from brainstem to thalamus & cortex
    W[bs, :] += 0.15
    W[bs, bs] = 0.0

    # Row-normalize structural prior (keep self-loop weight separate in dynamics)
    row_sum = W.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    W_norm = W / row_sum

    h_tensor = torch.tensor(hier, dtype=torch.float32)
    # Biophysical priors from ibm/brain/cortex.py: lerp(lo, hi, h)
    tau_e_s = 0.010 + 0.010 * h_tensor       # 10 ms (V1) -> 20 ms (PFC)
    tau_adapt_s = 0.30 + 0.90 * h_tensor     # 0.30 s (V1) -> 1.20 s (PFC)
    sparsity = 0.06 + 0.06 * h_tensor        # 6% (V1) -> 12% (PFC)

    return BrainAtlas(
        names=tuple(names),
        systems=tuple(systems),
        is_cortical=torch.tensor(is_ctx, dtype=torch.bool),
        positions_m=pos_m,
        hierarchy=h_tensor,
        structural_prior=W_norm,
        distance_m=dist_m,
        delay_s=delay_s,
        tau_e_s=tau_e_s,
        tau_adapt_s=tau_adapt_s,
        target_sparsity=sparsity,
    )
