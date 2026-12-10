"""Executable IBM-1 NeuralBench substrate, 5-modality materializers, and evaluation suite."""

from __future__ import annotations

from ibm.neuralbench.anatomy import BrainAtlas, build_canonical_atlas
from ibm.neuralbench.materializers import (
    IBM1ModalityMaterializer,
    IBM1UniversalMaterializer,
    MODALITY_SPECS,
    ModalitySpec,
)
from ibm.neuralbench.substrate import (
    BiophysicalEIDynamics,
    BiophysicalSubstrateBlock,
    ImplicitBrainSubstrate,
)

__all__ = [
    "BrainAtlas",
    "build_canonical_atlas",
    "BiophysicalEIDynamics",
    "BiophysicalSubstrateBlock",
    "ImplicitBrainSubstrate",
    "ModalitySpec",
    "MODALITY_SPECS",
    "IBM1ModalityMaterializer",
    "IBM1UniversalMaterializer",
]
