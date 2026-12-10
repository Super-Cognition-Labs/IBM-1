"""Tests for IBM-1's 5-modality NeuralBench declarative materializations and executable substrate."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch

import ibm
from ibm.materialize import library
from ibm.materialize.library.neuralbench import NEURALBENCH_MODALITIES
from ibm.neuralbench import (
    IBM1UniversalMaterializer,
    ImplicitBrainSubstrate,
    MODALITY_SPECS,
    build_canonical_atlas,
)

ROOT = Path(__file__).resolve().parents[1]


def test_ontology_seals_with_all_five_neuralbench_materializations():
    ibm.load_all(seal=True, strict=True)
    for mod in ("eeg", "meg", "ieeg", "fmri", "fnirs"):
        model_id = f"neuralbench_{mod}"
        assert model_id in library.MODELS, f"{model_id} missing from library.MODELS"
        assert mod in NEURALBENCH_MODALITIES
        m = library.MODELS[model_id]
        assert m.constrained and m.prior_dominated
        # Verify every declared source card exists in data/sources/
        for card in m.cards:
            assert (ROOT / "data" / "sources" / card).is_dir(), (
                f"{model_id} references missing source card {card!r}"
            )


def test_canonical_atlas_structure_and_priors():
    atlas = build_canonical_atlas()
    assert atlas.n_nodes == 84
    assert atlas.n_cortical == 68
    assert atlas.positions_m.shape == (84, 3)
    assert atlas.structural_prior.shape == (84, 84)
    # Row-normalized adjacency
    row_sums = atlas.structural_prior.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)
    # Hierarchy timescales: V1 (pericalcarine) must be faster than PFC (frontalpole)
    idx_v1 = atlas.names.index("lh.pericalcarine")
    idx_pfc = atlas.names.index("lh.frontalpole")
    assert atlas.tau_e_s[idx_v1] < atlas.tau_e_s[idx_pfc]
    assert atlas.tau_adapt_s[idx_v1] < atlas.tau_adapt_s[idx_pfc]


def test_all_five_modalities_share_one_substrate():
    uni = IBM1UniversalMaterializer(d_model=64, n_layers=2, n_heads=4)
    sub_param_ids = {id(p) for p in uni.substrate.parameters()}
    assert len(sub_param_ids) > 0
    for mod in ("eeg", "meg", "ieeg", "fmri", "fnirs"):
        m = uni.materialize(mod)
        assert m.substrate is uni.substrate
        mat_param_ids = {id(p) for p in m.parameters()}
        assert sub_param_ids.issubset(mat_param_ids)
    summary = uni.parameter_summary()
    assert summary["shared_substrate"] > 0
    assert summary["total_all_5_modalities"] > summary["shared_substrate"]


@pytest.mark.parametrize(
    ("modality", "channels", "samples", "pos_dims"),
    [
        ("eeg", 3, 60, 3),
        ("eeg", 64, 240, 3),
        ("eeg", 128, 960, 3),
        ("meg", 306, 240, 8),
        ("meg", 274, 120, 3),
        ("ieeg", 48, 512, 3),
        ("ieeg", 128, 1024, 3),
        ("fmri", 64, 4, 3),
        ("fmri", 20484, 8, 3),
        ("fnirs", 16, 40, 3),
        ("fnirs", 72, 80, 3),
    ],
)
def test_forward_shapes_and_finiteness_all_modalities(modality, channels, samples, pos_dims):
    torch.manual_seed(0)
    uni = IBM1UniversalMaterializer(d_model=64, n_layers=2, n_heads=4)
    model = uni.materialize(modality).eval()

    x = torch.randn(2, channels, samples)
    pos = torch.randn(2, channels, pos_dims) * 0.07
    if modality == "ieeg":
        # Simulate per-recording zero-padded channels & NaN position
        x[0, -4:, :] = 0.0
        pos[0, -4:, :] = float("nan")

    with torch.no_grad():
        out = model(x, channel_positions=pos if modality != "fmri" else None)
    assert out.ndim == 3
    assert out.shape[0] == 2
    assert out.shape[2] == 64
    assert torch.isfinite(out).all()


def test_biophysical_dynamics_and_substrate_ablations_change_output():
    torch.manual_seed(42)
    uni = IBM1UniversalMaterializer(d_model=64, n_layers=2, n_heads=4).eval()
    x = torch.randn(2, 32, 240)
    pos = torch.randn(2, 32, 3) * 0.07

    with torch.no_grad():
        y_full = uni.materialize("eeg", bypass_dynamics=False, bypass_substrate=False)(x, channel_positions=pos)
        y_nodyn = uni.materialize("eeg", bypass_dynamics=True, bypass_substrate=False)(x, channel_positions=pos)
        y_nosub = uni.materialize("eeg", bypass_dynamics=False, bypass_substrate=True)(x, channel_positions=pos)

    assert y_full.shape == y_nodyn.shape == y_nosub.shape
    assert (y_full - y_nodyn).abs().mean().item() > 1e-4
    assert (y_full - y_nosub).abs().mean().item() > 1e-3


def test_neuralbench_external_compatibility(tmp_path, monkeypatch):
    """Verify check_forward, cloudpickle save_instance, and check_model on NeuralBench."""
    import json
    import os

    nb_ext = pytest.importorskip("neuralbench.external")
    nb_eval = pytest.importorskip("neuralbench.evaluate")

    if not (Path.home() / ".neuralbench" / "config.json").exists() and not os.environ.get("NEURALBENCH_CONFIG"):
        cfg_path = tmp_path / "nb_config.json"
        cfg_path.write_text(json.dumps({
            "USER": "test",
            "ENTITY_NAME": "test",
            "PROJECT_NAME": "neuralbench",
            "SLURM_PARTITION": "",
            "SLURM_CONSTRAINT": "",
            "SLURM_ACCOUNT": "",
            "SLURM_QOS": "",
            "SLURM_EXTRACTOR_QOS": "",
            "SLURM_CPU_PARTITION": "",
            "SLURM_CPU_QOS": "",
            "N_CPUS": 4,
            "CLUSTER": None,
            "CACHE_DIR": str(tmp_path / "cache"),
            "SAVE_DIR": str(tmp_path / "save"),
            "DATA_DIR": str(tmp_path / "data"),
        }))
        monkeypatch.setenv("NEURALBENCH_CONFIG", str(cfg_path))

    uni = IBM1UniversalMaterializer(d_model=64, n_layers=2, n_heads=4).eval()
    for mod, task in (
        ("eeg", "p3"),
        ("meg", "audiovisual_stimulus"),
        ("ieeg", "n170"),
        ("fmri", "motor_execution"),
        ("fnirs", "mental_arithmetic"),
    ):
        model = copy.deepcopy(uni.materialize(mod))
        nb_ext.check_forward(model)
        path, digest = nb_ext.save_instance(model, tmp_path / mod)
        assert path.exists() and len(digest) == 64
        report = nb_eval.check_model(model, mod, task)
        assert (report["status"] == "ok").all(), f"{mod}/{task} failed check_model:\n{report}"
