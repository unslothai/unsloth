# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import sys
import types

import pytest
import torch

from core.inference import diffusion as D
from core.inference import diffusion_rocm_hosted_int8 as RH
from core.inference import diffusion_transformer_quant as tq
from core.inference.diffusion_families import detect_family

KLEIN = ("black-forest-labs/flux-3-image-klein", "flux.3-klein")
ZIMAGE = ("Tongyi-MAI/Z-Image-Turbo", "z-image")
RX9070_MIB = 16_304
R9700_MIB = 32_624
ARGS = dict(kind = "pipeline", speed_mode = None, memory_mode = None, cpu_offload = False)
SWITCHES = (
    RH.ROCM_IMAGE_HOSTED_INT8_ENV,
    RH.ROCM_IMAGE_HOSTED_INT8_AUTO_ENV,
    "UNSLOTH_ROCM_DISCRETE_AUTO_INT8",
    "UNSLOTH_NATIVE_INT8_ACT",
    "UNSLOTH_NATIVE_INT8_ROT",
    "UNSLOTH_DIFFUSION_INT8_CONVROT",
)


def _fam(pair = KLEIN):
    fam = detect_family(pair[0], override = pair[1])
    assert fam is not None and fam.name == pair[1]
    return fam


def _target(ordinal = 0):
    return D.DiffusionDeviceTarget(
        backend = "rocm",
        device = "cuda",
        dtype = torch.bfloat16,
        ordinal = ordinal,
        vendor = "amd",
        supports_model_cpu_offload = True,
        supports_default_torch_compile = True,
        supports_pinned_transfer = True,
    )


def _card(
    monkeypatch,
    arch = "gfx1201",
    total_mib = RX9070_MIB,
):
    from core.inference import diffusion_layer_split_plan as lsp

    props = types.SimpleNamespace(gcnArchName = arch, total_memory = total_mib << 20)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index = None: props)
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: True)
    monkeypatch.setattr(tq, "is_stubbed", lambda _n: False)
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda ordinal = None: True)
    monkeypatch.setattr(tq, "_rdna_compile_tier_proven", lambda target: True)
    monkeypatch.setattr(lsp, "_rocm_card_unified", lambda ordinal: False)
    monkeypatch.setattr(D, "compile_eligible", lambda *a, **k: True)
    monkeypatch.setattr(D, "sdpa_subquadratic_confirmed", lambda target, *a, **k: True)
    monkeypatch.setattr(D, "dense_transformer_supported", lambda target: False)
    memory = D.DeviceMemory("rocm", "cuda", "discrete_vram", total_mib - 70, total_mib)
    for name in ("snapshot_device_memory", "settled_snapshot_device_memory"):
        monkeypatch.setattr(D, name, lambda target, *a, **k: memory)
    for env in SWITCHES:
        monkeypatch.delenv(env, raising = False)


def _planned(monkeypatch, pair = KLEIN):
    from core.inference import diffusion_prequant as pq

    fam = _fam(pair)
    monkeypatch.setattr(pq, "hosted_prequant_refusal", lambda *a, **k: None)
    source = pq.resolve_prequant_source(fam, "int8", base_repo = pair[0])
    assert source is not None
    monkeypatch.setattr(D, "denoiser_prequant_source", lambda *a, **k: source)
    backend = D.DiffusionBackend.__new__(D.DiffusionBackend)
    monkeypatch.setattr(backend, "_target_for_ordinal", lambda _fam, _ord: _target())
    return backend._pipeline_planned_denoiser_scheme(
        fam,
        base = pair[0],
        transformer_quant = None,
        repo_id = pair[0],
        fetch_base = pair[0],
        **ARGS,
    )


def test_auto_plans_the_hosted_int8_file_on_a_16gb_rx_9070(monkeypatch):
    _card(monkeypatch)
    assert _planned(monkeypatch) == tq.TQ_INT8


def test_an_explicit_int8_pick_reads_it_too(monkeypatch):
    _card(monkeypatch)
    for pick in (None, "auto", "int8"):
        assert D._rocm_hosted_int8_route_reason(_fam(), _target(), pick, **ARGS) is not None


@pytest.mark.parametrize(
    "arch, total_mib", [("gfx1201", R9700_MIB), ("gfx1100", 24_560), ("gfx1101", RX9070_MIB)]
)
def test_other_cards_keep_what_they_do(monkeypatch, arch, total_mib):
    _card(monkeypatch, arch, total_mib)
    assert D._rocm_hosted_int8_route_reason(_fam(), _target(), None, **ARGS) is None
    assert tq.rdna_auto_w8a8_reason(_target(), "flux.3-klein") is None
    assert _planned(monkeypatch) is None


@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
@pytest.mark.parametrize("total_mib, planned", [(12_272, "int8"), (8_176, "int8"), (6_128, None)])
def test_a_smaller_card_reads_the_file_and_streams_it(monkeypatch, arch, total_mib, planned):
    _card(monkeypatch, arch, total_mib)
    assert _planned(monkeypatch) == planned


def test_other_programs_on_a_16gb_card_no_longer_bring_back_the_16_bit_file(monkeypatch):
    from core.inference import gpu_arbiter, host_pinning

    _card(monkeypatch)
    memory = D.DeviceMemory("rocm", "cuda", "discrete_vram", 11_000, RX9070_MIB)
    for name in ("snapshot_device_memory", "settled_snapshot_device_memory"):
        monkeypatch.setattr(D, name, lambda target, *a, **k: memory)
    monkeypatch.setattr(D, "denoiser_prequant_cached", lambda *a, **k: False)
    monkeypatch.setattr(host_pinning, "device_integrated_status", lambda *a: False)
    monkeypatch.setattr(gpu_arbiter, "residents", lambda: {})
    monkeypatch.setattr(gpu_arbiter, "_chat_occupied", lambda: False)
    monkeypatch.setattr(gpu_arbiter, "_media_occupied", lambda owner: False)
    monkeypatch.setattr(gpu_arbiter, "_media_status", lambda owner: None)
    assert _planned(monkeypatch) == tq.TQ_INT8
    monkeypatch.setenv("UNSLOTH_ROCM_DISCRETE_STREAMED_INT8", "0")
    assert _planned(monkeypatch) is None


@pytest.mark.parametrize("free_mib, policy", [(15_000, "group"), (11_000, "streaming")])
def test_the_plan_and_the_load_place_the_file_alike(monkeypatch, free_mib, policy):
    """The load gives up a file that its own placement cannot run, so both ask one function."""
    from core.inference.diffusion_rocm_discrete import rocm_hosted_int8_placement

    _card(monkeypatch)
    memory = D.DeviceMemory("rocm", "cuda", "discrete_vram", free_mib, RX9070_MIB)
    plan = D.DiffusionBackend()._seeded_pipeline_plan(
        "int8",
        _target(),
        KLEIN[0],
        _fam(),
        None,
        False,
        repo_id = KLEIN[0],
        base_local_dir = None,
        fetch_base = KLEIN[0],
        device_memory_override = memory,
    )
    placed = rocm_hosted_int8_placement(_fam(), _target(), plan)
    assert placed is not None and placed.offload_policy == policy
    krea = types.SimpleNamespace(name = "krea-2")
    streams = not D.plan_keeps_transformer_resident(plan)
    assert (rocm_hosted_int8_placement(krea, _target(), plan) is None) is streams


def test_z_image_stays_off_on_the_small_card(monkeypatch):
    _card(monkeypatch)
    assert D._rocm_hosted_int8_route_reason(_fam(ZIMAGE), _target(), None, **ARGS) is None
    assert _planned(monkeypatch, ZIMAGE) is None


@pytest.mark.parametrize("current", [0, 1])
@pytest.mark.parametrize("ordinal", [0, 1, None])
def test_two_cards_the_one_that_is_used_decides(monkeypatch, current, ordinal):
    _card(monkeypatch)
    cards = [
        types.SimpleNamespace(gcnArchName = "gfx1201", total_memory = mib << 20)
        for mib in (R9700_MIB, RX9070_MIB)
    ]
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index = None: cards[index or 0])
    small = (current if ordinal is None else ordinal) == 1
    target = _target(ordinal)
    assert (D._rocm_hosted_int8_route_reason(_fam(), target, None, **ARGS) is not None) is small
    assert (tq.rdna_auto_w8a8_reason(target, "flux.3-klein") is not None) is small


def test_offline_with_only_the_16_bit_files_builds_int8_from_them(monkeypatch, tmp_path):
    from core.inference import diffusion_denoiser_prequant as DP

    _card(monkeypatch)
    assert not DP.denoiser_prequant_cached(
        _fam(), tq.TQ_INT8, base_repo = KLEIN[0], cache_dir = str(tmp_path)
    )
    fam, base, target = _fam(), KLEIN[0], _target()
    backend = D.DiffusionBackend.__new__(D.DiffusionBackend)
    bf16 = backend._bf16_table_plan(
        target, fam, base, None, False, kind = "pipeline", repo_id = base, fetch_base = base
    )
    assert backend._rocm_discrete_auto_int8(
        bf16, target, fam, base, None, False, single_file_path = None, kind = "pipeline", repo_id = base
    )
    assert tq.rdna_explicit_int8_reason(target, fam.name) is not None
    assert tq.native_quant_scheme(target, tq.TQ_INT8, family = fam.name) == tq.TQ_INT8


def test_unreadable_memory_keeps_the_old_build(monkeypatch):
    _card(monkeypatch)
    props = types.SimpleNamespace(gcnArchName = "gfx1201")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index = None: props)
    assert D._rocm_hosted_int8_route_reason(_fam(), _target(), None, **ARGS) is None
    assert tq.rdna_auto_w8a8_reason(_target(), "flux.3-klein") is None


def test_the_switch_restores_the_build_from_the_16_bit_files(monkeypatch):
    _card(monkeypatch)
    fam, base, target = _fam(), KLEIN[0], _target()
    build = dict(rdna_auto_w8a8 = None, rdna_explicit_int8 = "compiled")
    assert D._native_build_act_int8(target, tq.TQ_INT8, fam.name, **build) is True
    monkeypatch.setenv(RH.ROCM_IMAGE_HOSTED_INT8_ENV, "0")
    assert _planned(monkeypatch) is None
    backend = D.DiffusionBackend.__new__(D.DiffusionBackend)
    bf16 = backend._bf16_table_plan(
        target, fam, base, None, False, kind = "pipeline", repo_id = base, fetch_base = base
    )
    why = backend._rocm_discrete_auto_int8(
        bf16, target, fam, base, None, False, single_file_path = None, kind = "pipeline", repo_id = base
    )
    assert why is not None and "bf16 denoiser would stream" in why
    assert D._native_build_act_int8(target, tq.TQ_INT8, fam.name, **build) is False


def test_the_load_seeds_native_w8a8_linears_from_the_hosted_file(monkeypatch, tmp_path):
    from safetensors.torch import save_file

    from core.inference import diffusion_convrot as convrot
    from core.inference import diffusion_denoiser_prequant as DP
    from core.inference import diffusion_native_cache as nc
    from core.inference import diffusion_native_quant as nq
    from core.inference import diffusion_prequant as pq

    _card(monkeypatch)
    monkeypatch.setattr(tq, "dense_transformer_supported", lambda target: False)
    fam = _fam()
    spec = nc.native_spec(tq.TQ_INT8, fam.name, act_int8 = True)
    group = int(spec["rot_group"])
    dim = max(group, int(spec["min_features"]))

    class _TinyKlein(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = torch.nn.Linear(dim, dim, bias = False, dtype = torch.bfloat16)
            self.head = torch.nn.Linear(16, 16, bias = False, dtype = torch.bfloat16)

        @classmethod
        def load_config(cls, *_a, **_k):
            return {}

        @classmethod
        def from_config(cls, _cfg):
            return cls()

        def forward(self, x):
            return self.block(x)

    torch.manual_seed(0)
    dense = _TinyKlein()
    x = torch.randn(4, dim, dtype = torch.bfloat16)
    want = dense(x)
    rot = convrot.build_convrot_hadamard(group, device = "cpu", dtype = torch.float32)
    turned = convrot.rotate_convrot_activation(dense.block.weight.detach().float(), rot, group)
    scale = (turned.abs().amax(dim = 1) / 127.0).clamp(min = 1e-8)
    codes = torch.clamp(torch.round(turned / scale[:, None]), -127, 127).to(torch.int8)
    meta = {
        "family": fam.name,
        "component": "transformer",
        "scheme": "int8",
        "quant_backend": "torchao",
        "torch_dtype": "bfloat16",
        "base_model_id": KLEIN[0],
        convrot.ROTATION_KEY: convrot.CONVROT_KIND,
        convrot.ROTATION_GROUP_KEY: group,
        convrot.ROTATION_FQNS_KEY: ["block"],
        "min_features": int(spec["min_features"]),
        "exclude_name_tokens": list(spec["exclude_name_tokens"]),
    }
    path = tmp_path / "flux-3-image-klein-INT8-ConvRot.safetensors"
    save_file(
        {
            "block._weight_qdata": codes,
            "block._weight_scale": scale,
            "head.weight": dense.head.weight.detach().clone(),
        },
        str(path),
        metadata = {"unsloth_metadata": json.dumps(meta)},
    )
    monkeypatch.setattr(pq, "_resolve_checkpoint_path", lambda *a, **k: str(path))
    source = pq.PrequantSource(
        kind = "repo", location = "unsloth/flux-3-image-klein-FP8", filename = path.name
    )
    monkeypatch.setattr(DP, "denoiser_prequant_source", lambda *a, **k: source)
    diffusers = types.ModuleType("diffusers")
    setattr(diffusers, fam.transformer_class, _TinyKlein)
    monkeypatch.setitem(sys.modules, "diffusers", diffusers)
    seeded = DP.denoiser_prequant_pipe_kwargs(
        fam, KLEIN[0], scheme = "int8", dtype = torch.bfloat16, device = "cuda", target = _target()
    )
    loaded = seeded["transformer"]
    assert isinstance(loaded.block, nq.native_linear_class())
    assert loaded.block.act_int8 is True and loaded.block.rot_group == group
    cos = torch.nn.functional.cosine_similarity(
        want.float().flatten(), loaded(x).float().flatten(), dim = 0
    )
    assert cos.item() > 0.999
