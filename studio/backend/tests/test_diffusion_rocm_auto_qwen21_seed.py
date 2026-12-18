# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ROCm AUTO (rdna_auto_w8a8) seeds Qwen-Image-2.1 and Qwen-Image-2.1-Turbo from hosted INT8-ConvRot on gfx1151."""

from __future__ import annotations

import types

import pytest
import torch

from core.inference import diffusion as D
from core.inference import diffusion_rocm_hosted_int8 as RH
from core.inference import diffusion_transformer_quant as tq
from core.inference import rocm_bf16
from core.inference.diffusion_families import detect_family
from core.inference.diffusion_memory import OFFLOAD_GROUP, OFFLOAD_NONE

FLUX3 = ("black-forest-labs/flux-3-image-klein", "flux.3-klein")
QWEN21 = ("Qwen/Qwen-Image-2.1", "qwen-image-2.1")
QWEN21_TURBO = ("Qwen/Qwen-Image-2.1-Turbo", "qwen-image-2.1")
QWEN = ("Qwen/Qwen-Image", "qwen-image")
GPU_BF16 = types.SimpleNamespace(device = "cuda", dtype = torch.bfloat16, ordinal = 0)


def _setup_rocm(monkeypatch, *, arch: str = "gfx1151"):
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda _t, _o: arch)
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: True)
    monkeypatch.setattr(tq, "is_stubbed", lambda _n: False)
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda ordinal = None: True)
    monkeypatch.setattr(tq, "_rdna_compile_tier_proven", lambda target: True)
    monkeypatch.setattr(D, "compile_eligible", lambda *a, **k: True)
    for env in (
        RH.ROCM_IMAGE_HOSTED_INT8_ENV,
        "UNSLOTH_ROCM_IMAGE_HOSTED_INT8_AUTO",
        "UNSLOTH_NATIVE_INT8_ACT",
        "UNSLOTH_NATIVE_INT8_ROT",
        "UNSLOTH_DIFFUSION_INT8_CONVROT",
    ):
        monkeypatch.delenv(env, raising = False)


def test_rocm_auto_route_admits_qwen21_and_turbo_on_gfx1151_with_kill_switch(monkeypatch):
    _setup_rocm(monkeypatch, arch = "gfx1151")
    args = dict(kind = "pipeline", speed_mode = None, memory_mode = None, cpu_offload = False)

    for pair in (QWEN21, QWEN21_TURBO):
        fam = detect_family(pair[0], override = pair[1])
        assert D._rocm_hosted_int8_route_reason(fam, GPU_BF16, None, **args) is not None
        assert D._rocm_hosted_int8_route_reason(fam, GPU_BF16, "auto", **args) is not None
        # Non-compiling or offloaded modes still decline AUTO hosted seeding.
        for off in (
            dict(speed_mode = "off"),
            dict(speed_mode = "eager"),
            dict(memory_mode = "low_vram"),
            dict(cpu_offload = True),
        ):
            assert D._rocm_hosted_int8_route_reason(fam, GPU_BF16, None, **{**args, **off}) is None

    # Qwen-Image (no hosted ConvRot build) stays untouched.
    assert (
        D._rocm_hosted_int8_route_reason(
            detect_family(QWEN[0], override = QWEN[1]), GPU_BF16, None, **args
        )
        is None
    )

    # Dedicated AUTO kill switch disables Qwen-Image-2.1 AUTO seeding while keeping FLUX.3 AUTO intact.
    monkeypatch.setenv("UNSLOTH_ROCM_IMAGE_HOSTED_INT8_AUTO", "0")
    assert (
        D._rocm_hosted_int8_route_reason(
            detect_family(QWEN21[0], override = QWEN21[1]), GPU_BF16, None, **args
        )
        is None
    )
    assert (
        D._rocm_hosted_int8_route_reason(
            detect_family(FLUX3[0], override = FLUX3[1]), GPU_BF16, None, **args
        )
        is not None
    )
    # Explicit int8 on Qwen-Image-2.1 still works when only AUTO switch is off.
    assert (
        D._rocm_hosted_int8_route_reason(
            detect_family(QWEN21[0], override = QWEN21[1]), GPU_BF16, "int8", **args
        )
        is not None
    )


@pytest.mark.parametrize("arch", ["gfx1100", "gfx1201"])
def test_rocm_auto_qwen21_keeps_unmeasured_discrete_rdna_off_hosted_seed(monkeypatch, arch):
    _setup_rocm(monkeypatch, arch = arch)
    fam = detect_family(QWEN21[0], override = QWEN21[1])
    args = dict(kind = "pipeline", speed_mode = None, memory_mode = None, cpu_offload = False)
    assert D._rocm_hosted_int8_route_reason(fam, GPU_BF16, None, **args) is None


def test_rocm_auto_planner_seeds_qwen21_turbo_on_resident_plan(monkeypatch):
    _setup_rocm(monkeypatch, arch = "gfx1151")
    from core.inference import diffusion_prequant as pq

    fam = detect_family(QWEN21_TURBO[0], override = QWEN21_TURBO[1])
    source = pq.PrequantSource(
        kind = "repo",
        location = "unsloth/Qwen-Image-2.1-Turbo-FP8",
        filename = "Qwen-Image-2.1-Turbo-INT8-ConvRot.safetensors",
    )
    monkeypatch.setattr(pq, "hosted_prequant_refusal", lambda *a, **k: None)
    monkeypatch.setattr(D, "denoiser_prequant_source", lambda *a, **k: source)
    monkeypatch.setattr(
        D,
        "snapshot_device_memory",
        lambda target: D.DeviceMemory(
            backend = "rocm", device = "cuda", memory_kind = "unified_memory", total_mib = 1000, free_mib = 10
        ),
    )

    class _Planner:
        def __init__(self, plan):
            self.plan = plan
            self.calls = []

        def _seeded_pipeline_plan(self, scheme, *a, **k):
            self.calls.append(scheme)
            return self.plan

    kw = dict(
        raw = None,
        kind = "pipeline",
        speed_mode = None,
        memory_mode = None,
        cpu_offload = False,
        base = QWEN21_TURBO[0],
        repo_id = QWEN21_TURBO[0],
        fetch_base = QWEN21_TURBO[0],
        transformer_prequant_path = None,
        local_files_only = False,
        text_encoder_quant = None,
    )
    res_planner = _Planner(types.SimpleNamespace(offload_policy = OFFLOAD_NONE))
    assert D.DiffusionBackend._rocm_hosted_int8_seed(res_planner, fam, GPU_BF16, **kw) == tq.TQ_INT8
    assert res_planner.calls == [tq.TQ_INT8]

    off_planner = _Planner(
        types.SimpleNamespace(offload_policy = OFFLOAD_GROUP, stream_transformer = True)
    )
    assert D.DiffusionBackend._rocm_hosted_int8_seed(off_planner, fam, GPU_BF16, **kw) is None


def test_failed_hosted_seed_restores_auto_at_load_w8a8_for_qwen21_only(monkeypatch):
    _setup_rocm(monkeypatch, arch = "gfx1151")
    args = dict(kind = "pipeline", speed_mode = None, memory_mode = None, cpu_offload = False)
    pick = D._rdna_auto_w8a8_after_failed_seed
    for pair in (QWEN21, QWEN21_TURBO):
        assert (
            pick(detect_family(pair[0], override = pair[1]), GPU_BF16, tq.TQ_AUTO, **args) is not None
        )
    qwen21 = detect_family(QWEN21[0], override = QWEN21[1])
    # Explicit int8 keeps its own fallback; hosted-only rows keep bf16; offload never took the seed.
    assert pick(qwen21, GPU_BF16, tq.TQ_INT8, **args) is None
    assert pick(detect_family(FLUX3[0], override = FLUX3[1]), GPU_BF16, tq.TQ_AUTO, **args) is None
    assert pick(qwen21, GPU_BF16, tq.TQ_AUTO, **{**args, "memory_mode": "low_vram"}) is None


def test_failed_seed_branch_re_picks_the_auto_build():
    import ast
    import inspect

    tree = ast.parse(
        inspect.getsource(D.DiffusionBackend.load_pipeline).replace("\n    ", "\n")[4:]
    )
    branches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and any(
            isinstance(s, ast.Assign)
            and isinstance(s.value, ast.Name)
            and s.value.id == "bf16_pipeline_plan"
            for s in node.orelse
        )
    ]
    assert len(branches) == 1
    body = ast.unparse(ast.Module(body = branches[0].orelse, type_ignores = []))
    assert "rdna_auto_w8a8 = _rdna_auto_w8a8_after_failed_seed(" in body
    assert "native_scheme = native_quant_scheme(" in body
    assert "native_resident_act = _native_resident_cache_act(" in body
