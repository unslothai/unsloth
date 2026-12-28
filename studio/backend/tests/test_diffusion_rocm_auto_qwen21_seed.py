# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ROCm AUTO and explicit int8 seed Qwen-Image-2.1 / Turbo from hosted INT8-ConvRot on gfx1151, gfx1200 and gfx1201."""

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
ZIMAGE = ("Tongyi-MAI/Z-Image-Turbo", "z-image")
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
        getattr(
            RH,
            "ROCM_QWEN21_DISCRETE_HOSTED_INT8_ENV",
            "UNSLOTH_ROCM_QWEN21_DISCRETE_HOSTED_INT8",
        ),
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


@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
def test_rocm_discrete_rdna_seeds_the_measured_families_with_kill_switch(monkeypatch, arch):
    _setup_rocm(monkeypatch, arch = arch)
    args = dict(kind = "pipeline", speed_mode = None, memory_mode = None, cpu_offload = False)

    for pair in (QWEN21, QWEN21_TURBO):
        fam = detect_family(pair[0], override = pair[1])
        for req in (None, "auto", "int8"):
            reason = D._rocm_hosted_int8_route_reason(fam, GPU_BF16, req, **args)
            assert reason is not None and "83.3 vs 95.1 s/image" in reason
        for off in (
            dict(speed_mode = "off"),
            dict(speed_mode = "eager"),
            dict(memory_mode = "low_vram"),
            dict(cpu_offload = True),
        ):
            assert D._rocm_hosted_int8_route_reason(fam, GPU_BF16, None, **{**args, **off}) is None
        # Failed hosted seed still restores AUTO's at-load W8A8 build rather than bf16.
        assert D._rdna_auto_w8a8_after_failed_seed(fam, GPU_BF16, tq.TQ_AUTO, **args) is not None

    assert RH.ROCM_IMAGE_HOSTED_INT8_ARCHS == frozenset({"gfx1151"})
    klein = detect_family(FLUX3[0], override = FLUX3[1])
    took = D._rocm_hosted_int8_route_reason(klein, GPU_BF16, None, **args) is not None
    assert took is (arch == "gfx1200")
    for other in (ZIMAGE, QWEN):
        other_fam = detect_family(other[0], override = other[1])
        assert D._rocm_hosted_int8_route_reason(other_fam, GPU_BF16, None, **args) is None
        assert D._rocm_hosted_int8_route_reason(other_fam, GPU_BF16, "int8", **args) is None

    monkeypatch.setenv(
        getattr(
            RH,
            "ROCM_QWEN21_DISCRETE_HOSTED_INT8_ENV",
            "UNSLOTH_ROCM_QWEN21_DISCRETE_HOSTED_INT8",
        ),
        "0",
    )
    qwen21_fam = detect_family(QWEN21[0], override = QWEN21[1])
    assert D._rocm_hosted_int8_route_reason(qwen21_fam, GPU_BF16, None, **args) is None
    assert D._rocm_hosted_int8_route_reason(qwen21_fam, GPU_BF16, "int8", **args) is None


@pytest.mark.parametrize("arch", ["gfx1100", "gfx1101", "gfx1030", "gfx942", ""])
def test_rocm_auto_qwen21_keeps_unmeasured_discrete_rdna_off_hosted_seed(monkeypatch, arch):
    _setup_rocm(monkeypatch, arch = arch)
    fam = detect_family(QWEN21[0], override = QWEN21[1])
    args = dict(kind = "pipeline", speed_mode = None, memory_mode = None, cpu_offload = False)
    assert D._rocm_hosted_int8_route_reason(fam, GPU_BF16, None, **args) is None
    assert D._rocm_hosted_int8_route_reason(fam, GPU_BF16, "int8", **args) is None


@pytest.mark.parametrize(
    "arch, total_mib, expected",
    [
        ("gfx1200", 8192, None),
        ("gfx1200", 12288, None),
        ("gfx1200", 16304, tq.TQ_INT8),
        ("gfx1201", 32768, tq.TQ_INT8),
    ],
)
def test_rocm_discrete_rdna_real_planner_seeds_16gb_plus_and_skips_8_to_12gb(
    monkeypatch, arch, total_mib, expected
):
    _setup_rocm(monkeypatch, arch = arch)
    from core.inference import diffusion_layer_split_plan as lsp
    from core.inference import diffusion_prequant as pq

    monkeypatch.setattr(lsp, "_rocm_card_unified", lambda ordinal: False)
    monkeypatch.setattr(D, "sdpa_subquadratic_confirmed", lambda target: True)
    monkeypatch.setattr(D, "dense_transformer_supported", lambda target: False)
    monkeypatch.setattr(pq, "hosted_prequant_refusal", lambda *a, **k: None)
    fam = detect_family(QWEN21_TURBO[0], override = QWEN21_TURBO[1])
    source = pq.resolve_prequant_source(fam, "int8", base_repo = QWEN21_TURBO[0])
    assert source is not None
    monkeypatch.setattr(D, "denoiser_prequant_source", lambda *a, **k: source)
    monkeypatch.setattr(
        D,
        "snapshot_device_memory",
        lambda target: D.DeviceMemory(
            backend = "rocm",
            device = "cuda",
            memory_kind = "discrete_vram",
            total_mib = total_mib,
            free_mib = total_mib // 2,
        ),
    )
    target = D.DiffusionDeviceTarget(
        backend = "rocm",
        device = "cuda",
        dtype = torch.bfloat16,
        ordinal = 0,
        vendor = "amd",
        supports_model_cpu_offload = True,
        supports_default_torch_compile = True,
        supports_pinned_transfer = True,
    )
    backend = D.DiffusionBackend.__new__(D.DiffusionBackend)
    monkeypatch.setattr(backend, "_target_for_ordinal", lambda _fam, _ord: target)
    planned = backend._pipeline_planned_denoiser_scheme(
        fam,
        base = QWEN21_TURBO[0],
        kind = "pipeline",
        transformer_quant = None,
        speed_mode = None,
        memory_mode = None,
        cpu_offload = False,
        repo_id = QWEN21_TURBO[0],
        fetch_base = QWEN21_TURBO[0],
    )
    assert planned == expected


def test_rocm_discrete_rdna_reader_builds_native_w8a8_convrot_linears_roundtrip(
    monkeypatch, tmp_path
):
    import json
    import sys
    from safetensors.torch import save_file
    from core.inference import diffusion_convrot as convrot
    from core.inference import diffusion_denoiser_prequant as DP
    from core.inference import diffusion_native_cache as nc
    from core.inference import diffusion_native_quant as nq
    from core.inference import diffusion_prequant as pq

    _setup_rocm(monkeypatch, arch = "gfx1200")
    monkeypatch.setattr(tq, "dense_transformer_supported", lambda target: False)
    fam = detect_family(QWEN21_TURBO[0], override = QWEN21_TURBO[1])
    spec = nc.native_spec(tq.TQ_INT8, fam.name, act_int8 = True)
    group = int(spec["rot_group"])
    dim = max(group, int(spec["min_features"]))
    assert group == 256 and dim % group == 0

    class _TinyQwen21DiT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = torch.nn.Linear(dim, dim, bias = True, dtype = torch.bfloat16)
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
    dense = _TinyQwen21DiT()
    x = torch.randn(4, dim, dtype = torch.bfloat16)
    expected_out = dense(x)

    rot = convrot.build_convrot_hadamard(group, device = "cpu", dtype = torch.float32)
    w_rot = convrot.rotate_convrot_activation(dense.block.weight.detach().float(), rot, group)
    scale = (w_rot.abs().amax(dim = 1) / 127.0).clamp(min = 1e-8).to(torch.float32)
    codes = torch.clamp(torch.round(w_rot / scale[:, None]), -127, 127).to(torch.int8)

    meta = {
        "family": fam.name,
        "component": "transformer",
        "scheme": "int8",
        "quant_backend": "torchao",
        "torch_dtype": "bfloat16",
        "base_model_id": QWEN21_TURBO[0],
        convrot.ROTATION_KEY: convrot.CONVROT_KIND,
        convrot.ROTATION_GROUP_KEY: group,
        convrot.ROTATION_FQNS_KEY: ["block"],
        "min_features": int(spec["min_features"]),
        "exclude_name_tokens": list(spec["exclude_name_tokens"]),
    }
    ckpt = tmp_path / "Qwen-Image-2.1-Turbo-INT8-ConvRot.safetensors"
    save_file(
        {
            "block._weight_qdata": codes,
            "block._weight_scale": scale,
            "block.bias": dense.block.bias.detach().clone(),
            "head.weight": dense.head.weight.detach().clone(),
        },
        str(ckpt),
        metadata = {"unsloth_metadata": json.dumps(meta)},
    )
    monkeypatch.setattr(pq, "_resolve_checkpoint_path", lambda *a, **k: str(ckpt))
    source = pq.PrequantSource(
        kind = "repo",
        location = "unsloth/Qwen-Image-2.1-Turbo-FP8",
        filename = ckpt.name,
    )
    monkeypatch.setattr(DP, "denoiser_prequant_source", lambda *a, **k: source)
    # Backend CI has no diffusers; the seed only looks the class up on it.
    diffusers = types.ModuleType("diffusers")
    setattr(diffusers, fam.transformer_class, _TinyQwen21DiT)
    monkeypatch.setitem(sys.modules, "diffusers", diffusers)
    seeded = DP.denoiser_prequant_pipe_kwargs(
        fam,
        QWEN21_TURBO[0],
        scheme = "int8",
        dtype = torch.bfloat16,
        device = "cuda",
        target = GPU_BF16,
    )
    assert "transformer" in seeded
    loaded = seeded["transformer"]
    assert isinstance(loaded.block, nq.native_linear_class())
    assert loaded.block.act_int8 is True and loaded.block.rot_group == group
    assert isinstance(loaded.head, torch.nn.Linear)
    assert getattr(loaded, "_unsloth_prequant_path", None) == str(ckpt)
    actual_out = loaded(x)
    cos = torch.nn.functional.cosine_similarity(
        expected_out.float().flatten(), actual_out.float().flatten(), dim = 0
    ).item()
    assert cos > 0.999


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
