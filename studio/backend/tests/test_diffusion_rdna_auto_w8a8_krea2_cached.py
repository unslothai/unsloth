# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""AUTO picks the int8 W8A8 transformer for Krea-2 on gfx1151 once the resident build cache can serve it back.

Krea-2 has no hosted int8 file, so its W8A8 build quantises the dense shards on the card at load. That cold build is
why AUTO kept bf16 (AMD CI Dec 13: 3-8 s slower cold). The resident ROCm build cache now reads the build back on later
launches, and the W8A8 transformer is 14-20% faster per image with a lower peak, so AUTO takes it on gfx1151 while the
cache is on. Every other arch, host and family resolves as before. CPU only: ROCm, the card's gfx arch and the kernel
readiness are monkeypatched."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_native_quant as nq
import core.inference.diffusion_prequant_cache as pc
import core.inference.diffusion_transformer_quant as tq
import core.inference.rocm_bf16 as rocm_bf16

OTHER_ARCHS = ("gfx1100", "gfx1101", "gfx1102", "gfx1150", "gfx1200", "gfx1201", "gfx942", "")
SWITCH = "UNSLOTH_DIFFUSION_RDNA_AUTO_CACHED_BUILD"
RESIDENT = "UNSLOTH_DIFFUSION_NATIVE_CACHE_RESIDENT"


def _target(ordinal = 0):
    return types.SimpleNamespace(device = "cuda", dtype = torch.bfloat16, ordinal = ordinal)


def _rocm(
    monkeypatch,
    arch = "gfx1151",
    platform = "linux",
    compile_ok = True,
):
    monkeypatch.setattr(tq, "is_stubbed", lambda name: False)
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: True)
    for env in (nq.NATIVE_INT8_ACT_ENV, SWITCH, RESIDENT, pc.ENV_MODE):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setattr(tq._sys, "platform", platform)
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda *_a: True)
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda _torch, _ordinal: arch)
    from core.inference import diffusion_rocm_compile as rc

    monkeypatch.setattr(rc, "rocm_block_compile_works", lambda device = None: compile_ok)


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_gfx1151_auto_picks_w8a8_for_krea2(monkeypatch, platform):
    _rocm(monkeypatch, platform = platform)
    reason = tq.rdna_auto_w8a8_reason(_target(), "krea-2")
    assert reason is not None and "gfx1151" in reason
    # the same build an explicit int8 request takes there (W8A8, compiled tier)
    assert tq.rdna_explicit_w8a8_reason(_target(), "krea-2") is not None


def test_family_name_is_normalised(monkeypatch):
    _rocm(monkeypatch)
    assert tq.rdna_auto_w8a8_reason(_target(), " KREA-2 ") is not None


@pytest.mark.parametrize("arch", OTHER_ARCHS)
def test_other_rocm_archs_keep_bf16(monkeypatch, arch):
    _rocm(monkeypatch, arch = arch)
    assert tq.rdna_auto_w8a8_reason(_target(), "krea-2") is None


@pytest.mark.parametrize("value", ["0", "off", "false", "no"])
def test_kill_switch_keeps_bf16(monkeypatch, value):
    _rocm(monkeypatch)
    monkeypatch.setenv(SWITCH, value)
    assert tq.rdna_auto_w8a8_reason(_target(), "krea-2") is None
    # only the cached-build row: Klein and the Qwen rows do not move
    for family in ("flux.3-klein", "qwen-image", "qwen-image-2.1"):
        assert tq.rdna_auto_w8a8_reason(_target(), family) is not None


@pytest.mark.parametrize("env", [RESIDENT, pc.ENV_MODE])
def test_a_disabled_build_cache_keeps_bf16(monkeypatch, env):
    # without the cache every launch quantises again: the cold-start loss the row was blocked on
    _rocm(monkeypatch)
    monkeypatch.setenv(env, "0")
    assert tq.rdna_auto_w8a8_reason(_target(), "krea-2") is None
    assert tq.rdna_auto_w8a8_reason(_target(), "flux.3-klein") is not None


def test_windows_needs_the_compile_probe(monkeypatch):
    _rocm(monkeypatch, platform = "win32", compile_ok = False)
    assert tq.rdna_auto_w8a8_reason(_target(), "krea-2") is None


def test_shared_kill_switches_still_apply(monkeypatch):
    _rocm(monkeypatch)
    monkeypatch.setenv(nq.NATIVE_INT8_ACT_ENV, "0")
    assert tq.rdna_auto_w8a8_reason(_target(), "krea-2") is None
    monkeypatch.delenv(nq.NATIVE_INT8_ACT_ENV)
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda *_a: False)
    assert tq.rdna_auto_w8a8_reason(_target(), "krea-2") is None


def test_nvidia_and_cpu_never_take_it(monkeypatch):
    monkeypatch.setattr(tq, "is_stubbed", lambda name: False)
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: False)
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda *_a: True)
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda _torch, _ordinal: "gfx1151")
    assert tq.rdna_auto_w8a8_reason(_target(), "krea-2") is None
    assert (
        tq.rdna_auto_w8a8_reason(
            types.SimpleNamespace(device = "cpu", dtype = torch.bfloat16), "krea-2"
        )
        is None
    )


def test_krea2_takes_the_quantise_at_load_row_not_the_hosted_file_row():
    # the hosted-file AUTO route is for MEASURED_ARCH_ONLY rows; Krea-2 has no hosted file, so it must stay out of it
    # and go through the loader's quantise-at-load AUTO row, which the resident cache then serves back
    assert "krea-2" not in tq.RDNA_AUTO_W8A8_MEASURED_ARCH_ONLY
    assert "krea-2" in tq.RDNA_AUTO_W8A8_CACHED_BUILD
    assert tq.RDNA_AUTO_W8A8_CACHED_BUILD <= set(tq._FAMILY_RDNA_AUTO_W8A8)
    assert "krea-2" in tq.RDNA_W8A8_QUANT_ON_CARD


def _loader_auto_row(monkeypatch, family, loras):
    # Evaluates load_pipeline's real AUTO W8A8 assignment (the one `rdna_auto_w8a8 = ... if <guard> else None`).
    import ast
    import inspect

    import core.inference.diffusion as D

    rows = [
        node.value
        for node in ast.walk(ast.parse(inspect.getsource(D)))
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.IfExp)
        and any(isinstance(t, ast.Name) and t.id == "rdna_auto_w8a8" for t in node.targets)
    ]
    assert len(rows) == 1
    scope = dict(vars(D))
    scope.update(
        transformer_quant = D.TQ_AUTO,
        kind = "pipeline",
        pipeline_seed_scheme = None,
        fam = types.SimpleNamespace(name = family),
        loras = loras,
        memory_mode = None,
        cpu_offload = False,
        speed_mode = None,
        target = _target(),
        compile_eligible = lambda *_a, **_k: True,
    )
    return eval(compile(ast.Expression(rows[0]), "<auto row>", "eval"), scope)


def test_loader_auto_row_builds_w8a8_for_krea2_and_the_cache_serves_it(monkeypatch):
    import core.inference.diffusion as D

    _rocm(monkeypatch)
    monkeypatch.setattr(torch.version, "hip", "7.14", raising = False)
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _torch: True)
    reason = _loader_auto_row(monkeypatch, "krea-2", [])
    assert reason is not None
    act = D._native_resident_cache_act(
        _target(),
        tq.TQ_INT8,
        None,
        "krea-2",
        kind = "pipeline",
        rdna_auto_w8a8 = reason,
        rdna_explicit_int8 = None,
        forced_offload = False,
        lora_active = False,
    )
    assert act is True


def test_loader_auto_row_keeps_bf16_for_krea2_with_a_lora(monkeypatch):
    # the resident cache never serves a LoRA load, so the cached-build row would quantise on every load
    _rocm(monkeypatch)
    assert _loader_auto_row(monkeypatch, "krea-2", [("lora", 1.0)]) is None
    assert _loader_auto_row(monkeypatch, "krea-2", [("lora", 0.0)]) is not None
    # rows that do not rely on the cache keep their LoRA behaviour
    assert _loader_auto_row(monkeypatch, "qwen-image", [("lora", 1.0)]) is not None
