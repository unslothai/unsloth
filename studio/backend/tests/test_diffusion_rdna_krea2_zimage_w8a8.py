# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Explicit int8 Krea-2 / Z-Image on gfx1151 runs W8A8 on the compiled RDNA tier (weight-only was slower than bf16).

ROCm, the card's arch, the platform and the kernel / compile probes are monkeypatched: no GPU needed."""

from __future__ import annotations

import re
import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_native_quant as nq
import core.inference.diffusion_rocm_hosted_int8 as RH
import core.inference.diffusion_transformer_quant as tq
import core.inference.rocm_bf16 as rocm_bf16
from core.inference.diffusion_families import detect_family

FAMILIES = ("krea-2", "z-image")


def _target(
    device = "cuda",
    dtype = None,
    ordinal = 0,
):
    return types.SimpleNamespace(
        device = device, dtype = torch.bfloat16 if dtype is None else dtype, ordinal = ordinal
    )


@pytest.fixture(params = ["win32", "linux"])
def gfx1151(monkeypatch, request):
    """gfx1151 whose RDNA W8A8 kernels are ready and whose compile probe passed (the compiled tier)."""
    from core.inference import diffusion_rocm_compile as rc

    monkeypatch.setattr(tq, "torch_is_rocm", lambda: True)
    monkeypatch.setattr(tq, "is_stubbed", lambda name: False)
    monkeypatch.setattr(tq._sys, "platform", request.param)
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda *_a: True)
    monkeypatch.setattr(rc, "rocm_block_compile_works", lambda *_a: True)
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda _torch, _ordinal: "gfx1151")
    for env in (
        nq.NATIVE_INT8_ACT_ENV,
        RH.ROCM_IMAGE_HOSTED_INT8_ENV,
        "UNSLOTH_DIFFUSION_INT8_CONVROT",
    ):
        monkeypatch.delenv(env, raising = False)
    return request.param


@pytest.mark.parametrize("family", FAMILIES)
def test_explicit_int8_runs_w8a8_on_gfx1151(gfx1151, family):
    assert tq.rdna_explicit_int8_reason(_target(), family) is not None
    assert tq.rdna_explicit_w8a8_reason(_target(), family)
    # AUTO: Z-Image reads the same hosted file on gfx1151; Krea-2 takes W8A8 only through its cached-build row
    # (test_diffusion_rdna_auto_w8a8_krea2_cached.py)
    if family == "z-image":
        assert tq.rdna_auto_w8a8_reason(_target(), family) is not None
    elif family not in tq.RDNA_AUTO_W8A8_CACHED_BUILD:
        assert tq.rdna_auto_w8a8_reason(_target(), family) is None


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("arch", ["gfx1100", "gfx1101", "gfx1201", ""])
def test_unmeasured_rdna_archs_stay_weight_only(gfx1151, monkeypatch, family, arch):
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda _torch, _ordinal: arch)
    # Krea-2 was measured on the R9700 too (test_diffusion_rocm_gfx1201_int8_picks.py)
    measured = family == "krea-2" and arch == "gfx1201"
    assert (tq.rdna_explicit_w8a8_reason(_target(), family) is not None) is measured


@pytest.mark.parametrize("family", FAMILIES)
def test_kill_switch_and_non_rocm_stay_weight_only(gfx1151, monkeypatch, family):
    assert tq.rdna_explicit_w8a8_reason(_target(dtype = torch.float16), family) is None
    assert tq.rdna_explicit_w8a8_reason(_target("cpu"), family) is None
    monkeypatch.setenv(nq.NATIVE_INT8_ACT_ENV, "0")
    assert tq.rdna_explicit_w8a8_reason(_target(), family) is None
    monkeypatch.delenv(nq.NATIVE_INT8_ACT_ENV)
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: False)
    assert tq.rdna_explicit_w8a8_reason(_target(), family) is None


@pytest.mark.parametrize("family", FAMILIES)
def test_eager_tier_keeps_weight_only(gfx1151, monkeypatch, family):
    # Measured on the compiled tier only: a load with no compile (failed probe) keeps the weight-only build.
    monkeypatch.setattr(tq._sys, "platform", "win32")
    monkeypatch.setattr(tq, "_rdna_triton_w8a8_ready", lambda target: True)
    assert tq.rdna_eager_w8a8_reason(_target(), family) is None
    assert tq.rdna_eager_w8a8_reason(_target(), "flux.3-klein") is not None


def test_zimage_reads_its_hosted_convrot_file_on_the_compiled_tier(gfx1151, monkeypatch):
    from core.inference import diffusion_rocm_compile as rc

    monkeypatch.setattr(rc, "rocm_block_compile_known", lambda device = None: True)
    fam = detect_family("Tongyi-MAI/Z-Image-Turbo", override = "z-image")
    assert fam is not None and fam.name == "z-image"
    assert RH.rocm_image_hosted_int8_reason(fam, "int8", _target())
    assert RH.rocm_image_hosted_int8_reason(fam, "auto", _target()) is None
    assert RH.rocm_image_hosted_int8_reason(fam, None, _target()) is None


def test_krea2_has_no_hosted_w8a8_file_and_quantises_at_load(gfx1151, monkeypatch):
    from core.inference import diffusion_rocm_compile as rc

    monkeypatch.setattr(rc, "rocm_block_compile_known", lambda device = None: True)
    fam = detect_family("unsloth/Krea-2-Turbo", override = "krea-2")
    assert fam is not None and fam.name == "krea-2"
    assert RH.rocm_image_hosted_int8_reason(fam, "int8", _target()) is None


def test_other_families_are_unchanged():
    assert {"flux.3-klein", "flux.3-klein-base", "ltx-2.5"} <= set(tq._FAMILY_RDNA_EXPLICIT_W8A8)
    assert set(tq._FAMILY_RDNA_EXPLICIT_W8A8) - {
        "flux.3-klein",
        "flux.3-klein-base",
        "ltx-2.5",
    } == set(FAMILIES)
    for family in FAMILIES:
        assert (family in tq._FAMILY_RDNA_AUTO_W8A8) == (
            family in tq.RDNA_AUTO_W8A8_CACHED_BUILD
            or family in tq.RDNA_AUTO_W8A8_MEASURED_ARCH_ONLY
        )
    # Z-Image's AUTO row is hosted-file only (gfx1151), never the quantise-at-load AUTO route
    assert "z-image" in tq.RDNA_AUTO_W8A8_MEASURED_ARCH_ONLY


def test_krea2_w8a8_quantises_on_the_card(gfx1151, monkeypatch):
    # The dense Krea-2 shards sit on the host; their fp32 ConvRot rotation there took 137 s of the load.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.delenv(nq.NATIVE_QUANT_ON_DEVICE_ENV, raising = False)
    dev = tq.rdna_w8a8_host_quant_device(_target(), "krea-2", True)
    assert dev is not None and dev.type == "cuda"
    assert tq.rdna_w8a8_host_quant_device(_target(), "Krea-2 ", True) is not None
    # weight-only builds, other families and non-ROCm targets build where the weights lie, as before
    assert tq.rdna_w8a8_host_quant_device(_target(), "krea-2", False) is None
    assert tq.rdna_w8a8_host_quant_device(_target(), "z-image", True) is not None
    for family in ("flux.3-klein-base", "qwen-image", None):
        assert tq.rdna_w8a8_host_quant_device(_target(), family, True) is None
    assert tq.rdna_w8a8_host_quant_device(_target("cpu"), "krea-2", True) is None
    # an unmeasured arch (W8A8 forced by UNSLOTH_NATIVE_INT8_ACT=1) builds where the weights lie
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda _torch, _ordinal: "gfx1100")
    assert tq.rdna_w8a8_host_quant_device(_target(), "krea-2", True) is None
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda _torch, _ordinal: "gfx1151")
    monkeypatch.setenv(nq.NATIVE_QUANT_ON_DEVICE_ENV, "0")
    assert tq.rdna_w8a8_host_quant_device(_target(), "krea-2", True) is None
    monkeypatch.delenv(nq.NATIVE_QUANT_ON_DEVICE_ENV)
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: False)
    assert tq.rdna_w8a8_host_quant_device(_target(), "krea-2", True) is None


def test_image_load_quantises_inside_the_card_scope():
    # AST, not text: a formatter rewrapping the call (#24143) broke the text match.
    import ast
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "core" / "inference" / "diffusion.py").read_text(
        encoding = "utf-8"
    )
    tree = ast.parse(src)

    def calls(node, name):
        return [
            c
            for c in ast.walk(node)
            if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == name
        ]

    picks = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "quant_device" for t in n.targets)
        and calls(n.value, "rdna_w8a8_host_quant_device")
    ]
    assert len(picks) == 1, [p.lineno for p in picks]
    (rdna,) = calls(picks[0].value, "rdna_w8a8_host_quant_device")
    assert "native_kwargs.get('act_int8')" in [ast.unparse(a) for a in rdna.args], ast.unparse(rdna)
    # Only the function that picks the device: other loaders in the module use the same scope.
    owner = min(
        (
            f
            for f in ast.walk(tree)
            if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
            and f.lineno <= picks[0].lineno <= f.end_lineno
        ),
        key = lambda f: f.end_lineno - f.lineno,
    )
    scopes = [
        w
        for w in ast.walk(owner)
        if isinstance(w, ast.With)
        and w.lineno > picks[0].lineno
        and any(
            ast.unparse(item.context_expr) == "quantise_host_linears_on(quant_device)"
            for item in w.items
        )
        and any(calls(stmt, "quantize_transformer") for stmt in w.body)
    ]
    assert (
        scopes
    ), "quantize_transformer no longer runs inside quantise_host_linears_on(quant_device)"


@pytest.mark.parametrize("arch, pinned", [("gfx1151", True), ("gfx1100", False), (None, False)])
def test_zimage_pins_reduction_configs_on_gfx1151(monkeypatch, arch, pinned):
    # W8A8 Z-Image rendered one seed differently across fresh processes on gfx1151 Linux; the filter pins one config.
    from core.inference import diffusion_compile_config as cc

    monkeypatch.setattr(cc, "_rocm_gfx_arch", lambda: arch)
    monkeypatch.setattr(cc, "_device_capability", lambda: None)
    fam = detect_family("Tongyi-MAI/Z-Image-Turbo", override = "z-image")
    assert cc.family_filters_reductions(fam) is pinned
