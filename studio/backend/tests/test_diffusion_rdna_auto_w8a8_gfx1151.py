# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""AUTO picks the int8 W8A8 transformer for FLUX.3 Klein (also gfx1200) and Z-Image on gfx1151 (rdna_auto_w8a8);
Krea-2's row also needs the resident build cache (test_diffusion_rdna_auto_w8a8_krea2_cached.py).

AMD CI measured the explicit int8 W8A8 build faster than AUTO's bf16 transformer on gfx1151 Linux and Windows for both
families; FLUX.3 Klein also takes it on the RX 9060 XT. Every other arch, every other family and every non-ROCm host
must resolve exactly as before. CPU only: ROCm, the card's gfx arch and the kernel readiness are monkeypatched."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_native_quant as nq
import core.inference.diffusion_transformer_quant as tq
import core.inference.rocm_bf16 as rocm_bf16

NEW = ("flux.3-klein", "moss-image", "moss-image-base", "z-image")
# families whose AUTO answer must not move anywhere
UNCHANGED_NONE = (
    "flux.3-klein-base",
    "ltx-2.5",
    "minimax-h3-image",
    "wan2.2-5b",
    "toy-family",
)
QWEN = ("qwen-image", "qwen-image-2.1")
OTHER_ARCHS = ("gfx1100", "gfx1101", "gfx1102", "gfx1150", "gfx1200", "gfx1201", "gfx942", "")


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
    monkeypatch.delenv(nq.NATIVE_INT8_ACT_ENV, raising = False)
    monkeypatch.setattr(tq._sys, "platform", platform)
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda *_a: True)
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda _torch, _ordinal: arch)
    from core.inference import diffusion_rocm_compile as rc

    monkeypatch.setattr(rc, "rocm_block_compile_works", lambda device = None: compile_ok)


@pytest.mark.parametrize("platform", ["linux", "win32"])
@pytest.mark.parametrize("family", NEW)
def test_gfx1151_auto_picks_w8a8_for_klein(monkeypatch, platform, family):
    _rocm(monkeypatch, platform = platform)
    reason = tq.rdna_auto_w8a8_reason(_target(), family)
    assert reason is not None and "gfx1151" in reason
    # Auto = the explicit int8 build (W8A8, compiled); MOSS-Image has no explicit row, its hosted file reads through it.
    assert (tq.rdna_explicit_w8a8_reason(_target(), family) is not None) == (
        not family.startswith("moss-image")
    )


@pytest.mark.parametrize("family", NEW)
def test_family_names_are_normalised(monkeypatch, family):
    _rocm(monkeypatch)
    assert tq.rdna_auto_w8a8_reason(_target(), f" {family.upper()} ") is not None


@pytest.mark.parametrize("arch", OTHER_ARCHS)
@pytest.mark.parametrize("family", NEW)
def test_other_rocm_archs_keep_bf16_for_the_new_rows(monkeypatch, arch, family):
    _rocm(monkeypatch, arch = arch)
    # FLUX.3 Klein takes it on the RX 9060 XT too, on the compiled tier.
    takes = family == "flux.3-klein" and arch == "gfx1200"
    assert (tq.rdna_auto_w8a8_reason(_target(), family) is not None) is takes
    # an int8 picked by hand reads Klein's hosted file on the R9700 too; its AUTO keeps bf16
    picked = takes or (family == "flux.3-klein" and arch == "gfx1201")
    assert (tq.rdna_explicit_w8a8_reason(_target(), family) is not None) is picked
    monkeypatch.setattr(tq, "_rdna_triton_w8a8_ready", lambda _t: True)
    monkeypatch.setattr(tq._sys, "platform", "win32")
    assert tq.rdna_eager_w8a8_reason(_target(), family) is None


@pytest.mark.parametrize("arch, at_load_w8a8", [("gfx1200", False), ("gfx1151", True)])
def test_hosted_switch_off_keeps_the_old_at_load_build(monkeypatch, arch, at_load_w8a8):
    from core.inference import diffusion as D

    _rocm(monkeypatch, arch = arch)
    build = dict(rdna_auto_w8a8 = None, rdna_explicit_int8 = "compiled")
    assert D._native_build_act_int8(_target(), tq.TQ_INT8, "flux.3-klein", **build) is True
    monkeypatch.setenv("UNSLOTH_ROCM_IMAGE_HOSTED_INT8", "0")
    act = D._native_build_act_int8(_target(), tq.TQ_INT8, "flux.3-klein", **build)
    assert act is at_load_w8a8


def test_unreadable_arch_keeps_bf16(monkeypatch):
    _rocm(monkeypatch)

    def boom(_torch, _ordinal):
        raise RuntimeError("no properties")

    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", boom)
    for family in NEW:
        assert tq.rdna_auto_w8a8_reason(_target(), family) is None


def test_arch_is_read_from_the_target_card(monkeypatch):
    _rocm(monkeypatch)
    asked: list = []

    def gfx_arch(_torch, ordinal):
        asked.append(ordinal)
        return "gfx1151" if ordinal == 1 else "gfx1100"

    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", gfx_arch)
    assert tq.rdna_auto_w8a8_reason(_target(ordinal = 1), "flux.3-klein") is not None
    assert tq.rdna_auto_w8a8_reason(_target(ordinal = 0), "flux.3-klein") is None
    assert asked == [1, 0]


@pytest.mark.parametrize("arch", ("gfx1151",) + OTHER_ARCHS)
def test_qwen_rows_resolve_as_before_on_every_arch(monkeypatch, arch):
    # the shipped Qwen rows carry no arch gate; this change must not add one
    _rocm(monkeypatch, arch = arch)
    for family in QWEN:
        assert tq.rdna_auto_w8a8_reason(_target(), family) is not None


@pytest.mark.parametrize("arch", ("gfx1151",) + OTHER_ARCHS)
def test_unlisted_families_stay_bf16_on_every_arch(monkeypatch, arch):
    _rocm(monkeypatch, arch = arch)
    for family in UNCHANGED_NONE:
        assert tq.rdna_auto_w8a8_reason(_target(), family) is None


def test_windows_needs_the_compile_probe_like_every_auto_row(monkeypatch):
    _rocm(monkeypatch, platform = "win32", compile_ok = False)
    for family in NEW + QWEN:
        assert tq.rdna_auto_w8a8_reason(_target(), family) is None


def test_kill_switches_keep_bf16(monkeypatch):
    _rocm(monkeypatch)
    monkeypatch.setenv(nq.NATIVE_INT8_ACT_ENV, "0")
    for family in NEW:
        assert tq.rdna_auto_w8a8_reason(_target(), family) is None
    monkeypatch.delenv(nq.NATIVE_INT8_ACT_ENV)
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda *_a: False)
    for family in NEW:
        assert tq.rdna_auto_w8a8_reason(_target(), family) is None


@pytest.mark.parametrize("family", NEW + QWEN)
def test_nvidia_and_cpu_never_take_the_rdna_auto_rows(monkeypatch, family):
    monkeypatch.setattr(tq, "is_stubbed", lambda name: False)
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: False)
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda *_a: True)
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda _torch, _ordinal: "gfx1151")
    assert tq.rdna_auto_w8a8_reason(_target(), family) is None
    assert (
        tq.rdna_auto_w8a8_reason(types.SimpleNamespace(device = "cpu", dtype = torch.bfloat16), family)
        is None
    )


def test_auto_table_is_the_measured_set():
    assert set(tq._FAMILY_RDNA_AUTO_W8A8) == {
        "qwen-image",
        "qwen-image-2.1",
        "flux.3-klein",
        "moss-image",
        "moss-image-base",
        "z-image",
        "krea-2",
    }
    assert tq.RDNA_AUTO_W8A8_MEASURED_ARCH_ONLY == frozenset(NEW)
    assert tq.RDNA_AUTO_W8A8_MEASURED_ARCH_ONLY <= set(tq._FAMILY_RDNA_AUTO_W8A8)


def test_eager_tier_answers_do_not_move(monkeypatch):
    # rdna_eager_w8a8_reason keys on table membership: Klein was already in the explicit table, Krea-2 is compiled only
    _rocm(monkeypatch, platform = "win32")
    monkeypatch.setattr(tq, "_rdna_triton_w8a8_ready", lambda _t: True)
    assert tq.rdna_eager_w8a8_reason(_target(), "flux.3-klein") is not None
    assert tq.rdna_eager_w8a8_reason(_target(), "krea-2") is None
    # Z-Image's explicit W8A8 is compiled only, so its new AUTO row adds no eager W8A8 tier
    assert tq.rdna_eager_w8a8_reason(_target(), "z-image") is None


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_krea2_auto_keeps_bf16_without_the_resident_build_cache(monkeypatch, platform):
    # no hosted int8 file: the W8A8 build quantises at load, which lost the cold start (AMD CI Dec 13) on every load
    # while no cache served it back, so a disabled resident cache keeps bf16
    _rocm(monkeypatch, platform = platform)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_NATIVE_CACHE_RESIDENT", "0")
    assert tq.rdna_auto_w8a8_reason(_target(), "krea-2") is None
    assert tq.rdna_explicit_w8a8_reason(_target(), "krea-2") is not None


def test_unseeded_klein_auto_keeps_bf16_at_load():
    # Klein gets W8A8 under AUTO only from the hosted seed; without it (kill switch, refused or uncached file) the
    # loader's runtime AUTO row must not quantise the dense shards at load
    import ast
    import inspect

    import core.inference.diffusion as D

    tree = ast.parse(inspect.getsource(D))
    rows = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.IfExp)
        and any(isinstance(t, ast.Name) and t.id == "rdna_auto_w8a8" for t in node.targets)
    ]
    assert len(rows) == 1
    guard = ast.unparse(rows[0].test)
    assert "pipeline_seed_scheme is None" in guard
    assert "not in RDNA_AUTO_W8A8_MEASURED_ARCH_ONLY" in guard
