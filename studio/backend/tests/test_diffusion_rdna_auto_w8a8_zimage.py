# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""AUTO reads Z-Image's hosted int8 ConvRot DiT as W8A8 on gfx1151 only (rdna_auto_w8a8, hosted-file route).

AMD CI measured the explicit int8 W8A8 pick faster than AUTO's bf16 transformer on gfx1151 Linux and Windows with no
slower load, so AUTO now takes the same hosted-file build there. Every other arch, the kill switch, a failed Windows
compile probe and every non-ROCm host keep bf16. CPU only: ROCm, the gfx arch and kernel readiness are monkeypatched."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_native_quant as nq
import core.inference.diffusion_transformer_quant as tq
import core.inference.rocm_bf16 as rocm_bf16

FAMILY = "z-image"
SWITCH = "UNSLOTH_DIFFUSION_RDNA_AUTO_ZIMAGE_W8A8"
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
    monkeypatch.delenv(SWITCH, raising = False)
    monkeypatch.setattr(tq._sys, "platform", platform)
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda *_a: True)
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda _torch, _ordinal: arch)
    from core.inference import diffusion_rocm_compile as rc

    monkeypatch.setattr(rc, "rocm_block_compile_works", lambda device = None: compile_ok)


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_gfx1151_auto_picks_w8a8_for_zimage(monkeypatch, platform):
    _rocm(monkeypatch, platform = platform)
    reason = tq.rdna_auto_w8a8_reason(_target(), FAMILY)
    assert reason is not None and "gfx1151" in reason
    # the same build an explicit int8 pick takes there (W8A8 from the hosted file, compiled tier)
    assert tq.rdna_explicit_w8a8_reason(_target(), FAMILY) is not None


@pytest.mark.parametrize("alias", ["Z-Image", " z-image ", "Z-IMAGE"])
def test_family_name_is_normalised(monkeypatch, alias):
    _rocm(monkeypatch)
    assert tq.rdna_auto_w8a8_reason(_target(), alias) is not None


@pytest.mark.parametrize("arch", OTHER_ARCHS)
def test_other_rocm_archs_keep_bf16(monkeypatch, arch):
    _rocm(monkeypatch, arch = arch)
    assert tq.rdna_auto_w8a8_reason(_target(), FAMILY) is None


def test_takes_the_hosted_file_route_not_a_quantise_at_load():
    # hosted-file rows are gfx1151 only and the loader's quantise-at-load AUTO row skips them
    assert FAMILY in tq.RDNA_AUTO_W8A8_MEASURED_ARCH_ONLY
    assert FAMILY in tq._FAMILY_RDNA_AUTO_W8A8


def test_undistilled_base_has_no_hosted_file():
    # the hosted file is the distilled Turbo's: the undistilled base never seeds from it, so its AUTO stays bf16
    from core.inference import diffusion_families as df

    fam = next(f for f in df._FAMILIES if f.name == FAMILY)
    assert df.family_prequant_repo(fam, "int8", "Tongyi-MAI/Z-Image") is None
    assert (
        df.family_prequant_repo(fam, "int8", "Tongyi-MAI/Z-Image-Turbo")
        == "unsloth/Z-Image-Turbo-FP8"
    )


@pytest.mark.parametrize("value", ["0", "off", "false", "no", " OFF "])
def test_kill_switch_keeps_bf16_for_zimage_only(monkeypatch, value):
    _rocm(monkeypatch)
    monkeypatch.setenv(SWITCH, value)
    assert tq.rdna_auto_w8a8_reason(_target(), FAMILY) is None
    # the other AUTO rows do not move
    assert tq.rdna_auto_w8a8_reason(_target(), "flux.3-klein") is not None
    assert tq.rdna_auto_w8a8_reason(_target(), "qwen-image-2.1") is not None
    # an explicit int8 pick is untouched by the AUTO switch
    assert tq.rdna_explicit_w8a8_reason(_target(), FAMILY) is not None


@pytest.mark.parametrize("value", ["1", "on", ""])
def test_switch_on_or_unset_keeps_the_row(monkeypatch, value):
    _rocm(monkeypatch)
    monkeypatch.setenv(SWITCH, value)
    assert tq.rdna_auto_w8a8_reason(_target(), FAMILY) is not None


def test_global_w8a8_switches_still_apply(monkeypatch):
    _rocm(monkeypatch)
    monkeypatch.setenv(nq.NATIVE_INT8_ACT_ENV, "0")
    assert tq.rdna_auto_w8a8_reason(_target(), FAMILY) is None
    monkeypatch.delenv(nq.NATIVE_INT8_ACT_ENV)
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda *_a: False)
    assert tq.rdna_auto_w8a8_reason(_target(), FAMILY) is None


def test_windows_needs_the_compile_probe(monkeypatch):
    _rocm(monkeypatch, platform = "win32", compile_ok = False)
    assert tq.rdna_auto_w8a8_reason(_target(), FAMILY) is None


def test_nvidia_and_cpu_never_take_the_row(monkeypatch):
    monkeypatch.setattr(tq, "is_stubbed", lambda name: False)
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: False)
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda *_a: True)
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda _torch, _ordinal: "gfx1151")
    assert tq.rdna_auto_w8a8_reason(_target(), FAMILY) is None
    assert (
        tq.rdna_auto_w8a8_reason(types.SimpleNamespace(device = "cpu", dtype = torch.bfloat16), FAMILY)
        is None
    )
