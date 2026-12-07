# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Explicit int8 on Windows ROCm RDNA with no compiled tier runs W8A8 on the eager RDNA Triton kernels.

ROCm, the card's arch, the platform and the Triton kernel probe are monkeypatched: no GPU needed."""

from __future__ import annotations

import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_native_quant as nq
import core.inference.diffusion_native_w8a8_rdna as rdna
import core.inference.diffusion_transformer_quant as tq
import core.inference.rocm_bf16 as rocm_bf16

_COMPILE_TIER_PROVEN = tq._rdna_compile_tier_proven

_BACKEND = Path(__file__).resolve().parents[1]
MEASURED = ("flux.3-klein", "qwen-image-2.1", "qwen-image")


def _target(
    device = "cuda",
    dtype = None,
    ordinal = 0,
):
    return types.SimpleNamespace(
        device = device, dtype = torch.bfloat16 if dtype is None else dtype, ordinal = ordinal
    )


@pytest.fixture
def win_rocm(monkeypatch):
    """Windows ROCm gfx1151 whose RDNA Triton kernels pass their probe; records every probe and compile ask."""
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: True)
    monkeypatch.setattr(tq, "is_stubbed", lambda name: False)
    monkeypatch.setattr(tq._sys, "platform", "win32")
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda _torch, _ordinal: "gfx1151")
    monkeypatch.delenv(nq.NATIVE_INT8_ACT_ENV, raising = False)
    monkeypatch.delenv(rdna.RDNA_TRITON_ENV, raising = False)
    calls = {"prepare": [], "compile": [], "w8a8_ready": []}

    def prepare(device = None):
        calls["prepare"].append(device)
        return True

    def compile_probe(device = None):
        calls["compile"].append(device)
        return False

    def ready(*a):
        calls["w8a8_ready"].append(a)
        return False

    from core.inference import diffusion_rocm_compile as rc

    monkeypatch.setattr(rdna, "prepare", prepare)
    monkeypatch.setattr(rc, "rocm_block_compile_works", compile_probe)
    # the compiled tier's readiness (Inductor / TORCHDYNAMO_DISABLE) says no: the eager tier must not read it
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", ready)
    return calls


@pytest.mark.parametrize("family", MEASURED)
def test_measured_families_run_eager_w8a8_without_a_compiled_tier(win_rocm, family):
    target = _target()
    assert tq.rdna_explicit_int8_reason(target, family) is None  # no compiled tier on this host
    assert tq.rdna_eager_w8a8_reason(target, family) == tq.RDNA_EAGER_W8A8_REASON
    assert tq.rdna_eager_w8a8_reason(target, family.upper() + " ") == tq.RDNA_EAGER_W8A8_REASON
    assert win_rocm["prepare"], "the pure-Triton kernel probe decides readiness"


def test_eager_w8a8_never_asks_the_compile_probe_or_the_inductor_readiness(win_rocm):
    assert tq.rdna_eager_w8a8_reason(_target(), "flux.3-klein") is not None
    assert win_rocm["compile"] == []
    assert win_rocm["w8a8_ready"] == []


def test_eager_w8a8_probes_the_targets_own_card(win_rocm):
    assert tq.rdna_eager_w8a8_reason(_target(ordinal = 1), "flux.3-klein") is not None
    assert win_rocm["prepare"] == [torch.device("cuda", 1)]
    assert tq.rdna_eager_w8a8_reason(_target(ordinal = None), "flux.3-klein") is not None
    assert win_rocm["prepare"][-1] is None  # no ordinal: the current card


@pytest.mark.parametrize("family", ["z-image", "wan2.2", "toy-family", "", None])
def test_unmeasured_families_stay_weight_only(win_rocm, family):
    assert tq.rdna_eager_w8a8_reason(_target(), family) is None
    assert win_rocm["prepare"] == []


@pytest.mark.parametrize("platform", ["linux", "linux2"])
def test_linux_keeps_its_tiers(win_rocm, monkeypatch, platform):
    monkeypatch.setattr(tq._sys, "platform", platform)
    for family in MEASURED:
        assert tq.rdna_eager_w8a8_reason(_target(), family) is None
    assert win_rocm["prepare"] == []


def test_cheap_gates_come_before_the_kernel_probe(win_rocm, monkeypatch):
    assert tq.rdna_eager_w8a8_reason(_target(dtype = torch.float16), "flux.3-klein") is None
    assert tq.rdna_eager_w8a8_reason(_target("cpu"), "flux.3-klein") is None
    monkeypatch.setenv(nq.NATIVE_INT8_ACT_ENV, "0")
    assert tq.rdna_eager_w8a8_reason(_target(), "flux.3-klein") is None
    monkeypatch.delenv(nq.NATIVE_INT8_ACT_ENV)
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda _torch, _ordinal: "gfx1100")
    assert tq.rdna_eager_w8a8_reason(_target(), "flux.3-klein") is None
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda _torch, _ordinal: "gfx1151")
    monkeypatch.setitem(tq._FAMILY_SCHEME_DENY, "flux.3-klein", frozenset({tq.TQ_INT8}))
    assert tq.rdna_eager_w8a8_reason(_target(), "flux.3-klein") is None
    assert win_rocm["prepare"] == []


def test_nvidia_and_cpu_hosts_never_take_it(win_rocm, monkeypatch):
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: False)
    assert tq.rdna_eager_w8a8_reason(_target(), "flux.3-klein") is None
    assert win_rocm["prepare"] == []


@pytest.mark.parametrize("probe", [False, RuntimeError("triton")])
def test_a_failed_or_raising_kernel_probe_keeps_weight_only(win_rocm, monkeypatch, probe):
    def prepare(device = None):
        if isinstance(probe, BaseException):
            raise probe
        return probe

    monkeypatch.setattr(rdna, "prepare", prepare)
    assert tq.rdna_eager_w8a8_reason(_target(), "flux.3-klein") is None


def test_rdna_triton_kill_switch_keeps_weight_only(monkeypatch):
    # The real ``prepare``: its kill switch answers before any torch / GPU query.
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: True)
    monkeypatch.setattr(tq, "is_stubbed", lambda name: False)
    monkeypatch.setattr(tq._sys, "platform", "win32")
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda _torch, _ordinal: "gfx1151")
    monkeypatch.delenv(nq.NATIVE_INT8_ACT_ENV, raising = False)
    monkeypatch.setenv(rdna.RDNA_TRITON_ENV, "0")
    assert tq.rdna_eager_w8a8_reason(_target(), "flux.3-klein") is None


def _load_src() -> str:
    return (_BACKEND / "core" / "inference" / "diffusion.py").read_text(encoding = "utf-8")


def test_the_at_load_build_stays_weight_only():
    # Only the hosted file serves the eager tier: quantising W8A8 at load costs ~40-60 s on gfx1151, so a load without
    # the hosted file keeps today's weight-only build (never slower to its first image than before).
    src = _load_src()
    i = src.index('"act_int8": native_scheme == TQ_INT8')
    block = src[i : src.index("if native_scheme is not None", i)]
    assert "rdna_eager" not in block
    assert "rdna_explicit_int8 is not None" in block and "rdna_explicit_w8a8_reason(" in block


# --- the hosted int8 ConvRot read --------------------------------------------------------------------------------

D = pytest.importorskip("core.inference.diffusion")
RH = pytest.importorskip("core.inference.diffusion_rocm_hosted_int8")


def _fam(repo, name):
    from core.inference.diffusion_families import detect_family

    fam = detect_family(repo, override = name)
    assert fam is not None and fam.name == name
    return fam


KLEIN = ("black-forest-labs/flux-3-image-klein", "flux.3-klein")
QWEN21 = ("Qwen/Qwen-Image-2.1", "qwen-image-2.1")
ZIMAGE = ("Tongyi-MAI/Z-Image-Turbo", "z-image")


@pytest.fixture
def no_compiled_tier(win_rocm, monkeypatch):
    """Windows gfx1151, RDNA Triton kernels ready, the compile probe failed: no compiled RDNA tier."""
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda *a: True)
    monkeypatch.setattr(tq, "_rdna_compile_tier_proven", lambda target: False)
    monkeypatch.setattr(D, "compile_eligible", lambda *a, **k: False)
    for env in (
        RH.ROCM_IMAGE_HOSTED_INT8_ENV,
        "UNSLOTH_NATIVE_INT8_ROT",
        "UNSLOTH_DIFFUSION_INT8_CONVROT",
    ):
        monkeypatch.delenv(env, raising = False)
    return win_rocm


@pytest.mark.parametrize("pair", [KLEIN, QWEN21])
def test_hosted_file_serves_the_eager_tier(no_compiled_tier, pair):
    assert (
        RH.rocm_image_hosted_int8_reason(_fam(*pair), "int8", _target())
        == tq.RDNA_EAGER_W8A8_REASON
    )


def test_hosted_file_keeps_its_other_gates_for_the_eager_tier(no_compiled_tier, monkeypatch):
    assert RH.rocm_image_hosted_int8_reason(_fam(*ZIMAGE), "int8", _target()) is None
    assert RH.rocm_image_hosted_int8_reason(_fam(*KLEIN), "auto", _target()) is None
    assert RH.rocm_image_hosted_int8_reason(_fam(*KLEIN), None, _target()) is None
    monkeypatch.setenv(RH.ROCM_IMAGE_HOSTED_INT8_ENV, "0")
    assert RH.rocm_image_hosted_int8_reason(_fam(*KLEIN), "int8", _target()) is None
    monkeypatch.delenv(RH.ROCM_IMAGE_HOSTED_INT8_ENV)
    monkeypatch.setenv(nq.NATIVE_INT8_ACT_ENV, "0")
    assert RH.rocm_image_hosted_int8_reason(_fam(*KLEIN), "int8", _target()) is None


def test_hosted_file_on_linux_without_a_compiled_tier_is_untouched(no_compiled_tier, monkeypatch):
    monkeypatch.setattr(tq._sys, "platform", "linux")
    assert RH.rocm_image_hosted_int8_reason(_fam(*KLEIN), "int8", _target()) is None
    assert no_compiled_tier["prepare"] == []


def test_compiled_tier_keeps_its_own_reason(no_compiled_tier, monkeypatch):
    from core.inference import diffusion_rocm_compile as rc

    monkeypatch.setattr(tq, "_rdna_compile_tier_proven", lambda target: True)
    monkeypatch.setattr(rc, "rocm_block_compile_known", lambda device = None: True)
    assert "1.365 vs 1.418 s/step" in RH.rocm_image_hosted_int8_reason(
        _fam(*KLEIN), "int8", _target()
    )
    assert no_compiled_tier["prepare"] == []


def _route(pair = KLEIN, **kw):
    args = dict(kind = "pipeline", speed_mode = None, memory_mode = None, cpu_offload = False)
    args.update(kw)
    return D._rocm_hosted_int8_route_reason(_fam(*pair), _target(), "int8", **args)


def test_route_takes_the_eager_tier_when_nothing_compiles(no_compiled_tier):
    assert _route() == tq.RDNA_EAGER_W8A8_REASON
    assert _route(QWEN21) == tq.RDNA_EAGER_W8A8_REASON
    assert _route(speed_mode = "eager") == tq.RDNA_EAGER_W8A8_REASON
    assert _route(speed_mode = "default") == tq.RDNA_EAGER_W8A8_REASON
    assert _route(speed_mode = "off") is None
    assert _route(kind = "gguf") is None
    assert _route(memory_mode = "low_vram") is None
    assert _route(cpu_offload = True) is None
    assert _route(ZIMAGE) is None


def test_route_without_the_eager_kernels_keeps_the_dense_shards(no_compiled_tier, monkeypatch):
    monkeypatch.setattr(rdna, "prepare", lambda device = None: False)
    assert _route() is None
    monkeypatch.setattr(tq._sys, "platform", "linux")
    monkeypatch.setattr(rdna, "prepare", lambda device = None: True)
    assert _route() is None


def test_route_speed_eager_with_a_working_compile_reads_the_file(no_compiled_tier, monkeypatch):
    # speed_mode eager on a card whose compile probe passed: no compile, the hosted W8A8 build runs eager.
    monkeypatch.setattr(tq, "_rdna_compile_tier_proven", lambda target: True)
    monkeypatch.setattr(D, "compile_eligible", lambda *a, **k: True)
    assert _route(speed_mode = "eager") is not None
    assert _route(speed_mode = "off") is None


def test_eager_load_on_an_unprobed_card_never_runs_the_compile_probe(no_compiled_tier, monkeypatch):
    from core.inference import diffusion_rocm_compile as rc

    monkeypatch.setattr(tq, "_rdna_compile_tier_proven", _COMPILE_TIER_PROVEN)
    monkeypatch.setattr(rc, "rocm_block_compile_known", lambda device = None: None)
    assert _route(speed_mode = "eager") == tq.RDNA_EAGER_W8A8_REASON
    assert RH.rocm_image_hosted_int8_reason(_fam(*KLEIN), "int8", _target()) is not None
    assert no_compiled_tier["compile"] == []


@pytest.mark.parametrize("requested", [None, "auto", "fp8", "off"])
def test_route_never_probes_the_eager_kernels_for_other_requests(no_compiled_tier, requested):
    assert (
        D._rocm_hosted_int8_route_reason(
            _fam(*KLEIN),
            _target(),
            requested,
            kind = "pipeline",
            speed_mode = "eager",
            memory_mode = None,
            cpu_offload = False,
        )
        is None
    )
    assert no_compiled_tier["prepare"] == []


KLEIN_BASE = ("black-forest-labs/flux-3-image-klein-base", "flux.3-klein-base")
QWEN = ("Qwen/Qwen-Image", "qwen-image")


@pytest.mark.parametrize("pair", [KLEIN_BASE, QWEN])
@pytest.mark.parametrize("speed_mode", [None, "eager", "default"])
def test_route_never_probes_the_eager_kernels_without_a_hosted_file(
    no_compiled_tier, pair, speed_mode
):
    # Measured W8A8 families with no hosted int8 ConvRot file: the eager tier needs that file, so the load keeps its
    # weight-only build whatever the kernel probe says; the probe must not run.
    assert RH._hosted_convrot_file(_fam(*pair)) is None
    assert tq.rdna_eager_w8a8_reason(_target(), pair[1]) == tq.RDNA_EAGER_W8A8_REASON
    no_compiled_tier["prepare"].clear()
    assert _route(pair, speed_mode = speed_mode) is None
    assert RH.rocm_image_hosted_int8_reason(_fam(*pair), "int8", _target()) is None
    assert no_compiled_tier["prepare"] == []


@pytest.mark.parametrize(
    "env", [("UNSLOTH_DIFFUSION_INT8_CONVROT", "0"), ("UNSLOTH_NATIVE_INT8_ROT", "0")]
)
def test_route_never_probes_the_eager_kernels_with_the_hosted_file_switched_off(
    no_compiled_tier, monkeypatch, env
):
    monkeypatch.setenv(*env)
    assert _route() is None
    assert RH.rocm_image_hosted_int8_reason(_fam(*KLEIN), "int8", _target()) is None
    assert no_compiled_tier["prepare"] == []


def test_route_with_a_hosted_file_still_probes_the_eager_kernels(no_compiled_tier):
    assert _route() == tq.RDNA_EAGER_W8A8_REASON
    assert no_compiled_tier["prepare"] != []
