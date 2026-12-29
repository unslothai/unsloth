# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Conventional video families (Wan2.2, HunyuanVideo-1.5, LTX-2) when the card has to offload."""

import dataclasses
import sys
import types

import pytest

from .test_video_backend import (  # noqa: F401 -- fixtures
    _assume_the_restricted_load_is_available,
    _FakePipe,
    _load_gguf,
    fake_runtime,
)
from core.inference.video import VideoBackend

GIB = 1024
TIERS = (8, 12, 16, 24, 32, 48, 80)
CAPS = {"sm_120": (12, 0), "sm_89": (8, 9)}
SUPPORTED = {(12, 0): {"int8", "fp8", "mxfp8", "nvfp4"}, (8, 9): {"int8", "fp8"}}

FAMILIES = {
    "wan2.2-ti2v-5b": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
    "wan2.2-t2v-a14b": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
    "hv15-480p": "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v",
    "hv15-720p": "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_t2v",
    "ltx-2": "Lightricks/LTX-2",
}

_BF, _AO, _W8 = "bf16", "ao", "w8"
EXPECTED = {
    "wan2.2-ti2v-5b": {
        8: ("model", _W8),
        12: ("model", _W8),
        16: ("model", _W8),
        24: ("dit", _AO),
        # bf16 stays where it fits: INT8 failed the 0.05 LPIPS video bar (see video_families).
        32: ("dit", _BF),
        48: ("none", _BF),
        80: ("none", _BF),
    },
    "wan2.2-t2v-a14b": {
        8: ("model", _W8),
        12: ("both", _W8),
        16: ("both", _W8),
        24: ("model", _W8),
        32: ("model", _W8),
        # Hosted INT8 where bf16 does not stay resident (the 57 GB bf16 pair).
        48: ("dit", _AO),
        # bf16 where it stays resident: INT8 failed the 0.05 video bar (see video_families).
        80: ("dit", _BF),
    },
    "hv15-480p": {
        8: ("model", _W8),
        12: ("model", _W8),
        16: ("both", _W8),
        24: ("dit", _AO),
        32: ("dit", _BF),
        48: ("dit", _BF),
        80: ("none", _BF),
    },
    "ltx-2": {
        8: ("model", _W8),
        12: ("model", _W8),
        16: ("both", _W8),
        24: ("both", _W8),
        32: ("model", _W8),
        48: ("dit", _AO),
        80: ("dit", _BF),
    },
}
EXPECTED["hv15-720p"] = EXPECTED["hv15-480p"]


def _tier_code(plan) -> str:
    if plan.offload_policy == "group":
        if not plan.stream_transformer:
            return "dit"
        return "both" if plan.stream_text_encoders else "stream"
    return plan.offload_policy


def _spoof(
    monkeypatch,
    *,
    tier_gib: int,
    cap = (12, 0),
):
    import core.inference.video as V
    from core.inference import diffusion_transformer_quant as tq
    from core.inference.diffusion_device import DiffusionDeviceTarget
    from core.inference.diffusion_memory import DeviceMemory

    torch = sys.modules["torch"]
    target = DiffusionDeviceTarget(
        device = "cuda",
        dtype = torch.bfloat16,
        backend = "cuda",
        vendor = "nvidia",
        supports_model_cpu_offload = True,
        supports_default_torch_compile = True,
        supports_pinned_transfer = True,
    )
    total = tier_gib * GIB
    mem = DeviceMemory(
        backend = "cuda",
        device = "cuda",
        memory_kind = "discrete_vram",
        free_mib = total - 600,
        total_mib = total,
    )
    monkeypatch.setattr(V, "settled_snapshot_device_memory", lambda *a, **k: mem)
    monkeypatch.setattr(VideoBackend, "_device_target", lambda self, ordinal = None: target)
    monkeypatch.setattr(V, "resolve_diffusion_device_target", lambda *a, **k: target)
    monkeypatch.setattr(V, "dense_transformer_supported", lambda t: True)
    monkeypatch.setattr(tq, "dense_transformer_supported", lambda t: True)
    monkeypatch.setattr(tq, "_capability", lambda ordinal = None: cap)
    monkeypatch.setattr(
        tq, "_scheme_supported", lambda s, d, unproven_ok = False: s in SUPPORTED[cap]
    )
    monkeypatch.setattr(tq, "_is_consumer_gpu", lambda d: tier_gib <= 32)
    monkeypatch.setattr(tq, "native_quant_host", lambda t: False)
    monkeypatch.setattr(tq, "native_offload_host", lambda t: True)
    monkeypatch.setattr(V, "stored_denoiser_precision", lambda *a, **k: None)
    # A roomy host unless a test pins one: Auto reads host RAM, and CI runners are small.
    import core.inference.diffusion_small_host as small_host

    monkeypatch.setattr(small_host, "host_ram_mib", lambda: (1 << 30, 1 << 30))
    spy = types.SimpleNamespace(plans = [], quant = [], speed = [], seeded = [], seed_kw = [])

    import core.inference.video_denoiser_prequant as vdp

    def _seed(fam, base, *, scheme, **kw):
        spy.seeded.append(scheme)
        spy.seed_kw.append(kw)
        return {"transformer": object()}

    monkeypatch.setattr(vdp, "denoiser_prequant_pipe_kwargs", _seed)

    def _quantize(
        view,
        tgt,
        *,
        mode,
        family = None,
        logger = None,
        **kw,
    ):
        spy.quant.append({"mode": mode, **kw})
        if kw.get("offload"):
            return "int8"
        return tq.select_transformer_quant_scheme(tgt, mode, family = family)

    monkeypatch.setattr(V, "quantize_transformer", _quantize)
    monkeypatch.setattr(V, "native_quant_reason", lambda m, s: f"native {s}")

    def _speed(view, tgt, *, is_gguf, family, speed_mode, cache_active, offload_active, **kw):
        compiled = (
            speed_mode in ("default", "max") and not is_gguf and family.supports_torch_compile
        )
        spy.speed.append({"compiled": compiled, "offload_active": offload_active})
        return {"compiled": compiled}

    monkeypatch.setattr(V, "apply_speed_optims", _speed)

    def _apply(
        pipe,
        plan,
        *,
        device = None,
        placement_device = None,
        logger = None,
    ):
        spy.plans.append(plan)
        return plan.offload_policy, plan.vae_tiling

    monkeypatch.setattr(V, "apply_memory_plan", _apply)
    return spy


def _precision_code(spy, status) -> str:
    engaged = status.get("transformer_quant")
    if not engaged or engaged == "off":
        return _BF
    assert engaged == "int8", engaged
    return _W8 if spy.quant and spy.quant[0].get("offload") else _AO


@pytest.mark.parametrize("cap_name", list(CAPS))
@pytest.mark.parametrize("tier_gib", TIERS)
@pytest.mark.parametrize("family", list(FAMILIES))
def test_auto_planner_table(fake_runtime, monkeypatch, family, tier_gib, cap_name):
    spy = _spoof(monkeypatch, tier_gib = tier_gib, cap = CAPS[cap_name])
    status = VideoBackend().load_pipeline(FAMILIES[family])
    tier, precision = EXPECTED[family][tier_gib]
    assert _tier_code(spy.plans[-1]) == tier
    assert _precision_code(spy, status) == precision
    assert spy.speed and all(call["compiled"] for call in spy.speed)
    assert status["loaded"] is True
    if precision == _W8:
        assert spy.quant[0]["mode"] == "int8"


@pytest.mark.parametrize("family", ["ltx-2"])
def test_auto_keeps_bf16_where_the_dit_stays_resident_at_80(fake_runtime, monkeypatch, family):
    spy = _spoof(monkeypatch, tier_gib = 80)
    status = VideoBackend().load_pipeline(FAMILIES[family])
    assert _tier_code(spy.plans[-1]) == "dit"
    assert status["transformer_quant"] in (None, "off")
    assert not spy.quant


def test_explicit_fp8_resident_dit_beside_streamed_text_encoder(fake_runtime, monkeypatch):
    spy = _spoof(monkeypatch, tier_gib = 24)
    status = VideoBackend().load_pipeline(FAMILIES["wan2.2-ti2v-5b"], transformer_quant = "fp8")
    assert _tier_code(spy.plans[-1]) == "dit"
    assert status["transformer_quant"] == "fp8"
    assert spy.seeded == ["fp8"]
    assert not spy.quant


def test_explicit_fp8_runtime_quant_without_a_hosted_artifact(fake_runtime, monkeypatch):
    spy = _spoof(monkeypatch, tier_gib = 24)
    status = VideoBackend().load_pipeline(FAMILIES["hv15-480p"], transformer_quant = "fp8")
    assert _tier_code(spy.plans[-1]) == "dit"
    assert status["transformer_quant"] == "fp8"
    assert not spy.seeded
    assert spy.quant and not spy.quant[0].get("offload")


@pytest.mark.parametrize("family", ["wan2.2-ti2v-5b", "wan2.2-t2v-a14b"])
@pytest.mark.parametrize("tier_gib", [24, 48])
def test_auto_seeds_the_hosted_artifact_only_where_it_would_quantise(
    fake_runtime, monkeypatch, family, tier_gib
):
    spy = _spoof(monkeypatch, tier_gib = tier_gib)
    status = VideoBackend().load_pipeline(FAMILIES[family])
    tier, precision = EXPECTED[family][tier_gib]
    if precision == _BF:
        assert not spy.seeded and status["transformer_quant"] in (None, "off")
    elif precision == _AO:
        assert spy.seeded == ["int8"] and not spy.quant
        assert status["transformer_quant"] == "int8"


def test_explicit_int8_still_seeds_the_hosted_a14b_pair_where_bf16_fits(fake_runtime, monkeypatch):
    spy = _spoof(monkeypatch, tier_gib = 80)
    status = VideoBackend().load_pipeline(FAMILIES["wan2.2-t2v-a14b"], transformer_quant = "int8")
    assert status["transformer_quant"] == "int8"
    assert spy.seeded == ["int8"] and not spy.quant


@pytest.mark.parametrize(
    "host_gib, precision", [(32, _AO), (64, _AO), (72, _AO), (83, _BF), (128, _BF)]
)
def test_a14b_auto_at_80_keeps_the_hosted_int8_pair_where_dense_bf16_misses_host_ram(
    fake_runtime, monkeypatch, host_gib, precision
):
    """Auto keeps bf16 only if its dense load fits available host RAM, else INT8, to avoid an OOM kill."""
    import core.inference.diffusion_small_host as small_host

    spy = _spoof(monkeypatch, tier_gib = 80)
    monkeypatch.setattr(
        small_host, "host_ram_mib", lambda: (host_gib * GIB, host_gib * GIB - 4 * GIB)
    )
    status = VideoBackend().load_pipeline(FAMILIES["wan2.2-t2v-a14b"])
    assert _precision_code(spy, status) == precision
    if precision == _AO:
        assert spy.seeded == ["int8"] and _tier_code(spy.plans[-1]) == "none"
    else:
        assert not spy.seeded and _tier_code(spy.plans[-1]) == "dit"


def test_a14b_host_ram_check_opt_out_keeps_bf16(fake_runtime, monkeypatch):
    import core.inference.diffusion_small_host as small_host

    monkeypatch.setenv(small_host.HOST_RAM_CHECK_ENV, "0")
    spy = _spoof(monkeypatch, tier_gib = 80)
    monkeypatch.setattr(small_host, "host_ram_mib", lambda: (64 * GIB, 60 * GIB))
    status = VideoBackend().load_pipeline(FAMILIES["wan2.2-t2v-a14b"])
    assert _precision_code(spy, status) == _BF and not spy.seeded


def _streaming_supported(monkeypatch):
    """Pin what torchao / diffusers versions and host RAM would otherwise decide about streaming."""
    import core.inference.diffusion_memory as dm

    monkeypatch.setattr(dm, "torchao_scheme_streams", lambda scheme, **kw: True)
    monkeypatch.setattr(dm, "_torchao_stream_pinnable", lambda plan, reclaimable_host_mib = 0: True)


def test_explicit_fp8_refused_with_reason_when_the_dit_must_move(fake_runtime, monkeypatch):
    _streaming_supported(monkeypatch)
    monkeypatch.setenv("UNSLOTH_VIDEO_FP8_STREAM", "0")
    _spoof(monkeypatch, tier_gib = 16)
    with pytest.raises(RuntimeError, match = r"moves the DiT .*int8 runs torchao-free"):
        VideoBackend().load_pipeline(FAMILIES["wan2.2-ti2v-5b"], transformer_quant = "fp8")


def test_explicit_fp8_refused_where_the_card_has_no_fp8_gemm(fake_runtime, monkeypatch):
    _streaming_supported(monkeypatch)
    monkeypatch.setitem(SUPPORTED, (8, 0), {"int8"})
    _spoof(monkeypatch, tier_gib = 16, cap = (8, 0))
    with pytest.raises(RuntimeError):
        VideoBackend().load_pipeline(FAMILIES["wan2.2-ti2v-5b"], transformer_quant = "fp8")


def test_explicit_fp8_streams_the_hosted_torchao_dit_when_the_dit_must_move(
    fake_runtime, monkeypatch
):
    _streaming_supported(monkeypatch)
    spy = _spoof(monkeypatch, tier_gib = 16, cap = (8, 9))
    status = VideoBackend().load_pipeline(FAMILIES["wan2.2-ti2v-5b"], transformer_quant = "fp8")
    assert status["transformer_quant"] == "fp8"
    assert spy.seeded == ["fp8"]
    assert not spy.quant
    assert spy.plans[-1].offload_policy in ("group", "streaming")
    # Built on the host for block-by-block offload; on the card first it OOMed a 16 GiB budget.
    assert spy.seed_kw[0]["placement_device"] == "cpu"


def test_resident_fp8_seed_is_built_on_the_card(fake_runtime, monkeypatch):
    spy = _spoof(monkeypatch, tier_gib = 24)
    VideoBackend().load_pipeline(FAMILIES["wan2.2-ti2v-5b"], transformer_quant = "fp8")
    assert spy.seed_kw[0]["placement_device"] is None


def test_explicit_int8_under_streamed_dit_is_torchao_free(fake_runtime, monkeypatch):
    spy = _spoof(monkeypatch, tier_gib = 24)
    status = VideoBackend().load_pipeline(FAMILIES["ltx-2"], transformer_quant = "int8")
    assert _tier_code(spy.plans[-1]) == "both"
    assert status["transformer_quant"] == "int8"
    assert spy.quant[0] == {"mode": "int8", "offload": True, "act_int8": True}


def test_speed_off_keeps_bf16_under_offload(fake_runtime, monkeypatch):
    """speed_mode='off' is the bit-exact contract: no auto quant even where the DiT moves."""
    spy = _spoof(monkeypatch, tier_gib = 16)
    status = VideoBackend().load_pipeline(FAMILIES["wan2.2-ti2v-5b"], speed_mode = "off")
    assert status["transformer_quant"] in (None, "off")
    assert not spy.quant


def test_explicit_nvfp4_is_refused_on_the_wan_5b_that_failed_the_gate(fake_runtime, monkeypatch):
    monkeypatch.setenv("UNSLOTH_NVFP4_DIFFUSION", "1")
    spy = _spoof(monkeypatch, tier_gib = 32)
    with pytest.raises(RuntimeError, match = "measured deny list"):
        VideoBackend().load_pipeline(FAMILIES["wan2.2-ti2v-5b"], transformer_quant = "nvfp4")
    assert not spy.seeded


def _lift_wan5b_nvfp4_deny(monkeypatch):
    """Lift Wan 5B's nvfp4 deny in both the selection table and the profile the hosted list filters on."""
    import core.inference.diffusion_transformer_quant as tq
    from core.inference import video_families as vf

    deny = {k: v for k, v in tq._FAMILY_SCHEME_DENY.items() if k != "wan2.2-ti2v-5b"}
    monkeypatch.setattr(tq, "_FAMILY_SCHEME_DENY", deny)
    families = tuple(
        dataclasses.replace(fam, profile = dataclasses.replace(fam.profile, scheme_deny = frozenset()))
        if fam.name == "wan2.2-ti2v-5b"
        else fam
        for fam in vf._FAMILIES
    )
    monkeypatch.setattr(vf, "_FAMILIES", families)


def test_hosted_nvfp4_seeds_beside_streamed_text_encoder(fake_runtime, monkeypatch):
    monkeypatch.setenv("UNSLOTH_NVFP4_DIFFUSION", "1")
    _lift_wan5b_nvfp4_deny(monkeypatch)
    spy = _spoof(monkeypatch, tier_gib = 32)
    status = VideoBackend().load_pipeline(FAMILIES["wan2.2-ti2v-5b"], transformer_quant = "nvfp4")
    assert spy.seeded == ["nvfp4"]
    assert status["transformer_quant"] == "nvfp4"
    assert _tier_code(spy.plans[-1]) == "dit"


def test_hosted_nvfp4_refused_where_the_dit_must_stream(fake_runtime, monkeypatch):
    monkeypatch.setenv("UNSLOTH_NVFP4_DIFFUSION", "1")
    _lift_wan5b_nvfp4_deny(monkeypatch)
    spy = _spoof(monkeypatch, tier_gib = 16)
    with pytest.raises(RuntimeError, match = "moves the DiT"):
        VideoBackend().load_pipeline(FAMILIES["wan2.2-ti2v-5b"], transformer_quant = "nvfp4")
    assert not spy.seeded


def test_seed_stays_resident_counts_the_streamed_text_encoder(monkeypatch):
    torch = pytest.importorskip("torch")
    import core.inference.video as V
    from core.inference.diffusion_memory import DeviceMemory
    from core.inference.video_families import detect_video_family

    fam = detect_video_family(FAMILIES["wan2.2-ti2v-5b"])
    target = types.SimpleNamespace(
        device = "cuda", dtype = torch.bfloat16, supports_model_cpu_offload = True
    )

    def _at(gib):
        mem = DeviceMemory(
            backend = "cuda",
            device = "cuda",
            memory_kind = "discrete_vram",
            free_mib = gib * GIB - 600,
            total_mib = gib * GIB,
        )
        monkeypatch.setattr(V, "settled_snapshot_device_memory", lambda *a, **k: mem)
        return V._video_seed_stays_resident(
            fam,
            target = target,
            scheme = "nvfp4",
            memory_mode = None,
            text_encoder_quant = None,
            base_repo = FAMILIES["wan2.2-ti2v-5b"],
        )

    assert _at(32) is True
    assert _at(12) is False


def test_offload_tiers_rank_fastest_first():
    from core.inference.video import _video_plan_label, _video_plan_rank

    def _plan(
        policy,
        te = False,
        dit = True,
    ):
        return types.SimpleNamespace(
            offload_policy = policy, stream_text_encoders = te, stream_transformer = dit
        )

    whole = _plan("model")
    whole.estimates = {"whole_module_fits_mib": 20000}
    order = [
        _plan("none"),
        _plan("group", te = True, dit = False),
        whole,
        _plan("group"),
        _plan("group", te = True),
        _plan("model"),
        _plan("streaming"),
    ]
    assert [_video_plan_rank(p) for p in order] == [0, 1, 2, 3, 4, 5, 6]
    assert _video_plan_label(order[1]) == "denoiser resident, text encoders streamed"


@pytest.mark.parametrize(
    "state, expected",
    [
        (dict(transformer_quant = "int8", offload_policy = "model"), True),
        (dict(transformer_quant = "fp8", offload_policy = "group"), True),
        (dict(transformer_quant = "int8", offload_policy = "none"), False),
        (dict(transformer_quant = None, offload_policy = "model"), False),
        (dict(transformer_quant = "int8", offload_policy = "model", modular = True), False),
        (
            dict(
                transformer_quant = "int8",
                offload_policy = "model",
                modular = True,
                denoiser_streamed = True,
            ),
            True,
        ),
    ],
)
def test_render_grad_mode(state, expected):
    from core.inference.video import _render_under_no_grad

    modular = state.pop("modular", False)
    ns = types.SimpleNamespace(
        family = types.SimpleNamespace(modular_workflow = "t2v" if modular else None),
        denoiser_streamed = state.pop("denoiser_streamed", False),
        **state,
    )
    assert _render_under_no_grad(ns) is expected


def test_vram_floor_counts_what_each_tier_holds_at_once():
    torch = pytest.importorskip("torch")
    from core.inference.video import _video_offload_vram_floor_mib

    def _module(mib):
        module = torch.nn.Module()
        module.register_buffer("w", torch.zeros(mib * 1024 * 1024 // 2, dtype = torch.bfloat16))
        return module

    pipe = types.SimpleNamespace(
        components = {
            "transformer": _module(10),
            "transformer_2": _module(10),
            "text_encoder": _module(12),
            "vae": _module(3),
            "scheduler": object(),
        }
    )

    def _plan(
        policy,
        te = False,
        dit = True,
    ):
        return types.SimpleNamespace(
            offload_policy = policy, stream_text_encoders = te, stream_transformer = dit
        )

    assert _video_offload_vram_floor_mib(pipe, _plan("none")) is None
    assert _video_offload_vram_floor_mib(pipe, _plan("model")) == 12
    assert _video_offload_vram_floor_mib(pipe, _plan("group", te = True, dit = False)) == 35
    assert _video_offload_vram_floor_mib(pipe, _plan("group")) == 25
    assert _video_offload_vram_floor_mib(pipe, _plan("group", te = True)) == 15
    assert _video_offload_vram_floor_mib(pipe, _plan("streaming")) == 15


def test_vram_floor_adds_the_largest_onloaded_block_or_leaf():
    """Streamed tiers hold the unmatched group plus current and prefetched block or leaf on the device."""
    torch = pytest.importorskip("torch")
    from core.inference.video import _video_offload_vram_floor_mib

    def _linear(mib):
        return torch.nn.Linear(1024, mib * 512, bias = False).to(torch.bfloat16)

    dit = torch.nn.Module()
    dit.patch_embedding = _linear(1)
    dit.blocks = torch.nn.ModuleList([_linear(2) for _ in range(4)])
    encoder = torch.nn.Module()
    encoder.shared = torch.nn.Embedding(1024, 3 * 512).to(torch.bfloat16)
    encoder.layers = torch.nn.ModuleList([_linear(1) for _ in range(4)])
    vae = _linear(3)
    pipe = types.SimpleNamespace(
        components = {"transformer": dit, "text_encoder": encoder, "vae": vae}
    )

    def _plan(
        policy,
        backend,
        te = False,
        dit = True,
    ):
        return types.SimpleNamespace(
            offload_policy = policy,
            stream_text_encoders = te,
            stream_transformer = dit,
            device_memory = types.SimpleNamespace(backend = backend),
        )

    assert _video_offload_vram_floor_mib(pipe, _plan("group", "cuda")) == 15
    assert _video_offload_vram_floor_mib(pipe, _plan("group", "mps")) == 13
    assert _video_offload_vram_floor_mib(pipe, _plan("group", "cuda", te = True, dit = False)) == 16
    assert _video_offload_vram_floor_mib(pipe, _plan("streaming", "cuda")) == 8
    assert _video_offload_vram_floor_mib(pipe, _plan("streaming", "cpu")) == 6
    assert _video_offload_vram_floor_mib(pipe, _plan("group", "cuda"), phase = "decode") == 10
    assert _video_offload_vram_floor_mib(pipe, _plan("group", "cuda", te = True), phase = "decode") == 3
    assert _video_offload_vram_floor_mib(pipe, _plan("streaming", "cuda"), phase = "decode") == 3
    assert _video_offload_vram_floor_mib(pipe, _plan("model", "cuda"), phase = "decode") == 3


def test_shortfall_message_only_for_what_cannot_run():
    from core.inference.video import video_offload_shortfall_message

    assert (
        video_offload_shortfall_message(
            family = "wan2.2-t2v-a14b", floor_mib = 20000, available_mib = 24000, placement = "x"
        )
        is None
    )
    message = video_offload_shortfall_message(
        family = "wan2.2-t2v-a14b",
        floor_mib = 27300,
        available_mib = 24000,
        placement = "whole-module CPU offload",
        width = 1280,
        height = 720,
        frames = 81,
    )
    assert "wan2.2-t2v-a14b needs about" in message and "1280x720 at 81 frames" in message


def test_generate_requirement_grows_with_the_requested_clip():
    import re

    from core.inference.video import video_offload_shortfall_message

    def _required(width, height, frames):
        message = video_offload_shortfall_message(
            family = "wan2.2-ti2v-5b",
            floor_mib = 10000,
            available_mib = 0,
            placement = "x",
            width = width,
            height = height,
            frames = frames,
        )
        return float(re.search(r"needs about ([0-9.]+) GiB", message).group(1))

    base = _required(640, 480, 49)
    assert _required(1280, 480, 49) > base
    assert _required(640, 960, 49) > base
    assert _required(640, 480, 161) > base
    kwargs = dict(family = "f", floor_mib = 10000, available_mib = 12500, placement = "x")
    assert video_offload_shortfall_message(**kwargs, width = 256, height = 256, frames = 9) is None
    assert video_offload_shortfall_message(**kwargs, width = 1280, height = 720, frames = 121)


def test_the_refusal_names_only_what_then_fits():
    import re

    from core.inference.video import video_offload_shortfall_message

    # Wan 2.2 5B, 1280x704, beside 0.7 GB of other programs: the decode is what does not fit
    clip = dict(family = "wan2.2-ti2v-5b", placement = "x", width = 1280, height = 704)
    wan = dict(clip, floor_mib = 3386, decode_floor_mib = 1344, available_mib = 6970)
    message = video_offload_shortfall_message(**wan, frames = 121, shorter_frames = range(117, 0, -4))
    frames = int(re.search(r"clip shorter \(up to (\d+) frames\)", message).group(1))
    assert "precision" not in message
    assert video_offload_shortfall_message(**wan, frames = frames) is None
    assert video_offload_shortfall_message(**wan, frames = frames + 4) is not None

    # the weights are what does not fit: a lower precision helps, a shorter clip does not
    heavy = dict(clip, floor_mib = 9000, decode_floor_mib = 500, available_mib = 9500)
    message = video_offload_shortfall_message(**heavy, frames = 49, shorter_frames = range(45, 0, -4))
    assert "precision lower" in message and "clip shorter" not in message
    # neither does
    none = video_offload_shortfall_message(**dict(wan, available_mib = 1500), frames = 5)
    assert "precision" not in none and "clip shorter" not in none


def test_a_shorter_clip_is_judged_by_its_own_prices():
    from core.inference.video import video_offload_shortfall_message

    price = lambda n: dict(denoise_mib = 1000 + 14 * n, decode_mib = 600 + n)  # noqa: E731
    clip = dict(family = "ltx-2.5", placement = "x", width = 1280, height = 704)
    clip.update(floor_mib = 4000, decode_floor_mib = 1000, available_mib = 6500)
    message = video_offload_shortfall_message(
        **clip,
        **price(121),
        frames = 121,
        shorter_frames = range(113, 0, -8),
        shorter_prices = price,
    )
    assert "make the clip shorter (up to 105 frames)" in message
    assert video_offload_shortfall_message(**clip, **price(105), frames = 105) is None
    assert video_offload_shortfall_message(**clip, **price(113), frames = 113) is not None


def test_load_refuses_a_tier_whose_weights_cannot_fit(fake_runtime, monkeypatch):
    import core.inference.video as V

    spy = _spoof(monkeypatch, tier_gib = 24)
    monkeypatch.setattr(V, "_video_offload_vram_floor_mib", lambda pipe, plan, **k: 30000)
    with pytest.raises(RuntimeError, match = "needs about"):
        VideoBackend().load_pipeline(FAMILIES["wan2.2-t2v-a14b"])
    assert not spy.plans
    monkeypatch.setattr("utils.hardware.other_programs_bytes", lambda *_a: 16 * 1024**3)
    VideoBackend().load_pipeline(FAMILIES["wan2.2-t2v-a14b"])
    assert spy.plans


def test_load_reads_the_card_again_before_it_refuses(fake_runtime, monkeypatch):
    """Another program held the card when the load was planned and has left since."""
    import core.inference.video as V

    spy = _spoof(monkeypatch, tier_gib = 24)
    full = V.settled_snapshot_device_memory()
    busy = dataclasses.replace(full, free_mib = 3800)
    monkeypatch.setattr(V, "settled_snapshot_device_memory", lambda *a, **k: busy)
    monkeypatch.setattr(V, "_video_offload_vram_floor_mib", lambda pipe, plan, **k: 12000)
    now = [busy]
    monkeypatch.setattr(V, "snapshot_device_memory", lambda *a, **k: now[0])
    with pytest.raises(RuntimeError, match = "3.7 GiB is available"):
        VideoBackend().load_pipeline(FAMILIES["wan2.2-t2v-a14b"])
    assert not spy.plans
    now[0] = full
    VideoBackend().load_pipeline(FAMILIES["wan2.2-t2v-a14b"])
    assert spy.plans


def test_generate_refuses_below_the_offload_floor(fake_runtime, monkeypatch, tmp_path):
    backend = VideoBackend()
    _load_gguf(backend, tmp_path)
    torch = sys.modules["torch"]
    monkeypatch.setattr(
        torch,
        "device",
        lambda kind, index = None: types.SimpleNamespace(type = kind, index = index),
        raising = False,
    )
    free = {"bytes": 40 * 1024**3}
    monkeypatch.setattr(
        torch,
        "cuda",
        types.SimpleNamespace(
            is_available = lambda: False,
            mem_get_info = lambda device = None: (free["bytes"], 80 * 1024**3),
            memory_reserved = lambda device = None: 0,
        ),
    )
    backend._state = dataclasses.replace(
        backend._state, device = "cuda", offload_policy = "model", vram_floor_mib = 27300
    )
    backend.generate(prompt = "a sloth", width = 256, height = 256, num_frames = 9, fps = 8)
    free["bytes"] = 20 * 1024**3
    with pytest.raises(RuntimeError, match = "needs about"):
        backend.generate(prompt = "a sloth", width = 256, height = 256, num_frames = 9, fps = 8)
    with monkeypatch.context() as beside_a_game:
        beside_a_game.setattr("utils.hardware.other_programs_bytes", lambda *_a: 11 * 1024**3)
        backend.generate(prompt = "a sloth", width = 256, height = 256, num_frames = 9, fps = 8)
    free["bytes"] = 31 * 1024**3
    backend.generate(prompt = "a sloth", width = 256, height = 256, num_frames = 9, fps = 8)
    with pytest.raises(RuntimeError, match = "at 121 frames"):
        backend.generate(prompt = "a sloth", width = 1280, height = 720, num_frames = 121, fps = 8)


@pytest.fixture
def fraction(monkeypatch):
    from utils import vram_budget_settings

    state = {"value": vram_budget_settings.VRAM_FRACTION_DEFAULT}
    monkeypatch.setattr(vram_budget_settings, "get_vram_budget_fraction", lambda: state["value"])
    return state


def test_conventional_video_generate_guard_charges_the_reserve(
    fraction, fake_runtime, monkeypatch, tmp_path
):
    backend = VideoBackend()
    _load_gguf(backend, tmp_path)
    torch = sys.modules["torch"]
    monkeypatch.setattr(
        torch,
        "device",
        lambda kind, index = None: types.SimpleNamespace(type = kind, index = index),
        raising = False,
    )
    monkeypatch.setattr(
        torch,
        "cuda",
        types.SimpleNamespace(
            is_available = lambda: False,
            mem_get_info = lambda device = None: (40 * GIB << 20, 80 * GIB << 20),
            memory_reserved = lambda device = None: 0,
        ),
    )

    def _as_on_cuda():
        backend._state = dataclasses.replace(
            backend._state, device = "cuda", offload_policy = "model", vram_floor_mib = 27300
        )

    _as_on_cuda()
    backend.generate(prompt = "a sloth", width = 256, height = 256, num_frames = 9, fps = 8)
    fraction["value"] = 0.80  # 40 GIB free less a 16 GIB reserve cannot hold the 27.3 GIB floor
    backend.generate(prompt = "a sloth", width = 256, height = 256, num_frames = 9, fps = 8)
    _load_gguf(backend, tmp_path)
    _as_on_cuda()
    with pytest.raises(RuntimeError, match = "needs about"):
        backend.generate(prompt = "a sloth", width = 256, height = 256, num_frames = 9, fps = 8)


def test_video_load_refuses_a_tier_only_the_reserve_rules_out(fraction, fake_runtime, monkeypatch):
    import core.inference.video as V

    spy = _spoof(monkeypatch, tier_gib = 24)  # 24 GiB card, 600 MiB in use
    monkeypatch.setattr(V, "_video_offload_vram_floor_mib", lambda pipe, plan, **k: 18000)
    VideoBackend().load_pipeline(FAMILIES["wan2.2-t2v-a14b"])
    assert spy.plans
    spy.plans.clear()
    fraction["value"] = (
        0.70  # 7.2 GiB kept free: 16.2 GiB cannot hold 18000 MiB plus its activations
    )
    with pytest.raises(RuntimeError, match = "needs about"):
        VideoBackend().load_pipeline(FAMILIES["wan2.2-t2v-a14b"])
    assert not spy.plans


def test_quantise_stages_what_fits_on_the_card_and_unstages_it(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    import core.inference.video as V

    dit = torch.nn.Module()
    dit.blocks = torch.nn.ModuleList(
        [torch.nn.Linear(1024, 1024, bias = False).to(torch.bfloat16) for _ in range(4)]
    )
    dit.proj_out = torch.nn.Linear(1024, 64, bias = False).to(torch.bfloat16)
    block_bytes = 1024 * 1024 * 2
    target = types.SimpleNamespace(device = "cuda", torch_device = "cuda")
    free = (
        V.DEFAULT_BASE_OVERHEAD_MIB * 1024 * 1024
        + V._STAGE_LINEAR_WORKSPACE * block_bytes
        + 2 * block_bytes
        + 1
    )
    monkeypatch.setattr(
        "utils.hardware.trusted_mem_get_info", lambda d, module = None: (free, 10 * free)
    )
    staged = V._stage_denoiser_for_quant(dit, target)
    on_card = [m for m in staged if next(m.parameters()).is_cuda]
    assert len(on_card) == len(staged) >= 2
    assert all(next(b.parameters()).is_cuda for b in dit.blocks[:2])
    assert not next(dit.blocks[3].parameters()).is_cuda
    V._unstage_modules(staged)
    assert all(not p.is_cuda for p in dit.parameters())
    assert V._stage_denoiser_for_quant(dit, types.SimpleNamespace(device = "mps")) == []


def test_leaf_streaming_peak_keeps_an_enclosing_parent_group_onloaded():
    """A parent's own params stay onloaded across its descendant leaves, adding to the two-leaf window."""
    torch = pytest.importorskip("torch")
    from core.inference.video import _video_streamed_peak_bytes

    mib = 1 << 20

    def _linear(n):
        return torch.nn.Linear(1024, n * 512, bias = False).to(torch.bfloat16)

    root = torch.nn.Module()
    root.block = torch.nn.Module()
    root.block.table = torch.nn.Parameter(torch.zeros(mib // 2, dtype = torch.bfloat16))
    root.block.a = _linear(2)
    root.block.b = _linear(2)
    root.head = _linear(2)
    root.norm = torch.nn.LayerNorm(mib // 4, dtype = torch.bfloat16)

    def size(t):
        return t.numel() * t.element_size()

    assert _video_streamed_peak_bytes(root, "leaf_level", prefetch = True, size = size) == 5 * mib
    assert _video_streamed_peak_bytes(root, "leaf_level", prefetch = False, size = size) == 3 * mib


def test_decoded_clip_share_sits_beside_the_decode_floor_not_the_streamed_dit():
    import inspect
    import re

    import core.inference.video as V

    kwargs = dict(family = "f", floor_mib = 20000, placement = "x", width = 1280, height = 720, frames = 121)
    assert (
        V.video_offload_shortfall_message(**kwargs, available_mib = 23000, decode_floor_mib = 3000)
        is None
    )
    assert V.video_offload_shortfall_message(**kwargs, available_mib = 23000)
    big = dict(kwargs, floor_mib = 5000, width = 1920, height = 1080, frames = 241)
    message = V.video_offload_shortfall_message(**big, available_mib = 12000, decode_floor_mib = 4000)
    assert message and float(re.search(r"needs about ([0-9.]+) GiB", message).group(1)) > 20
    src = inspect.getsource(V)
    assert 'decode_floor_mib = getattr(state, "vram_decode_floor_mib", None)' in src
    assert 'phase = "decode"' in src


def test_leaf_streaming_peak_does_not_stack_sibling_branch_groups():
    """A sibling branch offloads its params before the next runs: only the enclosing chain stacks."""
    torch = pytest.importorskip("torch")
    from core.inference.video import _video_streamed_peak_bytes

    mib = 1 << 20

    def _branch():
        branch = torch.nn.Module()
        branch.table = torch.nn.Parameter(torch.zeros(mib // 2, dtype = torch.bfloat16))
        branch.leaf = torch.nn.Linear(1024, 2 * 512, bias = False).to(torch.bfloat16)
        return branch

    root = torch.nn.Module()
    root.first, root.second = _branch(), _branch()

    def size(t):
        return t.numel() * t.element_size()

    assert _video_streamed_peak_bytes(root, "leaf_level", prefetch = True, size = size) == 5 * mib


def test_applied_floor_is_recorded_even_when_lower_than_planned():
    import inspect

    import core.inference.video as V

    src = inspect.getsource(V)
    assert "raised = applied_floor is not None and applied_floor > vram_floor_mib" in src
    assert (
        "if applied_floor is not None:\n                    # record what landed even when lower"
        in src
    )


def test_whole_module_vae_phase_counts_only_the_decoded_clip_share():
    import dataclasses as dc

    import core.inference.video as V
    from core.inference.diffusion_memory import MEMORY_MODE_AUTO, OFFLOAD_GROUP, OFFLOAD_MODEL

    @dc.dataclass
    class _Plan:
        offload_policy: str = OFFLOAD_GROUP
        stream_transformer: bool = True
        stream_text_encoders: bool = False
        requested_mode: str = MEMORY_MODE_AUTO
        vae_tiling: bool = False
        vae_slicing: bool = False
        reasons: tuple = ()
        estimates: dict = dc.field(default_factory = lambda: {"safe_device_budget_mib": 17000})

    runtime = V.estimate_video_runtime_mib(width = 1280, height = 704, num_frames = 121)
    out = V._video_prefer_whole_module(
        _Plan(), denoiser_mib = 10000, text_encoder_mib = 6000, vae_mib = 8000, runtime_mib = runtime
    )
    assert out.offload_policy == OFFLOAD_MODEL
    assert out.estimates["whole_module_fits_mib"] == 10000 + V._VIDEO_DENOISE_ACTIVATION_MIB + 2048


def test_quantised_replan_prices_companions_like_the_split_it_passes():
    import inspect

    import core.inference.video as V

    src = inspect.getsource(V)
    assert "quant_mib = int((components[0] * factor + scaled_companions_gb) * mib_per_gb)" in src
    assert "quant_mib = int((components[0] * factor + companions_gb) * mib_per_gb)" not in src


def test_leaf_streaming_peak_counts_a_large_parent_group_once():
    """A parent's loose params are held once, not also counted as a second prefetch candidate."""
    torch = pytest.importorskip("torch")
    from core.inference.video import _video_streamed_peak_bytes

    mib = 1 << 20
    root = torch.nn.Module()
    root.parent = torch.nn.Module()
    root.parent.table = torch.nn.Parameter(torch.zeros(2 * mib, dtype = torch.bfloat16))
    root.parent.a = torch.nn.Linear(1024, 512, bias = False).to(torch.bfloat16)
    root.parent.b = torch.nn.Linear(1024, 512, bias = False).to(torch.bfloat16)

    def size(t):
        return t.numel() * t.element_size()

    assert _video_streamed_peak_bytes(root, "leaf_level", prefetch = True, size = size) == 6 * mib
    assert _video_streamed_peak_bytes(root, "leaf_level", prefetch = False, size = size) == 5 * mib


def test_applied_floor_counts_an_encoder_that_refused_leaf_offload():
    """_apply_group_offload keeps a refusing encoder resident under the same policy."""
    torch = pytest.importorskip("torch")
    import inspect

    import core.inference.video as V

    def _module(mib):
        module = torch.nn.Module()
        module.register_buffer("w", torch.zeros(mib * 1024 * 1024 // 2, dtype = torch.bfloat16))
        return module

    dit, encoder = _module(10), _module(12)
    dit._diffusers_hook = types.SimpleNamespace(hooks = {"group_offloading": object()})
    pipe = types.SimpleNamespace(
        components = {"transformer": dit, "text_encoder": encoder, "vae": _module(3)}
    )
    plan = types.SimpleNamespace(
        offload_policy = "group",
        stream_text_encoders = True,
        stream_transformer = True,
        device_memory = types.SimpleNamespace(backend = "cuda"),
    )
    assert V._video_offload_vram_floor_mib(pipe, plan) == 15
    assert V._video_offload_vram_floor_mib(pipe, plan, applied = True) == 25
    assert "_video_offload_vram_floor_mib(pipe, plan, applied = True)" in inspect.getsource(V)


def test_failed_staging_leaves_nothing_on_the_card(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    import core.inference.video as V

    class _Refuses(torch.nn.Linear):
        def to(self, *args, **kwargs):
            raise RuntimeError("CUDA out of memory")

    dit = torch.nn.Module()
    dit.blocks = torch.nn.ModuleList(
        [torch.nn.Linear(256, 256, bias = False).to(torch.bfloat16) for _ in range(2)]
        + [_Refuses(256, 256, bias = False)]
    )
    monkeypatch.setattr(
        "utils.hardware.trusted_mem_get_info", lambda d, module = None: (80 * 1024**3, 80 * 1024**3)
    )
    target = types.SimpleNamespace(device = "cuda", torch_device = "cuda")
    assert V._stage_denoiser_for_quant(dit, target) == []
    assert all(not p.is_cuda for p in dit.parameters())


def test_applied_floor_counts_a_dit_the_fallback_hooked():
    """A refusing encoder can make _apply_group_offload hook a DiT the plan kept resident."""
    torch = pytest.importorskip("torch")
    import core.inference.video as V

    def _linear(mib):
        return torch.nn.Linear(1024, mib * 512, bias = False).to(torch.bfloat16)

    dit = torch.nn.Module()
    dit.patch_embedding = _linear(1)
    dit.blocks = torch.nn.ModuleList([_linear(2) for _ in range(4)])
    dit.blocks[0]._diffusers_hook = types.SimpleNamespace(hooks = {"group_offloading": object()})
    encoder = torch.nn.Module()
    encoder.register_buffer("w", torch.zeros(12 * 1024 * 1024 // 2, dtype = torch.bfloat16))
    vae = torch.nn.Module()
    vae.register_buffer("w", torch.zeros(3 * 1024 * 1024 // 2, dtype = torch.bfloat16))
    pipe = types.SimpleNamespace(
        components = {"transformer": dit, "text_encoder": encoder, "vae": vae}
    )
    plan = types.SimpleNamespace(
        offload_policy = "group",
        stream_text_encoders = True,
        stream_transformer = False,
        device_memory = types.SimpleNamespace(backend = "cuda"),
    )
    assert V._video_offload_vram_floor_mib(pipe, plan, applied = True) == 20


def test_a_declined_quant_unstages_before_any_bf16_rollback():
    import inspect

    import core.inference.video as V
    assert "if staged and (video_offload or scheme is None):" in inspect.getsource(V)


def test_a_render_starts_only_after_the_background_pins_finish(fake_runtime, monkeypatch, tmp_path):
    """A render overlapping the post-load pinner slowed every later render, so it must wait."""
    import core.inference.diffusion_memory as mem

    backend = VideoBackend()
    _load_gguf(backend, tmp_path)
    pipe = backend._state.pipe
    order: list = []

    class _Pinner:
        module = None

        def start(self):
            order.append("start")

        def join(self, timeout = None):
            order.append("pinned")
            return True

        def stop(self, timeout = None):
            pass

    setattr(pipe, mem._PENDING_PINS_ATTR, [_Pinner()])
    monkeypatch.setattr(
        pipe, "scheduler", types.SimpleNamespace(step = lambda *a, **k: None), raising = False
    )
    original_call = type(pipe).__call__

    def _call(self, *args, **kwargs):
        order.append("render")
        return original_call(self, *args, **kwargs)

    monkeypatch.setattr(type(pipe), "__call__", _call)
    backend.generate(prompt = "a sloth", width = 256, height = 256, num_frames = 9, fps = 8)
    assert order[:3] == ["start", "pinned", "render"], order


def test_a_cancel_during_the_background_pin_wait_ends_the_render_promptly(
    fake_runtime, monkeypatch, tmp_path
):
    import re
    import threading
    import time

    import core.inference.diffusion_memory as mem
    from core.inference.video import VIDEO_CANCELLED_MSG

    backend = VideoBackend()
    _load_gguf(backend, tmp_path)
    pipe = backend._state.pipe
    rendered: list = []

    class _SlowPinner:
        module = None

        def start(self):
            pass

        def join(self, timeout = None):
            time.sleep(3.0 if timeout is None else timeout)
            return timeout is None

        def stop(self, timeout = None):
            pass

    setattr(pipe, mem._PENDING_PINS_ATTR, [_SlowPinner()])
    monkeypatch.setattr(
        pipe, "scheduler", types.SimpleNamespace(step = lambda *a, **k: None), raising = False
    )
    original_call = type(pipe).__call__

    def _call(self, *args, **kwargs):
        rendered.append(1)
        return original_call(self, *args, **kwargs)

    monkeypatch.setattr(type(pipe), "__call__", _call)
    cancel = threading.Event()
    threading.Timer(0.5, cancel.set).start()
    began = time.perf_counter()
    with pytest.raises(RuntimeError, match = re.escape(VIDEO_CANCELLED_MSG)):
        backend.generate(
            prompt = "a sloth", width = 256, height = 256, num_frames = 9, fps = 8, cancel_event = cancel
        )
    assert time.perf_counter() - began < 10
    assert not rendered


def test_refine_prices_the_denoise_phase_not_the_decoded_clip():
    """10000 MiB DiT at 17000 MiB stays whole-module; the LTX-2.5 Q4 DiT at 16 GiB streams."""
    import types

    import core.inference.video as V

    runtime = V.estimate_video_runtime_mib(width = 1280, height = 704, num_frames = 121)
    plan = types.SimpleNamespace(estimates = {"runtime_headroom_mib": runtime})
    headroom = V._video_denoise_phase_headroom_mib(plan)
    assert headroom == V._VIDEO_DENOISE_ACTIVATION_MIB + 2048 < runtime + 2048
    assert 10000 + headroom <= 17000
    assert 11642 + headroom > 13396
    assert V._video_denoise_phase_headroom_mib(types.SimpleNamespace(estimates = {})) == 2048
