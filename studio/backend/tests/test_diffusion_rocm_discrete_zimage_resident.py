# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Z-Image-Turbo on a 16 GB discrete RDNA card with a 15 GiB host (RX 9060 XT, gfx1200), with the planner inputs its
load logged: the bf16 DiT streams from the cast cache, AUTO keeps the int8 DiT resident instead."""

from __future__ import annotations

import types

import pytest
import torch

import core.inference.diffusion as d
import core.inference.diffusion_layer_split_plan as lsp
import core.inference.diffusion_transformer_quant as tq
from core.inference.diffusion_auto_policy import estimate_dense_quant
from core.inference.diffusion_families import detect_family
from core.inference.diffusion_memory import (
    OFFLOAD_GROUP,
    DeviceMemory,
    plan_diffusion_memory,
    plan_keeps_transformer_resident,
)

# estimates={...} of the logged load (diffusion.loaded on the 9060 XT pod)
COMPANIONS = 7_820
TEXT_ENCODER = 7_629
BF16_MODEL = 19_571
RUNTIME_FLAT = 6_963
KILL_SWITCH = "UNSLOTH_ROCM_DISCRETE_AUTO_INT8"


def _fam():
    fam = detect_family("z-image", override = "z-image")
    assert fam is not None and fam.name == "z-image"
    return fam


def _card(
    free = 16_236,
    total = 16_304,
    kind = "discrete_vram",
):
    return DeviceMemory("rocm", "cuda", kind, free, total)


def _rocm_target():
    return types.SimpleNamespace(
        device = "cuda",
        backend = "rocm",
        vendor = "amd",
        dtype = torch.bfloat16,
        ordinal = 0,
        supports_model_cpu_offload = True,
    )


def _int8_model():
    return estimate_dense_quant(_fam(), "int8").steady_transformer_mib + COMPANIONS


def _act():
    return d._calibrated_activation(_fam(), _rocm_target())


def _plan(
    model,
    act = None,
    memory = None,
):
    return plan_diffusion_memory(
        target = _rocm_target(),
        device_memory = memory or _card(),
        model_dense_mib = model,
        companion_dense_mib = COMPANIONS,
        text_encoder_dense_mib = TEXT_ENCODER,
        runtime_headroom_mib = RUNTIME_FLAT,
        calibrated_activation = act,
    )


@pytest.fixture
def rocm(monkeypatch):
    monkeypatch.delenv(KILL_SWITCH, raising = False)
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: True)
    monkeypatch.setattr(tq, "is_stubbed", lambda name: False)
    monkeypatch.setattr(d, "sdpa_subquadratic_confirmed", lambda target, *a, **k: True)
    monkeypatch.setattr(lsp, "_rocm_card_unified", lambda ordinal: False)


def test_the_logged_load_streams_the_bf16_dit_with_or_without_the_measured_table(rocm):
    plan = _plan(BF16_MODEL)
    assert plan.estimates["safe_device_budget_mib"] == 14_188
    assert plan.offload_policy == OFFLOAD_GROUP and plan.stream_text_encoders
    assert not plan_keeps_transformer_resident(plan)
    # 11.7 GB of bf16 weights + the 2 GiB reserve leave no room for a 1024^2 render, even with the encoder streamed
    assert not plan_keeps_transformer_resident(_plan(BF16_MODEL, _act()))


def test_a_discrete_rocm_card_prices_z_image_with_the_measured_table(rocm):
    act = _act()
    assert act is not None
    assert act.headroom(False) < RUNTIME_FLAT


def test_the_int8_dit_stays_resident_only_with_the_measured_table(rocm):
    assert not plan_keeps_transformer_resident(_plan(_int8_model()))
    plan = _plan(_int8_model(), _act())
    assert plan_keeps_transformer_resident(plan)
    assert plan.stream_text_encoders


def _backend(monkeypatch, memory = None):
    backend = d.DiffusionBackend.__new__(d.DiffusionBackend)
    seen = []

    def plan_memory(target, single_file_path, base, fam, memory_mode, cpu_offload, **kw):
        seen.append(kw)
        return plan_diffusion_memory(
            target = target,
            device_memory = memory or _card(),
            model_dense_mib = kw["transformer_resident_override_mib"] + kw["companion_override_mib"],
            companion_dense_mib = kw["companion_override_mib"],
            text_encoder_dense_mib = kw["text_encoder_override_mib"],
            runtime_headroom_mib = RUNTIME_FLAT,
            requested_mode = memory_mode,
            explicit_offload = cpu_offload,
            calibrated_activation = d._calibrated_activation(fam, target),
        )

    monkeypatch.setattr(backend, "_plan_memory", plan_memory, raising = False)
    monkeypatch.setattr(
        d.DiffusionBackend,
        "_candidate_companion_overrides",
        staticmethod(
            lambda *a, **k: {
                "companion_override_mib": COMPANIONS,
                "text_encoder_override_mib": TEXT_ENCODER,
            }
        ),
    )
    return backend, seen


def _ask(
    backend,
    plan,
    target = None,
    kind = "pipeline",
):
    fam = _fam()
    return backend._rocm_discrete_auto_int8(
        plan,
        target or _rocm_target(),
        fam,
        fam.base_repo,
        None,
        False,
        single_file_path = None,
        kind = kind,
        repo_id = None,
    )


def test_auto_takes_int8_on_the_logged_9060xt_load(rocm, monkeypatch):
    backend, seen = _backend(monkeypatch)
    reason = _ask(backend, _plan(BF16_MODEL))
    assert reason is not None and "resident" in reason
    assert seen and seen[-1]["transformer_resident_override_mib"] == _int8_model() - COMPANIONS


@pytest.mark.parametrize(
    "free,total",
    [(24_400, 24_560), (32_000, 32_624)],  # 7900 XTX, R9700 / W6800
)
def test_roomy_rocm_cards_keep_bf16(rocm, monkeypatch, free, total):
    backend, seen = _backend(monkeypatch)
    for act in (None, _act()):
        big = _plan(BF16_MODEL, act, memory = _card(free = free, total = total))
        assert plan_keeps_transformer_resident(big)
        assert _ask(backend, big) is None
    assert not seen


def test_apus_nvidia_gguf_and_the_kill_switch_keep_bf16(rocm, monkeypatch):
    backend, seen = _backend(monkeypatch)
    streamed = _plan(BF16_MODEL)
    nvidia = types.SimpleNamespace(
        **{**vars(_rocm_target()), "backend": "cuda", "vendor": "nvidia"}
    )
    assert _ask(backend, streamed, target = nvidia) is None
    assert _ask(backend, streamed, kind = "gguf") is None
    assert not seen
    monkeypatch.setattr(lsp, "_rocm_card_unified", lambda ordinal: True)
    assert _ask(backend, streamed) is None
    assert d._calibrated_activation(_fam(), _rocm_target()) is None
    monkeypatch.setattr(lsp, "_rocm_card_unified", lambda ordinal: False)
    monkeypatch.setenv(KILL_SWITCH, "0")
    assert _ask(backend, streamed) is None
    assert d._calibrated_activation(_fam(), _rocm_target()) is None


def test_a_12gb_card_keeps_bf16_when_even_int8_streams(rocm, monkeypatch):
    small = _card(free = 12_200, total = 12_272)
    backend, _seen = _backend(monkeypatch, memory = small)
    assert _ask(backend, _plan(BF16_MODEL, memory = small)) is None


# The second process's learned placement lent 4446 MiB of encoder groups to the decode (learned decode peak 6054 MiB).
# Its decode check read 3858 MiB free + 1097 MiB cached, streamed the 2264 MiB shortfall, and the decode still ran out
# (with main's usable-cache sizing it streamed 2549 MiB and still ran out, then moved the int8 DiT to the host).
_LEND = (4_446, 6_054, 1024 * 1024, False)
_MIB = 1 << 20


def _decode_release(
    monkeypatch,
    rocm_torch,
    free_mib = 3_858,
    cached_mib = 1_097,
    env = None,
    encoder_mib = 4_446,
):
    import core.inference.diffusion_memory as dm

    asked = []
    monkeypatch.setattr(dm, "is_rocm_torch", lambda _torch: rocm_torch)
    monkeypatch.setattr(dm, "user_budget_reserve_bytes", lambda dev, total: 0)
    monkeypatch.setattr(dm, "_graph_held_cache_bytes", lambda index: 0)
    monkeypatch.setattr(dm, "_decode_usable_cache_bytes", lambda index: cached_mib * _MIB)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (free_mib * _MIB, 16_304 * _MIB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev: (10_798 + cached_mib) * _MIB)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev: 10_798 * _MIB)
    monkeypatch.setattr(
        dm,
        "release_resident_groups",
        lambda pipe, need, logger, **kw: asked.append(need) or (lambda: None),
    )
    if env is None:
        monkeypatch.delenv(dm.ROCM_DECODE_FULL_LEND_ENV, raising = False)
    else:
        monkeypatch.setenv(dm.ROCM_DECODE_FULL_LEND_ENV, env)
    groups = {}
    components = {"transformer": types.SimpleNamespace(_unsloth_resident_room = 6_000)}
    if encoder_mib:
        encoder = types.SimpleNamespace(_unsloth_resident_room = encoder_mib)
        components["text_encoder"] = encoder
        groups[id(encoder)] = [
            types.SimpleNamespace(
                _unsloth_resident = True, _unsloth_resident_bytes = encoder_mib * _MIB
            )
        ]
    monkeypatch.setattr(dm, "_offload_groups", lambda m: groups.get(id(m), []))
    pipe = types.SimpleNamespace(components = components, **{dm.DECODE_LEND_ATTR: _LEND})
    restore = dm.release_for_decode(pipe, width = 1024, height = 1024, device = "cuda:0")
    return restore, asked


def test_a_short_rocm_decode_streams_the_whole_lend(monkeypatch):
    restore, asked = _decode_release(monkeypatch, rocm_torch = True)
    assert restore is not None and asked == [_LEND[0]]


def test_nvidia_and_the_kill_switch_stream_only_the_shortfall(monkeypatch):
    _restore, asked = _decode_release(monkeypatch, rocm_torch = False)
    assert asked == [2_264]
    _restore, asked = _decode_release(monkeypatch, rocm_torch = True, env = "0")
    assert asked == [2_264]


def test_a_rocm_transformer_lend_streams_only_the_shortfall(monkeypatch):
    # no resident encoder: the lend is the resident DiT, which must not move whole every decode
    _restore, asked = _decode_release(monkeypatch, rocm_torch = True, encoder_mib = 0)
    assert asked == [2_264]
    _restore, asked = _decode_release(monkeypatch, rocm_torch = True, encoder_mib = 3_000)
    assert asked == [3_000]


def test_a_rocm_decode_with_room_streams_nothing(monkeypatch):
    restore, asked = _decode_release(monkeypatch, rocm_torch = True, free_mib = 9_000)
    assert restore is None and not asked
