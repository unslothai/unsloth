# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""FLUX.3 Klein on a 16 GB discrete RDNA card (RX 9060 XT, gfx1200): the bf16 DiT streamed at 365 s/step while the
card held 4.3 GB. The planner inputs below are the ones that load logged."""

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

# diffusion.loaded estimates of the 9060 XT load (bf16 DiT, int8 text encoder priced dense, 1024^2 flat headroom).
COMPANIONS = 8_678
TEXT_ENCODER = 8_487
BF16_MODEL = 19_264
RUNTIME_FLAT = 8_192
KILL_SWITCH = "UNSLOTH_ROCM_DISCRETE_AUTO_INT8"
KLEIN = ("flux.3-klein", "flux.3-klein-base")


def get_family(name):
    fam = detect_family(name, override = name)
    assert fam is not None and fam.name == name
    return fam


def _card(
    free = 16_236,
    total = 16_304,
    kind = "discrete_vram",
):
    return DeviceMemory("rocm", "cuda", kind, free, total)


def _rocm_target(ordinal = 0):
    return types.SimpleNamespace(
        device = "cuda",
        backend = "rocm",
        vendor = "amd",
        dtype = torch.bfloat16,
        ordinal = ordinal,
        supports_model_cpu_offload = True,
    )


def _int8_model(family = "flux.3-klein"):
    return estimate_dense_quant(get_family(family), "int8").steady_transformer_mib + COMPANIONS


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


def test_the_logged_9060xt_load_streams_the_bf16_transformer():
    plan = _plan(BF16_MODEL)
    assert plan.estimates["safe_device_budget_mib"] == 14_188
    assert plan.offload_policy == OFFLOAD_GROUP
    assert not plan_keeps_transformer_resident(plan)


@pytest.mark.parametrize("family", KLEIN)
def test_a_discrete_rocm_card_takes_the_measured_klein_table(rocm, family):
    act = d._calibrated_activation(types.SimpleNamespace(name = family), _rocm_target())
    assert act is not None
    assert act.headroom(False) < RUNTIME_FLAT


def test_the_measured_table_alone_still_streams_bf16_but_keeps_int8_resident(rocm):
    act = d._calibrated_activation(types.SimpleNamespace(name = "flux.3-klein"), _rocm_target())
    assert not plan_keeps_transformer_resident(_plan(BF16_MODEL, act))
    int8 = _plan(_int8_model(), act)
    assert plan_keeps_transformer_resident(int8)
    # the flat 8 GiB estimate streams even the int8 DiT
    assert not plan_keeps_transformer_resident(_plan(_int8_model()))


def test_an_apu_unreadable_card_other_families_and_the_kill_switch_keep_the_flat_estimate(
    rocm, monkeypatch
):
    klein = types.SimpleNamespace(name = "flux.3-klein")
    assert d._calibrated_activation(types.SimpleNamespace(name = "z-image"), _rocm_target()) is None
    for unified in (True, None):
        monkeypatch.setattr(lsp, "_rocm_card_unified", lambda ordinal, u = unified: u)
        assert d._calibrated_activation(klein, _rocm_target()) is None
    monkeypatch.setattr(lsp, "_rocm_card_unified", lambda ordinal: False)
    monkeypatch.setenv(KILL_SWITCH, "0")
    assert d._calibrated_activation(klein, _rocm_target()) is None
    monkeypatch.delenv(KILL_SWITCH)
    # NVIDIA stays as it was; an unconfirmed SDPA kernel still keeps the flat estimate on ROCm
    nvidia = types.SimpleNamespace(backend = "cuda", vendor = "nvidia")
    assert d._calibrated_activation(klein, nvidia) is not None
    monkeypatch.setattr(d, "sdpa_subquadratic_confirmed", lambda target, *a, **k: False)
    assert d._calibrated_activation(klein, _rocm_target()) is None


def _backend(monkeypatch):
    backend = d.DiffusionBackend.__new__(d.DiffusionBackend)
    seen = []

    def plan_memory(target, single_file_path, base, fam, memory_mode, cpu_offload, **kw):
        seen.append(kw)
        return plan_diffusion_memory(
            target = target,
            device_memory = _card(),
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
    family = "flux.3-klein",
    kind = "pipeline",
):
    return backend._rocm_discrete_auto_int8(
        plan,
        target or _rocm_target(),
        get_family(family),
        get_family(family).base_repo,
        None,
        False,
        single_file_path = None,
        kind = kind,
        repo_id = None,
    )


@pytest.mark.parametrize("family", KLEIN)
def test_auto_takes_int8_when_it_turns_the_streamed_bf16_dit_resident(rocm, monkeypatch, family):
    backend, seen = _backend(monkeypatch)
    act = d._calibrated_activation(types.SimpleNamespace(name = family), _rocm_target())
    reason = _ask(backend, _plan(BF16_MODEL, act), family = family)
    assert reason is not None and "resident" in reason
    assert (
        seen and seen[-1]["transformer_resident_override_mib"] == _int8_model(family) - COMPANIONS
    )


def test_auto_keeps_bf16_everywhere_else(rocm, monkeypatch):
    backend, seen = _backend(monkeypatch)
    streamed = _plan(BF16_MODEL)
    # a plan already holding the bf16 DiT (a 32 GB card)
    big = plan_diffusion_memory(
        target = _rocm_target(),
        device_memory = _card(free = 32_000, total = 32_624),
        model_dense_mib = BF16_MODEL,
        companion_dense_mib = COMPANIONS,
        text_encoder_dense_mib = TEXT_ENCODER,
        runtime_headroom_mib = RUNTIME_FLAT,
    )
    assert plan_keeps_transformer_resident(big)
    assert _ask(backend, big) is None
    # GGUF picks, unmeasured families, NVIDIA targets
    assert _ask(backend, streamed, kind = "gguf") is None
    assert _ask(backend, streamed, family = "qwen-image-2.1") is None
    nvidia = types.SimpleNamespace(
        **{**vars(_rocm_target()), "backend": "cuda", "vendor": "nvidia"}
    )
    assert _ask(backend, streamed, target = nvidia) is None
    assert not seen  # none of those paid for a re-plan
    # an APU
    monkeypatch.setattr(lsp, "_rocm_card_unified", lambda ordinal: True)
    assert _ask(backend, streamed) is None
    monkeypatch.setattr(lsp, "_rocm_card_unified", lambda ordinal: False)
    # the kill switch
    monkeypatch.setenv(KILL_SWITCH, "0")
    assert _ask(backend, streamed) is None
    monkeypatch.delenv(KILL_SWITCH)
    # a card too small for even the int8 DiT keeps bf16
    tiny = DeviceMemory("rocm", "cuda", "discrete_vram", 8_000, 8_176)
    monkeypatch.setattr(
        backend,
        "_plan_memory",
        lambda *a, **kw: plan_diffusion_memory(
            target = _rocm_target(),
            device_memory = tiny,
            model_dense_mib = kw["transformer_resident_override_mib"] + kw["companion_override_mib"],
            companion_dense_mib = COMPANIONS,
            text_encoder_dense_mib = TEXT_ENCODER,
            runtime_headroom_mib = RUNTIME_FLAT,
            calibrated_activation = d._calibrated_activation(
                get_family("flux.3-klein"), _rocm_target()
            ),
        ),
    )
    assert _ask(backend, streamed) is None


def test_the_native_int8_gate_still_applies(rocm, monkeypatch):
    backend, _seen = _backend(monkeypatch)
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: False)
    assert _ask(backend, _plan(BF16_MODEL)) is None


# Qwen-Image-2.1-Turbo on the same 16 GB card: AUTO picks int8 W8A8 on RDNA resident-only, and the int8 replan priced with
# the flat estimate still streamed, so the load fell back to streaming the 13.7 GB bf16 DiT. Sizes from the R9700 load
# (int8 W8A8 DiT 7448 MiB steady, companions 10680 MiB, encoder 9345 MiB, flat 1024^2 headroom 6963 MiB).
QWEN_INT8 = dict(
    model_dense_mib = 7_448 + 10_680, companion_dense_mib = 10_680, text_encoder_dense_mib = 9_345
)


def _qwen_plan(act):
    return plan_diffusion_memory(
        target = _rocm_target(),
        device_memory = _card(),
        runtime_headroom_mib = 6_963,
        calibrated_activation = act,
        **QWEN_INT8,
    )


def test_qwen_int8_on_16gb_rdna_stays_resident_with_the_measured_table(rocm):
    import core.inference.diffusion_memory as dm

    assert not plan_keeps_transformer_resident(_qwen_plan(None))
    qwen = types.SimpleNamespace(name = "qwen-image-2.1")
    seen = []

    @d._plans_at_requested_speed
    def load(**kwargs):
        seen.append(d._calibrated_activation(qwen, _rocm_target()))

    load()  # Speed unset: the default tier
    act = seen.pop()
    assert act == dm.calibrated_image_activation("qwen-image-2.1", max_speed = False)
    plan = _qwen_plan(act)
    assert plan_keeps_transformer_resident(plan)
    assert plan.stream_text_encoders and plan.vae_tiling
    # the max tier's 2048^2 denoise does not fit beside the int8 DiT on 16 GB: it keeps streaming, as before
    assert not plan_keeps_transformer_resident(
        _qwen_plan(dm.calibrated_image_activation("qwen-image-2.1", max_speed = True))
    )


def test_qwen_never_takes_the_klein_auto_int8_rule(rocm, monkeypatch):
    backend, seen = _backend(monkeypatch)
    assert _ask(backend, _plan(BF16_MODEL), family = "qwen-image-2.1") is None
    assert not seen
