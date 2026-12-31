# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
    assert not plan_keeps_transformer_resident(_plan(_int8_model()))


def test_an_apu_unreadable_card_other_families_and_the_kill_switch_keep_the_flat_estimate(
    rocm, monkeypatch
):
    klein = types.SimpleNamespace(name = "flux.3-klein")
    assert d._calibrated_activation(types.SimpleNamespace(name = "flux.1"), _rocm_target()) is None
    for unified in (True, None):
        monkeypatch.setattr(lsp, "_rocm_card_unified", lambda ordinal, u = unified: u)
        assert d._calibrated_activation(klein, _rocm_target()) is None
    monkeypatch.setattr(lsp, "_rocm_card_unified", lambda ordinal: False)
    monkeypatch.setenv(KILL_SWITCH, "0")
    assert d._calibrated_activation(klein, _rocm_target()) is None
    monkeypatch.delenv(KILL_SWITCH)
    nvidia = types.SimpleNamespace(backend = "cuda", vendor = "nvidia")
    assert d._calibrated_activation(klein, nvidia) is not None
    # An unconfirmed SDPA kernel keeps the flat estimate on ROCm.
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
    assert _ask(backend, streamed, kind = "gguf") is None
    assert _ask(backend, streamed, family = "qwen-image-2.1") is None
    nvidia = types.SimpleNamespace(
        **{**vars(_rocm_target()), "backend": "cuda", "vendor": "nvidia"}
    )
    assert _ask(backend, streamed, target = nvidia) is None
    assert not seen
    monkeypatch.setattr(lsp, "_rocm_card_unified", lambda ordinal: True)
    assert _ask(backend, streamed) is None
    monkeypatch.setattr(lsp, "_rocm_card_unified", lambda ordinal: False)
    monkeypatch.setenv(KILL_SWITCH, "0")
    assert _ask(backend, streamed) is None
    monkeypatch.delenv(KILL_SWITCH)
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
    # INT8 streams on this card: only where the RAM can page-lock it.
    for lockable, streams in ((4_000, False), (16_000, True)):
        monkeypatch.setattr(d.diffusion_memory, "_pin_budget_mib", lambda *a, mib = lockable: mib)
        assert (_ask(backend, streamed) is not None) is streams, lockable
    monkeypatch.setenv("UNSLOTH_ROCM_DISCRETE_STREAMED_INT8", "0")
    assert _ask(backend, streamed) is None


def test_the_native_int8_gate_still_applies(rocm, monkeypatch):
    backend, _seen = _backend(monkeypatch)
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: False)
    assert _ask(backend, _plan(BF16_MODEL)) is None


# Sizes from the R9700 Qwen-Image-2.1-Turbo load.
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
    # The max tier's 2048^2 denoise does not fit beside the int8 DiT on 16 GB.
    assert not plan_keeps_transformer_resident(
        _qwen_plan(dm.calibrated_image_activation("qwen-image-2.1", max_speed = True))
    )


def test_qwen_never_takes_the_klein_auto_int8_rule(rocm, monkeypatch):
    backend, seen = _backend(monkeypatch)
    assert _ask(backend, _plan(BF16_MODEL), family = "qwen-image-2.1") is None
    assert not seen


def _load_pipeline_tests():
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(d))
    return [node for node in ast.walk(tree) if isinstance(node, ast.If)], ast


def _names_in(node, ast):
    return {ast.unparse(c) for c in ast.walk(node) if isinstance(c, ast.Compare)} | {
        ast.unparse(c) for c in ast.walk(node) if isinstance(c, ast.UnaryOp)
    }


def test_a_declined_auto_rocm_int8_loads_bf16_instead_of_refusing():
    # Refusals that spare the Turing AUTO pick must spare this one, else a failed int8 build refuses the load.
    ifs, ast = _load_pipeline_tests()
    refusals = [
        n
        for n in ifs
        if {"transformer_quant_pinned is not None", "turing_auto_int8 is None"}
        <= _names_in(n.test, ast)
    ]
    assert len(refusals) >= 2
    for node in refusals:
        assert "rocm_discrete_auto_int8 is None" in _names_in(node.test, ast), ast.unparse(
            node.test
        )


def test_auto_rocm_int8_reverts_to_bf16_when_the_loaded_replan_streams():
    ifs, ast = _load_pipeline_tests()
    reverts = [
        n
        for n in ifs
        if {"rocm_discrete_auto_int8 is not None", "not keeps_resident"} <= _names_in(n.test, ast)
    ]
    assert len(reverts) == 1
    body = "\n".join(ast.unparse(s) for s in reverts[0].body)
    assert (
        "native_scheme = None" in body and "plan = bf16_plan" in body and "inplace_decline" in body
    )
    # The pick stays set so the refusal still reads this as AUTO's choice.
    assert "rocm_discrete_auto_int8 = None" not in body
