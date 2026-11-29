# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Image request batching recheck: the card a verdict is read for, the configuration it was measured on, and the
seeded-size rule through the engine's OOM backoff and the race."""

from __future__ import annotations

import types

import pytest
import torch

from core.inference import diffusion_batch_quality as quality

G4 = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
L4 = "NVIDIA L4"


def _two_cards(monkeypatch):
    monkeypatch.setattr(quality, "_DEVICE_CLASS", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: [G4, L4][int(i)])


def _pipe(devices, execution = None):
    params = [types.SimpleNamespace(device = torch.device(d)) for d in devices]
    return types.SimpleNamespace(
        transformer = types.SimpleNamespace(parameters = lambda: iter(params)),
        _execution_device = execution,
    )


def test_a_host_first_weight_does_not_pick_the_current_card(monkeypatch):
    _two_cards(monkeypatch)
    assert quality.pipe_device_class(_pipe(["cpu", "cuda:1"])) == L4


def test_a_streamed_denoiser_reads_its_execution_device(monkeypatch):
    _two_cards(monkeypatch)
    assert quality.pipe_device_class(_pipe(["cpu", "cpu"], torch.device("cuda:1"))) == L4
    # Nothing on CUDA and no execution device: the current card, as before.
    assert quality.pipe_device_class(_pipe(["cpu"])) == G4


def _state(
    family,
    card,
    *,
    quant = None,
    memory_mode = "auto",
    gguf = None,
):
    return types.SimpleNamespace(
        family = types.SimpleNamespace(name = family),
        device_name = card,
        transformer_quant = quant,
        memory_mode = memory_mode,
        gguf_filename = gguf,
        pipe = None,
    )


@pytest.fixture
def no_local_verdicts(monkeypatch, tmp_path):
    monkeypatch.setattr(quality, "_file", lambda: tmp_path / quality.FILE_NAME)


def test_the_anima_bf16_verdict_does_not_admit_streamed_int8(no_local_verdicts):
    measured = _state("anima", G4)
    assert quality.quality_ok(measured, "eager") and quality.any_quality_ok(measured)
    for other in (
        _state("anima", G4, quant = "int8", memory_mode = "low_vram"),
        _state("anima", G4, quant = "int8"),
        _state("anima", G4, memory_mode = "low_vram"),
    ):
        assert not quality.quality_ok(other, "eager")
        assert not quality.any_quality_ok(other)
        held = quality.gate({"promoted": True, "path": "eager"}, other)
        assert held["promoted"] is False and "no G2c verdict" in held["quality_gate"]


@pytest.mark.parametrize(
    "family, card, path, quant, memory_mode",
    [
        ("flux.3-klein", G4, "eager", "int8", "low_vram"),
        ("flux.3-klein", G4, "graph", "int8", "low_vram"),
        ("flux.3-klein", "NVIDIA A100-SXM4-40GB", "eager", "int8", "auto"),
        ("flux.3-klein", L4, "eager", "int8", "auto"),
        ("anima", "NVIDIA A100-SXM4-40GB", "eager", None, "auto"),
        ("anima", G4, "graph", None, "auto"),
        ("sdxl", L4, "eager", None, "low_vram"),
    ],
)
def test_each_shipped_verdict_still_admits_the_load_it_was_measured_on(
    no_local_verdicts, family, card, path, quant, memory_mode
):
    measured = _state(family, card, quant = quant, memory_mode = memory_mode)
    assert quality.quality_ok(measured, path)
    flipped = _state(family, card, quant = None if quant else "int8", memory_mode = memory_mode)
    assert not quality.quality_ok(flipped, path)


def test_the_sdxl_seeded_allowance_holds_only_for_its_load(no_local_verdicts):
    assert quality.seeded_quality_ok(_state("sdxl", L4, memory_mode = "low_vram"), "eager")
    assert not quality.seeded_quality_ok(_state("sdxl", L4, memory_mode = "auto"), "eager")
    assert not quality.seeded_quality_ok(
        _state("sdxl", L4, quant = "fp8", memory_mode = "low_vram"), "eager"
    )


def test_anima_row_fusion_reads_the_serving_load(monkeypatch, no_local_verdicts):
    from core.inference import diffusion_minimax_h3_image_batch_race as h3_race

    monkeypatch.setattr(quality, "pipe_device_class", lambda pipe: G4)
    denoiser = object()
    pipe = types.SimpleNamespace(transformer = denoiser)
    backend = types.SimpleNamespace(_state = None)
    monkeypatch.setattr(h3_race, "_BACKENDS", [backend])
    backend._state = types.SimpleNamespace(
        pipe = pipe, transformer_quant = None, memory_mode = "auto", gguf_filename = None
    )
    assert quality.family_card_ok("anima", pipe)
    # A workflow pipe sharing the denoiser reads the same load.
    assert quality.family_card_ok("anima", types.SimpleNamespace(transformer = denoiser))
    backend._state.transformer_quant = "int8"
    assert not quality.family_card_ok("anima", pipe)
    # A pipe no loaded state holds cannot prove its load.
    assert not quality.family_card_ok("anima", types.SimpleNamespace(transformer = object()))


def _h3_state(**over):
    pipe = types.SimpleNamespace(transformer = None)
    base = dict(
        family = types.SimpleNamespace(name = "minimax-h3-image"),
        pipe = pipe,
        repo_id = "MiniMaxAI/H3-Image",
        transformer_quant = "int8",
        text_encoder_quant = "int8",
        int8_policy = None,
        offload_policy = "none",
        cuda_graphs = (),
        speed_optims = (),
    )
    base.update(over)
    return types.SimpleNamespace(**base)


def test_the_race_key_separates_baked_loras_encoder_precision_and_int8_attention():
    from core.inference import diffusion_batch_race as race
    from core.inference.diffusion_int8_attention import Int8Policy

    state = _h3_state()
    key = race.load_key(state)
    assert race.load_key(_h3_state()) == key
    assert race.load_key(_h3_state(text_encoder_quant = None)) != key
    assert race.load_key(_h3_state(int8_policy = Int8Policy(request = "off"))) != key
    assert race.load_key(_h3_state(int8_policy = Int8Policy(request = "on"))) != race.load_key(
        _h3_state(int8_policy = Int8Policy(request = "off"))
    )
    baked = _h3_state()
    baked.pipe._unsloth_loras = (("adapted", "adapted.safetensors", 0.8),)
    baked.pipe._unsloth_loras_baked = True
    assert race.load_key(baked) != key


def test_an_h3_verdict_never_serves_a_load_with_active_adapters(monkeypatch):
    from core.inference import diffusion_minimax_h3_image_batch_race as h3r

    state = _h3_state()
    serving = {"promoted": True, "engaged": True, "rows_exact": True, "solo_exact": True}
    monkeypatch.setattr(h3r, "state_of", lambda pipe: state)
    monkeypatch.setattr(h3r, "lookup", lambda *a: dict(serving))
    assert h3r.measured_size(state.pipe, 1024, 1024, 20, 3) == 3
    state.pipe._unsloth_loras = (("adapted", "adapted.safetensors", 0.8),)
    assert h3r.measured_size(state.pipe, 1024, 1024, 20, 3) is None
    # Attached at zero weight: no adapter runs, the adapter-free verdict holds.
    state.pipe._unsloth_loras = (("adapted", "adapted.safetensors", 0.0),)
    assert h3r.measured_size(state.pipe, 1024, 1024, 20, 3) == 3
