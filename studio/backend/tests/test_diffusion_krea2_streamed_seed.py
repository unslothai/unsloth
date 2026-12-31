# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Krea 2 Turbo INT8 keeps blocks on the card from the first load on, not only once a picture was measured."""

from __future__ import annotations

import types

import pytest

import core.inference.diffusion_fast_load as fast_load
import core.inference.diffusion_memory as dm

DIT, ENCODER, VAE, WINDOW = 12_672, 4_116, 242, 2_662  # MiB, from a load on an RTX 3060


@pytest.fixture
def placed(monkeypatch):
    for env in (
        dm.MEASURED_ACTIVATION_ENV,
        dm.PARTIAL_RESIDENT_ENV,
        dm.STREAMED_RESIDENCY_ENV,
        dm.RESIDENT_DIT_ENV,
    ):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_LEARNED_PEAKS", "0")
    sizes = {
        "transformer": (DIT, "dit"),
        "text_encoder": (ENCODER, "text_encoder"),
        "vae": (VAE, "other"),
    }
    monkeypatch.setattr(dm, "_loaded_component_mib", lambda _p: dict(sizes))
    monkeypatch.setattr(dm, "_pipe_denoisers_hold_torchao", lambda _p: True)
    monkeypatch.setattr(dm, "_stream_window_mib", lambda _p: WINDOW)
    # a Windows test machine has its own limit
    monkeypatch.setattr(fast_load, "_commit_room_mib", lambda: 1_000_000)

    def place(
        card_mib,
        used_mib,
        family = "krea-2",
    ):
        memory = dm.DeviceMemory("cuda", "cuda", "discrete_vram", card_mib - used_mib, card_mib)
        plan = dm.plan_diffusion_memory(
            target = types.SimpleNamespace(supports_model_cpu_offload = True),
            device_memory = memory,
            runtime_headroom_mib = dm.estimate_image_runtime_mib(
                width = None, height = None, family = family
            ),
            requested_mode = None,
            model_dense_mib = DIT + ENCODER + VAE,
            companion_dense_mib = ENCODER + VAE,
            text_encoder_dense_mib = ENCODER,
        )
        if plan.offload_policy == dm.OFFLOAD_MODEL:
            plan = dm.torchao_streaming_plan(plan)
        assert plan.stream_transformer is not False
        new = dm.refine_plan_from_loaded_weights(
            types.SimpleNamespace(), plan, family = family, speed_mode = "default"
        )
        return new.resident_transformer_mib or 0, memory

    return place


@pytest.mark.parametrize("card, used, least", [(12_288, 1_000, 3_500), (16_376, 700, 7_500)])
def test_the_first_load_keeps_blocks_on_the_card(placed, card, used, least):
    resident, memory = placed(card, used)
    assert resident >= least
    # the worst measured picture, a whole prefetch window and 10% of the card still fit beside them
    assert resident + VAE + 3_063 + WINDOW + dm._resident_dit_slack_mib(memory) <= memory.free_mib


def test_a_24_gb_card_holds_the_whole_model(placed):
    assert placed(24_564, 900)[0] == DIT


def test_no_figure_for_uncompiled_or_16_bit_loads():
    assert dm.measured_image_runtime_mib("krea-2", "off") is None
    assert dm.measured_image_runtime_mib("krea-2", "off", dense_transformer_mib = 25_082) is None
    assert dm.measured_image_runtime_mib("krea-2", "default") == 3_584
