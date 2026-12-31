# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Krea 2 Turbo INT8 keeps blocks on the card from the first load on, not only once a picture was measured."""

from __future__ import annotations

import types

import pytest

import core.inference.diffusion_fast_load as fast_load
import core.inference.diffusion_memory as dm

DIT, ENCODER, VAE, WINDOW = 12_672, 4_116, 242, 2_662  # MiB, from a load on an RTX 3060

REAL_COMMIT_ROOM = fast_load._commit_room_mib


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


RAM_16, RAM_32 = 15_900, 32_500  # MiB of RAM in a PC sold with 16 and 32 GB
PROGRAMS = 6_500  # Windows, a browser and Studio's server
FILES = DIT + ENCODER  # the mapped model files, which Windows counts like a copy


def _windows(
    monkeypatch,
    ram,
    pagefile,
    growth = 0,
    held = PROGRAMS + FILES,
    free_ram = None,
):
    from core.inference import llama_cpp
    from utils import host_memory

    limit = ram + pagefile
    free = max(0, limit - held)
    monkeypatch.setattr(dm.sys, "platform", "win32")
    monkeypatch.setattr(fast_load, "_commit_room_mib", REAL_COMMIT_ROOM)
    monkeypatch.setattr(host_memory, "windows_commit_mib", lambda: (free, limit))
    monkeypatch.setattr(
        llama_cpp, "_windows_pagefile_state", lambda: types.SimpleNamespace(growth_mib = growth)
    )
    # what the encoder may page-lock: free RAM, never more than the limit still allows
    lockable = max(0, min(free, ram - PROGRAMS if free_ram is None else free_ram) - 4_096)
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda *a, **k: lockable)


@pytest.mark.parametrize(
    "ram, pagefile, growth, held, stays",
    [
        (RAM_16, 4_096, 0, PROGRAMS + FILES, False),
        (RAM_16, 4_096, 0, PROGRAMS, False),  # even if the files did not count
        (
            RAM_16,
            8_192,
            3 * RAM_16 - 8_192,
            PROGRAMS + FILES,
            True,
        ),  # Windows manages the page file
        (
            RAM_16,
            8_192,
            2_048,
            PROGRAMS + FILES,
            False,
        ),  # it manages it, but the drive is nearly full
        (RAM_32, 4_096, 0, PROGRAMS + FILES, False),
        (RAM_32, 4_096, 0, PROGRAMS, True),
        (RAM_32, 4_864, 3 * RAM_32 - 4_864, PROGRAMS + FILES, True),
    ],
)
def test_windows_keeps_blocks_on_the_card_only_if_ram_plus_page_file_back_them(
    placed, monkeypatch, ram, pagefile, growth, held, stays
):
    before = placed(12_288, 1_000)[0]
    assert before >= 3_500
    _windows(monkeypatch, ram, pagefile, growth, held)
    assert placed(12_288, 1_000)[0] == (before if stays else 0)


def test_windows_keeps_no_block_when_the_limit_cannot_be_read(placed, monkeypatch):
    from utils import host_memory

    _windows(monkeypatch, RAM_32, 60_000)
    assert placed(12_288, 1_000)[0] > 0
    monkeypatch.setattr(host_memory, "windows_commit_mib", lambda: None)
    assert placed(12_288, 1_000)[0] == 0


def test_what_the_blocks_need_is_there_to_the_last_mib(placed, monkeypatch):
    resident, _memory = placed(12_288, 1_000)
    # card: blocks, VAE, a picture, the window; RAM: the encoder's lock and a window of copies
    need = resident + VAE + 3_584 + WINDOW + ENCODER + WINDOW + dm._COMMIT_SPARE_MIB
    _windows(monkeypatch, need, 0, held = 0, free_ram = 30_000)
    assert placed(12_288, 1_000)[0] == resident
    _windows(monkeypatch, need - 1, 0, held = 0, free_ram = 30_000)
    assert placed(12_288, 1_000)[0] == 0


def test_the_check_has_a_switch_and_leaves_other_families_and_systems_alone(placed, monkeypatch):
    _windows(monkeypatch, RAM_16, 0)
    monkeypatch.setenv(dm.WINDOWS_COMMIT_BLOCKS_ENV, "0")
    assert placed(12_288, 1_000)[0] > 0
    monkeypatch.delenv(dm.WINDOWS_COMMIT_BLOCKS_ENV)
    assert placed(12_288, 1_000)[0] == 0
    assert placed(12_288, 1_000, "z-image")[0] > 0
    monkeypatch.setattr(dm.sys, "platform", "linux")
    assert placed(12_288, 1_000)[0] > 0
