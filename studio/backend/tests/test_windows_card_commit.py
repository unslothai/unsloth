# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows charges the memory of the card to RAM plus page file: picture models keep no more on the card than that."""

from __future__ import annotations

import contextlib
import gc
import types

import pytest

import core.inference.diffusion_fast_load as fast_load
import core.inference.diffusion_memory as dm
import core.inference.windows_card_limit as windows_card_limit

with contextlib.suppress(ImportError):
    import torch  # noqa: F401 -- its first import fails while a test names another system

VAE = 170
# family -> image model, text encoder, prefetch window in MiB, from logged INT8 loads
MODELS = {
    "flux.2-klein": (3_887, 5_940, 702),
    "z-image": (6_000, 7_480, 545),
    "flux.3-klein": (6_144, 3_826, 702),
    "qwen-image-2.1": (6_922, 8_917, 624),
    "krea-2": (12_487, 4_116, 2_662),
    "qwen-image": (13_024, 7_269, 649),
}
CARDS = {8: 8_188, 12: 12_288, 16: 16_376, 24: 24_564}


class Pipe:
    _unsloth_phase_seeds = True


@pytest.fixture
def place(monkeypatch):
    for env in (
        dm.MEASURED_ACTIVATION_ENV,
        dm.PARTIAL_RESIDENT_ENV,
        dm.STREAMED_RESIDENCY_ENV,
        dm.RESIDENT_DIT_ENV,
        dm.WINDOWS_COMMIT_BLOCKS_ENV,
    ):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_LEARNED_PEAKS", "0")
    monkeypatch.setattr(dm, "_pipe_denoisers_hold_torchao", lambda _p: True)
    monkeypatch.setattr(dm.sys, "platform", "win32")
    monkeypatch.setattr(dm, "_PLANNED_CARD", [])
    # else a Windows PC with a card places Qwen-Image-2.1 by another rule than a faked Linux
    monkeypatch.setattr(windows_card_limit, "applies", lambda *a, **k: False)

    def run(
        family,
        card,
        room,
        pipe = None,
    ):
        """What stays on the card, and what the card then needs of the limit."""
        dit, encoder, window = MODELS[family]
        sizes = {
            "transformer": (dit, "dit"),
            "text_encoder": (encoder, "text_encoder"),
            "vae": (VAE, "other"),
        }
        monkeypatch.setattr(dm, "_loaded_component_mib", lambda _p: dict(sizes))
        monkeypatch.setattr(dm, "_stream_window_mib", lambda _p: window)
        monkeypatch.setattr(fast_load, "_commit_room_mib", lambda: room)
        total = CARDS[card]
        plan = dm.plan_diffusion_memory(
            target = types.SimpleNamespace(supports_model_cpu_offload = True),
            device_memory = dm.DeviceMemory("cuda", "cuda", "discrete_vram", total - 900, total),
            runtime_headroom_mib = dm.estimate_image_runtime_mib(
                width = None, height = None, family = family
            ),
            requested_mode = None,
            model_dense_mib = dit + encoder + VAE,
            companion_dense_mib = encoder + VAE,
            text_encoder_dense_mib = encoder,
        )
        if plan.offload_policy == dm.OFFLOAD_MODEL:
            plan = dm.torchao_streaming_plan(plan)
        assert plan.offload_policy in (dm.OFFLOAD_GROUP, dm.OFFLOAD_STREAMING)
        pipe = Pipe() if pipe is None else pipe
        new = dm.refine_plan_from_loaded_weights(pipe, plan, family = family, speed_mode = "default")
        on_card = dit if not new.stream_transformer else new.resident_transformer_mib or 0
        if new.offload_policy == dm.OFFLOAD_GROUP and not new.stream_text_encoders:
            encoders = encoder
        else:
            encoders = new.resident_text_encoder_mib or 0
        assert new.device_memory is plan.device_memory
        need = on_card + encoders + pipe._unsloth_card_beside_blocks_mib + dm._COMMIT_SPARE_MIB
        return on_card, encoders, need

    return run


CASES = [(family, card) for family in MODELS for card in CARDS if (family, card) != ("krea-2", 8)]
AMPLE = 10**6


@pytest.mark.parametrize("family, card", CASES)
def test_a_limit_with_room_changes_nothing(place, monkeypatch, family, card):
    on_windows = place(family, card, AMPLE)
    assert place(family, card, on_windows[2]) == on_windows  # to the last MiB
    assert place(family, card, None) == on_windows  # a limit that cannot be read
    monkeypatch.setenv(dm.WINDOWS_COMMIT_BLOCKS_ENV, "0")
    assert place(family, card, 0) == on_windows
    monkeypatch.delenv(dm.WINDOWS_COMMIT_BLOCKS_ENV)
    monkeypatch.setattr(dm.sys, "platform", "linux")
    assert place(family, card, 0) == on_windows


@pytest.mark.parametrize("family, card", CASES)
def test_a_short_limit_is_kept_and_the_encoder_leaves_the_card_first(place, family, card):
    dit, encoders, need = place(family, card, AMPLE)
    last = dit + encoders
    for lacking in (1, 700, 2_500, 5_000, 9_000):
        room = need - lacking
        now_dit, now_encoders, now_need = place(family, card, room)
        assert now_dit + now_encoders == 0 or now_need <= room
        assert now_dit <= dit and now_dit + now_encoders <= last
        if now_encoders:
            assert now_dit == dit
        last = now_dit + now_encoders
    assert place(family, card, 0)[:2] == (0, 0)


def test_a_flat_resident_part_leaves_the_card_too(place, monkeypatch):
    """The small-host route hands over a plan that already keeps some blocks."""
    dit, encoder, _window = MODELS["z-image"]
    place("z-image", 8, AMPLE)
    memory = dm.DeviceMemory("cuda", "cuda", "discrete_vram", 7_288, 8_188)
    plan = dm.MemoryPlan(
        requested_mode = dm.MEMORY_MODE_AUTO,
        offload_policy = dm.OFFLOAD_GROUP,
        vae_tiling = True,
        vae_slicing = True,
        device_memory = memory,
        estimates = {"safe_device_budget_mib": 6_500, "base_overhead_mib": 1_024},
        reasons = (),
        stream_text_encoders = True,
        resident_transformer_mib = 1_500,
    )
    for room in (0, 3_000):
        monkeypatch.setattr(fast_load, "_commit_room_mib", lambda room = room: room)
        new = dm.refine_plan_from_loaded_weights(
            Pipe(), plan, family = "z-image", speed_mode = "default"
        )
        assert not new.resident_transformer_mib and not new.resident_text_encoder_mib


@pytest.mark.parametrize("steps", [None, 4])
def test_whole_module_offload_does_not_undo_the_cut(place, monkeypatch, steps):
    dit, encoder = 7_393, 7_672
    sizes = {
        "transformer": (dit, "dit"),
        "text_encoder": (encoder, "text_encoder"),
        "vae": (VAE, "other"),
    }
    monkeypatch.setattr(dm, "_loaded_component_mib", lambda _p: dict(sizes))
    monkeypatch.setattr(dm, "_denoiser_is_dense_bf16", lambda _p: True)
    monkeypatch.setattr(dm, "_offload_cost_measurements", lambda: (6.0, 400.0))
    monkeypatch.setattr(dm, "_whole_module_offload_costs", lambda *a, **k: (1.0, 2.0))
    memory = dm.DeviceMemory("cuda", "cuda", "discrete_vram", 11_388, 12_288)
    plan = dm.MemoryPlan(
        requested_mode = dm.MEMORY_MODE_AUTO,
        offload_policy = dm.OFFLOAD_GROUP,
        vae_tiling = True,
        vae_slicing = True,
        device_memory = memory,
        estimates = {
            "model_dense_mib": dit + encoder + VAE,
            "companion_dense_mib": encoder + VAE,
            "text_encoder_dense_mib": encoder,
            "group_floor_streamed_te_mib": 9_000,
        },
        reasons = (),
        stream_text_encoders = True,
    )
    pipe = Pipe()
    setattr(pipe, dm._CARD_BESIDE_BLOCKS_ATTR, 3_000)

    def policy(room):
        monkeypatch.setattr(fast_load, "_commit_room_mib", lambda: room)
        return dm.prefer_whole_module_offload(pipe, plan, steps = steps).offload_policy

    need = encoder + 3_000 + dm._COMMIT_SPARE_MIB  # the larger of the two modules
    assert policy(need - 1) == dm.OFFLOAD_GROUP
    assert policy(need) == dm.OFFLOAD_MODEL
    assert dm._PLANNED_CARD[0][1] == max(dit, encoder) + 3_000


def test_a_whole_denoiser_is_noted_without_a_refined_estimate(place):
    dit, _encoder, _window = MODELS["z-image"]
    place("z-image", 16, AMPLE)
    pipe = Pipe()
    setattr(pipe, dm._CARD_BESIDE_BLOCKS_ATTR, 3_000)
    dm._note_planned_card(
        pipe,
        types.SimpleNamespace(
            estimates = {},
            offload_policy = dm.OFFLOAD_GROUP,
            stream_transformer = False,
            stream_text_encoders = True,
            resident_transformer_mib = None,
            resident_text_encoder_mib = None,
        ),
    )
    assert dm._PLANNED_CARD[0][1] == dit + 3_000


def test_most_of_what_the_limit_allows_is_used(place):
    dit, encoders, need = place("flux.2-klein", 16, AMPLE)
    now = place("flux.2-klein", 16, need - 2_000)
    assert now[0] == dit and encoders - 2_100 <= now[1] <= encoders - 2_000


@pytest.fixture
def budget(monkeypatch):
    """A PC with 16 GB of RAM: 11,000 MiB free, 9,000 of them may be promised, the page file does not grow."""
    monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: 15_900)
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: 11_000)
    monkeypatch.setattr(dm, "_pin_available_mib", lambda mib: mib)
    monkeypatch.setattr(dm, "_windows_commit_headroom_mib", lambda: 9_000)
    import torch

    held = [0]
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _i = 0: held[0] << 20)
    return held


def test_page_locks_leave_room_for_the_blocks_and_the_picture(place, budget, monkeypatch):
    pipe = Pipe()
    dit, encoders, need = place("flux.2-klein", 12, 9_000, pipe)
    assert dit > 0
    planned = need - dm._COMMIT_SPARE_MIB
    reserve = dm._pin_reserve_mib(15_900)
    assert dm._pin_budget_mib() == max(0, 9_000 - planned - reserve)
    # the blocks are on the card, and the limit shows it: only the picture is still to come
    budget[0] = dit + encoders
    monkeypatch.setattr(fast_load, "_commit_room_mib", lambda: 9_000 - budget[0])
    monkeypatch.setattr(dm, "_windows_commit_headroom_mib", lambda: 9_000 - budget[0])
    assert dm._pin_budget_mib() == max(0, 9_000 - planned - reserve)
    # a page file that grows by enough holds the locks and the card
    monkeypatch.setattr(fast_load, "_commit_room_mib", lambda: 60_000)
    assert dm._pin_budget_mib() == max(0, 9_000 - budget[0] - reserve)


def test_a_model_that_is_gone_or_another_system_holds_no_locks_back(place, budget, monkeypatch):
    before = dm._pin_budget_mib()
    pipe = Pipe()
    place("flux.2-klein", 12, 9_000, pipe)
    assert dm._pin_budget_mib() < before
    monkeypatch.setenv(dm.WINDOWS_COMMIT_BLOCKS_ENV, "0")
    assert dm._pin_budget_mib() == before
    monkeypatch.delenv(dm.WINDOWS_COMMIT_BLOCKS_ENV)
    del pipe
    gc.collect()
    assert dm._pin_budget_mib() == before
    monkeypatch.setattr(dm.sys, "platform", "linux")
    pipe = Pipe()
    linux = dm._pin_budget_mib()
    place("flux.2-klein", 12, 0, pipe)
    assert dm._pin_budget_mib() == linux
