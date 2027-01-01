# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""On Windows the card's memory counts against RAM plus page file: the picture engine's Auto placement needs it twice."""

import threading
import types

import pytest

from core.inference import diffusion_memory as dm
from core.inference import diffusion_small_host, sd_cpp_args, sd_cpp_backend, sd_cpp_multigpu
from core.inference import sd_cpp_windows_room as windows_room

# File sizes in MiB: denoiser Q4_K_M, text encoder BF16, VAE.
SIZES = {
    "flux.2-klein": (2_484, 7_678, 320),
    "z-image": (3_672, 7_678, 319),
    "flux.3-klein": (3_497, 4_082, 320),
    "qwen-image-2.1": (4_005, 4_910, 644),
}
CARD = {8: 7_288, 12: 11_388, 16: 15_476}
# Of that, Studio's own CUDA context: it is missing where Studio reads the card.
CONTEXT = 432
OFFLOAD = ("--offload-to-cpu", "--diffusion-fa", "--vae-tiling", "--vae-tile-size", "1536")
# What Studio itself held before the load in the measurement.
STUDIO = 1_909


@pytest.fixture
def pc(monkeypatch):
    def make(
        room,
        card = 12,
        family = "flux.2-klein",
        ram = 64_000,
        mappable = True,
        cards = 1,
        igpu = False,
    ):
        dit, te, vae = SIZES[family]
        sizes = {"dit": dit, "te": te, "vae": vae}
        monkeypatch.setattr(sd_cpp_multigpu, "file_mib", lambda path: sizes.get(path, 0))
        monkeypatch.setattr(dm, "_windows_commit_room_for_blocks_mib", lambda: room)
        monkeypatch.setattr(diffusion_small_host, "host_ram_mib", lambda *_a: (64_000, ram))
        monkeypatch.setattr(diffusion_small_host, "host_commit_mib", lambda: None)
        monkeypatch.setattr("utils.hardware.get_parent_visible_gpu_ids", lambda: [*range(cards)])
        monkeypatch.setattr(
            sd_cpp_backend,
            "_unmeasured_card_free_mib",
            lambda *_a: (CARD[card] - CONTEXT, card * 1024),
        )
        row = {"free_mib": CARD[card], "is_igpu": igpu}
        monkeypatch.setattr(sd_cpp_backend, "_vulkan_card_row", lambda *_a: row)
        monkeypatch.setattr(sd_cpp_backend, "_picked_vulkan_device", lambda *_a: None)
        monkeypatch.setattr(sd_cpp_backend, "_vulkan_chip_flags", lambda *_a: ())
        monkeypatch.setattr(sd_cpp_backend, "_RAM_SETTLE_S", 0.0)
        monkeypatch.setattr(sd_cpp_backend, "_shared_gpu_flags", lambda *_a: ())
        monkeypatch.setattr(sd_cpp_backend, "_offload_vae_flags", lambda *_a, **_k: list(OFFLOAD))
        monkeypatch.setattr(sd_cpp_args, "gpu_offload_maps_weights", lambda *_a, **_k: mappable)

        def flags(
            given = (),
            automatic = True,
            device = "cuda",
            ordinal = None,
        ):
            files = types.SimpleNamespace(diffusion_model = "dit", llm = "te", vae = "vae")
            return sd_cpp_backend._with_mmap_when_ram_short(
                given, files, "sd-server", device, threading.Event(), family, ordinal, automatic
            )

        return flags

    return make


@pytest.mark.parametrize(
    "family, card, limit, draws",
    [
        ("flux.2-klein", 12, 18_900, True),
        ("flux.2-klein", 12, 16_900, False),
        ("flux.2-klein", 8, 18_900, True),
        ("flux.2-klein", 8, 16_900, False),
        ("flux.2-klein", 16, 14_900, True),
        ("flux.2-klein", 16, 12_900, False),
        ("z-image", 12, 24_900, True),
        ("z-image", 12, 18_900, False),
        ("z-image", 8, 18_900, True),
        ("z-image", 8, 16_900, False),
    ],
)
def test_auto_changes_only_where_it_was_seen_to_fail(pc, family, card, limit, draws):
    flags = pc(limit - STUDIO, card, family)()
    assert flags == () if draws else "--offload-to-cpu" in flags and "--mmap" in flags


@pytest.mark.parametrize(
    "family, limit, encoder_on_card",
    [
        ("flux.2-klein", 12_900, True),
        ("flux.2-klein", 10_900, True),
        ("flux.2-klein", 8_900, False),
        ("z-image", 12_900, True),
        ("z-image", 10_900, False),
        ("z-image", 8_900, False),
    ],
)
def test_the_text_encoder_leaves_the_card_where_it_was_seen_not_to_fit(
    pc, family, limit, encoder_on_card
):
    flags = pc(limit - STUDIO, 12, family)()
    assert ("--clip-on-cpu" not in flags) is encoder_on_card and "--mmap" in flags


def test_with_enough_room_nothing_changes(pc):
    for given in ((), OFFLOAD, OFFLOAD[1:]):
        assert pc(40_000)(given) == given


def test_weights_in_ram_count_beside_the_card(pc):
    # 10.3 GB of weights and 6 GB on the card: free RAM holds the weights, RAM plus page file not both.
    assert pc(15_000)(OFFLOAD) == (*OFFLOAD, "--mmap")
    assert pc(12_000, 16)(OFFLOAD[1:]) == (*OFFLOAD, "--mmap")


def test_a_card_of_its_own_on_the_vulkan_build_counts_too(pc):
    given = ("--offload-to-cpu", "--clip-on-cpu", *OFFLOAD[1:])
    assert pc(11_500)(given, device = "vulkan") == (*given, "--mmap")
    assert pc(40_000)(given, device = "vulkan") == given


def test_an_encoder_that_waits_on_disk_is_not_counted(pc):
    assert pc(11_500, ram = 9_000)() == ()
    assert pc(11_500, ram = 12_000)() != ()


def test_every_other_load_keeps_its_flags(pc, monkeypatch):
    assert pc(9_000)(automatic = False) == ()
    assert pc(9_000, igpu = True)(device = "vulkan") == ()
    assert pc(9_000, mappable = False)() == ()
    assert pc(9_000, cards = 2)() == ()
    assert pc(9_000, cards = 2)(ordinal = 0) != ()
    flags = pc(9_000)
    monkeypatch.setattr(dm, "_windows_commit_room_for_blocks_mib", lambda: None)
    assert flags() == ()
    monkeypatch.setattr(dm, "_windows_commit_room_for_blocks_mib", lambda: 9_000)
    monkeypatch.setattr(sd_cpp_backend, "_unmeasured_card_free_mib", lambda *_a: (None, None))
    assert flags() == ()


@pytest.mark.parametrize(
    "family, card, peak",
    [
        ("flux.2-klein", 12, 18_801),
        ("flux.2-klein", 8, 17_081),
        ("z-image", 12, 22_714),
        ("z-image", 8, 18_602),
    ],
)
def test_the_need_matches_the_measured_peak(pc, family, card, peak):
    pc(0, card, family)
    files = types.SimpleNamespace(diffusion_model = "dit", llm = "te", vae = "vae")
    weights = windows_room.weights_of(files, family)
    needs = windows_room.own_placement_needs(weights, CARD[card] - CONTEXT, 113_000, 448)
    # Never below the peak: 16,900 MiB drew only one of two pictures on an 8 GB card.
    assert 64 <= STUDIO + windows_room.ENGINE_MIB["cuda"] + needs - peak < 300


@pytest.mark.parametrize(
    "family, auto_12, auto_8, from_files",
    [("flux.3-klein", 9_978, 11_112, 4_562), ("qwen-image-2.1", 15_481, 10_447, 8_054)],
)
def test_other_models_need_no_more_than_the_rule_says(pc, family, auto_12, auto_8, from_files):
    pc(0, 12, family)
    files = types.SimpleNamespace(diffusion_model = "dit", llm = "te", vae = "vae")
    weights = windows_room.weights_of(files, family)
    engine = windows_room.ENGINE_MIB["vulkan"]
    for needs, peak, spare in (
        (windows_room.own_placement_needs(weights, CARD[12], 60_000), auto_12, 1_500),
        (windows_room.own_placement_needs(weights, CARD[8], 60_000), auto_8, 2_600),
        (windows_room.offload_needs(weights, (*OFFLOAD, "--mmap")), from_files, 1_300),
    ):
        assert 0 <= engine + needs - peak < spare


def test_the_need_matches_the_measured_peak_on_the_vulkan_build(pc):
    pc(0)
    files = types.SimpleNamespace(diffusion_model = "dit", llm = "te", vae = "vae")
    weights = windows_room.weights_of(files, "flux.2-klein")
    on_cpu = (*OFFLOAD, "--clip-on-cpu", "--mmap")
    for needs, peak in (
        (windows_room.own_placement_needs(weights, CARD[12], 60_000), 15_256),
        (windows_room.own_placement_needs(weights, CARD[8], 60_000), 13_785),
        (windows_room.offload_needs(weights, (*OFFLOAD, "--mmap")), 6_769),
        (windows_room.offload_needs(weights, on_cpu), 4_195),
    ):
        assert 0 <= windows_room.ENGINE_MIB["vulkan"] + needs - peak < 600
