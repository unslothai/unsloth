# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import core.inference.sd_cpp_args as args_mod
import core.inference.sd_cpp_backend as bk
from core.inference import (
    diffusion_device,
    diffusion_memory,
    diffusion_small_host,
    sd_cpp_multigpu,
)
from core.inference.diffusion_families import detect_family
from core.inference.sd_cpp_backend import SdCppDiffusionBackend
from utils.hardware import hardware as hw
from utils.hardware import nvidia

SIZES = {"/m/z.gguf": 4800, "/m/v.sft": 320, "/m/l.gguf": 2500}
EMPTY_12, DESKTOP_12, CHAT_12 = (12288, 15), (12288, 600), (12288, 9000)


@pytest.fixture
def pc(monkeypatch):
    for name in (
        "CUDA_VISIBLE_DEVICES",
        "UNSLOTH_SD_CPP_VAE_GPU",
        "UNSLOTH_SD_CPP_TE_GPU",
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setenv("UNSLOTH_SD_CPP_KEEP_ON_CARD", "0")
    monkeypatch.setattr(hw, "IS_ROCM", False)
    monkeypatch.setattr(diffusion_device, "smi_free_total_mib", lambda *a, **k: (None, None))
    monkeypatch.setattr(diffusion_memory, "_user_budget_reserve_mib", lambda *a, **k: 0)
    monkeypatch.setattr(diffusion_small_host, "host_ram_mib", lambda: (65536, 50000))
    monkeypatch.setattr(sd_cpp_multigpu, "file_mib", lambda path: SIZES.get(path, 0))
    monkeypatch.setattr(args_mod, "sd_cpp_vae_tile_size_in_pixels", lambda _binary: True)
    monkeypatch.setattr(bk, "_installed_accelerator_of", lambda _binary: "cuda")
    monkeypatch.setattr(bk, "sd_cpp_listed_device", lambda _binary: ("cuda", "NVIDIA GeForce"))
    monkeypatch.setattr(bk, "_offload_host_spare_mib", lambda _files: 20_000)
    monkeypatch.setattr(
        bk,
        "resolve_diffusion_device_target",
        lambda: types.SimpleNamespace(device = "cpu"),
    )

    def load(
        *cards,
        mig = "[N/A]",
        listed = None,
        **load_kwargs,
    ):
        def query_rows(fields, timeout = 5):
            assert fields == "memory.total,memory.used,mig.mode.current,name"
            return [[str(total), str(used), mig, "NVIDIA GeForce"] for total, used in cards]

        listing = "".join(
            f"CUDA{i}\tNVIDIA GeForce\n" for i in range(len(cards) if listed is None else listed)
        )
        monkeypatch.setattr(nvidia, "query_rows", query_rows)
        monkeypatch.setattr(bk, "sd_cpp_device_listing", lambda _binary: listing)
        engine = types.SimpleNamespace(binary = "/sd/sd-cli", version = lambda **_: "x")
        backend = SdCppDiffusionBackend(engine = engine)
        monkeypatch.setattr(backend, "_resolve_engine", lambda: engine)
        monkeypatch.setattr(backend, "_asset_specs", lambda *a, **k: [])
        monkeypatch.setattr(backend, "_set_expected_bytes", lambda *a, **k: None)
        monkeypatch.setattr(
            backend,
            "_fetch_assets",
            lambda *a, **k: {"diffusion_model": "/m/z.gguf", "vae": "/m/v.sft", "llm": "/m/l.gguf"},
        )
        fam = detect_family("z-image")
        backend._load_token = 1
        backend._run_load(
            repo_id = "unsloth/Z-Image-Turbo-GGUF",
            gguf_filename = "z-image-turbo-Q4_K_S.gguf",
            base = fam.base_repo,
            fam = fam,
            hf_token = None,
            _load_token = 1,
            **load_kwargs,
        )
        assert backend._state is not None and backend._state.device == "cuda"
        return list(backend._state.offload_flags)

    return load


def _pin(flags):
    return flags[flags.index("--backend") + 1] if "--backend" in flags else None


def _on_processor(flags):
    return "--vae-on-cpu" in flags or "--clip-on-cpu" in flags


@pytest.mark.parametrize("second", [EMPTY_12, (8188, 15), (24576, 15)])
def test_a_second_card_changes_nothing_for_a_model_the_first_one_holds(pc, second):
    alone = pc(DESKTOP_12)
    assert "--offload-to-cpu" in alone and not _on_processor(alone) and _pin(alone) is None
    assert pc(DESKTOP_12, second) == alone


@pytest.mark.parametrize("cards", [(CHAT_12, EMPTY_12), ((8188, 600), (24576, 15))])
def test_the_picture_goes_to_the_card_that_has_the_room(pc, cards):
    flags = pc(*cards)
    assert "--offload-to-cpu" in flags and not _on_processor(flags)
    assert _pin(flags) == "diffusion=CUDA1,te=CUDA1,vae=CUDA1"


def test_a_load_that_keeps_its_weights_on_the_card_leaves_the_choice_to_the_engine(pc):
    flags = pc(CHAT_12, EMPTY_12, memory_mode = "fast")
    assert "--offload-to-cpu" not in flags and _pin(flags) is None
    picked = {"gpu_ordinal": 1, "gpu_explicit": True}
    assert _pin(pc(CHAT_12, EMPTY_12, memory_mode = "fast", **picked)) is not None


def test_with_too_little_ram_the_engine_places_the_weights_itself(pc, monkeypatch):
    monkeypatch.setattr(diffusion_small_host, "host_ram_mib", lambda: (16384, 6000))
    monkeypatch.setattr(
        bk,
        "_unmeasured_card_free_mib",
        lambda _k, _d, card: (12_273, 12_288) if card == 1 else (None, None),
    )
    flags = pc(CHAT_12, EMPTY_12)
    assert "--offload-to-cpu" not in flags and _pin(flags) is None


@pytest.mark.parametrize("planned", [0, 1])
def test_the_card_planned_for_the_load_draws_unless_it_filled_up(pc, planned):
    pin = lambda *cards, **mode: _pin(pc(*cards, gpu_ordinal = planned, **mode))
    assert (
        pin(DESKTOP_12, (24576, 15))
        == f"diffusion=CUDA{planned},te=CUDA{planned},vae=CUDA{planned}"
    )
    cards = [EMPTY_12, EMPTY_12]
    cards[planned] = CHAT_12
    other = 1 - planned
    assert pin(*cards) == f"diffusion=CUDA{other},te=CUDA{other},vae=CUDA{other}"
    assert pin(DESKTOP_12, (24576, 15), memory_mode = "fast") is None


@pytest.mark.parametrize("mode", [None, "fast"])
def test_an_old_card_with_more_room_is_never_the_one_that_draws(pc, monkeypatch, mode):
    monkeypatch.setattr(bk, "cuda_ordinals_older_than_engine", lambda: {0})
    flags = pc((24576, 15), CHAT_12, gpu_ordinal = 1, memory_mode = mode)
    assert "CUDA1" in _pin(flags) and "CUDA0" not in _pin(flags)


@pytest.mark.parametrize(
    "cards, mode, held, priced",
    [
        ((DESKTOP_12, (24576, 15)), None, {1}, {1: 7_320}),
        ((EMPTY_12, CHAT_12), None, {0}, {0: 7_320}),  # card 1 filled up since it was chosen
        ((EMPTY_12, EMPTY_12), "fast", None, {1: 7_320}),  # the engine chooses
    ],
)
def test_a_picture_model_counts_on_the_card_that_draws_it(
    pc, monkeypatch, cards, mode, held, priced
):
    from core.inference import gpu_arbiter as arb
    from core.inference.gpu_residency import MediaNeed
    from utils.hardware import hardware as hw

    need = MediaNeed({1: 7_320}, weights_mib = 320, headroom_mib = 7_000, kind = "image", streams = True)
    monkeypatch.setattr(hw, "get_parent_visible_gpu_ids", lambda: [0, 1])
    monkeypatch.setattr(arb, "_owner", arb.DIFFUSION)
    monkeypatch.setattr(arb, "_residents", {arb.CHAT: {0}, arb.DIFFUSION: frozenset({1})})
    monkeypatch.setattr(arb, "_media_needs", {arb.DIFFUSION: need})
    pc(*cards, gpu_ordinal = 1, memory_mode = mode)
    assert arb._residents[arb.DIFFUSION] == held and arb._residents[arb.CHAT] == {0}
    now = arb._media_needs[arb.DIFFUSION]
    assert dict(now) == priced and now.streams and now.headroom_mib == 7_000


def test_two_full_cards_decode_on_the_processor(pc):
    flags = pc((12288, 12000), (12288, 12100))
    assert _on_processor(flags) and _pin(flags) is None


@pytest.mark.parametrize("picked", [0, 1])
def test_a_card_that_was_picked_is_the_one_that_is_read(pc, picked):
    full = (12288, 12000)
    cards = [full, full]
    cards[1 - picked] = EMPTY_12
    assert _on_processor(pc(*cards, gpu_ordinal = picked, gpu_explicit = True))
    cards.reverse()
    flags = pc(*cards, gpu_ordinal = picked, gpu_explicit = True)
    assert not _on_processor(flags)
    assert _pin(flags) == f"diffusion=CUDA{picked},te=CUDA{picked},vae=CUDA{picked}"


def test_cards_hidden_by_a_mask_stay_as_before(pc, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    flags = pc(CHAT_12, EMPTY_12)
    assert _on_processor(flags) and _pin(flags) is None


def test_a_card_the_engine_does_not_list_is_not_taken(pc):
    assert _pin(pc(CHAT_12, EMPTY_12, listed = 1)) is None


@pytest.mark.parametrize("unsure", ["order", "mig"])
def test_cards_that_cannot_be_told_apart_stay_as_before(pc, monkeypatch, unsure):
    if unsure == "order":
        monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
        monkeypatch.setattr(hw, "get_physical_gpu_count", lambda: 2)
        monkeypatch.setattr(hw, "_physical_gpu_count_from_smi", True)
    flags = pc(CHAT_12, EMPTY_12, mig = "Enabled" if unsure == "mig" else "[N/A]")
    assert _on_processor(flags) and _pin(flags) is None


def test_a_large_second_card_holds_the_whole_model(pc, monkeypatch):
    from test_sd_cpp_vulkan_card_reading import serve_through_sd_server
    from utils import multi_model_settings

    monkeypatch.setattr(multi_model_settings, "get_multi_model_mode", lambda: "off")
    serve_through_sd_server(monkeypatch)
    monkeypatch.setenv("UNSLOTH_SD_CPP_KEEP_ON_CARD", "1")
    monkeypatch.setattr(args_mod, "vae_attn_chunked", lambda _binary: True)
    flags = pc(CHAT_12, (24576, 600))
    assert "--offload-to-cpu" not in flags
    assert flags[flags.index("--backend") + 1].startswith("diffusion=CUDA1")
    assert "--offload-to-cpu" in pc((24576, 600), CHAT_12)
