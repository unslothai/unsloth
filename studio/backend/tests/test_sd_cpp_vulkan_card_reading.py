# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import dataclasses
import sys
import types
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
for p in (_BACKEND, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import core.inference.sd_cpp_args as args_mod
import core.inference.sd_cpp_backend as bk
from core.inference.diffusion_families import detect_family
from core.inference.diffusion_memory import _user_budget_reserve_mib
from core.inference.llama_cpp import LlamaCppBackend
from core.inference.sd_cpp_backend import SdCppDiffusionBackend
from core.inference.video_minimax_h3 import amdgpu_vram_reading as _AMDGPU_READING

CARD = "Radeon RX 580 Series"
REAL_BUDGET_RESERVE = _user_budget_reserve_mib


def _row(
    index,
    free_mib,
    igpu = False,
    known = True,
):
    return {
        "index": index,
        "free_mib": free_mib,
        "total_mib": free_mib + 200,
        "is_igpu": igpu,
        "type_known": known,
        "name": CARD,
    }


@pytest.fixture
def pc(monkeypatch):
    from core.inference import diffusion_memory, video_minimax_h3

    for name in (
        "UNSLOTH_SD_CPP_VAE_GPU",
        "UNSLOTH_SD_CPP_TE_GPU",
        "UNSLOTH_SD_CPP_VULKAN_CARD_READING",
        "UNSLOTH_SD_CPP_KEEP_ON_CARD",
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(video_minimax_h3, "amdgpu_vram_reading", lambda *a, **k: (None, None))
    monkeypatch.setattr(diffusion_memory, "_user_budget_reserve_mib", lambda base: 0)
    monkeypatch.setattr(args_mod, "sd_cpp_vae_tile_size_in_pixels", lambda _binary: True)
    monkeypatch.setattr(bk, "_installed_accelerator_of", lambda _binary: "vulkan")
    monkeypatch.setattr(bk, "sd_cpp_listed_device", lambda _binary: ("vulkan", CARD))
    asked = []

    def load(
        rows,
        spare_mib = 20_000,
        torch_device = "cpu",
        device = "vulkan",
        old_state = None,
        **load_kwargs,
    ):
        monkeypatch.setattr(
            bk,
            "resolve_diffusion_device_target",
            lambda: types.SimpleNamespace(device = torch_device),
        )

        def probe(binary = None):
            asked.append(binary)
            return list(rows)

        monkeypatch.setattr(LlamaCppBackend, "_run_vulkan_probe", staticmethod(probe))
        monkeypatch.setattr(bk, "_offload_host_spare_mib", lambda _files: spare_mib)
        engine = types.SimpleNamespace(binary = "/sd/sd-cli", version = lambda **_: "x")
        backend = SdCppDiffusionBackend(engine = engine)
        monkeypatch.setattr(backend, "_resolve_engine", lambda: engine)
        monkeypatch.setattr(backend, "_asset_specs", lambda *a, **k: [])
        monkeypatch.setattr(backend, "_set_expected_bytes", lambda *a, **k: None)
        monkeypatch.setattr(
            backend,
            "_fetch_assets",
            lambda *a, **k: {"diffusion_model": "/m/k.gguf", "vae": "/m/v.sft", "llm": "/m/l.gguf"},
        )
        fam = detect_family("flux.2-klein")
        backend._load_token = 1
        backend._state = old_state
        backend._run_load(
            repo_id = "unsloth/FLUX.2-klein-4B-GGUF",
            gguf_filename = "flux-2-klein-4b-Q4_K_M.gguf",
            base = fam.base_repo,
            fam = fam,
            hf_token = None,
            _load_token = 1,
            **load_kwargs,
        )
        want = device if torch_device == "cpu" else torch_device
        assert backend._state is not None and backend._state.device == want
        return tuple(backend._state.offload_flags), asked

    return load


def test_a_roomy_card_decodes_the_picture_itself(pc):
    flags, asked = pc([_row(0, 7800)])
    assert "--vae-on-cpu" not in flags and "--clip-on-cpu" in flags
    assert "--offload-to-cpu" in flags
    assert asked == ["/sd/sd-cli"]


@pytest.mark.parametrize(
    "free_mib, tile", [(3400, "512"), (4096, "512"), (5400, "768"), (7300, "1024"), (15_200, None)]
)
def test_the_decode_takes_the_tile_that_fits_the_card(monkeypatch, pc, free_mib, tile):
    from core.inference import sd_cpp_multigpu

    monkeypatch.setattr(sd_cpp_multigpu, "file_mib", lambda path: 320 if path else 0)
    flags, _ = pc([_row(0, free_mib)])
    assert "--vae-on-cpu" not in flags and "--clip-on-cpu" in flags
    got = flags[flags.index("--vae-tile-size") + 1]
    assert got == tile if tile else int(got) >= 1024


def test_a_full_card_keeps_the_decode_on_the_processor(pc):
    flags, _ = pc([_row(0, 1700)])
    assert "--vae-on-cpu" in flags and "--clip-on-cpu" in flags


def test_the_discrete_card_counts_beside_an_integrated_one(pc):
    flags, _ = pc([_row(0, 400, igpu = True), _row(1, 7800)])
    assert "--vae-on-cpu" not in flags and "--clip-on-cpu" in flags


def test_the_reading_is_of_the_card_the_engine_picks(pc):
    # Nothing pins a card here, so no card number of another library may choose the reading.
    pc([_row(0, 500, igpu = True), _row(1, 7800), _row(2, 16_000)])
    files = types.SimpleNamespace()
    assert bk._vulkan_card_free_mib("/sd/sd-cli", files) == (7800, 8000)


def test_an_integrated_gpu_gets_what_the_weights_leave_in_ram(pc):
    flags, _ = pc([_row(0, 30_000, igpu = True)], spare_mib = 20_000)
    assert "--vae-on-cpu" not in flags and "--clip-on-cpu" in flags
    flags, _ = pc([_row(0, 30_000, igpu = True)], spare_mib = 500)
    assert "--vae-on-cpu" in flags and "--clip-on-cpu" in flags


@pytest.mark.parametrize("torch_device", ["cuda", "xpu"])
def test_a_card_torch_drives_is_not_read(pc, torch_device):
    # Such a load may pin a Vulkan card other than the first, whose reading says nothing about it.
    flags, asked = pc([_row(0, 7800)], torch_device = torch_device, memory_mode = "low_vram")
    assert "--vae-on-cpu" in flags and "--clip-on-cpu" in flags
    assert asked == []


@pytest.mark.parametrize("rows", [[], [_row(0, 7800, known = False)], [_row(0, 0)]])
def test_an_unread_card_stays_as_before(pc, rows):
    flags, _ = pc(rows)
    assert "--vae-on-cpu" in flags and "--clip-on-cpu" in flags


def test_a_reading_that_raises_stays_as_before(monkeypatch):
    def broken(binary = None):
        raise OSError("vulkan-1.dll")

    monkeypatch.setattr(LlamaCppBackend, "_run_vulkan_probe", staticmethod(broken))
    assert bk._vulkan_card_free_mib("/sd/sd-cli", types.SimpleNamespace()) == (None, None)


def test_the_switch_turns_the_reading_off(pc, monkeypatch):
    monkeypatch.setenv("UNSLOTH_SD_CPP_VULKAN_CARD_READING", "0")
    flags, asked = pc([_row(0, 7800)])
    assert "--vae-on-cpu" in flags and "--clip-on-cpu" in flags
    assert asked == []


GIB = 1024
RESIDENT = (
    "--clip-on-cpu",
    "--params-backend",
    "te=cpu",
    "--diffusion-fa",
    "--vae-tiling",
    "--vae-tile-size",
    "1024",
)


@pytest.fixture
def shared_pc(pc, monkeypatch):
    from core.inference import sd_cpp_multigpu, video_minimax_h3

    sizes = {"/m/k.gguf": 4577, "/m/v.sft": 320, "/m/l.gguf": 4796}
    monkeypatch.setattr(sd_cpp_multigpu, "file_mib", lambda path: sizes.get(path, 0))
    monkeypatch.setattr(bk, "_offload_would_exhaust_host_ram", lambda *a, **k: False)
    monkeypatch.setattr(args_mod, "sd_cpp_supports_flag", lambda _binary, _flag: True)

    def load(
        own,
        system = "win32",
        used = 700,
        shared = 16_447,
        spare_mib = 7_600,
        **load_kwargs,
    ):
        monkeypatch.setattr(bk.sys, "platform", system)
        share = int(own * GIB)
        if system == "win32":
            monkeypatch.setattr(
                LlamaCppBackend,
                "_igpu_dedicated_memory_bytes",
                staticmethod(lambda **_k: share << 20 or None),
            )
        else:
            reading = ((share - min(used, share)) << 20, share << 20)
            monkeypatch.setattr(video_minimax_h3, "amdgpu_vram_reading", lambda *a, **k: reading)
        row = {**_row(0, share + shared - used, igpu = True), "total_mib": share + shared}
        return pc([row], spare_mib = spare_mib, **load_kwargs)

    return load


@pytest.mark.parametrize("system", ["win32", "linux"])
def test_a_model_stays_in_the_memory_the_chip_has_for_itself(shared_pc, system):
    flags, _ = shared_pc(96, system)
    assert flags == RESIDENT


def test_the_tile_does_not_follow_the_free_ram_of_the_moment(shared_pc):
    assert {shared_pc(96, spare_mib = s)[0] for s in (1_000, 7_600, 20_000)} == {RESIDENT}


@pytest.mark.parametrize("missing, fits", [(4_897, True), (4_898, False)])
def test_the_text_encoder_has_to_fit_the_ram(shared_pc, missing, fits):
    flags, _ = shared_pc(96, spare_mib = -missing)
    assert (flags == RESIDENT) is fits


@pytest.mark.parametrize("lacks", ["sd_cpp_supports_flag", "sd_cpp_vae_tile_size_in_pixels"])
def test_an_engine_without_the_flags_keeps_the_offload(shared_pc, monkeypatch, lacks):
    monkeypatch.setattr(args_mod, lacks, lambda *_a: False)
    flags, _ = shared_pc(96)
    assert "--offload-to-cpu" in flags


@pytest.mark.parametrize("own", [0, 0.5, 2, 4, 8])
def test_a_small_share_keeps_the_plan_by_free_ram(shared_pc, own):
    flags, asked = shared_pc(own)
    assert flags[:2] == ("--offload-to-cpu", "--clip-on-cpu") and "--vae-on-cpu" not in flags
    assert flags[flags.index("--vae-tile-size") + 1] == "1024"
    assert len(asked) == 1


def test_a_linux_radeon_is_not_judged_by_the_little_it_reserves(shared_pc):
    # Radeon 8060S (gfx1151) with 318 of 512 MiB free beside 101131 MiB of RAM: read as a card of -1218 MiB.
    flags, _ = shared_pc(0.5, "linux", used = 194, shared = 65_536, spare_mib = 101_131)
    assert flags == shared_pc(0.5, used = 194, shared = 65_536, spare_mib = 101_131)[0]
    assert "--vae-on-cpu" not in flags and flags[flags.index("--vae-tile-size") + 1] == "1024"


@pytest.mark.parametrize("free_mib, on_card", [(1_700, False), (15_000, True)])
def test_a_separate_linux_radeon_is_judged_by_its_own_memory(pc, monkeypatch, free_mib, on_card):
    from core.inference import video_minimax_h3

    monkeypatch.setattr(
        video_minimax_h3,
        "amdgpu_vram_reading",
        lambda *_a, **_k: (int(free_mib) << 20, 16_384 << 20),
    )
    flags, _ = pc([_row(0, 1_700 if on_card else 15_000)])
    assert ("--vae-on-cpu" not in flags) is on_card


def test_a_small_share_with_little_ram_left_decodes_on_the_processor(shared_pc):
    flags, _ = shared_pc(8, spare_mib = 500)
    assert "--offload-to-cpu" in flags and "--vae-on-cpu" in flags


@pytest.mark.parametrize("used, stays", [(700, True), (20_000, False)])
def test_another_program_in_that_memory_is_counted(shared_pc, used, stays):
    flags, _ = shared_pc(32, used = used)
    assert ("--offload-to-cpu" not in flags) is stays


@pytest.mark.parametrize("spare_mib", [500, 7_600])
@pytest.mark.parametrize("asked_for", [{"memory_mode": "low_vram"}, {"cpu_offload": True}])
def test_an_offload_the_user_chose_keeps_its_whole_plan(shared_pc, asked_for, spare_mib):
    flags, _ = shared_pc(96, spare_mib = spare_mib, **asked_for)
    assert "--offload-to-cpu" in flags
    assert flags == shared_pc(0, spare_mib = spare_mib, **asked_for)[0]


def test_a_decode_kept_off_the_gpu_keeps_the_offload(shared_pc, monkeypatch):
    monkeypatch.setenv("UNSLOTH_SD_CPP_VAE_GPU", "0")
    flags, _ = shared_pc(96)
    assert "--offload-to-cpu" in flags and "--vae-on-cpu" in flags


def test_the_memory_of_a_radeon_beside_an_intel_gpu_is_not_counted(shared_pc, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "CARD", "Intel(R) Arc(TM) Graphics (MTL)")
    flags, _ = shared_pc(24, "linux")
    assert "--offload-to-cpu" in flags


def test_a_lost_device_moves_the_decode_to_the_processor(monkeypatch):
    monkeypatch.setattr(bk, "_cpu_vae_tile_size", lambda *_a: 512)
    fields = {"device": "vulkan", "offload_flags": RESIDENT}
    fields.update(dict.fromkeys(("files", "server", "family")))
    state = dataclasses.make_dataclass("State", list(fields))(**fields)
    assert bk._steps_only_on_card(state).offload_flags == (*RESIDENT[:-1], "512", "--vae-on-cpu")


def test_a_lowered_vram_budget_keeps_the_offload(shared_pc, monkeypatch):
    from core.inference import diffusion_memory

    monkeypatch.setattr(diffusion_memory, "_user_budget_reserve_mib", lambda base: 1000)
    flags, _ = shared_pc(96)
    assert "--offload-to-cpu" in flags


def test_the_switch_restores_the_offload_there_too(shared_pc, monkeypatch):
    monkeypatch.setenv("UNSLOTH_SD_CPP_VULKAN_CARD_READING", "0")
    flags, _ = shared_pc(96)
    assert "--offload-to-cpu" in flags and "--vae-on-cpu" in flags


def test_the_decode_of_an_offload_counts_only_free_ram(monkeypatch):
    monkeypatch.setattr(bk, "_offload_host_spare_mib", lambda _files: 7_596)
    row = {**_row(0, 108_844, igpu = True), "total_mib": 114_573}
    monkeypatch.setattr(LlamaCppBackend, "_run_vulkan_probe", staticmethod(lambda _b = None: [row]))
    assert bk._vulkan_card_free_mib("/sd/sd-cli", types.SimpleNamespace()) == (7_596, None)


KLEIN = {"/m/k.gguf": 4577, "/m/v.sft": 320, "/m/l.gguf": 4796}


@pytest.fixture
def own_card(pc, monkeypatch):
    from core.inference import sd_cpp_multigpu

    monkeypatch.setattr(sd_cpp_multigpu, "file_mib", lambda path: KLEIN.get(path, 0))
    monkeypatch.setattr(bk, "_offload_would_exhaust_host_ram", lambda *a, **k: False)
    monkeypatch.setattr(args_mod, "sd_cpp_supports_flag", lambda _binary, _flag: True)

    def load(
        free_mib,
        accelerator = "vulkan",
        **load_kwargs,
    ):
        if accelerator == "cuda":
            monkeypatch.setattr(bk, "_installed_accelerator_of", lambda _binary: "cuda")
            monkeypatch.setattr(bk, "sd_cpp_listed_device", lambda _binary: ("cuda", "RTX"))
            monkeypatch.setattr(
                bk, "_unmeasured_card_free_mib", lambda *_a: (free_mib, free_mib + 200)
            )
        return pc([_row(0, free_mib)], device = accelerator, **load_kwargs)[0]

    return load


def _offloaded(own_card, monkeypatch, *args, **kwargs):
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_SD_CPP_KEEP_ON_CARD", "0")
        flags = own_card(*args, **kwargs)
    assert flags[0] == "--offload-to-cpu"
    return flags


def test_a_model_that_fits_its_card_is_not_copied_for_each_picture(own_card, monkeypatch):
    before = _offloaded(own_card, monkeypatch, 31_000)
    flags = own_card(31_000)
    assert "--offload-to-cpu" not in flags and "--params-backend" in flags
    # Same encoder device and tiles, so the same picture.
    assert [f for f in flags if f not in ("--params-backend", "te=cpu")] == list(before[1:])


def serve_through_sd_server(monkeypatch):
    binary = "/sd/sd-server"
    server = types.SimpleNamespace(
        binary = binary, start = lambda *a, **k: None, stop = lambda: None, is_alive = lambda: True
    )
    monkeypatch.setattr(
        SdCppDiffusionBackend, "_resolve_backend", lambda _self: ("server", binary, None)
    )
    monkeypatch.setattr(bk, "ensure_sd_server_binary", lambda **_k: binary)
    monkeypatch.setattr(bk, "_server_binary_runnable", lambda *_a, **_k: True)
    monkeypatch.setattr(bk, "SdCppServer", lambda _binary: server)
    monkeypatch.setattr(bk, "_server_previews", lambda _server: None)


@pytest.fixture
def one_model(monkeypatch):
    from utils import multi_model_settings

    monkeypatch.setattr(multi_model_settings, "get_multi_model_mode", lambda: "off")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
    serve_through_sd_server(monkeypatch)


def test_a_large_card_through_cuda_holds_the_whole_model(own_card, one_model, monkeypatch):
    monkeypatch.setattr(args_mod, "vae_attn_chunked", lambda _binary: True)
    before = _offloaded(own_card, monkeypatch, 31_000, "cuda")
    assert "--clip-on-cpu" not in before
    assert own_card(31_000, "cuda") == before[1:]


def test_sd_cli_reads_the_weights_for_each_picture_so_nothing_changes_for_it(
    own_card, one_model, monkeypatch
):
    monkeypatch.setattr(args_mod, "vae_attn_chunked", lambda _binary: True)
    monkeypatch.setattr(
        SdCppDiffusionBackend, "_resolve_backend", lambda self: ("oneshot", None, self._engine)
    )
    assert own_card(31_000, "cuda")[0] == "--offload-to-cpu"


def test_a_model_that_stays_on_the_card_is_not_shown_as_offloaded():
    pin = ("--backend", "diffusion=CUDA1,te=CUDA1,vae=CUDA1")

    def shown(device, *flags):
        return bk._reports_offload(types.SimpleNamespace(device = device, offload_flags = flags))

    assert not shown("cuda", *CUDA_RESIDENT, *pin) and not shown("cuda", *pin)
    assert shown("cuda", "--offload-to-cpu", *CUDA_RESIDENT, *pin)
    assert shown("vulkan", *CUDA_RESIDENT)
    # A Vulkan card, or a chip that shares the RAM, with the text encoder on the processor.
    for device in ("vulkan", "cuda"):
        for held in (RESIDENT, RESIDENT[1:]):
            assert not shown(device, *held)
            assert shown(device, *held, "--vae-on-cpu")
            assert shown(device, "--offload-to-cpu", *held)


@pytest.mark.parametrize(
    "family, need_mib, tile",
    [
        ("flux.2-klein", 12_000, "2048"),
        ("z-image", 13_500, "2048"),
        ("qwen-image", 8_192, "1024"),
    ],
)
def test_through_cuda_the_largest_picture_has_to_fit_beside_the_whole_model(
    monkeypatch, one_model, family, need_mib, tile
):
    from core.inference import sd_cpp_multigpu

    monkeypatch.setattr(sd_cpp_multigpu, "file_mib", lambda path: KLEIN.get(path, 0))
    monkeypatch.setattr(args_mod, "vae_attn_chunked", lambda _binary: True)
    monkeypatch.setattr(args_mod, "whole_vae_tiles", lambda *_a, **_k: ())
    files = types.SimpleNamespace(diffusion_model = "/m/k.gguf", vae = "/m/v.sft", llm = "/m/l.gguf")
    offload = ("--offload-to-cpu", *CUDA_RESIDENT[:3], tile)
    limit = sum(KLEIN.values()) + sd_cpp_multigpu.CARD_RESERVE_MIB + need_mib
    for free, stays in ((limit, True), (limit - 1, False)):
        monkeypatch.setattr(bk, "_unmeasured_card_free_mib", lambda *_a: (free, 32_607))
        kept = bk._cuda_resident_flags(offload, files, "/sd/sd-server", family, None)
        assert kept == (offload[1:] if stays else None)


@pytest.mark.parametrize("ordinal, stays", [(None, False), (0, False), (1, True)])
def test_of_two_nvidia_cards_only_a_pinned_one_with_room_holds_the_model(
    monkeypatch, one_model, ordinal, stays
):
    from core.inference import sd_cpp_multigpu

    monkeypatch.setattr(sd_cpp_multigpu, "file_mib", lambda path: KLEIN.get(path, 0))
    monkeypatch.setattr(bk, "_unmeasured_card_free_mib", lambda *_a: (None, None))
    monkeypatch.setattr(bk, "_engine_card_free_mib", lambda o: ((12_000, 31_000)[o], 32_000))
    monkeypatch.setattr(args_mod, "vae_attn_chunked", lambda _binary: True)
    files = types.SimpleNamespace(diffusion_model = "/m/k.gguf", vae = "/m/v.sft", llm = "/m/l.gguf")
    offload = ("--offload-to-cpu", *CUDA_RESIDENT)
    kept = bk._cuda_resident_flags(offload, files, "/sd/sd-server", "flux.2-klein", ordinal)
    assert kept == (CUDA_RESIDENT if stays else None)


def test_a_mask_with_two_cards_keeps_the_offload(own_card, one_model, monkeypatch):
    monkeypatch.setattr(args_mod, "vae_attn_chunked", lambda _binary: True)
    for mask, stays in (("1", True), ("0,1", False)):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
        assert (own_card(31_000, "cuda")[0] != "--offload-to-cpu") is stays


@pytest.mark.parametrize("mode", ["fit", "always"])
def test_beside_other_models_an_nvidia_card_keeps_the_offload(
    own_card, one_model, monkeypatch, mode
):
    from utils import multi_model_settings

    monkeypatch.setattr(args_mod, "vae_attn_chunked", lambda _binary: True)
    monkeypatch.setattr(multi_model_settings, "get_multi_model_mode", lambda: mode)
    assert own_card(31_000, "cuda")[0] == "--offload-to-cpu"


@pytest.mark.parametrize("budget, stays", [(None, True), (0.9, False), (0.5, False)])
def test_a_set_vram_budget_keeps_the_offload_through_cuda(
    own_card, one_model, monkeypatch, budget, stays
):
    from core.inference import diffusion_memory
    from utils.vram_budget_settings import VRAM_FRACTION_DEFAULT

    monkeypatch.setattr(args_mod, "vae_attn_chunked", lambda _binary: True)
    monkeypatch.setattr(diffusion_memory, "_user_budget_reserve_mib", REAL_BUDGET_RESERVE)
    monkeypatch.setattr(
        diffusion_memory, "_live_vram_budget_fraction", lambda: budget or VRAM_FRACTION_DEFAULT
    )
    assert (own_card(31_000, "cuda")[0] != "--offload-to-cpu") is stays


@pytest.mark.parametrize("asked_for", [{"memory_mode": "low_vram"}, {"cpu_offload": True}])
def test_an_offload_the_user_chose_stays_through_cuda(own_card, one_model, monkeypatch, asked_for):
    monkeypatch.setattr(args_mod, "vae_attn_chunked", lambda _binary: True)
    assert own_card(31_000, "cuda", **asked_for)[0] == "--offload-to-cpu"


def test_a_card_without_the_room_keeps_the_offload(own_card, monkeypatch):
    for free_mib in (4_000, 7_800, 11_500):
        assert own_card(free_mib) == _offloaded(own_card, monkeypatch, free_mib)


def test_the_tiles_of_the_offload_come_before_the_speed(own_card, monkeypatch):
    # Room for the weights, but not beside the larger tile the card decodes when they are gone.
    whole = ((2048, 18_440), (1536, 8_181), (1024, 3_315))
    monkeypatch.setattr(args_mod, "whole_vae_tiles", lambda *_a, **_k: whole)
    before = _offloaded(own_card, monkeypatch, 24_000)
    assert before[before.index("--vae-tile-size") + 1] == "2048"
    assert own_card(24_000) == before
    assert "--offload-to-cpu" not in own_card(31_000)


def test_the_room_holds_a_large_picture_with_two_reference_photos(own_card):
    """FLUX.2 klein Q4_K_M on Vulkan above its weights, MiB: 7132 in the steps at 2048 px."""
    weights = KLEIN["/m/k.gguf"] + KLEIN["/m/v.sft"]
    kept = [mib for mib in range(8_000, 31_000, 250) if "--offload-to-cpu" not in own_card(mib)]
    assert kept and min(kept) - weights >= 7_132 + 1_536
    assert kept == list(range(min(kept), 31_000, 250))


@pytest.mark.parametrize("asked_for", [{"memory_mode": "low_vram"}, {"cpu_offload": True}])
def test_an_offload_the_user_chose_stays_on_an_own_card(own_card, asked_for):
    assert own_card(31_000, **asked_for)[0] == "--offload-to-cpu"


def test_a_lowered_vram_budget_keeps_the_offload_on_an_own_card(own_card, monkeypatch):
    from core.inference import diffusion_memory
    monkeypatch.setattr(diffusion_memory, "_user_budget_reserve_mib", lambda base: 1000)
    assert own_card(31_000)[0] == "--offload-to-cpu"


def test_a_chat_model_gets_the_card_of_a_kept_picture_model(monkeypatch):
    from core.inference import diffusion_engine_router, gpu_arbiter

    stopped = []
    backend = SdCppDiffusionBackend()
    backend._state = types.SimpleNamespace(
        server = types.SimpleNamespace(stop = lambda *a, **k: stopped.append(1)),
        offload_flags = RESIDENT[1:],
        lora_copies = types.SimpleNamespace(close = lambda: None),
    )
    monkeypatch.setattr(diffusion_engine_router, "get_active_diffusion_engine", lambda: backend)
    monkeypatch.setattr(gpu_arbiter, "_residents", {})
    monkeypatch.setattr(gpu_arbiter, "_owner", None)
    gpu_arbiter.acquire_for(gpu_arbiter.DIFFUSION)
    assert not stopped
    gpu_arbiter.acquire_for(gpu_arbiter.CHAT)
    assert stopped and backend._state is None


OUT_OF_MEMORY = "sd-server generation failed: vk::Device::allocateMemory: ErrorOutOfDeviceMemory"


CUDA_RESIDENT = ("--diffusion-fa", "--vae-tiling", "--vae-tile-size", "2048")


@pytest.mark.parametrize(
    "device, flags",
    [("vulkan", RESIDENT), ("vulkan", RESIDENT[1:]), ("cuda", CUDA_RESIDENT)],
)
@pytest.mark.parametrize("error", [None, OUT_OF_MEMORY])
def test_a_card_that_filled_up_after_the_load_still_makes_the_picture(
    monkeypatch, device, flags, error
):
    """The weights go back to RAM, then the memory limit is tried as for any model there."""
    from test_sd_cpp_backend import _VRAM_REFUSAL, _gen_kwargs, _vram_refusal_backend

    in_ram = ("--offload-to-cpu", *(f for f in flags if f not in ("--params-backend", "te=cpu")))
    for refusals, starts in ((1, 1), (2, 1 if error else 2)):
        backend, events = _vram_refusal_backend(
            monkeypatch,
            refusals = refusals,
            error = error or _VRAM_REFUSAL,
            planned_free_mib = {"Vulkan0": 20_000},
        )
        backend._state = dataclasses.replace(backend._state, device = device, offload_flags = flags)
        if error and refusals == 2:
            with pytest.raises(RuntimeError, match = "ErrorOutOfDeviceMemory"):
                backend._generate_server(backend._state, **_gen_kwargs())
        else:
            assert backend._generate_server(backend._state, **_gen_kwargs())[0]
        started = [e[1:] for e in events if e[0] == "start"]
        assert [offload for _extra, offload in started] == [in_ram] * starts
        assert started[0][0] == ()
        assert backend._state.offload_flags == in_ram


@pytest.mark.parametrize("fits_in_ram", [True, False])
@pytest.mark.parametrize("error", [None, OUT_OF_MEMORY])
def test_a_picture_by_the_command_line_tool_also_falls_back_to_ram(monkeypatch, error, fits_in_ram):
    from test_sd_cpp_backend import _VRAM_REFUSAL, _FakeEngine, _loaded_backend

    error = error or _VRAM_REFUSAL
    plans = []

    class Engine(_FakeEngine):
        def generate(self, *args, **kwargs):
            plans.append(tuple(kwargs["offload"]))
            if "--offload-to-cpu" not in plans[-1] or not fits_in_ram:
                raise RuntimeError(error)
            return super().generate(*args, **kwargs)

    backend = _loaded_backend(engine = Engine())
    backend._state = dataclasses.replace(backend._state, device = "vulkan", offload_flags = RESIDENT)
    in_ram = ("--offload-to-cpu", "--clip-on-cpu", *RESIDENT[3:])
    request = {"prompt": "x", "steps": 4, "seed": 1, "batch_size": 2}
    if fits_in_ram:
        assert len(backend.generate(**request)["images"]) == 2
        assert plans == [RESIDENT, in_ram, in_ram]
    else:
        with pytest.raises(RuntimeError):
            backend.generate(**request)
        assert plans == [RESIDENT, in_ram]
    assert backend._state.offload_flags == in_ram


@pytest.mark.parametrize(
    "error", ["sd-server generation failed: invalid sampler", "host malloc failed"]
)
def test_another_error_leaves_the_weights_on_the_card(monkeypatch, error):
    from test_sd_cpp_backend import _gen_kwargs, _vram_refusal_backend

    backend, events = _vram_refusal_backend(monkeypatch, refusals = 1, error = error)
    backend._state = dataclasses.replace(backend._state, device = "vulkan", offload_flags = RESIDENT)
    with pytest.raises(RuntimeError, match = error):
        backend._generate_server(backend._state, **_gen_kwargs())
    assert not events and backend._state.offload_flags == RESIDENT


def test_a_kept_model_that_moves_to_the_processor_decodes_in_tiles(monkeypatch):
    from test_sd_cpp_backend import _gen_kwargs, _vram_refusal_backend

    lost = "sd-server generation failed: vk::Queue::submit: ErrorDeviceLost"
    backend, events = _vram_refusal_backend(monkeypatch, refusals = 2, error = lost)
    backend._state = dataclasses.replace(backend._state, device = "vulkan", offload_flags = RESIDENT)
    monkeypatch.setattr(bk, "find_sd_server_binary", lambda: "/bin/sd-server")
    monkeypatch.setattr(bk, "_device_loss_cpu_fallback_applies", lambda _state: True)
    backend._generate_server(backend._state, **_gen_kwargs())
    extra, offload = [e[1:] for e in events if e[0] == "start"][-1]
    assert extra == tuple(bk.CPU_BACKEND_FLAGS)
    assert offload[0] == "--offload-to-cpu" and "--vae-tiling" in offload


@pytest.mark.parametrize("flags", [RESIDENT, RESIDENT[1:]])
def test_the_processor_backend_drops_the_plan_of_the_card(flags):
    assert bk._cpu_backend_offload(flags, types.SimpleNamespace(), "/sd/sd-cli") == []


def test_the_model_before_does_not_count_as_used_memory(own_card, monkeypatch):
    """Its server is gone before the next one starts, so the plan is made again."""
    stopped = []
    old = types.SimpleNamespace(
        server = types.SimpleNamespace(stop = lambda *a, **k: stopped.append(1)),
        offload_flags = RESIDENT,
    )
    rows = bk._vulkan_card_row

    def row(binary):
        found = rows(binary)
        return {**found, "free_mib": 31_000 if stopped else 9_000}

    monkeypatch.setattr(bk, "_vulkan_card_row", row)
    flags = own_card(31_000, old_state = old)
    assert stopped and "--offload-to-cpu" not in flags


RYZEN = ("AMD Ryzen 7 9700X 8-Core Processor (RADV RAPHAEL_MENDOCINO)", "0000:0d:00.0")
RX = ("AMD Radeon RX 9070 XT (RADV NAVI48)", "0000:03:00.0")


@pytest.fixture
def amd_pc(pc, monkeypatch, tmp_path):
    from core.inference import video_minimax_h3

    real = _AMDGPU_READING
    monkeypatch.setattr(
        video_minimax_h3,
        "amdgpu_vram_reading",
        lambda pci_slot = None: real(pci_slot, sysfs_root = str(tmp_path)),
    )

    def load(*chips):
        rows = []
        for i, ((name, slot), total_mib, used_mib, igpu) in enumerate(chips):
            device = tmp_path / "class" / "drm" / f"card{i}" / "device"
            device.mkdir(parents = True)
            (device / "vendor").write_text("0x1002\n")
            (device / "uevent").write_text(f"DRIVER=amdgpu\nPCI_SLOT_NAME={slot}\n")
            (device / "mem_info_vram_total").write_text(f"{total_mib << 20}\n")
            (device / "mem_info_vram_used").write_text(f"{used_mib << 20}\n")
            row = _row(i, 30_000 if igpu else total_mib - used_mib, igpu = igpu)
            rows.append({**row, "name": name, "pci_id": slot})
        return pc(rows)[0]

    return load


def test_a_radeon_beside_a_ryzens_graphics_encodes_the_prompt_like_a_radeon_alone(amd_pc):
    flags = amd_pc((RYZEN, 512, 100, True), (RX, 16_304, 700, False))
    assert "--clip-on-cpu" not in flags and "--vae-on-cpu" not in flags


def test_a_radeon_alone_encodes_the_prompt(amd_pc):
    flags = amd_pc((RX, 16_304, 700, False))
    assert "--clip-on-cpu" not in flags and "--vae-on-cpu" not in flags


def test_a_full_radeon_beside_a_ryzens_graphics_leaves_the_prompt_to_the_processor(amd_pc):
    assert "--clip-on-cpu" in amd_pc((RYZEN, 512, 100, True), (RX, 8_176, 3_500, False))


def test_of_two_radeon_cards_the_one_the_engine_takes_is_read(amd_pc):
    other = ("AMD Radeon RX 6600 (RADV NAVI23)", "0000:0a:00.0")
    assert "--clip-on-cpu" not in amd_pc((RX, 16_304, 700, False), (other, 8_176, 7_900, False))


def test_the_command_line_tool_maps_the_weights_that_the_ram_cannot_take(monkeypatch):
    from test_sd_cpp_backend import _FakeEngine, _loaded_backend

    plans = []

    class Engine(_FakeEngine):
        binary = "/sd/sd-cli"

        def generate(self, *args, **kwargs):
            plans.append(tuple(kwargs["offload"]))
            if "--offload-to-cpu" not in plans[-1]:
                raise RuntimeError(OUT_OF_MEMORY)
            return super().generate(*args, **kwargs)

    monkeypatch.setattr(bk.sd_cpp_args_mod, "gpu_offload_maps_weights", lambda *_a, **_k: True)
    monkeypatch.setattr(bk, "_settled_host_spare_mib", lambda *_a: -4_342)
    backend = _loaded_backend(engine = Engine())
    backend._state = dataclasses.replace(backend._state, device = "vulkan", offload_flags = RESIDENT)
    assert backend.generate(prompt = "x", steps = 4, seed = 1)["images"]
    assert plans[-1] == ("--offload-to-cpu", "--clip-on-cpu", *RESIDENT[3:], "--mmap")
    assert backend._state.offload_flags == plans[-1]
