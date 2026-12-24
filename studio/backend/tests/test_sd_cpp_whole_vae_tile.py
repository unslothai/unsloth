# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The offload path's VAE tile covers the family's largest output (one tile = the untiled decode) when the budget holds
that measured whole decode; otherwise, and for unmeasured families, the per-tile ladder is unchanged."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

from core.inference import sd_cpp_args as args_mod
from core.inference import sd_cpp_backend as backend_mod
from core.inference.diffusion_memory import OFFLOAD_MODEL, OFFLOAD_SEQUENTIAL
from core.inference.sd_cpp_args import (
    CPU_VAE_TILE_ENV,
    CPU_WHOLE_VAE_MARGIN,
    GPU_TE_ENV,
    GPU_VAE_ENV,
    GPU_WHOLE_VAE_MARGIN,
    WHOLE_VAE_DECODE_MIB,
    cpu_vae_tile_size,
    gpu_vae_tile_size,
    offload_flags,
    whole_vae_tiles,
)
from core.inference.sd_cpp_multigpu import CARD_RESERVE_MIB

from ._sparse_file import extend_sparse

VAE_MIB = 320
MEASURED = (
    "flux.2-klein",
    "flux.2-dev",
    "flux.3-klein",
    "flux.3-klein-base",
    "z-image",
    "flux.1",
    "flux.1-kontext",
    "chroma",
    "qwen-image-2.1",
)
# Unmeasured VAEs (Wan-style Qwen-Image, SDXL, ...) and MiniMax-H3's own tiler.
UNMEASURED = (
    "minimax-h3-image",
    "qwen-image",
    "qwen-image-edit",
    "sdxl",
    "krea-2",
    None,
    "",
)
L4_FREE_MIB = 22563  # nvidia-smi memory.free of an idle Colab L4


def _price(family: str, side: int, margin: float) -> int:
    return int(dict(WHOLE_VAE_DECODE_MIB[family])[side] * margin)


def _gpu_need(
    family: str,
    side: int,
    vae: int = VAE_MIB,
) -> int:
    return _price(family, side, GPU_WHOLE_VAE_MARGIN) + 2 * vae


def _cpu_need(family: str, side: int) -> int:
    return _price(family, side, CPU_WHOLE_VAE_MARGIN)


FLUX_VAE = tuple(f for f in MEASURED if f != "qwen-image-2.1")
SMALL = {1024: 3315, 768: 1865, 512: 829}


@pytest.mark.parametrize("family", MEASURED)
def test_measured_families_try_the_whole_image_tiles(family):
    small = [1024, 768, 512] if family in FLUX_VAE else []
    assert [side for side, _ in whole_vae_tiles(family)] == [2048, 1536, *small]
    metal = [] if family.startswith("flux.3") else [2048, 1536]
    assert [side for side, _ in whole_vae_tiles(family, "metal")] == metal
    assert whole_vae_tiles(family.upper()) == whole_vae_tiles(family)


@pytest.mark.parametrize("family", UNMEASURED)
def test_other_families_keep_the_ladder(family):
    assert whole_vae_tiles(family) == ()


def test_prices_are_the_measured_buffers():
    """ggml VAE compute buffer of one whole decode on the pinned build (L4): FLUX.2 / FLUX.1 / Qwen-Image 2.1."""
    assert dict(whole_vae_tiles("flux.2-klein")) == {2048: 17040, 1536: 6336, **SMALL}
    assert dict(whole_vae_tiles("z-image")) == {2048: 17028, 1536: 6336, **SMALL}
    assert dict(whole_vae_tiles("qwen-image-2.1")) == {2048: 15552, 1536: 8748}
    # Every whole tile costs more than the ladder's own 1024 px tile, so a budget that only held 1024 still gets it.
    for family in MEASURED:
        for side in (2048, 1536):
            assert _price(family, side, GPU_WHOLE_VAE_MARGIN) > args_mod.GPU_VAE_DECODE_MIB_PER_MPX
            assert _price(family, side, CPU_WHOLE_VAE_MARGIN) > args_mod.CPU_VAE_DECODE_MIB_PER_MPX


@pytest.mark.parametrize(
    "family, vae, free, want",
    [
        # Idle L4 (22563 free less the card reserve): klein / Z-Image / Qwen-Image 2.1 decode a 2048 px image whole.
        ("flux.2-klein", 320, L4_FREE_MIB - CARD_RESERVE_MIB, 2048),
        ("z-image", 319, L4_FREE_MIB - CARD_RESERVE_MIB, 2048),
        ("qwen-image-2.1", 644, L4_FREE_MIB - CARD_RESERVE_MIB, 2048),
        ("flux.2-klein", VAE_MIB, _gpu_need("flux.2-klein", 2048), 2048),
        ("flux.2-klein", VAE_MIB, _gpu_need("flux.2-klein", 2048) - 1, 1536),
        ("flux.2-klein", VAE_MIB, _gpu_need("flux.2-klein", 1536), 1536),
        ("flux.2-klein", VAE_MIB, _gpu_need("flux.2-klein", 1536) - 1, 1024),
        ("qwen-image-2.1", VAE_MIB, _gpu_need("qwen-image-2.1", 1536) - 1, 1024),
    ],
)
def test_gpu_whole_tile_follows_free_vram(family, vae, free, want):
    assert gpu_vae_tile_size(free, vae, env = {}, whole_tiles = whole_vae_tiles(family)) == want


@pytest.mark.parametrize(
    "family, spare, want",
    [
        ("z-image", 10**6, 2048),
        ("z-image", _cpu_need("z-image", 2048), 2048),
        ("z-image", _cpu_need("z-image", 2048) - 1, 1536),
        ("z-image", _cpu_need("z-image", 1536) - 1, 1024),
        ("qwen-image-2.1", _cpu_need("qwen-image-2.1", 1536), 1536),
    ],
)
def test_cpu_whole_tile_follows_spare_ram(family, spare, want):
    assert cpu_vae_tile_size(spare, env = {}, whole_tiles = whole_vae_tiles(family)) == want


@pytest.mark.parametrize("family", FLUX_VAE)
def test_a_card_or_pc_with_room_for_1024_px_does_not_tile_it(family):
    """The room one 1024 px decode of the FLUX VAEs needs, not the larger one of Qwen-Image 2.1."""
    need = int(3315 * GPU_WHOLE_VAE_MARGIN) + 2 * VAE_MIB
    pick = lambda free, where = "cuda": gpu_vae_tile_size(  # noqa: E731
        free, VAE_MIB, env = {}, whole_tiles = whole_vae_tiles(family, where)
    )
    assert need < 5632 and [pick(need), pick(need - 1)] == [1024, 768]
    assert pick(need, "metal") == gpu_vae_tile_size(need, VAE_MIB, env = {}) == 768
    cpu, need = whole_vae_tiles(family, "cpu"), int(2818 * CPU_WHOLE_VAE_MARGIN)
    assert cpu_vae_tile_size(need, env = {}, whole_tiles = cpu) == 1024
    assert cpu_vae_tile_size(need - 1, env = {}, whole_tiles = cpu) == 768
    # Never a smaller tile than the plain ladder gives.
    for room in range(0, 9000, 250):
        assert (pick(room) or 0) >= (gpu_vae_tile_size(room, VAE_MIB, env = {}) or 0)
        assert (cpu_vae_tile_size(room, env = {}, whole_tiles = cpu) or 0) >= (
            cpu_vae_tile_size(room, env = {}) or 0
        )


FLAGS = ("--offload-to-cpu", "--diffusion-fa", "--vae-tiling", "--vae-tile-size")


@pytest.fixture
def pixel_tiles(monkeypatch):
    monkeypatch.setattr(args_mod, "sd_cpp_vae_tile_size_in_pixels", lambda binary: binary != "old")


@pytest.mark.parametrize(
    "family, tile, size, want",
    [
        ("flux.3-klein", 1024, (1024, 1024), None),  # the load's tile already covers it
        ("flux.3-klein", 1024, (1536, 640), (1536, 640)),  # no more pixels than the tile: whole
        ("z-image", 1024, (768, 1360), (768, 1360)),
        ("z-image", 768, (1001, 500), (1008, 512)),
        ("qwen-image-2.1", 1024, (1360, 768), (1360, 768)),
        ("flux.3-klein", 1024, (1536, 1024), None),
        ("flux.3-klein", 1536, (2048, 1024), (2048, 1024)),
        # Not priced per family: their tile stays what it was.
        ("minimax-h3-image", 512, (640, 384), None),
        ("sdxl", 1024, (1536, 640), None),
        (None, 1024, (1536, 640), None),
    ],
)
def test_a_wide_or_tall_picture_that_fits_is_decoded_whole(pixel_tiles, family, tile, size, want):
    flags = (*FLAGS, str(tile))
    got = args_mod.vae_tile_for_picture(flags, family, "new", *size)
    assert got == (want and (*want, None))
    if got:
        assert got[0] >= size[0] and got[1] >= size[1] and got[0] * got[1] <= tile * tile
    argv = args_mod.with_vae_tile(flags, got)
    assert argv.count("--vae-tile-size") == 1 and argv[:3] == list(FLAGS[:3])
    assert argv[argv.index("--vae-tile-size") + 1] == (f"{got[0]}x{got[1]}" if got else str(tile))
    assert args_mod.vae_tile_for_picture(flags, family, "old", *size) is None


@pytest.fixture
def shared_norm(pixel_tiles, monkeypatch):
    monkeypatch.setattr(args_mod, "sd_cpp_vae_tiles_share_norm", lambda binary: binary == "shared")


@pytest.mark.parametrize(
    "family, tile, size, want",
    [
        # Strips over the whole width or height, as few as the room allows.
        ("flux.3-klein", 512, (1024, 1024), (1024, 256, 0.25)),
        ("z-image", 512, (1280, 720), (320, 720, 0.25)),
        ("z-image", 512, (720, 1280), (720, 320, 0.25)),
        ("flux.2-dev", 768, (1536, 1536), (1536, 368, 0.20652)),
        ("flux.1-kontext", 1024, (1536, 1536), (1536, 560, 0.12857)),
        ("flux.2-klein", 1024, (2048, 2048), (2048, 464, 0.14655)),
        ("moss-image", 512, (1024, 1024), (1024, 256, 0.25)),
        # Strips would be thinner than 256 px: a square.
        ("flux.3-klein", 512, (1536, 1536), (384, 384, None)),
        ("flux.3-klein", 512, (2048, 2048), None),
        ("flux.3-klein", 256, (1024, 1024), None),
        # What fits is still decoded whole.
        ("flux.3-klein", 1024, (1024, 1024), None),
        ("flux.3-klein", 1024, (1536, 640), (1536, 640, None)),
        # VAEs the engine still normalizes tile by tile.
        ("qwen-image-2.1", 512, (1024, 1024), None),
        ("qwen-image", 512, (1024, 1024), None),
        ("sdxl", 512, (1024, 1024), None),
        (None, 512, (1024, 1024), None),
    ],
)
def test_tiles_with_shared_statistics_are_strips(shared_norm, family, tile, size, want):
    """These builds decode in two passes: the tile of the older ones would take about 45% longer."""
    flags = (*FLAGS, str(tile))
    got = args_mod.vae_tile_for_picture(flags, family, "shared", *size)
    assert got == want
    argv = args_mod.with_vae_tile(flags, got)
    assert ("--vae-tile-overlap" in argv) == bool(got and got[2])
    if got and got[2]:
        assert argv[-4:] == [
            "--vae-tile-size",
            f"{got[0]}x{got[1]}",
            "--vae-tile-overlap",
            str(got[2]),
        ]
        params = args_mod.build_img_gen_request(prompt = "x", vae_tile = got)["vae_tiling_params"]
        assert params["target_overlap"] == got[2]
    if got and got[0] * got[1] < size[0] * size[1]:
        assert args_mod.vae_tile_for_picture(flags, family, "new", *size) is None


def _engine_tiles(dimension: int, tile: int, overlap: float) -> list[int]:
    """Where sd.cpp puts the tiles of one axis, in latents (sd_tiling_plan_axis)."""
    if tile >= dimension:
        return [0]
    extent = dimension - tile
    target = extent / ((1.0 - overlap) * tile)
    fewest, most = 1 + (extent - 1) // (tile - 1), max(1, 2 * extent // tile)
    clamp = lambda n: min(max(n, fewest), most)  # noqa: E731
    lower, upper = clamp(int(target)), clamp(int(-(-target // 1)))
    error = lambda n: abs(1 / n - 1 / target)  # noqa: E731
    count = upper if error(upper) < error(lower) else lower
    return [i * extent // count for i in range(count + 1)]


@pytest.mark.parametrize("tile", [512, 768, 1024, 1536, 2048])
def test_the_engine_cuts_as_few_strips_as_planned(tile):
    sides = range(256, 2560, 112)
    for width in sides:
        for height in sides:
            w16, h16 = -(-width // 16) * 16, -(-height // 16) * 16
            got = args_mod.shared_norm_vae_tile(w16, h16, tile)
            if got is None:
                continue
            assert got[0] * got[1] <= tile * tile
            if got[2] is None:
                continue
            cut, side = (h16, got[1]) if got[0] == w16 else (w16, got[0])
            assert (got[0] == w16 or got[1] == h16) and side % 16 == 0
            for cell in (8, 16):
                spots = _engine_tiles(cut // cell, side // cell, got[2])
                # 64 px of overlap, less at most one latent of rounding, and no strip more than needed.
                assert all(a + side // cell - b >= 64 // cell - 1 for a, b in zip(spots, spots[1:]))
                assert (len(spots) - 1) * (side - 64) < cut - 64 or len(spots) == 2


def test_the_small_tile_also_serves_macs_and_references(shared_norm, monkeypatch):
    state = SimpleNamespace(
        device = "cuda", offload_flags = (*FLAGS, "1024"), family = SimpleNamespace(name = "z-image")
    )
    engine = SimpleNamespace(binary = "shared")
    monkeypatch.setattr(sys, "platform", "linux")
    assert backend_mod._vae_tile(state, engine, 1536, 640) == (1536, 640, None)
    assert backend_mod._vae_tile(state, engine, 1536, 1536, True) == (1536, 560, 0.12857)
    monkeypatch.setattr(sys, "platform", "darwin")
    assert backend_mod._vae_tile(state, engine, 1536, 1536) == (1536, 560, 0.12857)
    # It fits, but its price on Metal is not known.
    small = backend_mod._vae_tile(state, engine, 1536, 640)
    assert small == (800, 640, 0.08)
    state.device = "cpu"
    assert backend_mod._vae_tile(state, engine, 1536, 640) is None


def test_shared_statistics_are_read_from_the_builds_help(tmp_path, monkeypatch):
    binary = tmp_path / "sd-server"
    binary.write_bytes(b"x")
    helps = iter(
        [
            "tile overlap for vae tiling, in fraction of tile size (default: 0.5; 0.25\n    for SDXL, FLUX and "
            "Z-Image VAEs, whose tiles are\n    normalized alike)",
            "tile overlap for vae tiling, in fraction of tile size (default: 0.5)",
            None,
        ]
    )
    monkeypatch.setattr(backend_mod, "_sd_cpp_probe_output", lambda *a: next(helps))
    for want in (True, False, False):
        args_mod._vae_shared_norm_in_help.cache_clear()
        assert args_mod.sd_cpp_vae_tiles_share_norm(str(binary)) is want
    args_mod._vae_shared_norm_in_help.cache_clear()
    assert not args_mod.sd_cpp_vae_tiles_share_norm(None)


def test_untiled_loads_are_left_alone(pixel_tiles):
    for flags in ((), None, ("--offload-to-cpu",), FLAGS[:3], (*FLAGS, "x"), FLAGS):
        assert args_mod.vae_tile_for_picture(flags, "z-image", "new", 1536, 640) is None
    assert args_mod.with_vae_tile(None, None) == []


def test_the_request_carries_the_tile():
    req = args_mod.build_img_gen_request(prompt = "x", vae_tile = (1536, 640, None))
    assert req["vae_tiling_params"] == {"enabled": True, "tile_size_w": 1536, "tile_size_h": 640}
    assert "vae_tiling_params" not in args_mod.build_img_gen_request(prompt = "x")


def test_the_cpu_backend_keeps_its_own_tile(pixel_tiles, monkeypatch):
    """After a move to the CPU the server runs with a tile sized from RAM; the state still has the card's flags."""
    state = SimpleNamespace(
        device = "cuda", offload_flags = (*FLAGS, "1024"), family = SimpleNamespace(name = "z-image")
    )
    engine = SimpleNamespace(binary = "new")
    monkeypatch.setattr(sys, "platform", "linux")
    assert backend_mod._vae_tile(state, engine, 1536, 640) == (1536, 640, None)
    # References are encoded in the same tile: a square one would be cut at 640 px.
    assert backend_mod._vae_tile(state, engine, 1536, 640, True) is None
    monkeypatch.setattr(sys, "platform", "darwin")
    assert backend_mod._vae_tile(state, engine, 1536, 640) is None
    monkeypatch.setattr(sys, "platform", "linux")
    state.device = "cpu"
    assert backend_mod._vae_tile(state, engine, 1536, 640) is None


@pytest.mark.parametrize(
    "platform, accelerator, env, want",
    [
        ("linux", "cuda", None, 1024),
        ("linux", "vulkan", None, 1024),
        # im2col needs more than twice the buffer, and the CPU has no retry.
        ("linux", "rocm", None, 768),
        ("linux", "cuda", "0", 768),
        ("darwin", "cpu", None, 768),
    ],
)
def test_the_cpu_price_needs_direct_conv(
    pixel_tiles, monkeypatch, platform, accelerator, env, want
):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(backend_mod, "_offload_host_spare_mib", lambda files: 4000)
    monkeypatch.setattr(backend_mod, "binary_accelerator", lambda binary: accelerator)
    monkeypatch.setattr(args_mod, "sd_cpp_supports_conv_direct_mode", lambda binary: True)
    if env:
        monkeypatch.setenv("UNSLOTH_SD_CPP_CONV_DIRECT", env)
    else:
        monkeypatch.delenv("UNSLOTH_SD_CPP_CONV_DIRECT", raising = False)
    assert backend_mod._cpu_vae_tile_size(None, "new", "flux.3-klein") == want


@pytest.mark.parametrize("family", ["qwen-image-2.1"])
def test_tight_budgets_are_unchanged(family):
    """Below the 1536 px whole decode both choosers give exactly what they gave without whole tiles."""
    tiles = whole_vae_tiles(family)
    for free in [None, -1, 0, 100, 1000, 2000, 4000, 6000, _gpu_need(family, 1536) - 1]:
        assert gpu_vae_tile_size(free, VAE_MIB, env = {}, whole_tiles = tiles) == gpu_vae_tile_size(
            free, VAE_MIB, env = {}
        )
    for spare in [None, -1, 0, 1000, 3000, 5000, 8000, _cpu_need(family, 1536) - 1]:
        assert cpu_vae_tile_size(spare, env = {}, whole_tiles = tiles) == cpu_vae_tile_size(
            spare, env = {}
        )


def test_env_switches_still_win():
    tiles = whole_vae_tiles("flux.2-klein")
    assert cpu_vae_tile_size(10**6, env = {CPU_VAE_TILE_ENV: "off"}, whole_tiles = tiles) is None
    assert cpu_vae_tile_size(10**6, env = {CPU_VAE_TILE_ENV: "640"}, whole_tiles = tiles) == 640
    assert gpu_vae_tile_size(10**6, VAE_MIB, env = {GPU_VAE_ENV: "0"}, whole_tiles = tiles) is None


def _files(tmp_path, vae_mib: int = VAE_MIB) -> SimpleNamespace:
    path = tmp_path / "vae.safetensors"
    with open(path, "wb") as f:
        extend_sparse(f, vae_mib << 20)
    return SimpleNamespace(diffusion_model = None, vae = str(path))


@pytest.fixture
def card(monkeypatch):
    from core.inference import diffusion_memory

    monkeypatch.delenv(GPU_VAE_ENV, raising = False)
    monkeypatch.delenv(GPU_TE_ENV, raising = False)
    monkeypatch.setattr(args_mod, "sd_cpp_vae_tile_size_in_pixels", lambda b: True)
    monkeypatch.setattr(diffusion_memory, "_user_budget_reserve_mib", lambda base: 0)

    def set_reading(free, total = 23034):
        monkeypatch.setattr(backend_mod, "_unmeasured_card_free_mib", lambda *a: (free, total))

    return set_reading


def _tile(flags):
    return flags[flags.index("--vae-tile-size") + 1] if "--vae-tile-size" in flags else None


@pytest.mark.parametrize("policy", [OFFLOAD_MODEL, OFFLOAD_SEQUENTIAL])
def test_idle_l4_decodes_klein_whole_on_the_card(tmp_path, card, policy):
    card(L4_FREE_MIB)
    flags = backend_mod._offload_vae_flags(
        policy, _files(tmp_path), "/bin/sd-server", "cuda", 0, family = "flux.2-klein"
    )
    assert "--vae-on-cpu" not in flags and _tile(flags) == "2048"
    # Same card, unmeasured family or no family: the 1024 px tile it had.
    for family in ("minimax-h3-image", "qwen-image", None):
        flags = backend_mod._offload_vae_flags(
            policy, _files(tmp_path), "/bin/sd-server", "cuda", 0, family = family
        )
        assert _tile(flags) == "1024"


def test_a_vulkan_card_keeps_the_tile_ladder(tmp_path, card):
    card(L4_FREE_MIB)
    flags = backend_mod._offload_vae_flags(
        OFFLOAD_MODEL, _files(tmp_path), "/bin/sd-server", "vulkan", 0, family = "flux.2-klein"
    )
    assert "--vae-on-cpu" not in flags and _tile(flags) == "1024"


def test_cpu_vae_and_cpu_restart_take_the_family_tile(tmp_path, card, monkeypatch):
    """A card too small for any GPU tile keeps the CPU VAE, sized for the family; a restart onto the CPU backend
    re-sizes the RAM tile for the family too."""
    calls = []

    def ram_tile(
        files,
        binary,
        family = None,
    ):
        calls.append(family)
        return 2048 if family else 1024

    monkeypatch.setattr(backend_mod, "_cpu_vae_tile_size", ram_tile)
    card(CARD_RESERVE_MIB + 100)
    flags = backend_mod._offload_vae_flags(
        OFFLOAD_MODEL, _files(tmp_path), "/bin/sd-server", "cuda", 0, family = "z-image"
    )
    assert "--vae-on-cpu" in flags and _tile(flags) == "2048"
    gpu = offload_flags(OFFLOAD_MODEL, vae_on_cpu = False, vae_tile_size = 2048)
    restarted = backend_mod._cpu_backend_offload(gpu, _files(tmp_path), "/bin/sd-server", "z-image")
    assert "--vae-on-cpu" in restarted and _tile(restarted) == "2048"
    assert calls == ["z-image", "z-image"]


class _HoldingServer:
    running: list = []

    def __init__(self, binary):
        self.binary = binary

    def is_alive(self):
        return self in _HoldingServer.running

    def start(self, files, **kwargs):
        _HoldingServer.running.append(self)

    def stop(self):
        if self in _HoldingServer.running:
            _HoldingServer.running.remove(self)


def _sized(tmp_path, name, mib):
    p = tmp_path / name
    with open(p, "wb") as f:
        extend_sparse(f, mib << 20)
    return str(p)


@pytest.mark.parametrize("family_name, want", [("z-image", "2048"), ("sdxl", "1024")])
def test_a_load_passes_its_family_to_the_tile_choice(tmp_path, monkeypatch, family_name, want):
    """Through _run_load: a roomy host gives Z-Image the whole-image CPU tile, SDXL (unmeasured) the 1024 px one."""
    from core.inference import diffusion_small_host
    from core.inference.diffusion_families import detect_family

    paths = {
        "diffusion_model": _sized(tmp_path, "d.gguf", 2000),
        "vae": _sized(tmp_path, "vae.sft", 100),
        "llm": _sized(tmp_path, "llm.gguf", 3000),
    }
    total = 65536
    monkeypatch.setattr(diffusion_small_host, "host_ram_mib", lambda: (total, 60000))
    monkeypatch.setattr(diffusion_small_host, "host_commit_mib", lambda: None)
    monkeypatch.setattr(args_mod, "sd_cpp_vae_tile_size_in_pixels", lambda b: True)
    monkeypatch.delenv(CPU_VAE_TILE_ENV, raising = False)
    monkeypatch.setattr(backend_mod, "_installed_accelerator_of", lambda binary: "vulkan")
    monkeypatch.setattr(backend_mod, "_unmeasured_card_free_mib", lambda *a: (None, None))
    monkeypatch.setattr(backend_mod, "find_sd_server_binary", lambda: "/x/sd-server")
    monkeypatch.setattr(backend_mod, "_server_binary_runnable", lambda *_a, **_k: True)
    monkeypatch.setattr(backend_mod, "SdCppServer", _HoldingServer)
    monkeypatch.setattr(
        backend_mod, "resolve_diffusion_device_target", lambda: types.SimpleNamespace(device = "cpu")
    )
    _HoldingServer.running = []
    fam = detect_family(family_name)
    assert fam is not None and fam.name == family_name
    b = backend_mod.SdCppDiffusionBackend()
    monkeypatch.setattr(b, "_asset_specs", lambda *a, **k: [])
    monkeypatch.setattr(b, "_set_expected_bytes", lambda *a, **k: None)
    monkeypatch.setattr(b, "_fetch_assets", lambda *a, **k: dict(paths))
    b._load_token = 1
    b._run_load(
        repo_id = "unsloth/x-GGUF",
        gguf_filename = "d.gguf",
        base = fam.base_repo,
        fam = fam,
        hf_token = None,
        _load_token = 1,
    )
    flags = list(b._state.offload_flags)
    assert "--vae-on-cpu" in flags
    assert _tile(flags) == want


CHUNKED_TAG = "master-982-0518b34-ue027360"
PREVIOUS_PIN = "master-982-0518b34-u0c69df2"


def _installed(
    tmp_path,
    tag: str,
    accelerator: str = "vulkan",
) -> str:
    import json

    root = tmp_path / tag
    (root / "bin").mkdir(parents = True)
    binary = root / "bin" / "sd-server"
    binary.write_text("")
    (root / args_mod._INSTALL_RECORD).write_text(
        json.dumps({"tag": tag, "accelerator": accelerator}), encoding = "utf-8"
    )
    args_mod._installed_sd_cpp_tag.cache_clear()
    return str(binary)


def test_prebuilts_since_the_change_are_chunked(tmp_path):
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[2] / "install_sd_cpp_prebuilt.py"
    spec = importlib.util.spec_from_file_location("install_sd_cpp_prebuilt_whole_vae", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    DEFAULT_TAG = module.DEFAULT_TAG

    assert args_mod.vae_attn_chunked(_installed(tmp_path, DEFAULT_TAG))
    assert args_mod.vae_attn_chunked(_installed(tmp_path, CHUNKED_TAG))
    assert not args_mod.vae_attn_chunked(_installed(tmp_path, PREVIOUS_PIN))
    assert not args_mod.vae_attn_chunked(None)
    assert not args_mod.vae_attn_chunked("/bin/sd-server")


@pytest.mark.parametrize("backend", ["cuda", "cpu", None])
def test_chunked_build_prices_the_flux_2048_decode_lower(tmp_path, backend):
    new = _installed(tmp_path, CHUNKED_TAG, "cuda")
    old = _installed(tmp_path, PREVIOUS_PIN, "cuda")
    for family in ("flux.2-klein", "flux.2-dev", "z-image", "flux.1", "flux.1-kontext", "chroma"):
        assert dict(whole_vae_tiles(family, backend, new)) == {
            2048: 11264,
            1536: 6336,
            **(SMALL if backend != "cpu" else {1024: 2818, 768: 1586, 512: 705}),
        }
        assert whole_vae_tiles(family, backend, old) == whole_vae_tiles(family, backend)
    assert whole_vae_tiles("qwen-image-2.1", backend, new) == whole_vae_tiles("qwen-image-2.1")
    for family in UNMEASURED:
        assert whole_vae_tiles(family, backend, new) == ()


def test_vulkan_whole_rows_need_the_chunked_build(tmp_path):
    new = _installed(tmp_path, CHUNKED_TAG)
    old = _installed(tmp_path, PREVIOUS_PIN)
    small = tuple(SMALL.items())
    for family in ("flux.2-klein", "flux.2-dev", "flux.3-klein", "flux.3-klein-base"):
        linux, win = ((2048, 18440), (1536, 8181)), ((2048, 18440), (1536, 11061))
        assert whole_vae_tiles(family, "vulkan", new, "linux") == linux + small
        assert whole_vae_tiles(family, "vulkan", new, "win32") == win + small
        assert whole_vae_tiles(family, "vulkan", new, "darwin") == small
        assert whole_vae_tiles(family, "vulkan", old, "linux") == small
        assert whole_vae_tiles(family, "vulkan", None, "linux") == small
    for family in ("z-image", "flux.1", "chroma"):
        assert whole_vae_tiles(family, "vulkan", new, "linux") == small
    for family in ("qwen-image-2.1", *UNMEASURED):
        assert whole_vae_tiles(family, "vulkan", new, "linux") == ()


@pytest.mark.parametrize("platform, side_1536", [("linux", 8181), ("win32", 11061)])
def test_vulkan_card_on_the_chunked_build_decodes_klein_whole(
    tmp_path, card, monkeypatch, platform, side_1536
):
    import sys

    monkeypatch.setattr(sys, "platform", platform)
    binary = _installed(tmp_path, CHUNKED_TAG)
    need_2048 = int(18440 * GPU_WHOLE_VAE_MARGIN) + 2 * VAE_MIB + CARD_RESERVE_MIB
    need_1536 = int(side_1536 * GPU_WHOLE_VAE_MARGIN) + 2 * VAE_MIB + CARD_RESERVE_MIB
    for free, want in [
        (need_2048, "2048"),
        (need_2048 - 1, "1536"),
        (need_1536, "1536"),
        (need_1536 - 1, "1024"),
    ]:
        card(free, 98304)
        flags = backend_mod._offload_vae_flags(
            OFFLOAD_MODEL, _files(tmp_path), binary, "vulkan", 0, family = "flux.2-klein"
        )
        assert "--vae-on-cpu" not in flags and _tile(flags) == want, (free, flags)
    card(need_2048, 98304)
    flags = backend_mod._offload_vae_flags(
        OFFLOAD_MODEL,
        _files(tmp_path),
        _installed(tmp_path, PREVIOUS_PIN),
        "vulkan",
        0,
        family = "flux.2-klein",
    )
    assert _tile(flags) == "1024"


def test_cuda_card_on_the_chunked_build_takes_2048_with_less_free_vram(tmp_path, card):
    new = _installed(tmp_path, CHUNKED_TAG, "cuda")
    old = _installed(tmp_path, PREVIOUS_PIN, "cuda")
    free = int(11264 * GPU_WHOLE_VAE_MARGIN) + 2 * VAE_MIB + CARD_RESERVE_MIB
    card(free)
    pick = lambda b: _tile(  # noqa: E731
        backend_mod._offload_vae_flags(
            OFFLOAD_MODEL, _files(tmp_path), b, "cuda", 0, family = "flux.2-klein"
        )
    )
    assert pick(new) == "2048"
    assert pick(old) == "1536"
