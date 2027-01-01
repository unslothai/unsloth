# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import types

import pytest

import core.inference.sd_cpp_args as args_mod
import core.inference.sd_cpp_backend as bk
from core.inference import diffusion_memory, diffusion_small_host, sd_cpp_replicas
from core.inference.diffusion_families import detect_family
from core.inference.sd_cpp_backend import SdCppDiffusionBackend
from utils import multi_model_settings
from utils.hardware import nvidia

from .test_sd_cpp_batch_split import _Batch, _payloads
from .test_sd_cpp_replicas import _clean_env, _Rig, _sparse  # noqa: F401
from .test_two_nvidia_cards_ranked_without_torch import SMALL, pc  # noqa: F401

RTX_3060, RTX_3060_TI = SMALL, ("NVIDIA GeForce RTX 3060 Ti", 8.0, (8, 6), (448.0, 65.0))
RTX_4060_TI = ("NVIDIA GeForce RTX 4060 Ti", 16.0, (8, 9), (288.0, 88.0))
PAIR = ((RTX_3060, 0.6), (RTX_3060, 0.1))
FILES = {"diffusion_model": 4_800, "llm": 2_500, "vae": 320}


@pytest.fixture
def load(pc, monkeypatch, tmp_path):  # noqa: F811
    rig = _Rig()
    monkeypatch.setattr(
        bk, "resolve_diffusion_device_target", lambda: types.SimpleNamespace(device = "cpu")
    )
    monkeypatch.setattr(multi_model_settings, "get_multi_model_mode", lambda: "off")
    monkeypatch.setattr(diffusion_memory, "_user_budget_reserve_mib", lambda *a, **k: 0)
    monkeypatch.setattr(args_mod, "sd_cpp_vae_tile_size_in_pixels", lambda _binary: True)
    monkeypatch.setattr(bk, "sd_cpp_listed_device", lambda *_a: ("cuda", "NVIDIA GeForce"))
    monkeypatch.setattr(bk, "find_sd_server_binary", lambda: "/x/sd-server")
    monkeypatch.setattr(bk, "ensure_sd_server_binary", lambda **_k: "/x/sd-server")
    monkeypatch.setattr(bk, "_server_binary_runnable", lambda *_a, **_k: True)
    monkeypatch.setattr(bk, "SdCppServer", rig.factory)
    monkeypatch.setattr(sd_cpp_replicas, "accelerator_ok", lambda _binary: True)

    def run(
        *rows,
        free_ram = 24_000,
        mask = None,
        **load_kwargs,
    ):
        pc(*rows, torch = False)
        if mask is not None:
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
        monkeypatch.setattr(diffusion_small_host, "host_ram_mib", lambda: (32_768, free_ram))
        monkeypatch.setattr(bk, "_offload_host_spare_mib", lambda _files: 8_000)
        monkeypatch.setattr(
            nvidia,
            "query_rows",
            lambda *_a, **_k: [
                [str(card[1] * 1024), str(used * 1024), "[N/A]", card[0]] for card, used in rows
            ],
        )
        monkeypatch.setattr(
            bk,
            "sd_cpp_device_listing",
            lambda _binary: "".join(
                f"CUDA{i}\t{card[0]}\n" for i, (card, _used) in enumerate(rows)
            ),
        )
        backend = SdCppDiffusionBackend()
        paths = {kind: _sparse(tmp_path / f"{kind}.bin", mib) for kind, mib in FILES.items()}
        monkeypatch.setattr(backend, "_resolve_backend", lambda: ("server", "/x/sd-server", None))
        monkeypatch.setattr(backend, "_asset_specs", lambda *a, **k: [])
        monkeypatch.setattr(backend, "_set_expected_bytes", lambda *a, **k: None)
        monkeypatch.setattr(backend, "_fetch_assets", lambda *a, **k: dict(paths))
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
        assert backend._state is not None, backend._loading and backend._loading.error
        assert backend._state.device == "cuda"
        return backend, rig

    return run


def _cards(rig):
    return [(server.env or {}).get("CUDA_VISIBLE_DEVICES") for server in rig.servers]


def _pictures(
    backend,
    rig,
    count = 4,
):
    call = _Batch(backend, batch_size = count)
    rig.wait(lambda: len(rig.entered) == 1)
    backend._on_log("  |====>     | 1/4 - 1.00it/s")
    if backend._replicas is not None:
        rig.wait(lambda: len(rig.entered) == 2)
    rig.gate.release(count)
    return call.done()


def test_four_pictures_are_drawn_on_both_cards_with_the_same_seeds(load):
    backend, rig = load(*PAIR)
    out = _pictures(backend, rig)
    assert len(rig.servers) == 2 and {server for server, _p in rig.entered} == set(rig.servers)
    assert _cards(rig) == ["0", "1"]
    assert out["seeds"] == [7, 8, 9, 10] == sorted(p["seed"] for p in _payloads(rig))
    # the same plan on both cards, so a picture does not depend on the card that draws it
    first, second = (server.started["offload"] for server in rig.servers)
    assert first == second and first[0] == "--offload-to-cpu"


def test_one_picture_starts_no_second_server(load):
    backend, rig = load(*PAIR)
    rig.gate.release(1)
    backend.generate(prompt = "p", width = 256, height = 256, steps = 4, seed = 7)
    assert _cards(rig) == ["0"]


def test_a_card_picked_by_studio_shares_with_its_twin_too(load):
    backend, rig = load((RTX_3060, 0.1), (RTX_3060, 0.1), gpu_ordinal = 1)
    _pictures(backend, rig)
    assert _cards(rig) == [None, "0"]
    assert "diffusion=CUDA1" in " ".join(rig.servers[0].started["offload"])
    assert "--backend" not in rig.servers[1].started["offload"]


@pytest.mark.parametrize(
    "rows, extra",
    [
        (((RTX_3060, 0.6),), {}),
        (((RTX_3060, 0.6), (RTX_3060_TI, 0.1)), {}),
        (((RTX_4060_TI, 0.6), (RTX_3060, 0.1)), {}),
        (((RTX_3060, 0.6), (RTX_3060, 8.0)), {}),
        (PAIR, {"free_ram": 11_000}),
        (PAIR, {"gpu_ordinal": 0, "gpu_explicit": True}),
        (PAIR, {"memory_mode": "low_vram"}),
        (PAIR, {"cpu_offload": True}),
    ],
)
def test_everybody_else_keeps_one_server(load, rows, extra):
    backend, rig = load(*rows, **extra)
    call = _Batch(backend, batch_size = 4)
    rig.wait(lambda: len(rig.entered) == 1)
    backend._on_log("  |====>     | 1/4 - 1.00it/s")
    rig.gate.release(4)
    assert len(call.done()["images"]) >= 1 and len(rig.servers) == 1


@pytest.mark.parametrize("why", ["switch", "kept_loaded", "mask"])
def test_the_switch_kept_models_and_a_mask_keep_one_server(load, monkeypatch, why):
    if why == "switch":
        monkeypatch.setenv("UNSLOTH_SD_CPP_REPLICAS", "0")
    elif why == "kept_loaded":
        monkeypatch.setattr("core.inference.diffusion_multigpu.models_kept_loaded", lambda: True)
    backend, _rig = load(*PAIR, mask = "0,1" if why == "mask" else None)
    assert backend._replicas is None


def test_a_second_copy_of_the_weights_is_paid_from_ram():
    files = dict(diffusion_mib = 4_800, text_encoder_mib = 2_500, vae_mib = 320)
    whole = sd_cpp_replicas.PROCESS_HOST_MIB + 7_620

    def price(room, **kwargs):
        got = sd_cpp_replicas.price_replica(
            ordinal = 1, limit_mib = 10_000, host_room_mib = room, **files, **kwargs
        )
        return got.fits, got.mmap

    assert price(whole, weights_in_ram = True) == (True, False)
    assert price(whole - 1, weights_in_ram = True) == (False, False)
    assert price(2_000) == (True, False)


def test_smaller_tiles_or_another_place_of_a_part_are_not_the_same_plan():
    wanted = ["--offload-to-cpu", "--diffusion-fa", "--vae-tiling", "--vae-tile-size", "1024"]
    covers = sd_cpp_replicas.plan_covers
    assert covers(wanted, [*wanted, "--mmap"]) and covers([*wanted[:-1], "2048"], wanted)
    assert not covers([*wanted[:-1], "512"], wanted) and not covers(
        [*wanted, "--clip-on-cpu"], wanted
    )


RTX_4090 = ("NVIDIA GeForce RTX 4090", 24.0, (8, 9), (1008.0, 450.0))


def test_weights_that_stay_on_the_card_do_not_lose_the_twin(load, monkeypatch):
    monkeypatch.setattr(args_mod, "vae_attn_chunked", lambda _binary: True)
    backend, rig = load((RTX_4090, 0.1), (RTX_4090, 0.1), gpu_ordinal = 1)
    assert "--offload-to-cpu" not in backend._state.offload_flags
    _pictures(backend, rig)
    assert _cards(rig) == [None, "0"]
    assert "--offload-to-cpu" not in rig.servers[1].started["offload"]
    assert "--backend" not in rig.servers[1].started["offload"]


def test_a_twin_without_room_for_the_weights_is_left_alone(load, monkeypatch):
    monkeypatch.setattr(args_mod, "vae_attn_chunked", lambda _binary: True)
    backend, _rig = load((RTX_4090, 12.0), (RTX_4090, 0.1), gpu_ordinal = 1)
    assert "--offload-to-cpu" not in backend._state.offload_flags and backend._replicas is None


def test_a_game_on_the_twin_after_the_load_keeps_the_weights_off_it(load, monkeypatch):
    monkeypatch.setattr(args_mod, "vae_attn_chunked", lambda _binary: True)
    backend, _rig = load((RTX_4090, 0.1), (RTX_4090, 0.1), gpu_ordinal = 1)
    pool = backend._replicas
    # 7620 MiB of weights, and room for the largest picture, as when the model was loaded
    for free, fits in ((24_000, True), (20_000, False), (8_000, False)):
        monkeypatch.setattr(
            bk, "_unmeasured_card_free_mib", lambda *_a, _f = free, **_k: (_f, 24_576)
        )
        assert pool._price_lane(pool.lanes[0], 24_000).fits is fits
