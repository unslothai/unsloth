# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Without PyTorch a picture model waits in RAM, so "When they fit" counts what passes through the card."""

from types import SimpleNamespace

import pytest

from core.inference import (
    diffusion_memory,
    diffusion_small_host,
    gpu_residency,
    sd_cpp_backend,
    sd_cpp_multigpu,
)

from .test_one_model_at_a_time_without_torch import PICKS, studio  # noqa: F401
from .test_sd_cpp_backend import (
    _ALLOCATION_FAILURE,
    _FakeEngine,
    _gen_kwargs,
    _loaded_backend,
    _vram_refusal_backend,
)

STREAMED = sd_cpp_backend.streamed_card_peak_mib
# The denoiser, 2 GiB for a step and the reserve of the card.
STREAMING = 4800 + 2048 + 1536
DISCRETE, SHARED = {"free_mib": 12_000, "is_igpu": False}, {"free_mib": 12_000, "is_igpu": True}


@pytest.fixture
def pc(studio, monkeypatch):  # noqa: F811
    """A 4800 MiB denoiser, 320 MiB VAE and 7672 MiB text encoder (Z-Image-Turbo) on a made-up PC."""

    def size(path):
        name = str(path).lower()
        if "qwen-image-2.1-turbo" in name:
            return 4005
        return 4800 if "z-image" in name else 7672 if "qwen3" in name else 320

    def made_up(
        name,
        free,
        *,
        ram = 50_000,
        vulkan = DISCRETE,
    ):
        monkeypatch.setattr(sd_cpp_backend, "streamed_card_peak_mib", STREAMED)
        studio.machine(name)
        studio.memory(free)
        studio.mode("fit")
        monkeypatch.setattr(diffusion_memory, "file_size_mib", size)
        monkeypatch.setattr(sd_cpp_multigpu, "file_mib", lambda path: size(path) if path else 0)
        monkeypatch.setattr(diffusion_small_host, "host_ram_mib", lambda: (65_536, ram))
        monkeypatch.setattr(
            sd_cpp_backend, "_unmeasured_card_free_mib", lambda *_a, **_k: (free, free)
        )
        monkeypatch.setattr(sd_cpp_backend, "_vulkan_card_row", lambda *_a: vulkan)
        return studio

    return made_up


@pytest.mark.parametrize("name", ["windows-cuda", "linux-cuda", "windows-vulkan", "linux-vulkan"])
@pytest.mark.parametrize("free, both", [(10_700, True), (9_500, True), (9_300, False)])
def test_a_picture_model_stays_beside_a_small_chat_model(pc, name, free, both):
    studio = pc(name, free)
    assert studio.load("chat").status_code == 200
    assert studio.load("image").status_code == 200
    assert studio.loaded() == ({"chat", "image"} if both else {"image"})


# Beside a 2.4 GB chat model: 12 GB and 16 GB cards.
@pytest.mark.parametrize("free, both", [(9_800, False), (13_900, True)])
def test_qwen_image_21_also_keeps_room_for_an_edit(pc, monkeypatch, free, both):
    pick = ("unsloth/Qwen-Image-2.1-Turbo-GGUF", "qwen-image-2.1-turbo-Q4_K_M.gguf")
    monkeypatch.setitem(PICKS, "image", pick)
    studio = pc("windows-cuda", free)
    assert _price() == 10_640
    assert studio.load("chat").status_code == 200
    assert studio.load("image").status_code == 200
    assert studio.loaded() == ({"chat", "image"} if both else {"image"})


def test_a_chat_model_leaves_room_for_the_next_picture(pc):
    studio = pc("windows-cuda", 10_700)
    studio.media["image"].flags = ("--offload-to-cpu",)
    assert studio.load("image").status_code == 200
    assert gpu_residency.media_unallocated_mib() == {0: STREAMING - 320}


def _price(memory_mode = None):
    repo, name = PICKS["image"]
    request = SimpleNamespace(
        model_path = repo,
        gguf_filename = name,
        model_kind = "gguf",
        family_override = None,
        base_repo = None,
        memory_mode = memory_mode,
    )
    return gpu_residency.media_load_need_mib("diffusion", request, None)[0]


WHOLE = 4800 + 320 + 7672 + 8192


def test_a_plan_that_keeps_the_weights_on_the_card_costs_all_of_them(pc):
    pc("windows-cuda", 24_000)
    assert _price() == _price("balanced") == _price("low_vram") == STREAMING
    assert _price("fast") == WHOLE
    # Too little RAM: the engine puts the denoiser on the card.
    pc("windows-cuda", 24_000, ram = 6_000)
    assert _price() == WHOLE


@pytest.mark.parametrize("row", [SHARED, None])
def test_a_gpu_that_shares_the_ram_is_priced_as_before(pc, row):
    pc("windows-vulkan", 24_000, vulkan = row)
    assert _price() == WHOLE


def test_a_radeon_pc_with_too_little_ram_is_priced_as_before(pc, monkeypatch):
    # The engine reads a Radeon's free memory only by its name.
    monkeypatch.setattr(
        sd_cpp_backend, "sd_cpp_listed_device", lambda *_a, **_k: ("vulkan", "AMD Radeon RX 7900")
    )
    pc("linux-vulkan", 24_000, ram = 6_000)
    monkeypatch.setattr(
        sd_cpp_backend,
        "_unmeasured_card_free_mib",
        lambda _klass, name, _ordinal: (24_000, 24_000) if name else (None, None),
    )
    assert _price() == WHOLE


def test_a_denoiser_that_stays_on_the_card_is_not_reserved_twice(pc, monkeypatch):
    monkeypatch.setattr(sd_cpp_multigpu, "DENOISE_HEADROOM_MIB", 6_000)
    studio = pc("linux-vulkan", 24_000)
    assert studio.load("image").status_code == 200
    files = SimpleNamespace(diffusion_model = "z-image.gguf", vae = "ae.safetensors")
    studio.media["image"]._state.files = files
    assert gpu_residency.media_held_mib() == {0: 4800 + 6_000 + 1536}
    assert gpu_residency.media_unallocated_mib() == {0: 8192}
    freed = gpu_residency.can_load_alongside("diffusion", {0: 1})[1]["free_mib"][0] - 24_000
    assert freed == 4800 + 320


OUT_OF_MEMORY = _ALLOCATION_FAILURE.format(stage = "workspace allocation")


@pytest.fixture
def both(pc, monkeypatch):
    studio = pc("windows-cuda", 10_700)
    assert studio.load("chat").status_code == studio.load("image").status_code == 200
    assert studio.loaded() == {"chat", "image"}
    return studio


def test_a_picture_that_runs_out_of_memory_beside_a_chat_model_is_still_made(both, monkeypatch):
    backend, events = _vram_refusal_backend(monkeypatch, refusals = 1, error = OUT_OF_MEMORY)
    object.__setattr__(backend._state, "vram_budget", "3.25")
    images, _seeds = backend._generate_server(backend._state, **_gen_kwargs())
    assert len(images) == 1 and both.loaded() == {"image"}
    # The new server plans with all the memory the chat model gave back.
    assert [e[1] for e in events if e[0] == "start"] == [()]
    assert backend._state.vram_budget is None


@pytest.mark.parametrize("unloads", [True, False])
def test_a_status_poll_during_the_unload_keeps_the_load_of_a_dead_server(
    both, monkeypatch, unloads
):
    backend, events = _vram_refusal_backend(monkeypatch, refusals = 1, error = OUT_OF_MEMORY)
    dead = backend._state.server
    dead.is_alive = lambda: False

    def unload(_cancel):
        assert backend.status()["loaded"]
        return unloads

    monkeypatch.setattr(gpu_residency, "unload_chat_for_picture", unload)
    if unloads:
        images, _seeds = backend._generate_server(backend._state, **_gen_kwargs())
        assert len(images) == 1 and backend._state.server is not dead
    else:
        with pytest.raises(RuntimeError):
            backend._generate_server(backend._state, **_gen_kwargs())
        assert not events
    assert backend._replacing_server is None
    # After the first crash the model stays loaded: its engine starts again with the next picture (#29593).
    assert backend.status()["loaded"]


def test_the_one_picture_program_also_starts_again(both, monkeypatch):
    engine = _FakeEngine()
    made = engine.generate

    def generate(*args, **kwargs):
        if both.loaded() == {"chat", "image"}:
            raise RuntimeError(OUT_OF_MEMORY)
        return made(*args, **kwargs)

    monkeypatch.setattr(engine, "generate", generate)
    monkeypatch.setattr(sd_cpp_backend, "_installed_accelerator_of", lambda _binary: None)
    assert len(_loaded_backend(engine = engine).generate(prompt = "a fox", steps = 2)["images"]) == 1
    assert both.loaded() == {"image"}


@pytest.mark.parametrize("why", ["always", "off", "pytorch", "answering", "key", "other error"])
def test_the_chat_model_stays_where_it_may_not_make_room(both, monkeypatch, why):
    from core.inference import load_policy, torch_free
    from state import active_generations

    if why in ("always", "off"):
        both.mode(why)
    elif why == "pytorch":
        monkeypatch.setattr(torch_free, "torch_absent", lambda: False)
    elif why == "answering":
        monkeypatch.setattr(active_generations, "count", lambda *_a, **_k: 1)
    elif why == "key":
        monkeypatch.setattr(
            load_policy, "current_load_policy", lambda: load_policy.LoadPolicy.BESIDE_ONLY
        )
    error = (
        "sd-server generation failed: invalid sampler" if why == "other error" else OUT_OF_MEMORY
    )
    backend, events = _vram_refusal_backend(monkeypatch, refusals = 1, error = error)
    with pytest.raises(RuntimeError):
        backend._generate_server(backend._state, **_gen_kwargs())
    assert both.loaded() == {"chat", "image"} and not events
