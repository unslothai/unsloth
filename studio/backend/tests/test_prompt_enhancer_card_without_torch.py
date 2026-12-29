# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
import threading
from types import SimpleNamespace

import pytest

from core.inference import (
    diffusion_engine_router,
    diffusion_memory,
    flux3_prompt_upsampler as pup,
    gpu_arbiter,
    llama_cpp,
    media_keepwarm,
    sd_cpp_args,
    stt_mtmd_sidecar,
    stt_sidecar,
)
from core.inference.llama_cpp import LlamaCppBackend
from utils import process_lifetime
from utils.hardware import hardware

from ._sparse_file import extend_sparse

BINARY = "/x/llama-server"
# The default enhancer with its context and buffers, as measured on an RTX 3060.
ENHANCER_MIB = 5690 + 270


class _Process:
    pid = 4242

    def poll(self):
        return None

    def terminate(self):
        pass


def _file(folder, name, mib):
    path = folder / name
    with open(path, "wb") as handle:
        extend_sparse(handle, mib << 20)
    return str(path)


@pytest.fixture
def host(monkeypatch, tmp_path):
    """A computer without PyTorch; ``cards`` are (total, free) MiB, total 0 for a chip that shares the RAM."""
    monkeypatch.setitem(sys.modules, "torch", None)
    for name in ("LLAMA_ARG_DEVICE", "LLAMA_ARG_MAIN_GPU", "GGML_VK_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.delenv(pup.ENV_ALLOW_PARTIAL_OFFLOAD, raising = False)
    state = SimpleNamespace(
        cards = [], vulkan = False, cpu_build = False, inventory = True, mac = None, argv = []
    )
    state.model = _file(tmp_path, "pup.gguf", 5690)
    files = SimpleNamespace(
        diffusion_model = _file(tmp_path, "klein.gguf", 3497),
        llm = _file(tmp_path, "encoder.gguf", 4090),
        vae = _file(tmp_path, "vae.safetensors", 160),
    )
    state.media = SimpleNamespace(
        mode = "server",
        files = files,
        offload_flags = ("--offload-to-cpu",),
        server = SimpleNamespace(is_alive = lambda: True, weights_read = True, weights_on_device = None),
    )
    engine = SimpleNamespace(_state = state.media, _generate_lock = threading.Lock(), _loading = None)
    monkeypatch.setattr(diffusion_engine_router, "get_active_diffusion_engine", lambda: engine)
    monkeypatch.setitem(media_keepwarm._ENGINES, gpu_arbiter.DIFFUSION, lambda: engine)
    monkeypatch.setattr(gpu_arbiter, "_owner", gpu_arbiter.DIFFUSION)

    def _held():
        return ENHANCER_MIB if state.sidecar.loaded else 0

    def _rows(binary = None, *, for_llama_server = False):
        return [(i, free - _held(), total) for i, (total, free) in enumerate(state.cards)]

    def _probe(binary = None):
        return [
            {"index": i, "free_mib": free, "is_igpu": not total, "total_mib": total, "name": "GPU"}
            for i, (total, free) in enumerate(state.cards)
        ]

    monkeypatch.setattr(pup, "find_llama_server_binary", lambda: BINARY)
    monkeypatch.setattr(LlamaCppBackend, "_get_gpu_memory", staticmethod(_rows))
    monkeypatch.setattr(LlamaCppBackend, "_run_vulkan_probe", staticmethod(_probe))
    monkeypatch.setattr(
        LlamaCppBackend, "_is_vulkan_backend", staticmethod(lambda binary = None: state.vulkan)
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_build_cannot_use_gpu",
        staticmethod(lambda binary = None: state.cpu_build),
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_igpu_backed_usable_mib", staticmethod(lambda mib, avail_mib = None: mib)
    )
    monkeypatch.setattr(llama_cpp, "_windows_amd_others_bytes", lambda card_bytes = None: None)
    monkeypatch.setattr(
        hardware,
        "get_physical_gpu_inventory",
        lambda **_kw: {"devices": [{"name": "GPU"}] if state.inventory else [], "unknown": False},
    )
    monkeypatch.setattr(sd_cpp_args, "apple_silicon_machine", lambda: state.mac is not None)
    monkeypatch.setattr(sd_cpp_args, "metal_is_paravirtual", lambda: False)
    monkeypatch.setattr(
        diffusion_memory,
        "_system_memory_mib",
        lambda: (state.mac[0], state.mac[1] - _held()) if state.mac else (65536, 32768),
    )
    monkeypatch.setattr(stt_sidecar, "_training_active", lambda: False)
    monkeypatch.setattr(stt_mtmd_sidecar, "_llama_server_child_env", lambda _binary: {})
    monkeypatch.setattr(stt_mtmd_sidecar, "_reap", lambda _process: None)
    monkeypatch.setattr(llama_cpp, "_llama_server_api_key_enabled", lambda: False)
    monkeypatch.setattr(llama_cpp, "keep_vulkan_kernels", lambda *_a, **_k: None)
    monkeypatch.setattr(process_lifetime, "is_process_shutting_down", lambda: False)
    monkeypatch.setattr(process_lifetime, "spawn_on_lifetime_thread", lambda start: start())
    monkeypatch.setattr(process_lifetime, "adopt_pid", lambda _pid: None)
    monkeypatch.setattr(pup, "full_speed_without_window", lambda _process: None)
    monkeypatch.setattr(pup, "_wait_for_server", lambda *_a: True)
    monkeypatch.setattr(pup, "_server_has_penalize_prompt", lambda *_a: False)
    monkeypatch.setattr(
        pup.subprocess, "Popen", lambda cmd, **_kw: state.argv.append(cmd) or _Process()
    )
    pup._vulkan_rows_memo.clear()
    state.sidecar = pup.PromptUpsamplerSidecar(keep_alive_seconds = 0)
    state.warm = lambda: state.sidecar.warm(binary = BINARY, model = state.model, mmproj = None)
    yield state
    pup._vulkan_rows_memo.clear()


def _enhance(host, side = 1024):
    """As a picture does: (layers on the card, or None where it is skipped; still loaded when the picture starts)."""
    token = pup._GENERATE_NEEDS_FULL_OFFLOAD.set(True)
    try:
        host.sidecar._launch(BINARY, host.model, None)
    except pup.UpsamplerUnavailableError:
        return None, host.sidecar.loaded
    finally:
        pup._GENERATE_NEEDS_FULL_OFFLOAD.reset(token)
    layers = host.sidecar.gpu_layers
    host.sidecar.release_if_tight(side * side)
    return layers, host.sidecar.loaded


@pytest.mark.parametrize("vulkan", [False, True], ids = ["cuda", "vulkan"])
@pytest.mark.parametrize(
    "total, free, layers, stays, warm",
    [
        # 8 GB: it writes the prompt, then leaves.
        (8, 7, 99, False, "tight"),
        # 8 GB with other programs on it: one layer runs on the processor.
        (8, 6, 31, False, "tight"),
        (12, 10, 99, False, "tight"),
        (12, 11, 99, True, "tight"),
        (16, 15, 99, True, "started"),
        (24, 23, 99, True, "started"),
        (32, 31, 99, True, "started"),
        # Most of it would run on the processor, which takes minutes.
        (24, 4, None, False, "tight"),
    ],
)
def test_one_card(host, vulkan, total, free, layers, stays, warm):
    host.vulkan, host.cards = vulkan, [(total * 1024, free * 1024)]
    assert host.warm() == warm
    host.sidecar.unload()
    assert _enhance(host) == (layers, stays)


def test_a_larger_picture_model_needs_more_room(host, tmp_path):
    host.cards = [(20 * 1024, 18 * 1024)]
    host.media.files.diffusion_model = _file(tmp_path, "h3.gguf", 12132)
    assert _enhance(host) == (99, False)
    # The text encoder takes its turn on the card, or stays on the processor.
    host.media.files.diffusion_model = _file(tmp_path, "small.gguf", 1000)
    host.media.files.llm = _file(tmp_path, "large.gguf", 15000)
    assert _enhance(host) == (99, False)
    host.media.offload_flags = ("--offload-to-cpu", "--clip-on-cpu")
    assert _enhance(host) == (99, True)
    # Its weights are on the card already: only the drawing itself still needs room.
    host.media.files.diffusion_model = str(tmp_path / "h3.gguf")
    host.media.offload_flags = ()
    assert _enhance(host) == (99, True)
    # Not read yet: the first picture brings all of them.
    host.media.server.weights_read = False
    host.sidecar.unload()
    assert _enhance(host) == (99, False)


def test_a_larger_picture_needs_more_room(host):
    host.cards = [(24 * 1024, 21 * 1024)]
    assert _enhance(host, 1024) == (99, True)
    assert _enhance(host, 2048) == (99, False)
    host.cards = [(32 * 1024, 31 * 1024)]
    assert _enhance(host, 2048) == (99, True)


@pytest.mark.parametrize("vulkan", [False, True], ids = ["cuda", "vulkan"])
def test_an_unreadable_card_counts_as_full(host, vulkan):
    host.vulkan = vulkan
    assert host.warm() in ("memory", "placement") and not host.argv
    assert _enhance(host) == (99, False)


def test_the_processor_keeps_the_server(host):
    host.cpu_build = True
    assert host.warm() == "memory"
    assert _enhance(host) == (0, True)
    # A graphics build of llama.cpp on a computer without a card.
    host.cpu_build, host.inventory = False, False
    host.sidecar.unload()
    assert _enhance(host) == (0, True)


def test_a_chip_that_shares_the_ram(host):
    host.vulkan, host.cards = True, [(0, 10 * 1024)]
    assert _enhance(host) == (99, False)
    host.cards = [(0, 40 * 1024)]
    assert host.warm() == "started" and _enhance(host) == (99, True)
    # llama-server leaves the chip alone beside a real card.
    host.sidecar.unload()
    host.cards = [(0, 40 * 1024), (12 * 1024, 10 * 1024)]
    assert _enhance(host) == (99, False)


def test_two_cards_share_the_enhancer(host):
    host.cards = [(12 * 1024, 7 * 1024), (12 * 1024, 7 * 1024)]
    assert host.warm() == "placement"
    assert _enhance(host) == (99, False)


@pytest.mark.parametrize(
    "ram, free, stays, warm",
    [(16, 10, False, "tight"), (24, 17, True, "started"), (64, 50, True, "started")],
)
def test_mac(host, ram, free, stays, warm):
    host.mac = (ram * 1024, free * 1024)
    assert host.warm() == warm
    host.sidecar.unload()
    assert _enhance(host) == (99, stays)


@pytest.mark.parametrize("total", [0, 16 * 1024], ids = ["ryzen", "card"])
def test_windows_counts_what_other_programs_hold_on_a_radeon(host, monkeypatch, total):
    # Vulkan reports a free card there, whatever the other processes hold.
    host.vulkan, host.cards = True, [(total, 15 * 1024)]
    held, asked = 12 * 1024**3, []
    monkeypatch.setattr(
        llama_cpp, "_windows_amd_others_bytes", lambda card = None: asked.append(card) or held
    )
    assert _enhance(host) == (None, False)
    # A shared chip has no dedicated memory to compare: all that is committed counts.
    assert set(asked) == {total << 20 or None}


def test_with_pytorch_nothing_is_asked(host, monkeypatch):
    from core.inference import torch_free

    monkeypatch.setattr(torch_free, "torch_absent", lambda: False)
    monkeypatch.setattr(
        LlamaCppBackend, "_get_gpu_memory", staticmethod(lambda *_a, **_k: pytest.fail("asked"))
    )
    monkeypatch.setattr(pup, "_accelerator_memory_mib", lambda _card = None: (7000, 16384, "cuda"))
    host.sidecar._process, host.sidecar._gpu_layers = _Process(), 99
    assert host.sidecar.release_if_tight() is False


def _start_caption(host, monkeypatch):
    """Another run's caption, written until the returned event is set."""
    writing, done = threading.Event(), threading.Event()

    def _post(*_a, **_k):
        writing.set()
        assert done.wait(10)
        return "caption"

    monkeypatch.setattr(pup, "_post_chat", _post)
    monkeypatch.setattr(pup, "_sidecar", host.sidecar)
    other = threading.Thread(
        target = host.sidecar.generate,
        args = ({},),
        kwargs = {"binary": BINARY, "model": host.model, "mmproj": None},
        daemon = True,
    )
    other.start()
    assert writing.wait(10)
    return other, done


def test_a_picture_waits_for_the_caption_of_another_run(host, monkeypatch):
    host.cards = [(8 * 1024, 7 * 1024)]
    other, done = _start_caption(host, monkeypatch)
    # The run's own release leaves the server to the other caption.
    host.sidecar.release_if_tight(1024 * 1024)
    assert host.sidecar.loaded
    render = threading.Thread(
        target = pup.make_room_for_render, args = (1024 * 1024, threading.Event()), daemon = True
    )
    render.start()
    render.join(0.5)
    assert render.is_alive() and host.sidecar.loaded
    done.set()
    render.join(10)
    other.join(10)
    assert not render.is_alive() and not host.sidecar.loaded


def test_stop_ends_the_wait_for_another_caption(host, monkeypatch):
    host.cards = [(8 * 1024, 7 * 1024)]
    other, done = _start_caption(host, monkeypatch)
    stop = threading.Event()
    render = threading.Thread(
        target = pup.make_room_for_render, args = (1024 * 1024, stop), daemon = True
    )
    render.start()
    stop.set()
    render.join(5)
    assert not render.is_alive() and host.sidecar.loaded
    done.set()
    other.join(10)


def test_with_room_a_picture_is_drawn_beside_another_caption(host, monkeypatch):
    host.cards = [(24 * 1024, 23 * 1024)]
    other, done = _start_caption(host, monkeypatch)
    pup.make_room_for_render(1024 * 1024, threading.Event())
    assert other.is_alive() and host.sidecar.loaded
    # A reading a moment old serves a picture of the same size, not a larger one.
    asked = []
    monkeypatch.setattr(pup, "_cards_without_torch", lambda: asked.append(1) or [(20000, 24576)])
    pup.make_room_for_render(1024 * 1024, threading.Event())
    assert not asked
    pup.make_room_for_render(2048 * 2048, threading.Event())
    assert asked
    done.set()
    other.join(10)


def test_with_pytorch_the_render_asks_nothing(host, monkeypatch):
    from core.inference import torch_free

    monkeypatch.setattr(torch_free, "torch_absent", lambda: False)
    monkeypatch.setattr(pup, "_sidecar", SimpleNamespace())
    pup.make_room_for_render(1024 * 1024, threading.Event())
