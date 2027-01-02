# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import struct
import sys
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import routes.inference as inf
import routes.video as video_routes
from auth.authentication import authenticated_via_api_key, get_current_subject
from core.inference import (
    diffusion_engine_router as router,
    diffusion_memory,
    gpu_arbiter,
    gpu_residency,
    model_slots,
    orchestrator,
    sd_cpp_args,
    sd_cpp_backend,
    sd_cpp_engine,
    torch_free,
    video as video_module,
    video_cpu_host,
    video_sd_cpp,
)
from core.inference.llama_cpp import LlamaCppBackend
from utils import multi_model_settings
from utils.hardware import hardware

NVIDIA = {"vendor": "nvidia", "index": 0, "name": "NVIDIA GeForce RTX 4070", "memory_total_gb": 12}
RADEON = {"vendor": "amd", "index": 0, "name": "AMD Radeon RX 7800 XT", "memory_total_gb": 16}
UHD = {"vendor": "intel", "index": 0, "name": "Intel UHD Graphics", "xpu_class": False}
# name: (system, cards, build of the installed engine, a Vulkan driver is there, runs on a graphics chip)
MACHINES = {
    "windows-cuda": ("win32", [NVIDIA], "cuda", True, True),
    "linux-cuda": ("linux", [NVIDIA], "cuda", True, True),
    "windows-vulkan": ("win32", [RADEON], "vulkan", True, True),
    "linux-vulkan": ("linux", [RADEON], "vulkan", True, True),
    "linux-rocm-kept": ("linux", [RADEON], "rocm", False, True),
    "mac-metal": ("darwin", [], "cpu", True, True),
    "mac-vm": ("darwin", [], "cpu", True, False),
    "windows-cpu": ("win32", [], "cpu", True, False),
    "linux-cpu": ("linux", [UHD], "cpu", True, False),
}
PICKS = {
    "image": ("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf"),
    "video": ("unsloth/Wan2.2-TI2V-5B-GGUF", "Wan2.2-TI2V-5B-Q4_K_M.gguf"),
}


class _Server:
    def __init__(self, media):
        self.media = media

    def is_alive(self):
        return self.media.process_up

    weights_read = property(lambda self: self.media.weights_read)
    weights_on_device = None


class _Slot:
    def __init__(self, server):
        self._server = server

    launched_flags = property(lambda self: self._server.media.flags)


class _Media:
    def __init__(self, real, engine):
        self._state = None
        self._real, self._engine = real, engine

    runs_off_torch_device = False
    process_up = weights_read = True
    flags = ()
    is_loaded = property(lambda self: self._state is not None)

    def __getattr__(self, name):
        return getattr(self._real, name)

    def preflight_base_access(self, *_a, **_k):
        return None

    def loading_repo_ids(self):
        return ()

    def generate_progress(self):
        return {"active": False}

    def begin_load(self, repo_id, **_k):
        server = _Server(self)
        held = (
            {"pipe": SimpleNamespace(server_slot = _Slot(server))}
            if self._engine == "native"
            else {"mode": "server", "server": server, "offload_flags": self.flags}
        )
        self._state = SimpleNamespace(repo_id = repo_id, family = None, **held)
        return self.status()

    def unload(self):
        self._state = None
        return self.status()

    def status(self):
        if self._state is None:
            return {"loaded": False}
        return {"loaded": True, "repo_id": self._state.repo_id, "engine": self._engine}


class _Llama(LlamaCppBackend):
    up = False
    is_loaded = is_active = property(lambda self: self.up)
    holds_no_vram = False

    def load_model(self, *_a, **_k):
        self.up = True
        return True

    def unload_model(self, *_a, **_k):
        self.up = False
        return True


@pytest.fixture
def studio(monkeypatch, tmp_path):
    from core.inference.diffusion import get_diffusion_backend

    image = _Media(get_diffusion_backend(), "sd_cpp")
    video = _Media(video_module.VideoBackend(), "native")
    llama = _Llama()
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(torch_free, "_torch_spec", lambda: None)
    monkeypatch.setattr(sd_cpp_args, "torch_spec", lambda: None)
    monkeypatch.setattr(hardware, "DEVICE", hardware.DeviceType.CPU)
    for name, value in (
        ("_owner", None),
        ("_residents", {}),
        ("_accounts", {}),
        ("_media_needs", {}),
    ):
        monkeypatch.setattr(gpu_arbiter, name, value)
    monkeypatch.setattr("core.inference.diffusion.get_diffusion_backend", lambda: image)
    monkeypatch.setattr(video_module, "get_video_backend", lambda: video)
    monkeypatch.setattr(router, "get_active_diffusion_engine", lambda: image)
    monkeypatch.setattr(router, "engine_for", lambda _name: image)
    monkeypatch.setattr(router, "_active_engine_name", "sd_cpp")
    monkeypatch.setattr(router, "select_and_activate_engine", lambda *_a, **_k: image)
    monkeypatch.setattr(router, "predict_engine", lambda *_a, **_k: "sd_cpp")
    monkeypatch.setattr(inf, "_llama_cpp_backend", llama)
    monkeypatch.setattr(
        orchestrator,
        "_inference_backend",
        SimpleNamespace(
            active_model_name = None,
            models = {},
            loading_models = (),
            _shutdown_subprocess = lambda **_k: True,
        ),
    )
    monkeypatch.setattr(model_slots, "slots", [])
    monkeypatch.setattr(model_slots, "stuck", [])
    for name, answer in (
        ("_nvidia_adapter_present", lambda: False),
        ("_accessible_render_vendors", lambda vendors: set(vendors)),
        ("_masked_vendors", set),
        ("_hardware_vulkan_driver", lambda _v: True),
    ):
        monkeypatch.setattr(router, name, answer)
    monkeypatch.setattr(sd_cpp_engine, "llama_cpp_cuda_major", lambda: 13)
    monkeypatch.setattr(sd_cpp_engine, "_llama_server_binary", lambda: None)
    monkeypatch.setattr(sd_cpp_backend, "find_sd_server_binary", lambda: "/x/sd-server")
    monkeypatch.setattr(sd_cpp_backend, "find_sd_cpp_binary", lambda: "/x/sd-cli")
    # Pictures with their weights on the card; test_when_they_fit_without_torch.py has the other plan.
    monkeypatch.setattr(sd_cpp_backend, "streamed_card_peak_mib", lambda *_a: None)
    monkeypatch.setattr(video_cpu_host, "cpu_video_host_capacity_mib", lambda *_a: 64 * 1024)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
    gguf = tmp_path / "chat-Q4_K_M.gguf"
    key, value = b"general.architecture", b"llama"
    gguf.write_bytes(
        b"GGUF"
        + struct.pack("<IQQ", 3, 0, 1)
        + struct.pack("<Q", len(key))
        + key
        + struct.pack("<IQ", 8, len(value))
        + value
    )

    app = FastAPI()
    app.include_router(inf.router, prefix = "/api/inference")
    app.include_router(inf.studio_router, prefix = "/api/inference")
    app.include_router(video_routes.router, prefix = "/api/inference")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    client = TestClient(app)

    def machine(name):
        system, cards, build, vulkan, _gpu = MACHINES[name]
        arch = {"linux": "x86_64", "win32": "AMD64", "darwin": "arm64"}[system]
        for module in (router, video_sd_cpp):
            monkeypatch.setattr(
                module, "sys", SimpleNamespace(platform = system, modules = sys.modules)
            )
        monkeypatch.setattr(router, "platform", SimpleNamespace(machine = lambda: arch))
        monkeypatch.setattr(router, "_vulkan_loader_loads", lambda: vulkan)
        monkeypatch.setattr(router, "_physical_inventory", lambda: {"devices": list(cards)})
        monkeypatch.setattr(sd_cpp_args, "apple_silicon_machine", lambda: system == "darwin")
        monkeypatch.setattr(sd_cpp_args, "metal_is_paravirtual", lambda: name == "mac-vm")
        monkeypatch.setattr(sd_cpp_backend, "_installed_accelerator_of", lambda _b: build)

    def memory(free_mib):
        monkeypatch.setattr(
            LlamaCppBackend,
            "_get_gpu_memory",
            staticmethod(lambda *_a, **_k: [(0, free_mib, free_mib)]),
        )
        monkeypatch.setattr(
            gpu_residency, "_metal_pool", lambda: ({0: {"free_mib": free_mib, "metal": True}}, None)
        )
        monkeypatch.setattr(gpu_residency, "_cached_pick", lambda _repo, name: name)
        monkeypatch.setattr(diffusion_memory, "file_size_mib", lambda _path: 2048)

    def mode(value):
        multi_model_settings.invalidate_multi_model_cache()
        monkeypatch.setattr(multi_model_settings, "get_multi_model_mode", lambda: value)

    def load(kind):
        if kind == "chat":
            return client.post("/api/inference/load", json = {"model_path": str(gguf)})
        repo, name = PICKS[kind]
        path = {"image": "images", "video": "video"}[kind]
        return client.post(
            f"/api/inference/{path}/load", json = {"model_path": repo, "gguf_filename": name}
        )

    def loaded():
        return {
            k
            for k, up in (
                ("chat", llama.up),
                ("image", image.is_loaded),
                ("video", video.is_loaded),
            )
            if up
        }

    return SimpleNamespace(
        machine = machine,
        mode = mode,
        load = load,
        loaded = loaded,
        memory = memory,
        media = {"image": image, "video": video},
    )


ORDERS = [(a, b) for a in ("chat", "image", "video") for b in ("chat", "image", "video") if a != b]
ON_A_GPU = [name for name, machine in MACHINES.items() if machine[-1]]


@pytest.mark.parametrize("first, second", ORDERS)
@pytest.mark.parametrize("name", MACHINES)
def test_off_keeps_one_model_on_the_graphics_chip(studio, name, first, second):
    studio.machine(name)
    studio.mode("off")
    assert studio.load(first).status_code == 200
    assert studio.loaded() == {first}
    answer = studio.load(second)
    assert answer.status_code == 200, answer.text
    assert studio.loaded() == ({second} if name in ON_A_GPU else {first, second})
    if name in ON_A_GPU and first != "chat":
        assert answer.json()["evicted"] == [PICKS[first][0]]


@pytest.mark.parametrize("first, second", ORDERS)
@pytest.mark.parametrize("mode", ["fit", "always"])
@pytest.mark.parametrize("name", ["windows-cuda", "linux-vulkan", "mac-metal"])
def test_on_keeps_both_models_that_fit(studio, name, mode, first, second):
    studio.machine(name)
    studio.mode(mode)
    studio.memory(60_000)
    assert studio.load(first).status_code == 200
    answer = studio.load(second)
    assert answer.status_code == 200, answer.text
    assert studio.loaded() == {first, second} and answer.json()["evicted"] == []


@pytest.mark.parametrize("first, second", [pair for pair in ORDERS if pair[1] != "chat"])
@pytest.mark.parametrize("name", ["windows-cuda", "mac-metal"])
def test_on_a_full_card_fit_replaces_and_always_refuses(studio, name, first, second):
    studio.machine(name)
    studio.memory(6_000)
    studio.mode("always")
    assert studio.load(first).status_code == 200
    answer = studio.load(second)
    assert answer.status_code == 409 and answer.headers["x-unsloth-refusal"] == "multi-model-always"
    assert studio.loaded() == {first}
    studio.mode("fit")
    assert studio.load(second).status_code == 200
    assert studio.loaded() == {second}


@pytest.mark.parametrize("name", ["windows-cuda", "linux-vulkan", "mac-metal"])
@pytest.mark.parametrize("missing", ["process_up", "weights_read"])
@pytest.mark.parametrize("first, second", [("video", "image"), ("image", "video")])
def test_a_model_whose_weights_are_not_read_yet_still_needs_its_room(
    studio, name, first, second, missing
):
    studio.machine(name)
    # The video is priced at its largest listed clip (1216x704).
    card = 30_500 if second == "image" else 26_500
    studio.memory(24_000 if name == "mac-metal" else card)
    studio.mode("always")
    assert studio.load(first).status_code == 200
    setattr(studio.media[first], missing, False)
    assert gpu_residency.media_unallocated_mib() == gpu_residency.media_held_mib() != {}
    assert studio.load(second).status_code == 409
    setattr(studio.media[first], missing, True)
    assert studio.load(second).status_code == 200
    assert studio.loaded() == {first, second}


def test_weights_parked_in_ram_reserve_the_headroom_and_free_nothing_when_replaced(studio):
    studio.machine("windows-cuda")
    studio.memory(24_000)
    studio.mode("fit")
    image = studio.media["image"]
    image.flags, image.weights_read = ("--offload-to-cpu",), False
    assert studio.load("image").status_code == 200
    need = gpu_residency.media_held_mib()[0]
    assert gpu_residency.media_unallocated_mib() == {0: 8192}
    assert gpu_residency.media_owner_held_mib("diffusion") is None

    def free_for_the_next_one():
        return gpu_residency.can_load_alongside("diffusion", {0: 1})[1]["free_mib"][0]

    assert free_for_the_next_one() == 24_000
    image._state.offload_flags, image.weights_read = (), True
    assert free_for_the_next_one() == 24_000 + need - 8192
    image._state.server.weights_on_device = False
    assert free_for_the_next_one() == 24_000
    image._state.server.weights_on_device = None
    image._state.offload_flags = ("--params-backend", "te=cpu")
    image._state.files = SimpleNamespace(diffusion_model = "dit", vae = "vae")
    assert free_for_the_next_one() == 24_000 + 2 * 2048
    assert gpu_residency.media_owner_held_mib("diffusion") == 2 * 2048


@pytest.mark.parametrize(
    "cards", [[], [(0, 20_000, 24_000), (1, 20_000, 24_000)], [(0, 20_000, 0)]]
)
def test_unreadable_memory_counts_as_no_room(studio, monkeypatch, cards):
    studio.machine("linux-vulkan")
    studio.mode("fit")
    studio.memory(60_000)
    monkeypatch.setattr(LlamaCppBackend, "_get_gpu_memory", staticmethod(lambda *_a, **_k: cards))
    assert studio.load("chat").status_code == studio.load("image").status_code == 200
    assert studio.loaded() == {"image"}


@pytest.mark.parametrize("offline", [True, False])
def test_a_file_still_to_be_downloaded_is_priced_by_its_size_on_the_hub(
    studio, monkeypatch, offline
):
    studio.machine("windows-cuda")
    studio.memory(60_000)
    studio.mode("fit")
    monkeypatch.setattr(
        gpu_residency, "_cached_pick", lambda _repo, name: name if "z-image" in name else None
    )
    monkeypatch.setattr("core.inference.diffusion_component_sizes.hub_disabled", lambda: offline)
    monkeypatch.setattr("core.inference.diffusion._hub_file_size", lambda *_a: 2048 * 1024 * 1024)
    assert studio.load("chat").status_code == studio.load("image").status_code == 200
    assert studio.loaded() == ({"image"} if offline else {"chat", "image"})


@pytest.mark.parametrize("name", MACHINES)
def test_an_automatic_switch_knows_whether_the_load_takes_the_chip(studio, name):
    from core.inference.media_switch_backends import load_takes_the_gpu
    studio.machine(name)
    assert load_takes_the_gpu() is (name in ON_A_GPU)
