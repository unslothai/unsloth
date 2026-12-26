# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""CPU-only torch beside a Radeon: a MiniMax-H3 GGUF video renders on the card pictures already use (Vulkan)."""

from __future__ import annotations

import threading
import types
from pathlib import Path

import pytest

from core.inference import diffusion_engine_router as router
from core.inference import sd_cpp_backend, sd_cpp_engine, video_minimax_h3
from core.inference import video as video_mod

REPO = "unsloth/MiniMax-H3-GGUF"
FILE = "minimax_h3_fl2va_pruned-Q4_K.gguf"
_HELP = (
    "stable-diffusion.cpp version 1\n  --max-vram\n  --stream-layers\n  --offload-to-cpu\n"
    "  --ref-video   MiniMax-H3 Ref2VA reference video frame directory\n"
)
_CPU = "CPU\tAMD Ryzen 5 3600 6-Core Processor\n"


def _listing(name: str, uma: int) -> str:
    return f"ggml_vulkan: 0 = {name} (radv) | uma: {uma} | fp16: 1 | bf16: 0 |\nVulkan0\t{name}\n{_CPU}"


RX5700 = _listing("AMD Radeon RX 5700 XT (RADV NAVI10)", 0)
HALO = _listing("AMD Radeon Graphics (RADV GFX1151)", 1)
DESKTOP_RYZEN = _listing("AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO)", 1)
# The processor's own graphics listed first: sd.cpp still renders on the card.
BOTH = (
    "ggml_vulkan: 0 = AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO) (radv) | uma: 1 | fp16: 1 | bf16: 0 |\n"
    "ggml_vulkan: 1 = AMD Radeon RX 5700 XT (RADV NAVI10) (radv) | uma: 0 | fp16: 1 | bf16: 0 |\n"
    "Vulkan0\tAMD Radeon Graphics (RADV RAPHAEL_MENDOCINO)\n"
    f"Vulkan1\tAMD Radeon RX 5700 XT (RADV NAVI10)\n{_CPU}"
)


class _Engine:
    def __init__(self, binary) -> None:
        self.binary = binary

    def version(self):
        return "stub-version"


@pytest.fixture
def pc(monkeypatch, tmp_path):
    """The real loader on a made-up PC; ``installed`` lists the engine builds it asked for, in order."""
    monkeypatch.setattr(video_mod, "_h3_vulkan_card_declined", False, raising = False)
    monkeypatch.setattr(video_mod, "_h3_vulkan_ram_short", {}, raising = False)
    monkeypatch.setattr(video_minimax_h3, "h3_native_host_budgets", lambda: (64 << 30, 0))
    monkeypatch.setattr(video_minimax_h3, "amdgpu_gtt_reading", lambda *_a: (30 << 30, True))
    target = types.SimpleNamespace(backend = "cpu", device = "cpu", dtype = None)
    monkeypatch.setattr(video_mod, "resolve_diffusion_device_target", lambda *_a, **_k: target)
    monkeypatch.setattr(sd_cpp_engine, "SdCppEngine", _Engine)
    monkeypatch.setattr(sd_cpp_backend, "_install_allowed", lambda: True)
    monkeypatch.setattr(sd_cpp_backend, "is_managed_binary", lambda _b: True)
    monkeypatch.setattr(sd_cpp_backend, "preferred_accelerator", lambda wanted, _card = None: wanted)

    installed: list[str] = []

    def _ensure(*, accelerator = "cpu", **_k):
        installed.append(accelerator)
        binary = tmp_path / f"sd-{'vulkan' if accelerator == 'vulkan' else 'cpu'}" / "sd-cli"
        binary.parent.mkdir(exist_ok = True)
        binary.write_bytes(b"x")
        return str(binary)

    monkeypatch.setattr(sd_cpp_backend, "ensure_sd_cpp_binary", _ensure)
    monkeypatch.setattr(
        sd_cpp_backend,
        "_installed_accelerator_of",
        lambda binary: "vulkan" if "sd-vulkan" in str(binary) else "cpu",
    )

    class _Api:
        def __init__(self, **_k):
            pass

        def model_info(self, *_a, **_k):
            return types.SimpleNamespace(siblings = [])

    monkeypatch.setattr("huggingface_hub.HfApi", _Api)

    def _download(_repo, wanted, *_a, **_k):
        path = tmp_path / Path(wanted).name
        path.write_bytes(b"x")
        return str(path)

    monkeypatch.setattr("utils.hf_xet_fallback.hf_hub_download_with_xet_fallback", _download)

    def load(
        listing: str,
        *,
        pictures: str = "vulkan",
        **kwargs,
    ):
        monkeypatch.setattr(router, "image_install_accelerator", lambda _backend: pictures)
        monkeypatch.setattr(
            sd_cpp_backend,
            "_sd_cpp_probe_output",
            lambda binary, *args: (
                (listing if "sd-vulkan" in str(binary) else _CPU)
                if args == ("--list-devices",)
                else _HELP
            ),
        )
        backend = video_mod.VideoBackend()
        backend._run_load_h3_native(
            fam = video_mod._detect_load_family(REPO, None, "minimax-h3"),
            token = None,
            cancel_event = threading.Event(),
            repo_id = REPO,
            gguf_filename = FILE,
            **kwargs,
        )
        return backend

    return types.SimpleNamespace(load = load, installed = installed, monkeypatch = monkeypatch)


@pytest.mark.parametrize("listing", [RX5700, HALO], ids = ["rx5700xt", "radeon8060s"])
@pytest.mark.parametrize("mode", ["auto", "fast", "low_vram"])
def test_the_clip_renders_on_the_card_and_its_weights_stay_in_ram(pc, listing, mode):
    backend = pc.load(listing, memory_mode = mode)
    status = backend.status()
    assert status["device"] == "vulkan"
    flags = backend._state.pipe.offload_flags
    assert "--offload-to-cpu" in flags and "--max-vram" in flags and "--stream-layers" in flags
    assert pc.installed == ["vulkan"]


def test_a_card_beside_the_processors_own_graphics_takes_the_clip(pc):
    backend = pc.load(BOTH)
    pipe = backend._state.pipe
    assert backend.status()["device"] == "vulkan"
    assert "diffusion=Vulkan1,te=Vulkan1,vae=Vulkan1" in pipe.offload_flags
    assert pipe.fit_inputs.uma is False
    assert pc.installed == ["vulkan"]


def test_without_a_vulkan_card_the_load_stays_as_it_was(pc):
    backend = pc.load(RX5700, pictures = "auto")
    assert backend.status()["device"] == "cpu"
    assert "--offload-to-cpu" not in backend._state.pipe.offload_flags
    assert pc.installed == ["auto"]


def test_a_pc_without_the_ram_keeps_the_processor(pc):
    pc.monkeypatch.setattr(video_minimax_h3, "h3_native_host_budgets", lambda: (2 << 30, 0))
    backend = pc.load(RX5700)
    assert backend.status()["device"] == "cpu"
    assert "--offload-to-cpu" not in backend._state.pipe.offload_flags
    assert pc.installed == ["vulkan", "auto"]
    # The next load does not swap the engine build again, until the route finds the RAM free.
    assert pc.load(RX5700).status()["device"] == "cpu"
    assert pc.installed == ["vulkan", "auto", "auto"]
    assert video_mod.h3_gguf_takes_vulkan_card(REPO, FILE, new_load = True) is False
    pc.monkeypatch.setattr(video_minimax_h3, "h3_native_host_budgets", lambda: (64 << 30, 0))
    assert video_mod.h3_gguf_takes_vulkan_card(REPO, FILE) is False
    assert video_mod.h3_gguf_takes_vulkan_card(REPO, FILE, new_load = True) is True
    assert pc.load(RX5700).status()["device"] == "vulkan"


def test_a_refusal_the_free_ram_does_not_explain_is_not_tried_again_on_every_load(pc):
    pc.monkeypatch.setattr(video_minimax_h3, "amdgpu_gtt_reading", lambda *_a: (0, True))
    assert pc.load(RX5700).status()["device"] == "cpu"
    assert pc.installed == ["vulkan", "auto"]
    assert video_mod.h3_gguf_takes_vulkan_card(REPO, FILE, new_load = True) is False
    pc.monkeypatch.setattr(video_minimax_h3, "h3_native_host_budgets", lambda: (96 << 30, 0))
    assert video_mod.h3_gguf_takes_vulkan_card(REPO, FILE, new_load = True) is True


def test_a_kept_vulkan_build_is_told_to_render_on_the_processor(pc, tmp_path):
    kept = tmp_path / "sd-vulkan" / "sd-cli"
    kept.parent.mkdir()
    kept.write_bytes(b"x")
    pc.monkeypatch.setattr(sd_cpp_backend, "ensure_sd_cpp_binary", lambda **_k: str(kept))
    backend = pc.load(DESKTOP_RYZEN)
    flags = backend._state.pipe.offload_flags
    assert backend.status()["device"] == "cpu"
    assert flags[flags.index("--backend") + 1] == "cpu"


def test_the_next_model_may_count_the_ram_the_clips_server_holds(pc):
    from core.inference import gpu_residency

    backend = pc.load(RX5700)
    pc.monkeypatch.setattr(video_mod, "_backend", backend)
    pc.monkeypatch.setattr(gpu_residency, "outgoing_server_host_bytes", lambda: 33_000_000_000)
    assert video_mod._resident_video_cpu_release_gb() == 33.0


def test_an_unmeasured_shared_memory_gpu_keeps_the_processor_and_is_asked_once(pc):
    assert pc.load(DESKTOP_RYZEN).status()["device"] == "cpu"
    assert pc.installed == ["vulkan", "auto"]
    assert pc.load(DESKTOP_RYZEN).status()["device"] == "cpu"
    assert pc.installed == ["vulkan", "auto", "auto"]


def test_a_vulkan_build_that_finds_no_card_falls_back_to_the_processor(pc):
    backend = pc.load(_CPU)
    assert backend.status()["device"] == "cpu"
    assert pc.installed == ["vulkan", "cpu"]


@pytest.mark.parametrize("ram_gb,takes", [(32, False), (48, True)])
def test_the_route_asks_the_whole_ram_before_it_claims_the_card(pc, tmp_path, ram_gb, takes):
    import psutil

    from core.inference import gpu_residency
    from utils import host_memory

    sizes = iter([10.64, 16.97, 4.85, 0.56])
    held = tmp_path / "file"
    held.write_bytes(b"x")
    pc.monkeypatch.setattr(router, "image_install_accelerator", lambda _backend: "vulkan")
    pc.monkeypatch.setattr(gpu_residency, "_cached_pick", lambda *_a: str(held))
    pc.monkeypatch.setattr(video_mod.os.path, "getsize", lambda _p: int(next(sizes) * 2**30))
    pc.monkeypatch.setattr(host_memory, "host_ram_capacity_mib", lambda: ram_gb << 10)
    pc.monkeypatch.setattr(psutil, "swap_memory", lambda: types.SimpleNamespace(total = 2 << 30))
    assert video_mod.h3_gguf_takes_vulkan_card(REPO, FILE) is takes
