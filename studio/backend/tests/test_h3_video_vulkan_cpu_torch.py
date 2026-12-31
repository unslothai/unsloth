# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest

from core.inference import diffusion_engine_router as router
from core.inference import sd_cpp_backend, sd_cpp_engine, video_cpu_host, video_minimax_h3
from core.inference import video as video_mod
from core.inference.llama_cpp import LlamaCppBackend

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
    monkeypatch.setattr(video_mod, "_h3_vulkan_card_declined", False, raising = False)
    monkeypatch.setattr(video_mod, "_h3_vulkan_ram_short", {}, raising = False)
    monkeypatch.setattr(video_minimax_h3, "h3_native_host_budgets", lambda: (64 << 30, 0))
    monkeypatch.setattr(video_minimax_h3, "amdgpu_gtt_reading", lambda *_a: (30 << 30, True))
    monkeypatch.setattr(video_cpu_host, "cpu_video_host_capacity_mib", lambda *_a: 64 * 1024)
    target = types.SimpleNamespace(backend = "cpu", device = "cpu", dtype = None)
    monkeypatch.setattr(video_mod, "resolve_diffusion_device_target", lambda *_a, **_k: target)
    monkeypatch.setattr(sd_cpp_engine, "SdCppEngine", _Engine)
    monkeypatch.setattr(sd_cpp_backend, "_install_allowed", lambda: True)
    monkeypatch.setattr(sd_cpp_backend, "is_managed_binary", lambda _b: True)
    monkeypatch.setattr(sd_cpp_backend, "preferred_accelerator", lambda wanted, _card = None: wanted)

    installed: list[str] = []

    def _ensure(*, accelerator = "cpu", **_k):
        installed.append(accelerator)
        accelerator = accelerator.replace("auto", "cpu")
        binary = tmp_path / f"sd-{accelerator}" / "sd-cli"
        binary.parent.mkdir(exist_ok = True)
        binary.write_bytes(b"x")
        monkeypatch.setattr(sd_cpp_engine, "find_sd_cpp_binary", lambda: str(binary))
        return str(binary)

    monkeypatch.setattr(sd_cpp_engine, "find_sd_cpp_binary", lambda: None)
    monkeypatch.setattr(LlamaCppBackend, "_run_vulkan_probe", staticmethod(lambda *_a: []))
    monkeypatch.setattr(video_mod, "_h3_vulkan_rows_read", None)
    monkeypatch.setattr(sd_cpp_backend, "ensure_sd_cpp_binary", _ensure)
    monkeypatch.setattr(
        sd_cpp_backend,
        "_installed_accelerator_of",
        lambda binary: Path(binary).parent.name.removeprefix("sd-") if binary else None,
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
        backend = None,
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
        backend = backend or video_mod.VideoBackend()
        backend._run_load_h3_native(
            fam = video_mod._detect_load_family(REPO, None, "minimax-h3"),
            token = None,
            cancel_event = threading.Event(),
            repo_id = REPO,
            gguf_filename = kwargs.pop("gguf_filename", FILE),
            **kwargs,
        )
        return backend

    return types.SimpleNamespace(
        load = load, installed = installed, install = _ensure, monkeypatch = monkeypatch
    )


@pytest.mark.parametrize("listing", [RX5700, HALO], ids = ["rx5700xt", "radeon8060s"])
@pytest.mark.parametrize("mode", ["auto", "fast", "low_vram"])
def test_the_clip_renders_on_the_card_and_its_weights_stay_in_ram(pc, listing, mode):
    backend = pc.load(listing, memory_mode = mode)
    status = backend.status()
    assert status["device"] == "vulkan"
    flags = backend._state.pipe.offload_flags
    assert "--offload-to-cpu" in flags and "--max-vram" in flags and "--stream-layers" in flags
    assert pc.installed == ["vulkan"]


def test_a_replaced_pytorch_model_is_gone_when_its_memory_is_cleaned_up(pc):
    import dataclasses
    import gc
    import weakref

    class _Residency:
        pass

    backend = pc.load(RX5700)
    backend._state = dataclasses.replace(
        backend._state, engine = "diffusers", pipe = types.SimpleNamespace(), h3_residency = _Residency()
    )
    held = weakref.ref(backend._state.h3_residency)
    gone = []

    def _clean_up(*_a, **_k):
        gc.collect()
        gone.append(held() is None)

    pc.monkeypatch.setattr(video_mod, "clear_gpu_cache", _clean_up)
    pc.load(RX5700, backend = backend)
    assert backend._state.engine == "sd_cpp" and gone and gone[0]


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
    assert pc.load(RX5700).status()["device"] == "cpu"
    assert set(pc.installed) == {"vulkan"}
    assert video_mod.h3_gguf_takes_vulkan_card(REPO, FILE, new_load = True) is False
    pc.monkeypatch.setattr(video_minimax_h3, "h3_native_host_budgets", lambda: (64 << 30, 0))
    assert video_mod.h3_gguf_takes_vulkan_card(REPO, FILE) is False
    assert video_mod.h3_gguf_takes_vulkan_card(REPO, FILE, new_load = True) is True
    assert pc.load(RX5700).status()["device"] == "vulkan"


def test_a_refusal_the_free_ram_does_not_explain_is_not_tried_again_on_every_load(pc):
    pc.monkeypatch.setattr(video_minimax_h3, "amdgpu_gtt_reading", lambda *_a: (0, True))
    assert pc.load(RX5700).status()["device"] == "cpu"
    assert video_mod.h3_gguf_takes_vulkan_card(REPO, FILE, new_load = True) is False
    pc.monkeypatch.setattr(video_minimax_h3, "h3_native_host_budgets", lambda: (96 << 30, 0))
    assert video_mod.h3_gguf_takes_vulkan_card(REPO, FILE, new_load = True) is True


_MODULE_HELP = (
    _HELP + "  --flash-attn   on|off|auto or module assignments, e.g. auto,te=off,vae=on\n"
)


def _flash_attn(pc, listing, tmp_path):
    from core.inference.sd_cpp_args import (
        SdCppVideoGenParams,
        build_sd_cpp_server_command,
        build_sd_cpp_video_command,
    )

    pipe = pc.load(listing)._state.pipe
    binary = pipe.engine.binary
    commands = [
        build_sd_cpp_server_command(
            binary, pipe.files, host = "127.0.0.1", port = 1, offload = list(pipe.offload_flags)
        ),
        build_sd_cpp_video_command(
            binary,
            pipe.files,
            SdCppVideoGenParams(prompt = "a fox", width = 864, height = 480, num_frames = 124),
            output_path = str(tmp_path / "clip.webm"),
            offload = list(pipe.offload_flags),
        ),
    ]
    values = [[c[i + 1] for i, f in enumerate(c) if f == "--flash-attn"] for c in commands]
    assert values[0] == values[1] and not any("--diffusion-fa" in c for c in commands)
    return pipe, values[0]


@pytest.mark.parametrize(
    "name,uma,cores,denoiser",
    [
        ("AMD Radeon RX 6950 XT", 0, "none", "auto"),
        ("AMD Radeon RX 5700 XT (RADV NAVI10)", 0, "none", "auto"),
        ("AMD Radeon RX 7900 XTX (RADV NAVI31)", 0, "KHR_coopmat", "on"),
        ("AMD Radeon RX 9070 XT", 0, "KHR_coopmat", "on"),
        ("AMD Radeon 8060S Graphics (RADV GFX1151)", 1, "KHR_coopmat", "on"),
        ("AMD Radeon RX 6950 XT", 0, None, "on"),
    ],
)
def test_the_engine_times_flash_attention_only_without_matrix_cores(
    pc, monkeypatch, tmp_path, name, uma, cores, denoiser
):
    monkeypatch.setitem(globals(), "_HELP", _MODULE_HELP)
    listing = _listing(name, uma)
    if cores:
        listing = listing.replace("bf16: 0 |", f"bf16: 0 | int dot: 1 | matrix cores: {cores}")
    pipe, flash = _flash_attn(pc, listing, tmp_path)
    assert flash == [f"off,diffusion={denoiser},te=auto"]
    assert pipe.fit_inputs.plain_attn_bytes == ((2 << 30) if denoiser == "auto" else 0)


def test_the_card_that_renders_decides_not_the_processors_own_graphics(pc, monkeypatch, tmp_path):
    monkeypatch.setitem(globals(), "_HELP", _MODULE_HELP)
    first, second, rest = BOTH.split("\n", 2)
    listing = f"{first} matrix cores: none\n{second} matrix cores: KHR_coopmat\n{rest}"
    assert _flash_attn(pc, listing, tmp_path)[1] == ["off,diffusion=on,te=auto"]
    listing = f"{first} matrix cores: KHR_coopmat\n{second} matrix cores: none\n{rest}"
    assert _flash_attn(pc, listing, tmp_path)[1] == ["off,diffusion=auto,te=auto"]


def test_an_engine_without_module_flash_attention_keeps_the_old_flag(pc):
    listing = RX5700.replace("bf16: 0 |", "bf16: 0 | matrix cores: none")
    pipe = pc.load(listing)._state.pipe
    assert "--diffusion-fa" in pipe.offload_flags and "--flash-attn" not in pipe.offload_flags
    assert pipe.fit_inputs.plain_attn_bytes == 0


def test_plain_attention_is_part_of_the_memory_estimate(monkeypatch):
    monkeypatch.setattr(video_minimax_h3, "h3_native_host_budgets", lambda: (64 << 30, 0))
    monkeypatch.setattr(video_minimax_h3, "amdgpu_gtt_reading", lambda *_a: (30 << 30, True))
    monkeypatch.setattr(video_minimax_h3, "amdgpu_vram_free_bytes", lambda *_a: 6 << 30)
    spills = []
    monkeypatch.setattr(
        video_minimax_h3,
        "h3_native_memory_fit",
        lambda *_a, device_spill_bytes, **_k: spills.append(device_spill_bytes),
    )
    for extra in (0, 2 << 30):
        inputs = video_minimax_h3.H3NativeFitInputs(
            base_flags = (),
            accelerator = "vulkan",
            check_gtt = True,
            gtt_pci_slot = None,
            dit_bytes = 1,
            te_bytes = 1,
            vae_bytes = 1,
            device_name = "Vulkan0",
            pageable_offload = True,
            plain_attn_bytes = extra,
        )
        video_minimax_h3.h3_native_live_fit(inputs, "auto", 5 << 30)
    assert spills == [0, 1 << 30]


@pytest.mark.parametrize("engine", ["vulkan", "cuda"])
def test_an_installed_card_engine_stays_and_renders_on_the_processor(pc, engine):
    kept = pc.install(accelerator = engine)
    backend = pc.load(DESKTOP_RYZEN, pictures = "auto")
    pipe = backend._state.pipe
    assert backend.status()["device"] == "cpu"
    assert pipe.engine.binary == kept and set(pc.installed) == {engine}
    assert pipe.offload_flags[pipe.offload_flags.index("--backend") + 1] == "cpu"


def test_the_engine_is_decided_without_torch(tmp_path):
    code = (
        "import sys\n"
        "class NoTorch:\n"
        "    def find_spec(self, name, *_a):\n"
        "        if name.split('.')[0] == 'torch':\n"
        "            raise ModuleNotFoundError(name, name = name)\n"
        "sys.meta_path.insert(0, NoTorch())\n"
        "from core.inference import diffusion_engine_router as router, sd_cpp_engine, video\n"
        "sd_cpp_engine.find_sd_cpp_binary = lambda: None\n"
        "for pictures in ('vulkan', 'auto'):\n"
        "    router.image_install_accelerator = lambda _b: pictures\n"
        f"    print(*video.h3_gguf_engine({REPO!r}, {FILE!r}))\n"
    )
    env = {**os.environ, "HF_HOME": str(tmp_path), "UNSLOTH_STUDIO_HOME": str(tmp_path)}
    root = Path(video_mod.__file__).parents[2]
    run = subprocess.run(
        [sys.executable, "-c", code], cwd = root, env = env, capture_output = True, text = True
    )
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.splitlines()[-2:] == ["vulkan vulkan", "cpu auto"]


def test_the_next_model_may_count_the_ram_the_clips_server_holds(pc):
    from core.inference import gpu_residency

    backend = pc.load(RX5700)
    pc.monkeypatch.setattr(video_mod, "_backend", backend)
    pc.monkeypatch.setattr(gpu_residency, "outgoing_server_host_bytes", lambda: 33_000_000_000)
    assert video_mod._resident_video_cpu_release_gb() == 33.0


def test_an_unmeasured_shared_memory_gpu_keeps_the_processor_and_is_asked_once(pc):
    assert pc.load(DESKTOP_RYZEN).status()["device"] == "cpu"
    assert video_mod.h3_gguf_engine(REPO, FILE) == ("cpu", "vulkan")
    assert pc.load(DESKTOP_RYZEN).status()["device"] == "cpu"
    assert set(pc.installed) == {"vulkan"}


def test_a_vulkan_build_that_finds_no_card_falls_back_to_the_processor(pc):
    backend = pc.load(_CPU)
    assert backend.status()["device"] == "cpu"
    assert pc.installed == ["vulkan"]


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


DEFAULT = "minimax_h3_fl2va_pruned-UD-Q3_K_XL.gguf"


@pytest.fixture
def pc_32gb(pc, tmp_path):
    import psutil

    from core.inference import gpu_residency, sd_cpp_args
    from utils import host_memory

    names = (
        DEFAULT,
        video_minimax_h3.h3_text_encoder_filename(DEFAULT),
        video_minimax_h3.H3_VIDEO_VAE,
        video_minimax_h3.H3_AUDIO_VAE,
    )
    sizes = dict(zip((Path(n).name for n in names), (8.90, 16.97, 4.85, 0.56)))
    held = lambda name: tmp_path / Path(name).name  # noqa: E731
    size_of = os.path.getsize
    patch = pc.monkeypatch.setattr
    pc.monkeypatch.setitem(globals(), "_HELP", _HELP + "  --mmap\n")
    pc.monkeypatch.delenv(sd_cpp_args.SD_CPP_MMAP_ENV, raising = False)
    patch(sys, "platform", "linux")
    patch(router, "image_install_accelerator", lambda _backend: "vulkan")
    patch(sd_cpp_args, "vulkan_pageable_offload", lambda _binary: True)
    patch(sd_cpp_backend, "_LAST_DEVICE_LISTING", {})
    patch(gpu_residency, "_cached_pick", lambda _r, n: str(held(n)) if held(n).exists() else None)
    patch(
        video_mod.os.path,
        "getsize",
        lambda p: int(sizes[Path(p).name] * 2**30) if Path(p).name in sizes else size_of(p),
    )
    patch(host_memory, "host_ram_capacity_mib", lambda: 32 << 10)
    patch(psutil, "swap_memory", lambda: types.SimpleNamespace(total = 2 << 30))
    patch(video_minimax_h3, "h3_native_host_budgets", lambda: (28 << 30, 0))
    patch(video_minimax_h3, "amdgpu_gtt_reading", lambda *_a: (15 << 30, True))

    def restart():
        sd_cpp_backend._LAST_DEVICE_LISTING.clear()
        video_mod._h3_vulkan_ram_short.clear()

    pc.restart = restart
    pc.download = lambda: [held(n).write_bytes(b"x") for n in names]
    pc.takes = lambda: video_mod.h3_gguf_takes_vulkan_card(REPO, DEFAULT, new_load = True)
    return pc


@pytest.mark.parametrize("listing", [RX5700, BOTH], ids = ["rx5700xt", "beside_ryzen_graphics"])
def test_the_second_load_stays_on_the_card_that_reads_the_files_from_disk(pc_32gb, listing):
    for restarted in (False, False, True):
        if restarted:
            pc_32gb.restart()
        backend = pc_32gb.load(listing, gguf_filename = DEFAULT)
        assert backend.status()["device"] == "vulkan"
        assert "--mmap" in backend._state.pipe.offloaded_flags
        assert pc_32gb.takes() is True


def test_measured_graphics_that_share_the_ram_take_a_capped_part_of_it(pc_32gb):
    for restarted in (False, True):
        if restarted:
            pc_32gb.restart()
        backend = pc_32gb.load(HALO, gguf_filename = DEFAULT)
        assert backend.status()["device"] == "vulkan"
        flags = backend._state.pipe.offloaded_flags
        assert "--mmap" in flags and flags[flags.index("--max-vram") + 1] == "6.00"
        assert pc_32gb.takes() is True


@pytest.mark.parametrize(
    "listing, maps",
    [
        (RX5700, True),
        (HALO, True),
        (_listing("AMD Radeon(TM) 8060S Graphics", 1), True),
        (_listing("AMD Radeon 780M Graphics (RADV PHOENIX)", 1), False),
        (HALO.replace(" | uma: 1", ""), False),
    ],
    ids = ["discrete", "halo", "halo_windows", "780m", "unreadable"],
)
def test_with_rocm_torch_only_measured_graphics_map_the_files(pc_32gb, listing, maps):
    target = types.SimpleNamespace(backend = "rocm", device = "cuda", dtype = None)
    patch = pc_32gb.monkeypatch.setattr
    patch(video_mod, "resolve_diffusion_device_target", lambda *_a, **_k: target)
    patch(sd_cpp_backend, "h3_install_accelerator", lambda *_a: "vulkan")
    if maps:
        pipe = pc_32gb.load(listing, gguf_filename = DEFAULT)._state.pipe
        assert pipe.fit_inputs.mappable and "--mmap" in pipe.offloaded_flags
        return
    with pytest.raises(RuntimeError, match = "in system RAM while it renders"):
        pc_32gb.load(listing, gguf_filename = DEFAULT)


def test_unmeasured_graphics_that_share_the_ram_keep_the_processor_after_a_restart(pc_32gb):
    assert pc_32gb.load(DESKTOP_RYZEN, gguf_filename = DEFAULT).status()["device"] == "cpu"
    pc_32gb.restart()
    assert pc_32gb.takes() is False
    assert pc_32gb.load(DESKTOP_RYZEN, gguf_filename = DEFAULT).status()["device"] == "cpu"


def test_a_load_refused_for_little_free_ram_is_tried_again_once_there_is_more(pc_32gb):
    budgets = lambda gb: pc_32gb.monkeypatch.setattr(  # noqa: E731
        video_minimax_h3, "h3_native_host_budgets", lambda: (gb << 30, 0)
    )
    budgets(1)
    assert pc_32gb.load(RX5700, gguf_filename = DEFAULT).status()["device"] == "cpu"
    assert pc_32gb.takes() is False
    budgets(28)
    assert pc_32gb.takes() is True
    assert pc_32gb.load(RX5700, gguf_filename = DEFAULT).status()["device"] == "vulkan"


def test_more_free_ram_counts_although_the_free_swap_shrank(pc_32gb):
    def budgets(ram, swap):
        pc_32gb.monkeypatch.setattr(
            video_minimax_h3, "h3_native_host_budgets", lambda: (ram << 30, swap << 30)
        )

    budgets(8, 8)
    assert pc_32gb.load(HALO, gguf_filename = DEFAULT).status()["device"] == "cpu"
    budgets(10, 5)
    assert pc_32gb.takes() is False
    budgets(14, 4)
    assert pc_32gb.takes() is True
    assert pc_32gb.load(HALO, gguf_filename = DEFAULT).status()["device"] == "vulkan"


@pytest.mark.parametrize("engine", [None, "cpu"])
@pytest.mark.parametrize(
    "name,shares_ram,known,takes",
    [
        ("AMD Radeon RX 5700 XT", False, True, True),
        ("AMD Radeon 780M Graphics", True, True, False),
        ("AMD Radeon 8060S Graphics (RADV GFX1151)", True, True, True),
        ("AMD Radeon RX 5700 XT", False, False, False),
        ("Intel(R) Arc(TM) A770 Graphics", False, True, False),
    ],
)
def test_without_our_vulkan_engine_the_chat_engine_knows_the_card(
    pc_32gb, engine, name, shares_ram, known, takes
):
    pc_32gb.download()
    if engine:
        pc_32gb.install(accelerator = engine)
    row = {"name": name, "is_igpu": shares_ram, "type_known": known}
    pc_32gb.monkeypatch.setattr(
        LlamaCppBackend, "_run_vulkan_probe", staticmethod(lambda *_a: [row])
    )
    assert pc_32gb.takes() is takes


def test_the_load_request_never_waits_for_an_engine_install(pc_32gb):
    pc_32gb.load(RX5700, gguf_filename = DEFAULT)
    pc_32gb.restart()
    pc_32gb.monkeypatch.setattr(sd_cpp_backend, "_tree_installing", True)
    waited = []
    pc_32gb.monkeypatch.setattr(sd_cpp_backend, "_tree_reader", waited.append)
    assert pc_32gb.takes() is False
    assert waited == []
