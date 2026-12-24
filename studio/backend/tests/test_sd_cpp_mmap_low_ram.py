# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import threading
import types

import pytest

from core.inference import diffusion_small_host, sd_cpp_args, sd_cpp_backend, sd_cpp_multigpu
from core.inference import video as v
from core.inference import video_minimax_h3 as h3
from utils import host_memory

GIB = 1024**3
AUTO = ("--offload-to-cpu", "--diffusion-fa", "--max-vram", "-1")
LOW_VRAM = (
    "--offload-to-cpu",
    "--clip-on-cpu",
    "--diffusion-fa",
    "--vae-tiling",
    "--max-vram",
    "-1",
)
# Published sizes: Q4_K denoiser, Q4_K_M encoder, video + audio VAE (33 GiB).
Q4 = dict(dit_bytes = int(10.64 * GIB), te_bytes = int(16.97 * GIB), vae_bytes = int(5.41 * GIB))


def _fit(
    flags,
    mode,
    host,
    *,
    mappable = True,
    accelerator = "cuda",
    gtt = None,
    swap = 0,
):
    return h3.h3_native_memory_fit(
        flags,
        accelerator = accelerator,
        memory_mode = mode,
        pinned_free_bytes = gtt,
        host_ram_bytes = int(host * GIB),
        host_swap_bytes = int(swap * GIB),
        mappable = mappable,
        env = {},
        **Q4,
    )


@pytest.mark.parametrize("host", [3, 8, 16, 30])
@pytest.mark.parametrize("mode", ["auto", "balanced"])
def test_h3_weights_ram_cannot_hold_are_mapped(host, mode):
    assert _fit(AUTO, mode, host, mappable = False).refusal
    fit = _fit(AUTO, mode, host)
    assert fit.refusal is None and fit.flags == AUTO + ("--mmap",)
    assert "33.0 GiB" in fit.note and "disk" in fit.note


@pytest.mark.parametrize(
    "flags, mode, host, swap",
    [
        (AUTO, "auto", 40, 0),
        (AUTO, "balanced", 40, 0),
        (LOW_VRAM, "low_vram", 40, 0),
        (AUTO, "auto", 25, 20),
    ],
)
def test_h3_with_room_keeps_its_flags(flags, mode, host, swap):
    fit = _fit(flags, mode, host, swap = swap)
    assert fit == _fit(flags, mode, host, swap = swap, mappable = False)
    assert "--mmap" not in fit.flags and fit.refusal is None


def test_h3_below_the_render_overhead_is_still_refused():
    assert _fit(AUTO, "auto", 2.9).refusal


def test_h3_low_vram_counts_the_encoder_the_cpu_loads():
    fit = _fit(LOW_VRAM, "low_vram", 16)
    assert fit.flags == LOW_VRAM and "Memory mode to Auto" in fit.refusal
    assert "Memory mode to Auto" not in _fit(LOW_VRAM, "low_vram", 16, mappable = False).refusal
    assert _fit(LOW_VRAM, "low_vram", 22).flags == LOW_VRAM + ("--mmap",)


def test_h3_gtt_shortage_is_not_answered_with_mmap():
    fit = _fit(AUTO, "auto", 60, accelerator = "vulkan", gtt = 8 * GIB)
    assert "GTT" in fit.refusal and "--mmap" not in fit.flags


@pytest.mark.parametrize("mode", ["auto", "balanced"])
def test_h3_launch_carries_the_flag_in_every_mode(monkeypatch, mode):
    inputs = h3.H3NativeFitInputs(
        base_flags = AUTO,
        accelerator = "cuda",
        check_gtt = False,
        gtt_pci_slot = None,
        device_name = "CUDA0",
        mappable = True,
        **Q4,
    )
    runtime = types.SimpleNamespace(fit_inputs = inputs)
    render = [*AUTO, *sd_cpp_args.device_backend_flags("CUDA0", list(AUTO))]
    monkeypatch.setattr(h3, "h3_native_host_budgets", lambda: (8 * GIB, 0))
    flags = v._h3_launch_flags(runtime, render, mode)
    assert flags.count("--mmap") == 1 and [f for f in flags if f != "--mmap"] == render
    monkeypatch.setattr(h3, "h3_native_host_budgets", lambda: (64 * GIB, 0))
    assert v._h3_launch_flags(runtime, render, mode) == render
    assert v._h3_launch_flags(runtime, flags, mode) == render


@pytest.mark.parametrize("live_mmap, free, released", [(1, 8, 0), (1, 64, 1), (0, 8, 0)])
def test_h3_server_reading_from_disk_is_replaced_once_ram_is_back(
    monkeypatch, live_mmap, free, released
):
    inputs = h3.H3NativeFitInputs(
        base_flags = AUTO,
        accelerator = "cuda",
        check_gtt = False,
        gtt_pci_slot = None,
        device_name = "CUDA0",
        mappable = True,
        **Q4,
    )
    render = [*AUTO, *sd_cpp_args.device_backend_flags("CUDA0", list(AUTO))]
    live = render + ["--mmap"] * live_mmap
    stopped = []
    slot = types.SimpleNamespace(
        alive_signature = lambda: ("sd-server", (), tuple(live), ()),
        release = lambda reason: stopped.append(reason) or True,
        is_alive = lambda: not stopped,
    )
    runtime = types.SimpleNamespace(fit_inputs = inputs, server_slot = slot)
    monkeypatch.setattr(h3, "h3_native_host_budgets", lambda: (free * GIB, 0))
    flags = v._h3_offloaded_render_flags(runtime, render, render_resident = False, memory_mode = "auto")
    assert len(stopped) == released and flags == (render if released else live)


def test_h3_advice_names_the_gguf_that_reads_from_disk():
    advice = h3.h3_gguf_host_advice(12 * GIB, True)
    assert "Load the GGUF artifact instead" in advice and "disk" in advice
    assert "does not fit" in h3.h3_gguf_host_advice(12 * GIB, False)
    assert "does not fit" in h3.h3_gguf_host_advice(2 * GIB, True)
    assert h3.h3_gguf_host_advice(64 * GIB, True) == " Load the GGUF artifact instead."


@pytest.fixture
def image_host(monkeypatch, tmp_path):
    monkeypatch.delenv(sd_cpp_args.SD_CPP_MMAP_ENV, raising = False)
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setattr(sd_cpp_backend, "_RAM_SETTLE_S", 0.0)
    monkeypatch.setattr(sd_cpp_backend, "_sd_cpp_probe_output", lambda *a: "  --mmap   map weights")
    paths, sizes = {}, {}
    for name, size in (("diffusion_model", 7), ("llm", 4), ("vae", 1)):
        paths[name] = str(tmp_path / name)
        sizes[paths[name]] = size * 1024
    monkeypatch.setattr(sd_cpp_multigpu, "file_mib", lambda path: sizes.get(path, 0))
    binary = tmp_path / "sd-server"
    binary.write_bytes(b"x")
    files = sd_cpp_args.SdCppModelFiles(**paths)

    def run(
        free,
        offload = ("--offload-to-cpu", "--diffusion-fa"),
        device = "cuda",
        commit = None,
    ):
        monkeypatch.setattr(
            diffusion_small_host,
            "host_ram_mib",
            lambda: (32 * 1024, None if free is None else free * 1024),
        )
        monkeypatch.setattr(
            diffusion_small_host, "host_commit_mib", lambda: commit and commit * 1024
        )
        return sd_cpp_backend._with_mmap_when_ram_short(
            offload, files, str(binary), device, threading.Event()
        )

    return run


def test_image_load_short_of_ram_maps_its_weights(image_host):
    flags = image_host(8)
    assert flags == ("--offload-to-cpu", "--diffusion-fa", "--mmap")
    assert image_host(8, offload = flags) == flags
    # Windows refuses the allocation at the commit limit, whatever RAM is free.
    assert "--mmap" in image_host(30, commit = 8)


def test_image_load_with_room_or_nothing_to_map_is_unchanged(image_host, monkeypatch):
    plain = ("--offload-to-cpu", "--diffusion-fa")
    assert image_host(24) == plain
    assert image_host(None) == plain
    assert image_host(8, device = "cpu") == plain
    assert image_host(8, offload = ()) == ()
    monkeypatch.setenv(sd_cpp_args.SD_CPP_MMAP_ENV, "0")
    assert image_host(8) == plain
    monkeypatch.delenv(sd_cpp_args.SD_CPP_MMAP_ENV)
    monkeypatch.setattr("sys.platform", "darwin")
    assert image_host(8) == plain


def test_ram_still_being_given_back_is_waited_for(monkeypatch):
    readings = [-9000, -10, 500]
    monkeypatch.setattr(sd_cpp_backend, "_offload_host_spare_mib", lambda files: readings.pop(0))
    assert sd_cpp_backend._settled_host_spare_mib(None, threading.Event()) == 500
    cancelled = threading.Event()
    cancelled.set()
    monkeypatch.setattr(sd_cpp_backend, "_offload_host_spare_mib", lambda files: -1)
    assert sd_cpp_backend._settled_host_spare_mib(None, cancelled) == -1


def test_a_build_without_the_flag_is_never_sent_it(image_host, monkeypatch):
    sd_cpp_args._flag_in_help.cache_clear()
    monkeypatch.setattr(sd_cpp_backend, "_sd_cpp_probe_output", lambda *a: "  --offload-to-cpu")
    assert "--mmap" not in image_host(8)
    sd_cpp_args._flag_in_help.cache_clear()


def test_the_flag_reaches_the_command_once(monkeypatch):
    for forced in ("", "1"):
        monkeypatch.setenv(sd_cpp_args.SD_CPP_MMAP_ENV, forced)
        for platform in ("linux", "win32", "darwin"):
            monkeypatch.setattr("sys.platform", platform)
            assert sd_cpp_args.mmap_flags("/b/sd-cli", None, ["--offload-to-cpu", "--mmap"]) == []


def test_a_restart_on_the_cpu_leaves_the_choice_to_the_build():
    flags = sd_cpp_backend._cpu_backend_offload(
        ["--offload-to-cpu", "--diffusion-fa", "--mmap", "--backend", "CUDA0"], None, None
    )
    assert flags == ["--offload-to-cpu", "--diffusion-fa"]


def test_h3_next_clip_is_not_refused_for_the_weights_its_own_server_maps(monkeypatch, tmp_path):
    monkeypatch.delenv(h3.H3_NATIVE_FIT_ENV, raising = False)
    monkeypatch.setattr(host_memory, "CGROUP_ROOT", str(tmp_path))
    monkeypatch.setattr(host_memory, "PROC_SELF_CGROUP", str(tmp_path / "self"))
    monkeypatch.setattr(host_memory, "system_available_mib", lambda: 64 * 1024)
    (tmp_path / "self").write_text("0::/\n")
    (tmp_path / "memory.max").write_text(str(8 * GIB))
    (tmp_path / "memory.current").write_text(str(7 * GIB))
    stat = f"inactive_file 0\nactive_file {5 * GIB}\nfile_mapped {5 * GIB}\n"
    (tmp_path / "memory.stat").write_text(stat)
    assert h3.h3_native_render_overhead_refusal()
    assert h3.h3_native_render_overhead_refusal(from_disk = True) is None
    (tmp_path / "memory.stat").write_text(stat + f"file_dirty {4 * GIB}\n")
    assert h3.h3_native_render_overhead_refusal(from_disk = True)


@pytest.mark.parametrize("keeps_repack", [True, False])
def test_modules_on_the_cpu_need_a_build_that_keeps_their_repack(
    image_host, monkeypatch, keeps_repack
):
    monkeypatch.setattr(sd_cpp_args, "sd_cpp_mmap_keeps_cpu_repack", lambda binary: keeps_repack)
    for module in ("--clip-on-cpu", "--vae-on-cpu"):
        assert ("--mmap" in image_host(8, offload = ("--offload-to-cpu", module))) is keeps_repack
    assert "--mmap" in image_host(8)
