# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import threading
import types

import pytest

from core.inference import (
    diffusion_small_host,
    sd_cpp_args,
    sd_cpp_backend,
    sd_cpp_engine,
    sd_cpp_multigpu,
)
from core.inference import video as v
from core.inference import video_minimax_h3 as h3
from utils import host_memory

from ._sparse_file import extend_sparse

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


@pytest.mark.parametrize("mode", ["auto", "balanced"])
@pytest.mark.parametrize("host, swap", [(10, 0), (20, 0), (32, 4), (24, 16)])
def test_h3_on_a_mac_keeps_the_encoder_on_the_gpu(mode, host, swap):
    """Metal page-locks nothing: no refusal, no text encoder on the CPU, no flag a Mac launch adds by itself."""
    fit = _fit(AUTO, mode, host, swap = swap, accelerator = "metal")
    assert fit.refusal is None and fit.flags == AUTO
    assert "from the disk" in fit.notice
    roomy = _fit(AUTO, mode, 40, accelerator = "metal")
    assert roomy == h3.H3NativeFit(AUTO)


def test_h3_on_a_mac_without_mapping_needs_ram_and_swap_for_the_weights():
    assert _fit(AUTO, "balanced", 24, swap = 16, accelerator = "metal", mappable = False).flags == AUTO
    assert "36.0 GiB" in _fit(AUTO, "auto", 24, accelerator = "metal", mappable = False).refusal


def test_h3_on_a_mac_below_the_floor_is_refused():
    fit = _fit(AUTO, "auto", 9.9, swap = 30, accelerator = "metal")
    assert "needs about 10.0 GiB of free memory on a Mac" in fit.refusal
    # Low VRAM loads the encoder into RAM of its own: Auto is the way out.
    low = _fit(LOW_VRAM, "low_vram", 20, accelerator = "metal")
    assert "Memory mode to Auto" in low.refusal
    assert _fit(LOW_VRAM, "low_vram", 28, accelerator = "metal").flags == LOW_VRAM
    swapping = _fit(LOW_VRAM, "low_vram", 24, swap = 16, accelerator = "metal")
    assert swapping == h3.H3NativeFit(LOW_VRAM)  # as before: the encoder it loads can swap


@pytest.mark.parametrize("mode", ["auto", "balanced"])
def test_h3_on_a_mac_counts_an_encoder_the_launch_puts_on_the_cpu(monkeypatch, mode):
    monkeypatch.setattr(sd_cpp_args, "metal_text_encoder_flags", lambda: ["--clip-on-cpu"])
    fit = _fit(AUTO, mode, 17, accelerator = "metal")
    assert "needs about 27.0 GiB" in fit.refusal and "Set Memory mode" not in fit.refusal
    roomy = _fit(AUTO, mode, 28, accelerator = "metal")
    assert roomy.refusal is None and roomy.flags == AUTO


def test_h3_on_a_mac_the_cpu_encoder_retry_is_fitted_again(monkeypatch):
    inputs = h3.H3NativeFitInputs(
        base_flags = AUTO,
        accelerator = "metal",
        check_gtt = False,
        gtt_pci_slot = None,
        device_name = None,
        mappable = True,
        **Q4,
    )
    runtime = types.SimpleNamespace(fit_inputs = inputs)
    latched = []
    monkeypatch.setattr(
        sd_cpp_args, "metal_te_cpu_rung", lambda *a: not latched and not latched.append(1)
    )
    monkeypatch.setattr(
        sd_cpp_args, "metal_text_encoder_flags", lambda: ["--clip-on-cpu"] if latched else []
    )
    monkeypatch.setattr(v, "_h3_metal_unified_free_bytes", lambda credit = 0: 14 * GIB)
    runs = []

    def run(flags):
        runs.append(flags)
        if len(runs) == 1:
            raise RuntimeError("unsupported op")
        return "clip"

    def render(ram):
        latched.clear()
        runs.clear()
        monkeypatch.setattr(h3, "h3_native_host_budgets", lambda: (ram * GIB, 0))
        return v._h3_one_shot_with_vram_retry(runtime, run, AUTO, threading.Event())

    with pytest.raises(h3.H3NativeMemoryRefusal, match = "27.0 GiB"):
        render(17)
    assert len(runs) == 1
    assert render(40) == "clip" and len(runs) == 2


def test_h3_mac_launch_budget_follows_free_ram(monkeypatch):
    """ "-1" is Metal's working set less 1 GiB, whatever else the Mac holds; a resident render keeps it."""
    inputs = h3.H3NativeFitInputs(
        base_flags = AUTO,
        accelerator = "metal",
        check_gtt = False,
        gtt_pci_slot = None,
        device_name = None,
        mappable = True,
        **Q4,
    )
    runtime = types.SimpleNamespace(fit_inputs = inputs, vram_free_probe = lambda: None)
    monkeypatch.setattr(v, "_h3_metal_unified_free_bytes", lambda credit = 0: 14 * GIB)
    monkeypatch.setattr(h3, "h3_native_host_budgets", lambda: (17 * GIB, 0))
    render = v._h3_launch_flags(runtime, list(AUTO), "auto")
    assert render == list(AUTO)
    out = v._h3_budgeted_launch_flags(runtime, render)
    assert float(out[out.index("--max-vram") + 1]) == 12.0
    # Plenty of RAM: the budget still holds the largest module whole, so nothing is cut.
    monkeypatch.setattr(v, "_h3_metal_unified_free_bytes", lambda credit = 0: 48 * GIB)
    out = v._h3_budgeted_launch_flags(runtime, render)
    assert float(out[out.index("--max-vram") + 1]) == 46.0
    resident = ["--diffusion-fa", "--max-vram", "-1"]
    assert v._h3_budgeted_launch_flags(runtime, resident) == resident


def test_metal_maps_weights_answers_what_a_launch_does(monkeypatch):
    monkeypatch.setattr("sys.platform", "darwin")
    monkeypatch.delenv(sd_cpp_args.SD_CPP_MMAP_ENV, raising = False)
    tags = {"/new/sd-cli": "master-982-0518b34", "/old/sd-cli": "master-812-ea7f0c8"}
    monkeypatch.setattr(sd_cpp_args, "_installed_sd_cpp_tag", tags.get)
    maps = sd_cpp_args.metal_maps_weights
    assert maps("/new/sd-cli") and maps(None, to_install = True)
    assert not (maps("/old/sd-cli") or maps("/unknown/sd-cli") or maps(None))
    monkeypatch.setenv(sd_cpp_args.SD_CPP_MMAP_ENV, "0")
    assert not (maps("/new/sd-cli") or maps(None, to_install = True))


def test_h3_advice_on_a_mac_has_the_same_floor(monkeypatch):
    monkeypatch.setattr(sd_cpp_args, "_runs_on_apple_metal", lambda *a, **k: True)
    monkeypatch.setattr(sd_cpp_args, "metal_maps_weights", lambda *a, **k: True)
    assert "disk" in h3.h3_gguf_host_advice(12 * GIB)
    assert "does not fit" in h3.h3_gguf_host_advice(9 * GIB)


@pytest.mark.parametrize("mode", ["auto", "balanced"])
@pytest.mark.parametrize("ram, swap", [(24, 16), (17, 0)])
def test_h3_load_on_a_mac_commits_no_cpu_encoder(monkeypatch, tmp_path, mode, ram, swap):
    """The real load on Apple Silicon: main refused Balanced here after the download and moved Auto's encoder."""
    sizes = {
        "minimax_h3_fl2va_pruned-UD-Q3_K_XL.gguf": 8.90,
        h3.H3_QWEN_Q4: 16.97,
        h3.H3_VIDEO_VAE: 4.98,
        h3.H3_AUDIO_VAE: 0.43,
    }

    def fetch(_repo, wanted, *_a, **_k):
        path = tmp_path / wanted.rsplit("/", 1)[-1]
        with open(path, "wb") as f:
            extend_sparse(f, int(sizes[wanted] * GIB))
        return str(path)

    binary = tmp_path / "sd-cli"
    binary.write_text("", encoding = "utf-8")
    helps = "stable-diffusion.cpp version master\n  --mmap\n  --ref-video\n  --max-vram\n  --stream-layers\n"
    monkeypatch.delenv(h3.H3_NATIVE_FIT_ENV, raising = False)
    monkeypatch.setattr(sd_cpp_backend, "_sd_cpp_probe_output", lambda *a: helps)
    monkeypatch.setattr(sd_cpp_args, "metal_is_paravirtual", lambda: False)
    monkeypatch.setattr(sd_cpp_args, "mac_mmap_flags", lambda *a, **k: ["--mmap"])
    monkeypatch.setattr(sd_cpp_backend, "ensure_h3_sd_cpp_binary", lambda **k: str(binary))
    monkeypatch.setattr(sd_cpp_backend, "usable_or_recorded_failure", lambda b, *a: b)
    monkeypatch.setattr(sd_cpp_engine.SdCppEngine, "version", lambda self, **k: "master")
    target = types.SimpleNamespace(backend = "mps", device = "mps", dtype = None)
    monkeypatch.setattr(v, "resolve_diffusion_device_target", lambda *a, **k: target)
    monkeypatch.setattr(v, "_h3_resident_free_bytes", lambda *a, **k: ram * GIB)
    monkeypatch.setattr(h3, "h3_native_host_budgets", lambda: (ram * GIB, swap * GIB))
    monkeypatch.setattr("utils.hf_xet_fallback.hf_hub_download_with_xet_fallback", fetch)
    backend = v.VideoBackend()
    backend._run_load_h3_native(
        fam = v.detect_video_family("unsloth/MiniMax-H3-GGUF"),
        token = None,
        cancel_event = threading.Event(),
        repo_id = "unsloth/MiniMax-H3-GGUF",
        gguf_filename = "minimax_h3_fl2va_pruned-UD-Q3_K_XL.gguf",
        memory_mode = mode,
        local_files_only = True,
    )
    runtime = backend._state.pipe
    assert runtime.fit_inputs.accelerator == "metal" and runtime.fit_inputs.mappable
    flags = v._h3_launch_flags(runtime, list(runtime.offload_flags), mode)
    assert flags == list(runtime.offload_flags) and "--clip-on-cpu" not in flags
