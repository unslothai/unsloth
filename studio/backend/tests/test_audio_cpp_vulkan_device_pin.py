# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The config device indexes --list-devices rows, and Vulkan may list NVIDIA first (#12248)."""

import json
import types

import pytest

import utils.llama_cpp_path_settings as path_settings
from core.inference import audio_cpp_server as srv

MODEL = types.SimpleNamespace(
    id = "fake/tts", family = "kokoro_tts", server_task = "tts", model_options = {}
)

NVIDIA_FIRST = (
    "available_devices=3\n"
    'CPU:0 "CPU" [CPU]\n'
    'Vulkan:0 "NVIDIA GeForce RTX 5070" [GPU]\n'
    'Vulkan:1 "AMD Radeon AI PRO R9700" [GPU]\n'
    "select with: --backend <cuda|hip|vulkan|metal|cpu> --device <index>\n"
)


@pytest.fixture
def host(tmp_path, monkeypatch):
    binary = tmp_path / srv.BINARY_NAME
    binary.write_bytes(b"")
    state = types.SimpleNamespace(
        binary = str(binary), vendors = {"nvidia", "amd"}, rows = NVIDIA_FIRST, listed = 0, config = None
    )

    def fake_run(command, **kwargs):
        assert command[1:] == ["--list-devices"]
        state.listed += 1
        return types.SimpleNamespace(stdout = state.rows, returncode = 0)

    def fake_popen(command, **kwargs):
        with open(command[command.index("--config") + 1], encoding = "utf-8") as f:
            state.config = json.load(f)
        raise OSError("captured")

    getattr(srv, "_vulkan_rows_cache", {}).clear()
    getattr(srv, "_vulkan_failed_lists", {}).clear()
    monkeypatch.delenv("GGML_VK_VISIBLE_DEVICES", raising = False)
    monkeypatch.setattr(path_settings, "host_gpu_vendors", lambda **kw: state.vendors)
    monkeypatch.setattr(srv, "ensure_binary", lambda: state.binary)
    monkeypatch.setattr(srv, "model_runtime_problem", lambda model, binary = None: None)
    monkeypatch.setattr(srv, "select_backend", lambda binary, force_cpu: state.backend)
    monkeypatch.setattr(srv.subprocess, "run", fake_run)
    monkeypatch.setattr(srv.subprocess, "Popen", fake_popen)
    state.backend = "vulkan"
    yield state
    getattr(srv, "_vulkan_rows_cache", {}).clear()


def _launch(state):
    with pytest.raises(srv.AudioCppUnavailableError):
        srv.AudioCppServer.start(MODEL, "/m.gguf")
    return state.config


def test_mixed_host_vulkan_launch_lands_on_the_amd_card(host):
    assert _launch(host)["device"] == 1


def test_a_discrete_amd_card_wins_over_an_amd_igpu(host):
    host.rows = (
        'Vulkan:0 "NVIDIA GeForce RTX 5070" [GPU]\n'
        'Vulkan:1 "AMD Radeon(TM) Graphics" [IGPU]\n'
        'Vulkan:2 "AMD Radeon RX 9070 XT" [GPU]\n'
    )
    assert _launch(host)["device"] == 2


@pytest.mark.parametrize("vendors", [{"nvidia"}, set()])
def test_hosts_without_an_integrated_gpu_are_not_listed(host, vendors):
    host.vendors = vendors
    assert "device" not in _launch(host)
    assert host.listed == 0


RYZEN_AND_RADEON = (
    "available_devices=3\n"
    'Vulkan:0 "AMD Radeon(TM) Graphics" [IGPU]\n'
    'Vulkan:1 "AMD Radeon RX 6700 XT" [GPU]\n'
    'CPU:0 "AMD Ryzen 5 5600G with Radeon Graphics         " [CPU]\n'
)


@pytest.mark.parametrize(
    "vendors, rows, device",
    [
        ({"amd"}, RYZEN_AND_RADEON, 1),
        (None, RYZEN_AND_RADEON, 1),
        (
            {"intel", "amd"},
            'Vulkan:0 "Intel(R) UHD Graphics 770" [IGPU]\n'
            'Vulkan:1 "AMD Radeon RX 7900 XTX" [GPU]\n',
            1,
        ),
        (
            {"intel"},
            'Vulkan:0 "Intel(R) Arc(TM) Graphics" [IGPU]\n'
            'Vulkan:1 "Intel(R) Arc(TM) B580 Graphics" [GPU]\n',
            1,
        ),
        (
            {"nvidia", "amd"},
            'Vulkan:0 "AMD Radeon(TM) Graphics" [IGPU]\n'
            'Vulkan:1 "NVIDIA GeForce GTX 1080 Ti" [GPU]\n',
            1,
        ),
        ({"amd"}, 'Vulkan:0 "AMD Radeon(TM) 8060S Graphics" [IGPU]\n', None),
        (
            {"amd"},
            'Vulkan:0 "AMD Radeon RX 9070 XT" [GPU]\nVulkan:1 "AMD Radeon(TM) Graphics" [IGPU]\n',
            None,
        ),
        ({"amd"}, 'Vulkan:0 "AMD Radeon RX 9070 XT" [GPU]\nVulkan:1 "AMD Radeon" [GPU]\n', None),
        ({"amd"}, "", None),
    ],
)
def test_speech_leaves_the_integrated_gpu_when_there_is_a_card(host, vendors, rows, device):
    host.vendors, host.rows = vendors, rows
    assert _launch(host).get("device") == device


def test_cuda_launch_on_a_mixed_host_is_unchanged(host):
    host.backend = "cuda"
    assert "device" not in _launch(host)
    assert host.listed == 0


def test_a_user_vulkan_mask_is_left_alone(host, monkeypatch):
    monkeypatch.setenv("GGML_VK_VISIBLE_DEVICES", "0")
    assert "device" not in _launch(host)
    assert host.listed == 0


def test_an_amd_igpu_alone_is_never_pinned(host):
    host.rows = (
        'Vulkan:0 "NVIDIA GeForce RTX 4070" [GPU]\n'
        'Vulkan:1 "AMD Radeon(TM) Graphics (RADV RAPHAEL_MENDOCINO)" [IGPU]\n'
    )
    assert "device" not in _launch(host)


@pytest.mark.parametrize("nvidia", ["Tesla T4", "Quadro RTX 8000", "GeForce GTX 1080 Ti"])
def test_an_nvidia_row_without_the_vendor_prefix_still_pins_amd(host, nvidia):
    host.rows = f'Vulkan:0 "{nvidia}" [GPU]\nVulkan:1 "AMD Radeon AI PRO R9700" [GPU]\n'
    assert _launch(host)["device"] == 1


def test_no_amd_vulkan_device_keeps_device_0(host):
    host.rows = 'Vulkan:0 "NVIDIA GeForce RTX 5070" [GPU]\n'
    assert "device" not in _launch(host)


def test_unknown_vendors_pin_only_when_the_list_shows_both(host):
    host.vendors = None
    assert _launch(host)["device"] == 1
    getattr(srv, "_vulkan_rows_cache", {}).clear()
    host.rows = 'Vulkan:0 "AMD Radeon AI PRO R9700" [GPU]\n'
    assert "device" not in _launch(host)


def test_the_device_list_is_read_once_per_binary(host):
    _launch(host)
    _launch(host)
    assert host.listed == 1


def test_unknown_vendors_never_pin_an_amd_and_intel_host(host):
    host.vendors = None
    host.rows = (
        'Vulkan:0 "Intel(R) Arc(TM) B580 Graphics" [GPU]\n'
        'Vulkan:1 "AMD Radeon AI PRO R9700" [GPU]\n'
    )
    assert "device" not in _launch(host)


def _torch(
    monkeypatch,
    device,
    rocm = False,
):
    import utils.hardware as hardware
    monkeypatch.setattr(hardware, "get_device", lambda: hardware.DeviceType[device])
    monkeypatch.setattr(hardware, "IS_ROCM", rocm)


NVIDIA_ONLY = 'Vulkan:0 "NVIDIA GeForce RTX 3050" [GPU]\n'
AMD_ONLY = 'Vulkan:0 "AMD Radeon RX 7900 XTX (RADV NAVI31)" [GPU]\n'
IGPU_FIRST = 'Vulkan:0 "AMD Radeon(TM) Graphics" [IGPU]\nVulkan:1 "NVIDIA GeForce RTX 4070" [GPU]\n'
INTEL_FIRST = 'Vulkan:0 "Intel(R) Arc(TM) B580 Graphics" [GPU]\n'


@pytest.mark.parametrize(
    "device, rocm, backend, vendors, rows, off",
    [
        ("CUDA", False, "vulkan", {"nvidia", "amd"}, NVIDIA_FIRST, True),
        ("CUDA", False, "vulkan", {"nvidia", "amd"}, IGPU_FIRST, False),
        ("CUDA", False, "vulkan", {"nvidia", "intel"}, INTEL_FIRST, True),
        ("CUDA", False, "hip", {"nvidia", "amd"}, "", True),
        ("CUDA", True, "cuda", {"nvidia", "amd"}, "", True),
        ("XPU", False, "vulkan", {"intel", "amd"}, AMD_ONLY, True),
        ("CUDA", False, "vulkan", {"nvidia"}, NVIDIA_ONLY, False),
        ("CUDA", True, "vulkan", {"amd"}, AMD_ONLY, False),
        ("CUDA", True, "vulkan", {"nvidia", "amd"}, NVIDIA_FIRST, False),
        ("CUDA", False, "cuda", {"nvidia", "amd"}, "", False),
        ("CUDA", True, "hip", {"amd"}, "", False),
        ("XPU", False, "vulkan", {"intel"}, INTEL_FIRST, False),
        ("CUDA", False, "vulkan", {"nvidia", "amd"}, "", False),
        ("CUDA", False, "cpu", {"nvidia", "amd"}, "", False),
        ("CPU", False, "vulkan", {"amd"}, AMD_ONLY, False),
    ],
)
def test_runs_off_torch_gpu(host, monkeypatch, device, rocm, backend, vendors, rows, off):
    _torch(monkeypatch, device, rocm)
    monkeypatch.setattr(srv, "find_audio_cpp_server_binary", lambda: host.binary)
    host.backend, host.vendors, host.rows = backend, vendors, rows
    assert srv.runs_off_torch_gpu() is off


@pytest.mark.parametrize("hangs", [True, False])
def test_a_broken_driver_is_asked_once_a_minute_but_again_at_a_launch(host, monkeypatch, hangs):
    from core.inference import audio_cpp_failures

    _torch(monkeypatch, "CUDA")
    monkeypatch.setattr(srv, "find_audio_cpp_server_binary", lambda: host.binary)
    now = [1000.0]
    monkeypatch.setattr(srv.time, "monotonic", lambda: now[0])

    def fail(command, **kwargs):
        host.listed += 1
        if hangs:
            raise srv.subprocess.TimeoutExpired(command, kwargs["timeout"])
        return types.SimpleNamespace(stdout = "", returncode = 1)

    monkeypatch.setattr(srv.subprocess, "run", fail)
    for audio_type in ("audiocpp_tts", "audiocpp_asr", "audiocpp_music"):
        audio_cpp_failures.gpu_estimate_applies(audio_type)
    assert srv.runs_off_torch_gpu() is False
    assert srv.runtime_runs_on_cpu() is False
    assert host.listed == 1
    srv.vulkan_device(host.binary)
    assert host.listed == 2
    now[0] += srv._FAILED_LIST_SECONDS
    assert srv.runs_off_torch_gpu() is False
    assert host.listed == 3


@pytest.mark.parametrize(
    "rows, off",
    [(NVIDIA_ONLY, False), (AMD_ONLY, True), (IGPU_FIRST, True), (NVIDIA_FIRST, False)],
)
def test_a_vulkan_mask_decides_the_card(host, monkeypatch, rows, off):
    _torch(monkeypatch, "CUDA")
    monkeypatch.setattr(srv, "find_audio_cpp_server_binary", lambda: host.binary)
    monkeypatch.setenv("GGML_VK_VISIBLE_DEVICES", "0")
    host.rows = rows
    assert srv.runs_off_torch_gpu() is off


@pytest.mark.parametrize(
    "igpu, vendors",
    [
        ("AMD Radeon(TM) Graphics", {"nvidia", "amd"}),
        ("Intel(R) UHD Graphics", {"nvidia", "intel"}),
    ],
)
def test_an_integrated_chip_beside_the_nvidia_card_keeps_the_check(
    host, monkeypatch, igpu, vendors
):
    _torch(monkeypatch, "CUDA")
    monkeypatch.setattr(srv, "find_audio_cpp_server_binary", lambda: host.binary)
    host.vendors = vendors
    host.rows = f'Vulkan:0 "NVIDIA GeForce RTX 4070" [GPU]\nVulkan:1 "{igpu}" [IGPU]\n'
    assert srv.runs_off_torch_gpu() is False
    host.backend, host.listed = "cuda", 0
    assert srv.runs_off_torch_gpu() is False and host.listed == 0


@pytest.mark.parametrize("device", ["CPU", "MLX"])
def test_no_torch_card_never_starts_the_server(host, monkeypatch, device):
    import utils.hardware as hardware

    _torch(monkeypatch, device)
    monkeypatch.setattr(srv, "find_audio_cpp_server_binary", lambda: host.binary)
    assert srv.runs_off_torch_gpu() is False and host.listed == 0


def test_the_slim_cuda_package_runs_on_the_torch_gpu(tmp_path, monkeypatch):
    _torch(monkeypatch, "CUDA")
    monkeypatch.delenv("UNSLOTH_AUDIO_CPP_BACKEND", raising = False)
    monkeypatch.setattr(path_settings, "host_gpu_vendors", lambda **kw: {"nvidia", "amd"})
    binary = tmp_path / srv.BINARY_NAME
    binary.write_bytes(b"")
    record = {"install_kind": "slim", "release_tag": "v0.9.10-preview-unsloth.1", "backend": "cuda"}
    (tmp_path / srv.INSTALL_RECORD).write_text(json.dumps(record), encoding = "utf-8")
    monkeypatch.setattr(srv, "find_audio_cpp_server_binary", lambda: str(binary))
    monkeypatch.setattr(srv.subprocess, "run", lambda *a, **k: pytest.fail("started the server"))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
    assert srv.select_backend(str(binary), False) == "cuda"
    assert srv.runs_off_torch_gpu() is False


def test_no_runtime_is_not_off_the_torch_gpu(monkeypatch):
    _torch(monkeypatch, "CUDA")
    monkeypatch.setattr(srv, "find_audio_cpp_server_binary", lambda: None)
    assert srv.runs_off_torch_gpu() is False


@pytest.mark.parametrize(
    "backend, rows, picked",
    [
        ("vulkan", RYZEN_AND_RADEON, True),
        ("vulkan", 'Vulkan:0 "AMD Radeon RX 9070 XT" [GPU]\n', False),
        ("cuda", RYZEN_AND_RADEON, False),
    ],
)
def test_dictation_knows_when_speech_left_the_chip(host, monkeypatch, backend, rows, picked):
    monkeypatch.setattr(srv, "find_audio_cpp_server_binary", lambda: host.binary)
    host.vendors, host.rows, host.backend = {"amd"}, rows, backend
    assert srv.runs_on_picked_card() is picked
