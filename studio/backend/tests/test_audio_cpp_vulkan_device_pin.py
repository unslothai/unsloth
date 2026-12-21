# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Vulkan audio.cpp build on an NVIDIA + AMD host launches on the AMD card (#12248).

The server takes ``"device"`` from its config (default 0) as an index into the rows
``--list-devices`` prints, and Vulkan can list the NVIDIA card first.
"""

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


@pytest.mark.parametrize("vendors", [{"amd"}, {"nvidia"}, {"intel", "amd"}, set()])
def test_single_vendor_hosts_launch_as_before(host, vendors):
    host.vendors = vendors
    assert "device" not in _launch(host)
    assert host.listed == 0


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
