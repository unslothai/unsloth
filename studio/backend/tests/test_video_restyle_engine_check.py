# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import subprocess
import threading

import pytest

from core.inference import sd_cpp_backend, sd_cpp_engine
from core.inference import video_restyle as vr
from core.inference import video_restyle_setup as rs


@pytest.fixture
def server(tmp_path, monkeypatch):
    binary = tmp_path / "stable-diffusion.cpp" / "sd-server"
    binary.parent.mkdir()
    binary.write_bytes(vr._COSMOS3_MARKER)
    for name in (vr.MODEL_ENV, vr.VAE_ENV):
        weight = tmp_path / f"{name}.safetensors"
        weight.touch()
        monkeypatch.setenv(name, str(weight))
    monkeypatch.setattr(sd_cpp_engine, "find_sd_server_binary", lambda: str(binary))
    monkeypatch.setattr(sd_cpp_backend, "_native_start_failure", None)
    monkeypatch.setattr(
        rs, "hardware_plan", lambda: {"weights": "bf16", "vram_gib": 80.0, "refusal": None}
    )
    replies = {"--help": (1, "stable-diffusion.cpp"), "--list-devices": (0, "CPU\tAMD EPYC\n")}
    calls = []
    original = subprocess.run

    def run(argv, *args, **kwargs):
        if argv[0] != str(binary):
            return original(argv, *args, **kwargs)
        calls.append(argv[1])
        code, text = replies[argv[1]]
        return subprocess.CompletedProcess(argv, code, text, "")

    monkeypatch.setattr(subprocess, "run", run)
    return binary, replies, calls


@pytest.mark.parametrize("device", ["CUDA0", "ROCm0", "Vulkan0", "Metal0"])
def test_gpu_with_legacy_help_exit_is_ready(server, device):
    _, replies, calls = server
    replies["--list-devices"] = (0, f"{device}\tGPU\nCPU\tCPU\n")
    assert vr.availability()["available"]
    assert vr.availability()["available"]
    assert calls.count("--list-devices") == 1


def test_cpu_only_server_needs_setup_and_cannot_finish_it(server, monkeypatch):
    binary, _, _ = server
    out = vr.availability()
    assert not out["available"] and out["missing"] == ["engine"]
    assert "only the CPU" in out["reason"] and out["can_setup"]
    monkeypatch.setattr(sd_cpp_backend, "ensure_sd_server_binary", lambda **k: str(binary))
    monkeypatch.setattr(rs, "install_accelerator", lambda: "cuda")
    with pytest.raises(rs.SetupError, match = "only the CPU"):
        rs._ensure_engine(threading.Event())


def test_loader_error_naming_the_install_dir_is_not_help(server):
    binary, replies, _ = server
    replies["--help"] = (127, f"{binary}: error while loading shared libraries: libcudart.so.13")
    assert "does not start" in vr.availability()["reason"]
    replies["--help"] = (1, "stable-diffusion.cpp")
    assert "only the CPU" in vr.availability()["reason"]


@pytest.mark.parametrize("listing", [(0, "no tabs here"), (1, "")])
def test_unknown_devices_do_not_block_or_stick(server, listing):
    _, replies, _ = server
    replies["--list-devices"] = listing
    assert vr.availability()["available"]
    replies["--list-devices"] = (0, "CPU\tCPU")
    assert not vr.availability()["available"]


def test_recheck_after_replacement_or_visibility_change(server, monkeypatch):
    binary, replies, _ = server
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert not vr.availability()["available"]
    replies["--list-devices"] = (0, "CUDA0\tGPU")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert vr.availability()["available"]
    stamp = binary.stat().st_mtime_ns
    replacement = binary.with_suffix(".new")
    replacement.write_bytes(binary.read_bytes())
    os.utime(replacement, ns = (stamp, stamp))
    replacement.replace(binary)
    replies["--list-devices"] = (0, "CPU\tCPU")
    assert not vr.availability()["available"]
