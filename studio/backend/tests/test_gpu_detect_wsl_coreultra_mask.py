# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import subprocess

import pytest

import utils.hardware.hardware as hw
from utils.hardware import nvidia

_UUID = "GPU-11111111-2222-3333-4444-555555555555"


def _fake_smi(where, calls):
    def run(argv, **_kwargs):
        calls.append(argv[0])
        if argv[0] not in where:
            raise FileNotFoundError(argv[0])
        args = " ".join(argv[1:])
        if args == "-L":
            out = "GPU 0: NVIDIA GeForce RTX 4090 (UUID: %s)\n" % _UUID
        elif "index,uuid" in args and "utilization" not in args:
            out = "0, %s\n" % _UUID
        elif args.startswith("--query-gpu=index,"):
            out = "0, 37, 51, 1024, 24564, 80.5, 450.0\n"
        else:
            out = "37, 51, 1024, 24564, 80.5, 450.0\n"
        return subprocess.CompletedProcess(argv, 0, stdout = out, stderr = "")

    return run


def _host(monkeypatch, *, system, which, wsl_file):
    monkeypatch.setattr(nvidia.platform, "system", lambda: system)
    monkeypatch.setattr(nvidia.shutil, "which", lambda _name: which)
    monkeypatch.setattr(
        nvidia.os.path, "isfile", lambda p: wsl_file and p == nvidia._WSL_NVIDIA_SMI
    )
    nvidia._uuid_mask_cache.clear()


def _queries():
    return {
        "count": nvidia.get_physical_gpu_count(),
        "primary": nvidia.get_primary_gpu_utilization().get("available"),
        "visible": len(nvidia.get_visible_gpu_utilization([0], "0")["devices"]),
        "uuid": nvidia._query_uuid_mask(_UUID),
    }


def test_wsl_nvidia_smi_off_path_answers_every_query(monkeypatch):
    calls = []
    _host(monkeypatch, system = "Linux", which = None, wsl_file = True)
    monkeypatch.setattr(
        nvidia.gpu_query, "run_nvidia_smi", _fake_smi({nvidia._WSL_NVIDIA_SMI}, calls)
    )
    assert _queries() == {"count": 1, "primary": True, "visible": 1, "uuid": [0]}
    assert set(calls) == {nvidia._WSL_NVIDIA_SMI}


def test_wsl_nvidia_smi_off_path_answers_the_gguf_load_queries(monkeypatch):
    from core.inference.llama_cpp import LlamaCppBackend

    answers = {
        "index,compute_cap": "0, 8.9\n1, 6.1\n",
        "index,pcie.link.gen.max,pcie.link.width.max,pcie.link.width.current": (
            "0, 4, 16, 16\n1, 3, 16, 8\n"
        ),
    }

    def run(argv, **_kwargs):
        if argv[0] != nvidia._WSL_NVIDIA_SMI:
            raise FileNotFoundError(argv[0])
        return subprocess.CompletedProcess(argv, 0, stdout = answers[argv[1].partition("=")[2]])

    _host(monkeypatch, system = "Linux", which = None, wsl_file = True)
    monkeypatch.setattr(nvidia.gpu_query, "run_nvidia_smi", run)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
    monkeypatch.setattr(LlamaCppBackend, "_MIG_DEVICE_SNAPSHOT", None, raising = False)
    monkeypatch.setattr(
        LlamaCppBackend,
        "_installed_llama_cuda_sms",
        staticmethod(lambda _binary: frozenset({75, 86, 89})),
    )
    # RTX 4090 beside a GTX 1060 the installed build has no code for.
    gpus = [(0, 20000, 24564), (1, 5000, 6144)]
    assert LlamaCppBackend._cuda_sm_gate_keep("llama-server", gpus) == gpus[:1]
    assert LlamaCppBackend._nvidia_host_links() == pytest.approx({0: 31.504, 1: 7.88})


def test_wsl_nvidia_smi_off_path_serves_image_offload_and_audio(monkeypatch):
    from core.inference import audio_cpp_server, sd_cpp_backend

    seen = []

    def run(argv, **kwargs):
        seen.append((argv[0], kwargs))
        return subprocess.CompletedProcess(argv, 0, stdout = "16376, 576, [N/A]\n")

    _host(monkeypatch, system = "Linux", which = None, wsl_file = True)
    monkeypatch.setattr(nvidia.gpu_query, "run_nvidia_smi", run)
    monkeypatch.setattr(
        nvidia, "_windows_hidden_subprocess_kwargs", lambda: {"creationflags": 0x08000000}
    )
    assert sd_cpp_backend._sole_nvidia_card_mib() == (15800, 16376)
    assert seen[0][0] == nvidia._WSL_NVIDIA_SMI
    assert seen[0][1]["creationflags"] == 0x08000000

    monkeypatch.delenv("UNSLOTH_AUDIO_CPP_BACKEND", raising = False)
    monkeypatch.setattr(audio_cpp_server.sys, "platform", "linux")
    monkeypatch.setattr(audio_cpp_server, "read_install_record", lambda _binary: {})
    monkeypatch.setattr(audio_cpp_server, "compiled_backends", lambda _binary: None)
    monkeypatch.setattr(audio_cpp_server, "_gpu_vendors", lambda: {"nvidia"})
    assert audio_cpp_server.select_backend("server", False) == "cuda"
    _host(monkeypatch, system = "Linux", which = None, wsl_file = False)
    assert audio_cpp_server.select_backend("server", False) == "cpu"


def test_a_hung_nvidia_smi_is_a_warning_and_an_absent_one_is_not(monkeypatch):
    logged = []
    monkeypatch.setattr(nvidia.logger, "warning", lambda *a, **_k: logged.append(a), raising = False)
    monkeypatch.setattr(nvidia.logger, "debug", lambda *_a, **_k: None, raising = False)
    for error in (FileNotFoundError("nvidia-smi"), subprocess.TimeoutExpired("nvidia-smi", 5)):

        def run(
            argv,
            _error = error,
            **_kwargs,
        ):
            raise _error

        monkeypatch.setattr(nvidia.gpu_query, "run_nvidia_smi", run)
        assert nvidia.query_rows("index,uuid") is None
    assert len(logged) == 1


def test_nvidia_smi_on_path_is_still_the_one_spawned(monkeypatch):
    calls = []
    _host(monkeypatch, system = "Linux", which = "/usr/bin/nvidia-smi", wsl_file = True)
    monkeypatch.setattr(
        nvidia.gpu_query, "run_nvidia_smi", _fake_smi({"nvidia-smi", "/usr/bin/nvidia-smi"}, calls)
    )
    assert _queries() == {"count": 1, "primary": True, "visible": 1, "uuid": [0]}


@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_no_nvidia_smi_anywhere_still_reports_unavailable(monkeypatch, system):
    calls = []
    _host(monkeypatch, system = system, which = None, wsl_file = False)
    monkeypatch.delenv("ProgramFiles", raising = False)
    monkeypatch.delenv("SystemRoot", raising = False)
    monkeypatch.setattr(nvidia.gpu_query, "run_nvidia_smi", _fake_smi(set(), calls))
    assert _queries() == {"count": None, "primary": False, "visible": 0, "uuid": None}
    assert set(calls) == {"nvidia-smi"}


@pytest.mark.parametrize(
    ("device_id", "xpu_class"),
    [
        ("0x7d55", True),  # Core Ultra (Meteor Lake-H) Arc Graphics
        ("0x7d51", True),  # Core Ultra 200H (Arrow Lake-H) Arc Graphics
        ("0x64a0", True),  # Core Ultra 200V (Lunar Lake) Arc 140V
        ("0xb080", True),  # Core Ultra Series 3 (Panther Lake) Arc B390
        ("0x56a0", True),
        ("0xe20b", True),
        ("0x7d45", False),
        ("0x7d67", False),
        ("0x9a49", False),
        ("0x46a6", False),
        ("0x7d60", False),  # Meteor Lake-M, absent from Intel compute-runtime
        ("0x7dd5", False),  # Meteor Lake "Intel Graphics", not Arc
        ("0x7dd1", False),  # Arrow Lake-H "Intel Graphics", not Arc
        ("0x6420", False),  # Lunar Lake "Intel Graphics", not Arc
        ("0xb0a0", False),  # Panther Lake "Intel Graphics", not Arc
    ],
)
def test_core_ultra_arc_igpus_are_xpu_class(tmp_path, device_id, xpu_class):
    (tmp_path / "device").write_text(device_id + "\n", encoding = "utf-8")
    assert hw._intel_pci_device_is_xpu_class(str(tmp_path)) is xpu_class


def test_a_core_ultra_record_establishes_a_mismatch(monkeypatch, tmp_path):
    monkeypatch.setattr(hw, "_expected_xpu_flavor_was_chosen", lambda: False)
    monkeypatch.setattr(hw, "_torch_reports_an_xpu_runtime", lambda: False)
    monkeypatch.setattr(hw, "_vendors_masked_off", lambda: set())
    (tmp_path / "device").write_text("0x64a0\n", encoding = "utf-8")
    lnl = [
        {
            "vendor": "intel",
            "name": None,
            "index": 0,
            "xpu_class": hw._intel_pci_device_is_xpu_class(str(tmp_path)),
        }
    ]
    assert hw._devices_that_can_establish_a_mismatch(lnl) == lnl


@pytest.mark.parametrize(
    ("mask", "numeric_ids"),
    [
        ("0,2,-1,1", [0, 2]),
        ("-1,0", []),
        ("1,0,abc,2", [1, 0]),
        ("0,abc", [0]),
        ("0,1gpu2,2", [0, 1, 2]),
        ("1,0,1", []),
        ("0,,1", [0]),
        ("1,,1", [1]),
        ("0,1,", [0, 1]),
        (",0", []),
        (",", []),
        ("-1", []),
        ("", []),
        ("1,0", [1, 0]),
        ("2", [2]),
        (_UUID, None),
        ("0," + _UUID, None),
        ("abc", None),
    ],
)
def test_a_cuda_mask_stops_at_the_first_invalid_index(monkeypatch, mask, numeric_ids):
    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CUDA)
    monkeypatch.setattr(hw, "IS_ROCM", False)
    for var in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"):
        monkeypatch.delenv(var, raising = False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    spec = hw._get_parent_visible_gpu_spec()
    assert spec["numeric_ids"] == numeric_ids
    assert spec["supports_explicit_gpu_ids"] is (numeric_ids is not None)


@pytest.mark.parametrize(
    ("env", "numeric_ids"),
    [
        ({"HIP_VISIBLE_DEVICES": "0,0,1"}, [0, 1]),
        ({"ROCR_VISIBLE_DEVICES": "0,0,1"}, [0]),
        ({"HIP_VISIBLE_DEVICES": "0,1gpu2,2"}, [0]),
        ({"HIP_VISIBLE_DEVICES": "1,0"}, [1, 0]),
        ({"HIP_VISIBLE_DEVICES": "0,-1,1"}, [0]),
    ],
)
def test_a_rocm_mask_keeps_the_runtime_repeat_rule(monkeypatch, env, numeric_ids):
    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CUDA)
    monkeypatch.setattr(hw, "IS_ROCM", True)
    monkeypatch.setattr(hw.sys, "platform", "linux")
    for var in (
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "CUDA_DEVICE_ORDER",
    ):
        monkeypatch.delenv(var, raising = False)
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    assert hw._get_parent_visible_gpu_spec()["numeric_ids"] == numeric_ids
