# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import subprocess
import sys
import types

import pytest

from core.inference.llama_cpp import LlamaCppBackend
from utils.hardware import nvidia

GIB = 1 << 30
# The real query, captured at import: the autouse conftest fixture replaces it for every test.
_REAL_GET_CUDA_DEVICE_INFO = getattr(nvidia, "get_cuda_device_info", None)
_REAL_GET_CUDA_MEMORY = getattr(nvidia, "get_cuda_memory", None)


class _CountingTorch(types.ModuleType):
    def __init__(self, count):
        super().__init__("torch")
        self.calls = []
        self.version = types.SimpleNamespace(hip = None)

        def _counted(name, value = None):
            def _call(*a, **k):
                self.calls.append(name)
                if name == "get_device_properties":
                    return types.SimpleNamespace(
                        name = "NVIDIA B200", total_memory = 180 * GIB, is_integrated = 0
                    )
                return value

            return _call

        self.cuda = types.SimpleNamespace(
            is_available = lambda: True,
            device_count = lambda: count,
            get_device_properties = _counted("get_device_properties"),
            _lazy_init = _counted("_lazy_init"),
            init = _counted("init"),
        )


@pytest.fixture
def host(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
    for cache in ("_INTEGRATED_CUDA_IDS", "_INTEGRATED_CUDA_POOL_MIB"):
        monkeypatch.setattr(LlamaCppBackend, cache, {}, raising = False)
    torch = _CountingTorch(7)
    monkeypatch.setitem(sys.modules, "torch", torch)
    queries = []
    devices = [(f"0000:{i + 1:02x}:00.0", False, 180 * GIB, "NVIDIA B200") for i in range(6)]
    devices.append(("0000:0f:00.0", True, 120 * GIB, "NVIDIA GB10"))

    def _child():
        queries.append(1)
        return list(devices)

    monkeypatch.setattr(nvidia, "get_cuda_device_info", _REAL_GET_CUDA_DEVICE_INFO, raising = False)
    monkeypatch.setattr(nvidia, "_query_cuda_device_info", _child, raising = False)
    return types.SimpleNamespace(torch = torch, queries = queries)


def test_metadata_lookups_never_initialise_torch_cuda(host):
    answers = (
        LlamaCppBackend._integrated_cuda_gpu_ids(),
        LlamaCppBackend._integrated_cuda_pool_total_mib(),
        LlamaCppBackend._integrated_cuda_unified_memory([0]),
        LlamaCppBackend._integrated_cuda_selection_is_all_shared([6]),
        LlamaCppBackend._all_selected_gpus_match(LlamaCppBackend._DATACENTER_GPU_RE, [0, 1]),
    )
    assert host.torch.calls == []
    assert answers == ({6}, {6: 120 * 1024}, False, True, True)
    assert len(host.queries) == 1


def test_without_pytorch_the_driver_names_the_shared_card(host, monkeypatch):
    """An install for GGUF models only on a Spark: its card would count as one with its own memory."""
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(sys, "platform", "darwin")
    assert LlamaCppBackend._integrated_cuda_gpu_ids() == set() and host.queries == []
    assert not LlamaCppBackend._is_datacenter_gpu([0])
    monkeypatch.setattr(sys, "platform", "win32")
    assert LlamaCppBackend._is_datacenter_gpu([0]) and not LlamaCppBackend._is_datacenter_gpu([6])
    assert LlamaCppBackend._integrated_cuda_gpu_ids() == {6}
    assert LlamaCppBackend._integrated_cuda_pool_total_mib() == {6: 120 * 1024}
    assert len(host.queries) == 1


@pytest.mark.parametrize("build", ["absent", "cpu"])
def test_a_lone_spark_without_cuda_pytorch_is_all_shared(host, monkeypatch, build):
    """No GPU is named when a model is too big to place; the RAM guard must still see the shared card."""
    if build == "absent":
        monkeypatch.setitem(sys.modules, "torch", None)
    else:
        host.torch.version.cuda = None
        host.torch.cuda.is_available = lambda: False
        host.torch.cuda.device_count = lambda: 0
    monkeypatch.setattr(sys, "platform", "linux")
    spark = [("0000:0f:00.0", True, 120 * GIB, "NVIDIA GB10")]
    monkeypatch.setattr(nvidia, "_query_cuda_device_info", lambda: list(spark))
    monkeypatch.setattr(nvidia, "_CUDA_DEVICE_INFO_CACHE", {})
    assert LlamaCppBackend._integrated_cuda_gpu_ids() == {0}
    assert LlamaCppBackend._integrated_cuda_selection_is_all_shared(None)


def _torch_cannot_answer_either(host, count):
    def _raise(ordinal):
        raise RuntimeError("no properties")

    host.torch.cuda.device_count = lambda: count
    host.torch.cuda.get_device_properties = _raise


def test_an_ordinal_that_did_not_answer_is_used_but_not_settled(host, monkeypatch):
    monkeypatch.setattr(
        nvidia,
        "get_cuda_device_info",
        lambda: [("0000:01:00.0", True, 120 * GIB, "NVIDIA GB10"), None],
    )
    _torch_cannot_answer_either(host, 2)
    assert LlamaCppBackend._integrated_cuda_gpu_ids() == {0}
    assert LlamaCppBackend._integrated_cuda_probe_is_free() is False


def test_an_unknown_answer_neither_side_knows_is_not_cached(host, monkeypatch):
    monkeypatch.setattr(nvidia, "get_cuda_device_info", lambda: None)
    _torch_cannot_answer_either(host, 2)
    assert LlamaCppBackend._integrated_cuda_gpu_ids() == set()
    assert LlamaCppBackend._integrated_cuda_probe_is_free() is False


def _torch_with_an_integrated_card(host):
    def _props(ordinal):
        host.torch.calls.append("get_device_properties")
        if ordinal == 1:
            return types.SimpleNamespace(
                name = "NVIDIA GB10", total_memory = 120 * GIB, is_integrated = 1
            )
        return types.SimpleNamespace(name = "NVIDIA B200", total_memory = 180 * GIB, is_integrated = 0)

    host.torch.cuda.device_count = lambda: 2
    host.torch.cuda.get_device_properties = _props


@pytest.mark.parametrize(
    "driver_answer", [None, [], [("0000:01:00.0", False, 180 * GIB, "NVIDIA B200"), None]]
)
def test_a_failed_driver_probe_never_hides_a_card_torch_sees(host, monkeypatch, driver_answer):
    monkeypatch.setattr(nvidia, "get_cuda_device_info", lambda: driver_answer)
    _torch_with_an_integrated_card(host)
    assert LlamaCppBackend._integrated_cuda_gpu_ids() == {1}
    assert LlamaCppBackend._integrated_cuda_pool_total_mib() == {1: 120 * 1024}
    assert host.torch.calls.count("get_device_properties") >= 1


def _child(
    monkeypatch,
    returncode,
    stdout = "",
):
    seen = {}

    def _run(cmd, **kw):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, returncode, stdout, "")

    monkeypatch.setattr(nvidia.subprocess, "run", _run)
    return seen


@pytest.mark.parametrize(
    "returncode, stdout, expected",
    [
        (
            0,
            "0000:3b:00.0 0 85899345920 NVIDIA H100 80GB HBM3\n0000:00:00.0 1 128000000000 NVIDIA GB10\n",
            [
                ("0000:3b:00.0", False, 85899345920, "NVIDIA H100 80GB HBM3"),
                ("0000:00:00.0", True, 128000000000, "NVIDIA GB10"),
            ],
        ),
        (
            0,
            "0000:3b:00.0 0 85899345920 NVIDIA H100\nERR\n",
            [("0000:3b:00.0", False, 85899345920, "NVIDIA H100"), None],
        ),
        (0, "- 1 128000000000 NVIDIA GB10\n", [("", True, 128000000000, "NVIDIA GB10")]),
        (0, "", []),
        (2, "", []),
        (3, "", None),
        (0, "garbage\n", None),
    ],
)
def test_the_driver_child_answer_is_parsed(monkeypatch, returncode, stdout, expected):
    monkeypatch.setattr(nvidia, "get_cuda_device_info", _REAL_GET_CUDA_DEVICE_INFO)
    seen = _child(monkeypatch, returncode, stdout)
    assert nvidia.get_cuda_device_info() == expected
    assert seen["cmd"][1:] == ["-c", nvidia._CUDA_DEVICE_INFO_SCRIPT]


def test_a_child_that_times_out_is_unknown(monkeypatch):
    monkeypatch.setattr(nvidia, "get_cuda_device_info", _REAL_GET_CUDA_DEVICE_INFO)

    def _run(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))

    monkeypatch.setattr(nvidia.subprocess, "run", _run)
    assert nvidia.get_cuda_device_info() is None


def test_an_unknown_answer_is_not_asked_again_for_a_while(monkeypatch):
    monkeypatch.setattr(nvidia, "get_cuda_device_info", _REAL_GET_CUDA_DEVICE_INFO)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    clock = [1000.0]
    monkeypatch.setattr(nvidia.time, "monotonic", lambda: clock[0])
    answers = iter(
        [
            (3, ""),
            (0, "0000:01:00.0 0 8589934592 NVIDIA T4\nERR\n"),
            (0, "0000:01:00.0 0 8589934592 NVIDIA T4\n"),
        ]
    )
    runs = []

    def _run(cmd, **kw):
        runs.append(1)
        rc, out = next(answers)
        return subprocess.CompletedProcess(cmd, rc, out, "")

    monkeypatch.setattr(nvidia.subprocess, "run", _run)
    assert nvidia.get_cuda_device_info() is None
    assert nvidia.get_cuda_device_info() is None and len(runs) == 1
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert nvidia.get_cuda_device_info() == [("0000:01:00.0", False, 8589934592, "NVIDIA T4"), None]
    assert len(runs) == 2
    clock[0] += nvidia._CUDA_DEVICE_INFO_RETRY_S + 1
    assert nvidia.get_cuda_device_info() == [("0000:01:00.0", False, 8589934592, "NVIDIA T4")]
    assert len(runs) == 3
    clock[0] += 10 * nvidia._CUDA_DEVICE_INFO_RETRY_S
    assert nvidia.get_cuda_device_info() == [("0000:01:00.0", False, 8589934592, "NVIDIA T4")]
    assert len(runs) == 3


def test_the_real_query_answers_no_device_under_an_empty_mask(monkeypatch):
    monkeypatch.setattr(nvidia, "get_cuda_device_info", _REAL_GET_CUDA_DEVICE_INFO)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert nvidia.get_cuda_device_info() == []


def test_the_driver_child_runs_and_finds_no_device_under_an_empty_mask():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "")
    r = subprocess.run(
        [sys.executable, "-c", nvidia._CUDA_DEVICE_INFO_SCRIPT],
        capture_output = True,
        text = True,
        timeout = 60,
        env = env,
    )
    assert r.returncode in (0, 2), r.stderr
    assert r.stdout.strip() == ""


def test_an_ordinal_that_did_not_answer_leaves_the_pool_unsettled(host, monkeypatch):
    monkeypatch.setattr(
        nvidia,
        "get_cuda_device_info",
        lambda: [("0000:01:00.0", True, 120 * GIB, "NVIDIA GB10"), None],
    )
    _torch_cannot_answer_either(host, 2)
    assert LlamaCppBackend._integrated_cuda_pool_total_mib() == {0: 120 * 1024}
    assert LlamaCppBackend._INTEGRATED_CUDA_POOL_MIB == {}


def test_the_inventory_poll_reads_nvidia_cards_from_the_driver(host, monkeypatch):
    from utils.hardware import hardware as hw

    monkeypatch.setattr(hw, "IS_ROCM", False)
    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CUDA)
    inventory = hw._torch_get_device_inventory([4, 6])
    assert host.torch.calls == []
    assert [
        (d["index"], d["visible_ordinal"], d["name"], d["total_gb"], d["_cuda_integrated"])
        for d in inventory
    ] == [
        (4, 0, "NVIDIA B200", 180.0, False),
        (6, 1, "NVIDIA B200", 180.0, False),
    ]


def test_the_device_list_keeps_the_names_that_answered(host, monkeypatch, capsys):
    from utils.hardware import hardware as hw

    monkeypatch.setattr(
        nvidia,
        "get_cuda_device_info",
        lambda: [None, ("0000:02:00.0", False, 180 * GIB, "NVIDIA B200")],
    )
    _torch_cannot_answer_either(host, 2)
    hw._print_cuda_device_list(False)
    out = capsys.readouterr().out
    assert "[0] <unavailable>" in out and "[1] NVIDIA B200" in out
    with pytest.raises(RuntimeError, match = "device 0"):
        hw._cuda_device0_name()


def test_hardware_redetection_asks_the_driver_again(monkeypatch):
    from utils.hardware import gpu_query

    monkeypatch.setattr(nvidia, "get_cuda_device_info", _REAL_GET_CUDA_DEVICE_INFO)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    answers = iter(
        ["0000:01:00.0 0 8589934592 NVIDIA T4\n", "0000:02:00.0 0 25769803776 NVIDIA L4\n"]
    )
    runs = []

    def _run(cmd, **kw):
        runs.append(1)
        return subprocess.CompletedProcess(cmd, 0, next(answers), "")

    monkeypatch.setattr(nvidia.subprocess, "run", _run)
    assert nvidia.get_cuda_device_info()[0][3] == "NVIDIA T4"
    assert nvidia.get_cuda_device_info()[0][3] == "NVIDIA T4" and len(runs) == 1
    gpu_query.invalidate_static("test: card replaced")
    assert nvidia.get_cuda_device_info() == [("0000:02:00.0", False, 25769803776, "NVIDIA L4")]
    assert len(runs) == 2


def _torch_that_reads_memory(monkeypatch, count):
    opened = []

    def _mem_get_info(ordinal = 0):
        opened.append(ordinal)
        return 7 * GIB, 8 * GIB

    torch = types.ModuleType("torch")
    torch.version = types.SimpleNamespace(hip = None, cuda = "13.0")
    torch.cuda = types.SimpleNamespace(
        is_available = lambda: True,
        device_count = lambda: count,
        mem_get_info = _mem_get_info,
        get_device_properties = lambda o: types.SimpleNamespace(
            name = "NVIDIA B200", total_memory = 8 * GIB, is_integrated = 0
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    return torch, opened


def _free_memory_by_path(monkeypatch, torch):
    from utils.hardware import hardware as hw

    monkeypatch.setattr(
        LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: set())
    )
    monkeypatch.setattr(LlamaCppBackend, "_integrated_cuda_gpu_ids", staticmethod(lambda: set()))
    monkeypatch.setattr(
        LlamaCppBackend, "_resolve_visible_physical_ids", staticmethod(lambda: None)
    )
    monkeypatch.setattr(hw, "_torch_get_device_module", lambda: (torch.cuda, "cuda"))
    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CUDA)
    monkeypatch.setattr(hw, "IS_ROCM", False)
    chat = [(i, free) for i, free, _ in LlamaCppBackend._get_gpu_memory_torch(None, False)]
    rows = [(d["index"], d["used_gb"]) for d in hw._torch_get_per_device_info([0, 1])]
    return chat, rows


@pytest.mark.parametrize(
    "stdout, opened",
    [
        (
            f"{6 * GIB} {8 * GIB}\n{5 * GIB} {8 * GIB}\n",
            [],
        ),
        (f"{6 * GIB} {8 * GIB}\nERR\n", [1, 1]),
        (f"{6 * GIB} {8 * GIB}\n", [0, 1, 0, 1]),
        ("garbage\n", [0, 1, 0, 1]),
    ],
)
def test_reading_free_memory_opens_no_context_here(monkeypatch, stdout, opened):
    monkeypatch.setattr(nvidia, "get_cuda_memory", _REAL_GET_CUDA_MEMORY, raising = False)
    _child(monkeypatch, 0, stdout)
    torch, torch_opened = _torch_that_reads_memory(monkeypatch, 2)
    chat, rows = _free_memory_by_path(monkeypatch, torch)
    free = [6 if 0 not in opened else 7, 5 if not opened else 7]
    assert chat == [(0, free[0] * 1024), (1, free[1] * 1024)]
    assert rows == [(0, 8 - free[0]), (1, 8 - free[1])]
    assert torch_opened == opened


def test_the_free_figure_is_the_free_half(monkeypatch):
    monkeypatch.setattr(nvidia, "get_cuda_memory", _REAL_GET_CUDA_MEMORY)
    _child(monkeypatch, 0, f"{6 * GIB} {8 * GIB}\nERR\n")
    assert nvidia.get_cuda_free_mib() == [6 * 1024, None]
    _child(monkeypatch, 3)
    assert nvidia.get_cuda_free_mib() is None


@pytest.mark.parametrize(
    "stdout, sms",
    [
        (f"{6 * GIB} {8 * GIB} 24\n", 24),
        (f"{6 * GIB} {8 * GIB} 0\n", None),
        (f"{6 * GIB} {8 * GIB}\n", None),
        (f"{6 * GIB} {8 * GIB} 24\n{6 * GIB} {8 * GIB} 24\n", None),
        ("ERR\n", None),
    ],
)
def test_the_child_reads_the_size_of_a_lone_chip(monkeypatch, stdout, sms):
    monkeypatch.setattr(nvidia, "get_cuda_memory", _REAL_GET_CUDA_MEMORY)
    monkeypatch.setattr(nvidia, "_cuda_sm_counts", [])
    _child(monkeypatch, 0, stdout)
    assert nvidia.get_cuda_free_mib()[0] == (None if "ERR" in stdout else 6 * 1024)
    assert nvidia.lone_cuda_sm_count() == sms
