# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Linux: a picture load does not wait for memory that another running program keeps."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import core.inference.diffusion_memory as dm
import utils.hardware.hardware as hw
from core.inference import llama_cpp
from utils.hardware import gpu_holders, nvidia

if not sys.platform.startswith("linux"):
    pytest.skip(reason = "reads Linux process and driver files", allow_module_level = True)

MIB = 1024 * 1024
TOTAL = 16_000
GPU_ID = "51234"
OTHER = 4_000_001  # above the kernel's highest process number


class _Nvml:
    """The two process lists; 100 rows overflow the first call like a busy server."""

    def __init__(
        self,
        held,
        padding = 0,
        instance = gpu_holders._NVML_NO_INSTANCE,
    ):
        self.instance = instance
        self.rows = [*held.items(), *((900_000 + i, 0) for i in range(padding))]
        self.nvmlDeviceGetComputeRunningProcesses_v3 = self._list
        self.nvmlDeviceGetGraphicsRunningProcesses_v3 = self._list

    def _list(self, _handle, count, rows):
        room, count._obj.value = count._obj.value, len(self.rows)
        if room < len(self.rows):
            return 7
        for i, (pid, mib) in enumerate(self.rows):
            rows[i].pid = pid
            rows[i].gpu_instance = self.instance
            rows[i].used = gpu_holders._NVML_NOT_AVAILABLE if mib is None else mib * MIB
        return 0


@pytest.fixture(params = ["nvidia", "amd"])
def card(request, monkeypatch, tmp_path):
    """settle(held, frees): best free MiB and the waits, on a card whose holders are ``held`` (pid: MiB)."""
    rocm = request.param == "amd"
    props = types.SimpleNamespace(
        uuid = "abc", pci_domain_id = 0, pci_bus_id = 3, pci_device_id = 0, total_memory = TOTAL * MIB
    )
    monkeypatch.setattr(hw, "IS_ROCM", rocm)
    monkeypatch.setattr(dm.sys.modules["torch"].cuda, "current_device", lambda: 0)
    monkeypatch.setattr(dm.sys.modules["torch"].cuda, "get_device_properties", lambda _i: props)
    monkeypatch.setattr(gpu_holders, "_KFD", tmp_path)
    monkeypatch.setattr(gpu_holders, "_PROC", tmp_path / "processes")
    monkeypatch.delenv(gpu_holders.LINUX_OTHERS_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_SETTLE_DELAY_S", raising = False)
    for node, gpu_id, where in ((0, "0", 0), (1, GPU_ID, 3 << 8), (2, "777", 4 << 8)):
        path = tmp_path / "topology/nodes" / str(node)
        path.mkdir(parents = True)
        (path / "gpu_id").write_text(f"{gpu_id}\n")
        (path / "properties").write_text(f"simd_count 4\nlocation_id {where}\ndomain 0\n")
    (tmp_path / "proc").mkdir()

    def settle(
        held,
        frees,
        padding = 0,
        listed = True,
        stat = "S 1",
        flags = 0x400000,
        **nvml,
    ):
        for pid, line in ((OTHER, stat), (1, "S 0"), (OTHER + 1, f"S {os.getpid()}")):
            path = tmp_path / "processes" / str(pid)
            path.mkdir(parents = True)
            (path / "stat").write_text(f"{pid} (a ) b) {line} 1 1 0 -1 {flags} 0 0\n")
        held = {**({os.getpid(): 300} if listed else {}), **held}
        monkeypatch.setattr(nvidia, "nvml_card", lambda _uuid: (_Nvml(held, padding, **nvml), None))
        for pid, mib in held.items():
            path = tmp_path / "proc" / str(pid)
            path.mkdir()
            (path / f"vram_{GPU_ID}").write_text(f"{(mib or 0) * MIB}\n")
            (path / "vram_777").write_text(f"{9_000 * MIB}\n")
        left, slept = list(frees), []
        monkeypatch.setattr(time, "sleep", slept.append)
        monkeypatch.setattr(
            dm,
            "snapshot_device_memory",
            lambda _t: dm.DeviceMemory(
                "cuda", "cuda", "discrete_vram", left.pop(0) if len(left) > 1 else left[0], TOTAL
            ),
        )
        target = types.SimpleNamespace(device = "cuda", backend = "rocm" if rocm else "cuda")
        return dm.settled_snapshot_device_memory(target).free_mib, slept

    return settle


def test_a_program_that_stays_costs_one_short_read(card):
    assert card({OTHER: 6_000}, [9_700]) == (9_700, [0.25])


def test_a_program_that_is_leaving_is_waited_for(card):
    assert card({OTHER: 6_000}, [9_700, 12_000, 15_700]) == (15_700, [0.25, 1.0])


def test_an_empty_card_waits_for_nothing(card):
    assert card({}, [15_700]) == (15_700, [])


def test_our_own_memory_is_waited_for(card):
    # 4,000 MiB more than the other program holds: an earlier picture model of this process.
    assert card({OTHER: 6_000}, [5_700, 5_700, 9_700]) == (9_700, [1.0, 1.0])


@pytest.mark.parametrize("stat, flags", [("Z 1", 0x40000C), ("R 1", 0x400004)])
def test_a_process_that_has_ended_is_waited_for(card, stat, flags):
    free = card({OTHER: 6_000}, [9_700, 9_700, 15_700], stat = stat, flags = flags)
    assert free == (15_700, [1.0, 1.0])


@pytest.mark.parametrize("parent", [os.getpid(), OTHER + 1])
@pytest.mark.parametrize("state", ["loaded", "unloading", "worker"])
def test_only_a_chat_model_that_stays_loaded_counts_of_our_children(
    card, monkeypatch, state, parent
):
    chat = types.SimpleNamespace(
        _lock = threading.Lock(),
        is_loaded = state != "worker",
        _process = types.SimpleNamespace(pid = OTHER),
    )
    if state == "unloading":
        chat._lock.acquire()
    monkeypatch.setattr(llama_cpp, "_serving_backends_snapshot", lambda: [chat])
    waits = [0.25] if state == "loaded" else [1.0, 1.0]
    assert card({OTHER: 6_000}, [9_700], stat = f"S {parent}") == (9_700, waits)
    assert chat._lock.locked() is (state == "unloading")


def test_real_processes():
    assert gpu_holders._stays(os.getppid(), ())
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        assert not gpu_holders._stays(child.pid, ())
        assert gpu_holders._stays(child.pid, {child.pid})
    finally:
        child.kill()
    os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
    assert not gpu_holders._stays(child.pid, {child.pid})
    child.wait()


@pytest.mark.parametrize("card", ["nvidia"], indirect = True)
def test_a_card_split_into_instances_says_nothing(card):
    assert card({OTHER: 6_000}, [9_700], instance = 3) == (9_700, [1.0, 1.0])


def test_process_ids_of_another_namespace_say_nothing(card):
    assert card({OTHER: 6_000}, [9_700], listed = False) == (9_700, [1.0, 1.0])


def test_a_long_process_list_is_read_whole(card):
    assert card({OTHER: 6_000}, [9_700], padding = 100) == (9_700, [0.25])


def test_the_switch_restores_every_wait(card, monkeypatch):
    monkeypatch.setenv(gpu_holders.LINUX_OTHERS_ENV, "0")
    assert card({OTHER: 6_000}, [9_700]) == (9_700, [1.0, 1.0])


def test_an_unreadable_driver_keeps_every_wait(card, monkeypatch):
    def broken(*_a, **_k):
        raise OSError("driver")

    monkeypatch.setattr(gpu_holders, "_nvidia_holders", broken)
    monkeypatch.setattr(gpu_holders, "_amd_holders", broken)
    assert card({OTHER: 6_000}, [9_700]) == (9_700, [1.0, 1.0])


def test_a_refusal_never_adds_another_program_back(card, monkeypatch):
    # Windows moves other programs out of the card, Linux does not: a load planned that way would run out of memory.
    assert card({OTHER: 6_000}, [9_700]) == (9_700, [0.25])
    monkeypatch.setattr(dm.sys.modules["torch"].cuda, "mem_get_info", lambda *_a: (9_700 * MIB, 0))
    assert dm.other_programs_mib() == 0


def test_the_row_layout_is_the_drivers():
    assert ctypes.sizeof(gpu_holders._NvmlProcess) == 24
