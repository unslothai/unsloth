# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ROCm CPU miss path for a spilled Qwen4 behind a slow host link: the AMD slot-link probe (sysfs, past the card's on-board
switch) and the _hip_pin_env rule that sets LLAMA_MOE_CPU_MISS + GGML_HIP_CPU_EXPERTS (unslothai/llama.cpp#799)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

MISS = "LLAMA_MOE_CPU_MISS"
HIPX = "GGML_HIP_CPU_EXPERTS"
SHARE = "LLAMA_MOE_CPU_MISS_DEV_SHARE"
IB = "GGML_CUDA_INPUT_BATCH"
CMD = ["llama-server", "-m", "q.gguf", "--moe-cache-mib", "auto"]
GIB16 = 16304.0  # RX 9060 XT as llama-server lists it


def _fn(path, **files):
    path.mkdir(parents = True, exist_ok = True)
    for k, v in files.items():
        (path / k).write_text(str(v) + "\n")
    return path


def _sysfs(
    tmp_path,
    slot_gts = "8.0 GT/s PCIe",
    slot_width = 16,
    igpu = False,
    vram_bytes = int(GIB16 * 1024 * 1024),
):
    """A Navi card behind its on-board switch: root port 00:01.1 -> switch up 03:00.0 -> switch down 04:00.0 -> GPU 05:00.0."""
    root = tmp_path / "sys"
    rp = _fn(
        root / "devices" / "pci0000:00" / "0000:00:01.1",
        max_link_speed = slot_gts,
        max_link_width = slot_width,
        vendor = "0x8086",
        **{"class": "0x060400"},
    )
    up = _fn(
        rp / "0000:03:00.0",
        max_link_speed = "32.0 GT/s PCIe",
        max_link_width = 16,
        vendor = "0x1002",
        **{"class": "0x060400"},
    )
    down = _fn(
        up / "0000:04:00.0",
        max_link_speed = "32.0 GT/s PCIe",
        max_link_width = 16,
        vendor = "0x1002",
        **{"class": "0x060400"},
    )
    gpu = _fn(
        down / "0000:05:00.0",
        max_link_speed = "32.0 GT/s PCIe",
        max_link_width = 16,
        vendor = "0x1002",
        mem_info_vram_total = vram_bytes,
        **{"class": "0x030000"},
    )
    devs = [rp, up, down, gpu]
    if igpu:  # a Ryzen iGPU on an internal bridge, 512 MiB carve-out
        br = _fn(
            root / "devices" / "pci0000:00" / "0000:00:08.1",
            max_link_speed = "16.0 GT/s PCIe",
            max_link_width = 16,
            vendor = "0x1022",
            **{"class": "0x060400"},
        )
        ig = _fn(
            br / "0000:0e:00.0",
            max_link_speed = "16.0 GT/s PCIe",
            max_link_width = 16,
            vendor = "0x1002",
            mem_info_vram_total = 512 * 1024 * 1024,
            **{"class": "0x030000"},
        )
        devs += [br, ig]
    bus = root / "bus" / "pci" / "devices"
    bus.mkdir(parents = True)
    for d in devs:
        os.symlink(d, bus / d.name)
    return str(root)


@pytest.fixture(autouse = True)
def _linux(monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "linux")


def test_slot_link_not_the_card_link(tmp_path):
    # the endpoint and the switch read 32 GT/s x16; the slot (PCIe 3 x16) decides: 0.985 * 16
    assert lc._amd_host_link_gbps(GIB16, _sysfs(tmp_path)) == pytest.approx(15.76)


@pytest.mark.parametrize(
    "gts, width, want",
    [
        ("16.0 GT/s PCIe", 16, 31.504),
        ("32.0 GT/s PCIe", 16, 63.008),
        ("16.0 GT/s PCIe", 4, 7.876),
        ("8.0 GT/s PCIe", 8, 7.88),
    ],
)
def test_slot_generations(tmp_path, gts, width, want):
    assert lc._amd_host_link_gbps(GIB16, _sysfs(tmp_path, gts, width)) == pytest.approx(want)


def test_igpu_beside_the_card(tmp_path):
    root = _sysfs(tmp_path, igpu = True)
    assert lc._amd_host_link_gbps(GIB16, root) == pytest.approx(15.76)
    assert (
        lc._amd_host_link_gbps(None, root) is None
    )  # two AMD display functions and no VRAM to tell them apart
    assert lc._amd_host_link_gbps(8192.0, root) is None  # no card of that size


def test_unreadable(tmp_path):
    assert lc._amd_host_link_gbps(GIB16, str(tmp_path / "nothing")) is None
    root = _sysfs(tmp_path)
    os.remove(os.path.join(root, "devices", "pci0000:00", "0000:00:01.1", "max_link_speed"))
    assert lc._amd_host_link_gbps(GIB16, root) is None


def test_not_linux(tmp_path, monkeypatch):
    root = _sysfs(tmp_path)
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert lc._amd_host_link_gbps(GIB16, root) is None


LLAMA_STRINGS = lc._ROCM_CPU_MISS_LLAMA_STRINGS
HIP_STRINGS = lc._ROCM_CPU_MISS_HIP_STRINGS
FULL = (*LLAMA_STRINGS, *HIP_STRINGS)


def _lib(path, keys):
    path.mkdir(parents = True, exist_ok = True)
    (path / "libggml-hip.so").write_bytes(
        b"x\0" + b"".join(k.encode() + b"\0" for k in keys if k in HIP_STRINGS or k == IB)
    )
    (path / "libllama.so").write_bytes(
        b"x\0" + b"".join(k.encode() + b"\0" for k in keys if k in LLAMA_STRINGS)
    )
    return path


def _pin(
    tmp_path,
    *,
    keys = FULL,
    env = None,
    switch_env = None,
    **kw,
):
    args = dict(
        gpu_backend = "rocm",
        single_gpu = True,
        arch = "gfx1200",
        gemma4 = False,
        cmd = CMD,
        qwen4 = True,
        gpu_total_mib = GIB16,
        host_link_gbps = 15.76,
        physical_cores = 6,
    )
    args.update(kw)
    lib = _lib(tmp_path / ("lib_%d" % abs(hash(tuple(keys)))), keys)
    return lc._hip_pin_env(dict(env or {}), lib_dir = lib, switch_env = switch_env or {}, **args)


def test_qwen4_slow_link_gets_the_cpu_miss_path(tmp_path):
    assert _pin(tmp_path) == {MISS: "1", HIPX: "1"}


def test_fast_link_few_cores_or_wrong_size_stay_off(tmp_path):
    assert _pin(tmp_path, host_link_gbps = 31.5) is None
    assert _pin(tmp_path, host_link_gbps = None) is None
    assert _pin(tmp_path, physical_cores = 4) is None
    assert _pin(tmp_path, gpu_total_mib = 24560.0) is None  # 24 GB: not measured
    assert _pin(tmp_path, gpu_total_mib = 8176.0) is None


def test_needs_every_library_string(tmp_path):
    # a build without the device-lookup share (or the coherent mailbox) would freeze a full cache: every string or nothing
    assert {
        MISS,
        SHARE,
        HIPX,
        "LLAMA_MOE_CPU_POOL_PROMOTE",
        "ggml_backend_host_alloc_coherent",
    } <= set(FULL)
    for drop in sorted(set(FULL)):
        keys = tuple(k for k in FULL if k != drop)
        assert _pin(tmp_path, keys = keys) is None, drop
    # the strings in the wrong library do not count: the HIP switch lives in libggml-hip, the share in libllama
    lib = tmp_path / "swapped"
    lib.mkdir()
    (lib / "libllama.so").write_bytes(b"x\0" + b"".join(k.encode() + b"\0" for k in HIP_STRINGS))
    (lib / "libggml-hip.so").write_bytes(
        b"x\0" + b"".join(k.encode() + b"\0" for k in LLAMA_STRINGS)
    )
    args = dict(
        gpu_backend = "rocm",
        single_gpu = True,
        arch = "gfx1200",
        gemma4 = False,
        cmd = CMD,
        qwen4 = True,
        gpu_total_mib = GIB16,
        host_link_gbps = 15.76,
        physical_cores = 6,
    )
    assert lc._hip_pin_env({}, lib_dir = lib, switch_env = {}, **args) is None


def test_rule_coexists_with_kv_lend(tmp_path):
    # LLAMA_KV_LEND (a _PIN_OPT_INS row) is already in env when the ROCm pins run: the CPU miss rule keeps it and adds its own
    env = {"LLAMA_KV_LEND": "20480"}
    out = _pin(tmp_path, env = env)
    assert out == {"LLAMA_KV_LEND": "20480", MISS: "1", HIPX: "1"}
    assert env == {"LLAMA_KV_LEND": "20480"}  # the caller's env is not mutated


def test_scope(tmp_path):
    assert _pin(tmp_path, qwen4 = False) is None
    assert _pin(tmp_path, cmd = ["llama-server", "-m", "q.gguf"]) is None  # no expert cache
    assert (
        _pin(tmp_path, cmd = None) is None
    )  # callers that do not pass the argv keep the old behaviour
    assert _pin(tmp_path, gpu_backend = "cuda") is None
    assert _pin(tmp_path, gpu_backend = "vulkan") is None
    assert _pin(tmp_path, single_gpu = False) is None
    assert (
        _pin(tmp_path, arch = "gfx1151") is None
    )  # Strix Halo: unified memory, nothing to miss over a link
    assert _pin(tmp_path, arch = "gfx1100") == {MISS: "1", HIPX: "1"}


def test_switch_and_user_values(tmp_path):
    assert _pin(tmp_path, switch_env = {"UNSLOTH_MOE_CPU_MISS": "0"}) is None
    assert _pin(tmp_path, switch_env = {"UNSLOTH_MOE_CPU_MISS": "1"}, host_link_gbps = 63.0) == {
        MISS: "1",
        HIPX: "1",
    }
    assert _pin(tmp_path, env = {MISS: "0"}) is None
    assert _pin(tmp_path, env = {HIPX: "0"}) is None


def test_callables_only_asked_when_qualified(tmp_path):
    asked = []
    link = lambda: asked.append("link") or 15.76  # noqa: E731
    cores = lambda: asked.append("cores") or 6  # noqa: E731
    assert _pin(tmp_path, qwen4 = False, host_link_gbps = link, physical_cores = cores) is None
    assert not asked
    assert _pin(tmp_path, host_link_gbps = link, physical_cores = cores) == {MISS: "1", HIPX: "1"}
    assert asked == ["link", "cores"]


def test_other_rocm_pins_unchanged(tmp_path):
    # the existing input-batch pin still comes alone when the CPU miss rule does not apply
    assert _pin(tmp_path, keys = (IB,), qwen4 = False) == {IB: "1"}
    assert _pin(tmp_path, keys = (IB, *FULL)) == {IB: "1", MISS: "1", HIPX: "1"}


def test_launch_path_passes_the_argv():
    import inspect

    src = inspect.getsource(lc)
    i = src.index("else _hip_pin_env(")
    call = src[i : src.index("if _hip_env is not None", i)]
    for name in (
        "cmd = run_cmd",
        "qwen4 = self._is_qwen4_model(model_path)",
        "_amd_host_link_gbps(",
        "physical_cores = _moe_cpu_miss_physical_cores",
    ):
        assert name in call, name
