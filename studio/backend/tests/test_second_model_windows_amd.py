# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys

import pytest

from core.inference import llama_cpp as lc
from core.inference.llama_cpp import LlamaCppBackend as B

MIB = 1024 * 1024
VK_TOTAL, VK_ROW, FIXED = 114507, 107820, 98126
DESKTOP = {"Dedicated Usage": 1035, "Shared Usage": 101, "Total Committed": 1488}
TWO_IDLE = {"Dedicated Usage": 1120, "Shared Usage": 176, "Total Committed": 50070}


@pytest.fixture
def amd_windows(monkeypatch):
    import utils.hardware.hardware as hw

    state = {
        "records": {0x14D00: {"dedicated_memory_bytes": FIXED * MIB}},
        "read": dict(DESKTOP),
        "asked": [],
        "own": FIXED,
        "modified": 0,
        "commit": (50000, 60000),
    }
    monkeypatch.setattr(lc.sys, "platform", "win32")
    monkeypatch.delenv(lc._WINDOWS_AMD_COUNTS_OTHERS_ENV, raising = False)
    monkeypatch.setattr(
        hw,
        "_windows_amd_adapter_records_by_luid",
        lambda vendor_id_filter = 0x1002, *, distinguish_failure = False: state["records"],
    )

    def _read(luid, names = ("Dedicated Usage", "Shared Usage")):
        state["asked"].append((luid, names))
        return None if state["read"] is None else sum(state["read"][n] for n in names) * MIB

    monkeypatch.setattr(hw, "_rocm_windows_adapter_memory_bytes", _read)
    monkeypatch.setattr(
        hw,
        "_rocm_windows_perf_counter_vram_by_adapter",
        lambda counter = "Dedicated Usage": [
            ("luid_0x00000000_0x00014D00_phys_0", float(state["read"][counter] * MIB))
        ],
    )
    monkeypatch.setattr(
        B,
        "_run_vulkan_probe",
        staticmethod(
            lambda binary = None: [
                {"index": 0, "name": "AMD Radeon(TM) 8060S Graphics", "total_mib": VK_TOTAL}
            ]
        ),
    )
    monkeypatch.setattr(B, "_other_servers_running", lambda self: state.get("others", False))
    monkeypatch.setattr(B, "_total_system_memory_mib", staticmethod(lambda: 32538))
    own = staticmethod(lambda *a, **k: state["own"] * MIB)
    monkeypatch.setattr(B, "_igpu_dedicated_memory_bytes", own)
    monkeypatch.setattr(hw, "_windows_modified_ram_bytes", lambda: state["modified"] * MIB)
    monkeypatch.setattr(lc, "_windows_host_commit_headroom_mib", lambda: state["commit"][0])
    monkeypatch.setattr(
        lc, "_windows_pagefile_state", lambda: lc._WindowsPagefile("system", state["commit"][1])
    )
    return state


def _net(
    rows,
    *,
    vulkan = True,
    moe_mib = 0,
    expert_mib = 0,
    stopped = 0.0,
):
    backend = B.__new__(B)
    backend._last_load_warning, backend._last_kill_monotonic = None, stopped
    got = backend._net_of_windows_amd_others(
        rows, None, vulkan, moe_gpu_bytes = moe_mib * MIB, expert_bytes = expert_mib * MIB
    )
    _net.warning = backend._last_load_warning
    return got


def test_strix_halo_counts_two_idle_servers(amd_windows):
    assert _net([(0, VK_ROW, 0)]) == ([(0, VK_ROW, 0)], 0)
    amd_windows["read"] = TWO_IDLE
    left = FIXED - 50070 + 2048
    assert _net([(0, VK_ROW, 0)]) == ([(0, left, 0)], VK_ROW - left)


@pytest.fixture
def shared_halo(amd_windows, monkeypatch):
    def pc(total_mib, ram_mib, own):
        probe = [{"index": 0, "name": "AMD Radeon(TM) 8060S Graphics", "total_mib": total_mib}]
        monkeypatch.setattr(B, "_run_vulkan_probe", staticmethod(lambda binary = None: probe))
        monkeypatch.setattr(B, "_total_system_memory_mib", staticmethod(lambda: ram_mib))
        amd_windows.update(own = own, commit = (116293, 225549))

    pc(104671, 130198, 336)
    return pc


def test_a_gpu_that_mostly_shares_the_ram_stays_under_what_windows_keeps_resident(
    amd_windows, shared_halo
):
    amd_windows["read"] = {
        "Dedicated Usage": 170,
        "Shared Usage": 14763,
        "Total Committed": 15021,
    }
    rows, taken = _net([(0, 98413, 0)])
    assert rows == [(0, 336 + 85930 - 1024 - 15021, 0)] and taken == 98413 - rows[0][1]


def test_one_model_stays_under_it_too(amd_windows, shared_halo, monkeypatch):
    amd_windows["read"] = {"Dedicated Usage": 9, "Shared Usage": 497, "Total Committed": 597}
    left = 336 + 85930 - 1024 - 597
    assert _net([(0, 98413, 0)]) == ([(0, left, 0)], 98413 - left)
    amd_windows["read"] = None  # counters unreadable: the limit itself still holds
    assert _net([(0, 98413, 0)])[0] == [(0, left + 597, 0)]
    monkeypatch.setenv(lc._WINDOWS_AMD_COUNTS_OTHERS_ENV, "0")
    assert _net([(0, 98413, 0)]) == ([(0, 98413, 0)], 0)


@pytest.mark.parametrize(
    "total, ram, own",
    [
        (114573, 32538, 98126),
        (32512, 64000, 512),
        (104671, 130198, 0),
        (104671, None, 336),
        (78432, 97400, 512),
        (51712, 64000, 512),
        (25952, 31800, 512),
        (111088, 97900, 32768),
        (169695, 130198, 65536),
    ],
)
def test_one_model_keeps_its_plan_on_other_splits(amd_windows, shared_halo, total, ram, own):
    shared_halo(total, ram, own)
    free = int(total * 0.95) - 1024
    assert _net([(0, free, 0)]) == ([(0, free, 0)], 0)


@pytest.mark.parametrize("growth, left", [(60000, 50104), (0, 18000 - 3072)])
def test_the_plan_stays_within_the_commit_that_windows_can_give(amd_windows, growth, left):
    amd_windows["read"], amd_windows["commit"] = TWO_IDLE, (18000, growth)
    assert _net([(0, VK_ROW, 0)])[0] == [(0, left, 0)]


@pytest.mark.parametrize(
    "read, modified, commit, want",
    [
        (DESKTOP, 0, (50000, 60000), 2000),
        (DESKTOP, 0, (1500, 60000), 1500),
        (TWO_IDLE, 23800, (18800, 45000), 25800),
        (TWO_IDLE, 90000, (18800, 99000), 2000 + 50070 - 1120 - 176),
        (TWO_IDLE, 23800, (1500, 0), 1500),
    ],
)
def test_the_ram_of_idle_models_counts_as_free(
    amd_windows, monkeypatch, read, modified, commit, want
):
    amd_windows.update(read = read, modified = modified, commit = commit)
    monkeypatch.setattr(B, "_available_system_memory_mib", staticmethod(lambda: 2000))
    assert B.__new__(B)._unified_host_available_mib() == want


def test_strix_halo_carve_out_counts_idle_servers(amd_windows):
    used = B._windows_apu_gpu_used_bytes()
    assert used == (1035 + 101) * MIB
    amd_windows["read"] = TWO_IDLE
    assert B._windows_apu_gpu_used_bytes() == 50070 * MIB


def test_a_busy_server_keeps_the_used_reading(amd_windows):
    amd_windows["read"] = {
        "Dedicated Usage": 58573,
        "Shared Usage": 1638,
        "Total Committed": 60518,
    }
    assert B._windows_apu_gpu_used_bytes() == (58573 + 1638) * MIB


@pytest.mark.parametrize("why", ["switch", "unread", "linux", "nvidia", "two"])
def test_amd_rows_stay_as_read(amd_windows, monkeypatch, why):
    amd_windows["read"] = TWO_IDLE
    rows = [(0, VK_ROW, 0)]
    if why == "switch":
        monkeypatch.setenv(lc._WINDOWS_AMD_COUNTS_OTHERS_ENV, "0")
    if why == "unread":
        amd_windows["read"] = None
    if why == "linux":
        monkeypatch.setattr(lc.sys, "platform", "linux")
    if why == "nvidia":
        monkeypatch.setattr(
            B,
            "_run_vulkan_probe",
            staticmethod(
                lambda binary = None: [{"index": 0, "name": "NVIDIA GeForce", "total_mib": 1}]
            ),
        )
    if why == "two":
        rows = rows + [(1, 9000, 12000)]
    assert _net(rows) == (rows, 0)


def test_a_discrete_radeon_reads_dedicated_memory_of_its_own_adapter(amd_windows, monkeypatch):
    amd_windows["records"] = {
        0xA: {"dedicated_memory_bytes": 512 * MIB},
        0xB: {"dedicated_memory_bytes": 16304 * MIB},
    }
    amd_windows["read"] = {
        "Dedicated Usage": 7000,
        "Shared Usage": 20000,
        "Total Committed": 27000,
    }
    monkeypatch.setattr(B, "_GPU_IDS_ARE_PCI_INDICES", False)
    monkeypatch.setattr(B, "_installed_ggml_backends", staticmethod(lambda binary = None: {"hip"}))
    assert _net([(0, 16200, 16304)], vulkan = False) == ([(0, 9304, 16304)], 6896)
    assert amd_windows["asked"] == [(0xB, ("Dedicated Usage",))]


@pytest.mark.parametrize("others, taken", [(False, 0), (True, 1896)])
def test_a_small_reading_counts_only_beside_a_model_of_ours(
    amd_windows, monkeypatch, others, taken
):
    amd_windows["records"] = {0xB: {"dedicated_memory_bytes": 16304 * MIB}}
    amd_windows["read"] = {
        "Dedicated Usage": 2000,
        "Shared Usage": 0,
        "Total Committed": 2000,
    }
    amd_windows["others"] = others
    monkeypatch.setattr(B, "_GPU_IDS_ARE_PCI_INDICES", False)
    monkeypatch.setattr(B, "_installed_ggml_backends", staticmethod(lambda binary = None: {"hip"}))
    assert _net([(0, 16200, 16304)], vulkan = False)[1] == taken


@pytest.mark.parametrize("held, moe_mib, taken", [(1638, 22800, 1509), (2560, 22800, 2431)])
def test_a_spilling_moe_counts_the_desktop(amd_windows, monkeypatch, held, moe_mib, taken):
    amd_windows["records"] = {0xB: {"dedicated_memory_bytes": 16368 * MIB}}
    amd_windows["read"] = {"Dedicated Usage": held, "Shared Usage": 0, "Total Committed": held}
    amd_windows["commit"] = (6000, 0)
    monkeypatch.setattr(B, "_GPU_IDS_ARE_PCI_INDICES", False)
    monkeypatch.setattr(B, "_installed_ggml_backends", staticmethod(lambda binary = None: {"hip"}))
    row = (0, 16239, 16368)
    got = _net([row], vulkan = False, moe_mib = moe_mib)
    assert got == ([(0, 16368 - held, 16368)], taken)
    fits = 16368 - held - 1024
    assert _net([row], vulkan = False, moe_mib = fits) == ([row], 0)
    assert _net([row], vulkan = False) == ([row], 0)


XTX, XTX_ROW = 24560, (0, 24410, 24560)


@pytest.fixture
def xtx(amd_windows, monkeypatch):
    def read(*held):
        left = list(held)

        def one(luid, names = ("Dedicated Usage", "Shared Usage")):
            return (left.pop(0) if len(left) > 1 else left[0]) * MIB

        monkeypatch.setattr(hw, "_rocm_windows_adapter_memory_bytes", one)

    import utils.hardware.hardware as hw

    amd_windows["records"] = {0xB: {"dedicated_memory_bytes": XTX * MIB}}
    monkeypatch.setattr(B, "_GPU_IDS_ARE_PCI_INDICES", False)
    monkeypatch.setattr(B, "_installed_ggml_backends", staticmethod(lambda binary = None: {"hip"}))
    monkeypatch.setattr(B, "_rocm_plans_as_apu", staticmethod(lambda binary = None: False))
    probe = [{"index": 0, "name": "AMD Radeon RX 7900 XTX", "total_mib": XTX}]
    monkeypatch.setattr(B, "_run_vulkan_probe", staticmethod(lambda binary = None: probe))
    clock = [1000.0]
    monkeypatch.setattr(lc.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(lc.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    read.clock = clock
    return read


@pytest.mark.parametrize("vulkan", [False, True])
def test_a_card_that_other_programs_fill_does_not_refuse_the_load(xtx, vulkan):
    # #28094: --fit-target became 24,839 MiB on a 24,560 MiB card.
    xtx(24253)
    qwen4 = dict(vulkan = vulkan, moe_mib = 20756, expert_mib = 18432)
    assert _net([XTX_ROW], **qwen4) == ([XTX_ROW], 0)
    assert "23.7 GB of the GPU's 24 GB" in _net.warning
    xtx(XTX - 2324 - 2048 - 1)
    assert _net([XTX_ROW], **qwen4) == ([(0, 4373, XTX)], 24410 - 4373) and _net.warning is None
    xtx(XTX - 2324 - 2048 + 1)
    assert _net([XTX_ROW], **qwen4)[1] == 0
    xtx(XTX - 2048)
    assert _net([XTX_ROW], vulkan = vulkan)[0] == [(0, 2048, XTX)]


@pytest.mark.parametrize("commit", [2000, 9000, 60000])
@pytest.mark.parametrize("total", [2048, 3072, 4096, 6144, 8176, 12272, 16368, 24560, 32624, 49136])
def test_no_card_is_planned_below_what_llama_cpp_needs(
    xtx, amd_windows, monkeypatch, total, commit
):
    row = (0, total - 150, total)
    amd_windows["records"] = {0xB: {"dedicated_memory_bytes": total * MIB}}
    amd_windows["commit"] = (commit, 0)
    probe = [{"index": 0, "name": "AMD Radeon RX", "total_mib": total}]
    monkeypatch.setattr(B, "_run_vulkan_probe", staticmethod(lambda binary = None: probe))
    counted = 0
    for share in range(0, 105, 5):
        xtx(total * share // 100)
        # (weights, experts): dense, or an MoE whose other weights stay on the GPU.
        for moe, expert in ((0, 0), (20756, 18432), (12500, 11800), (70000, 60000)):
            for vulkan in (False, True):
                rows, others = _net([row], vulkan = vulkan, moe_mib = moe, expert_mib = expert)
                if not others:
                    assert rows == [row]
                    continue
                # Refused below about 270 MiB; others go into --fit-target.
                counted += 1
                assert rows[0][1] == row[1] - others >= 2048, (share, moe, vulkan)
    assert counted or total <= 2048 or commit == 2000


def test_too_little_commit_is_left_to_the_page_file_check(xtx, amd_windows):
    amd_windows["commit"] = (4000, 0)
    xtx(3100)
    assert _net([XTX_ROW]) == ([XTX_ROW], 0)
    amd_windows["commit"] = (8000, 0)
    assert _net([XTX_ROW])[0] == [(0, 8000 - 3072, XTX)]


def test_a_server_of_ours_that_just_stopped_is_not_another_program(xtx):
    xtx(24253, 24253, 13000, 2585)
    assert _net([XTX_ROW], stopped = 999.5) == ([XTX_ROW], 0)
    assert xtx.clock[0] < 1001.5
    # A program that stays is waited for only while it could still be ours.
    xtx(12000)
    assert _net([XTX_ROW], stopped = xtx.clock[0])[0] == [(0, XTX - 12000, XTX)]
    start = xtx.clock[0]
    assert _net([XTX_ROW], stopped = start - 60)[0] == [(0, XTX - 12000, XTX)]
    assert xtx.clock[0] == start
    xtx(24253)
    assert _net([XTX_ROW], stopped = start)[1] == 0 and xtx.clock[0] <= start + 5.25


def test_a_cancelled_load_ends_the_wait(xtx):
    xtx(24253)
    backend = B.__new__(B)
    backend._last_load_warning, backend._last_kill_monotonic = None, 1000.0
    polls = iter([False, False, True])
    args = ([XTX_ROW], None, True)
    backend._net_of_windows_amd_others(*args, cancelled = lambda: next(polls))
    assert xtx.clock[0] == 1000.5


def test_a_radeon_apu_on_rocm_keeps_its_rule(xtx, monkeypatch):
    monkeypatch.setattr(B, "_rocm_plans_as_apu", staticmethod(lambda binary = None: True))
    xtx(24253)
    assert _net([XTX_ROW], vulkan = False, stopped = 1000.0)[0] == [(0, XTX - 24253, XTX)]
    assert xtx.clock[0] == 1000.0 and _net.warning is None


REFUSED = [
    "E common_fit_check_shortfall: the model does not fit at this context size: Vulkan0 is 220 MiB "
    "short of its free memory target",
    "E common_fit_refuses_load: not loading the model: Vulkan0 is 220 MiB short",
]


def _spawned(
    tmp_path,
    monkeypatch,
    *,
    output = REFUSED,
    total = XTX,
    fits = 2000,
    extra = (),
    held = 20000,
):
    import _sidecar_fit_helpers as h

    backend, gguf = h.cuda_backend(tmp_path, memory = [(0, 24410, total)], vulkan = True)
    backend._net_of_windows_amd_others = lambda rows, *a, **k: (
        [(i, free - held, t) for i, free, t in rows],
        held,
    )

    def ok(cmd):
        return h.margin(cmd) <= fits

    cmds = h.spawns(
        backend,
        gguf,
        healthy = lambda i, cmd: ok(cmd),
        crash = lambda i, cmd: None if ok(cmd) else 1,
        stdout = lambda i, cmd: () if ok(cmd) else output,
        extra_args = ["-c", "524288", *extra],
    )
    return cmds, [h.margin(c) for c in cmds], backend


def test_a_typed_context_that_v0_1_942_loaded_is_not_refused(tmp_path, monkeypatch):
    cmds, targets, backend = _spawned(tmp_path, monkeypatch)
    assert cmds.loaded is True and len(cmds) == 2
    assert targets[0] - targets[1] == 20000 and targets[1] >= 512
    first, last = ([a for a in c if a != str(t)] for c, t in zip(cmds, targets))
    assert first == last and "524288" in last
    assert "may be slow" in backend.last_load_warning


@pytest.mark.parametrize(
    "case",
    [
        {"output": ["error: unknown model architecture"]},
        {"total": 0},
        {"extra": ("--fit-target", "9000")},
    ],
)
def test_only_a_refusal_on_a_card_drops_the_count(tmp_path, monkeypatch, case):
    cmds, targets, _backend = _spawned(tmp_path, monkeypatch, fits = 0, **case)
    assert cmds and len(set(targets)) == 1


def test_an_integrated_gpu_still_counts_a_model_that_fills_it(amd_windows):
    amd_windows["read"] = {**TWO_IDLE, "Total Committed": 97000}
    # Its memory is system RAM, where a second model past the limit aborts.
    assert _net([(0, VK_ROW, 0)])[0][0][1] < 2048 and _net.warning is None


def test_a_moe_on_an_integrated_gpu_ignores_the_desktop(amd_windows):
    assert _net([(0, VK_ROW, 0)], moe_mib = 200000) == ([(0, VK_ROW, 0)], 0)


# Windowed programs on the shared part: nothing left the GPU, so its own memory reads as before.
SHARED = {"Dedicated Usage": 1035, "Shared Usage": 1800, "Total Committed": 2900}


@pytest.mark.parametrize("read, want", [(DESKTOP, 11753), (SHARED, 11753), (TWO_IDLE, 3920)])
def test_paged_headroom_uses_the_memory_that_is_left(amd_windows, monkeypatch, read, want):
    amd_windows["read"] = read
    monkeypatch.setattr(lc, "_paged_load_needs_fit_headroom", lambda: True)
    row = 51128 if read is TWO_IDLE else VK_ROW
    got = B._paged_fit_headroom_mib([(0, row)], {0}, is_vulkan_backend = True)
    assert got == want


@pytest.mark.skipif(sys.platform != "win32", reason = "reads a Windows performance counter")
def test_the_modified_page_list_is_read_on_windows():
    import psutil
    from utils.hardware.hardware import _windows_modified_ram_bytes

    got = _windows_modified_ram_bytes()
    assert isinstance(got, int) and 0 <= got < psutil.virtual_memory().total
