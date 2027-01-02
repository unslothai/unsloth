# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os

import pytest

from utils import gpu_memory_events
from utils.hardware import gpu_sensors, hardware as hw

posix_only = pytest.mark.skipif(os.name == "nt", reason = "simulates Linux /sys and /proc")

GIB = 1024**3
ARC = "0000:03:00.0"


class _Linux:
    def __init__(self, root):
        self.pci, self.proc, self.now = root / "pci", root / "proc", 100.0
        self.pci.mkdir()
        self.proc.mkdir()

    def card(self, bdf, driver):
        (self.pci / "drivers" / driver).mkdir(parents = True, exist_ok = True)
        (self.pci / bdf).mkdir()
        (self.pci / bdf / "driver").symlink_to(self.pci / "drivers" / driver)

    def opens(
        self,
        pid,
        fd,
        *lines,
        bdf = ARC,
        client = 7,
        target = "/dev/dri/renderD128",
    ):
        for folder in ("fd", "fdinfo"):
            (self.proc / str(pid) / folder).mkdir(parents = True, exist_ok = True)
        (self.proc / str(pid) / "fd" / str(fd)).symlink_to(target)
        head = ("pos:\t0", "drm-driver:\tx", f"drm-client-id:\t{client}", f"drm-pdev:\t{bdf}")
        (self.proc / str(pid) / "fdinfo" / str(fd)).write_text("\n".join((*head, *lines)) + "\n")


@pytest.fixture
def linux(monkeypatch, tmp_path):
    host = _Linux(tmp_path)
    monkeypatch.setattr(gpu_sensors.sys, "platform", "linux")
    monkeypatch.setattr(gpu_sensors.time, "monotonic", lambda: host.now)
    for name, value in {
        "_PCI_ROOT": str(host.pci),
        "_PROC_ROOT": str(host.proc),
        "_energy": {},
        "_drm_files": [],
        "_drm_scanned_at": None,
        "_drm_reporting": set(),
    }.items():
        monkeypatch.setattr(gpu_sensors, name, value)
    return host


def _arc(**extra):
    return {
        "index": 0,
        "index_kind": "vulkan",
        "name": "Intel(R) Arc(tm) A770 Graphics (DG2)",
        "pci_id": ARC,
        "memory_total_gb": 16.0,
        "vram_used_gb": 1.6,
        "vram_free_gb": 14.4,
        "vram_free_bytes": int(14.4 * GIB),
        "vram_utilization_pct": 10.0,
        "shared_memory": False,
        **extra,
    }


def _fill(*devices):
    gpu_sensors.fill_vulkan_devices({"devices": list(devices)})
    return [device["vram_used_gb"] for device in devices]


I915 = (
    "drm-total-system0:\t900 MiB",
    "drm-resident-system0:\t900 MiB",
    "drm-total-local0:\t13000 MiB",
    "drm-shared-local0:\t0",
    "drm-active-local0:\t0",
    "drm-resident-local0:\t12288 MiB",
    "drm-resident-stolen-local0:\t64 MiB",
)
XE = (
    "drm-resident-system:\t900 MiB",
    "drm-resident-gtt:\t5 MiB",
    "drm-resident-vram0:\t6291456 KiB",
)


@posix_only
@pytest.mark.parametrize(("driver", "lines", "used"), [("i915", I915, 12.0), ("xe", XE, 6.0)])
def test_an_intel_card_shows_what_the_programs_hold(linux, driver, lines, used):
    linux.card(ARC, driver)
    linux.opens(41, 5, *lines)
    linux.opens(41, 6, *lines)
    linux.opens(42, 9, *lines)
    linux.opens(43, 3, "drm-resident-local0:\t1073741824", client = 8, target = "/dev/dri/card1")
    linux.opens(44, 3, *lines, client = 9, target = "/home/me/renderD128")
    device = _arc()
    assert _fill(device) == [used + 1.0]
    assert device["vram_free_gb"] == 14.4
    assert device["vram_utilization_pct"] == round((used + 1.0) / 16 * 100, 1)
    assert device["vram_free_bytes"] == int(14.4 * GIB)


@posix_only
def test_two_tiles_add_up_and_never_pass_the_total(linux):
    linux.card(ARC, "xe")
    linux.opens(41, 5, "drm-resident-vram0:\t4096 MiB", "drm-resident-vram1:\t2048 MiB")
    assert _fill(_arc()) == [6.0]
    linux.opens(42, 5, "drm-resident-vram0:\t40960 MiB", client = 8)
    linux.now += 60
    assert _fill(_arc()) == [16.0]


@posix_only
def test_a_kernel_without_the_fields_shows_no_number(linux):
    linux.card(ARC, "i915")
    linux.opens(41, 5, "drm-engine-render:\t123 ns")
    device = _arc()
    assert _fill(device) == [None]
    assert device["vram_utilization_pct"] is None
    assert device["vram_free_gb"] == 14.4


@posix_only
def test_a_program_that_ends_or_cannot_be_read_is_left_out(linux, monkeypatch):
    linux.card(ARC, "i915")
    linux.opens(41, 5, "drm-resident-local0:\t2048 MiB")
    linux.opens(42, 5, "drm-resident-local0:\t4096 MiB", client = 8)
    assert _fill(_arc()) == [6.0]
    (linux.proc / "42" / "fdinfo" / "5").unlink()
    assert _fill(_arc()) == [2.0]

    listdir = os.listdir

    def denied(path):
        if str(path).endswith("/41/fd"):
            raise PermissionError(path)
        return listdir(path)

    monkeypatch.setattr(gpu_sensors.os, "listdir", denied)
    linux.now += 60
    assert _fill(_arc()) == [0.0]


@posix_only
@pytest.mark.parametrize("closed", ["41", "42"])
def test_a_shared_file_still_counts_when_one_copy_closes(linux, closed):
    linux.card(ARC, "i915")
    for pid in (41, 42):
        linux.opens(pid, 5, "drm-resident-local0:\t2048 MiB")
    assert _fill(_arc()) == [2.0]
    (linux.proc / closed / "fdinfo" / "5").unlink()
    assert _fill(_arc()) == [2.0]


@posix_only
def test_other_users_are_not_walked(linux, monkeypatch):
    linux.card(ARC, "i915")
    linux.opens(41, 5, "drm-resident-local0:\t2048 MiB")
    owner = os.stat(linux.proc / "41").st_uid
    monkeypatch.setattr(gpu_sensors.os, "geteuid", lambda: owner + 1)
    assert _fill(_arc()) == [None]
    monkeypatch.setattr(gpu_sensors.os, "geteuid", lambda: 0)
    linux.now += 60
    assert _fill(_arc()) == [2.0]


@posix_only
def test_proc_is_walked_again_only_after_a_load_or_twenty_seconds(linux, monkeypatch):
    linux.card(ARC, "i915")
    linux.opens(41, 5, "drm-resident-local0:\t1024 MiB")
    walks = []
    walk = gpu_sensors._open_drm_files
    monkeypatch.setattr(gpu_sensors, "_open_drm_files", lambda: walks.append(1) or walk())
    assert _fill(_arc()) == [1.0]
    (linux.proc / "41" / "fdinfo" / "5").write_text(
        f"drm-client-id:\t7\ndrm-pdev:\t{ARC}\ndrm-resident-local0:\t3072 MiB\n"
    )
    linux.opens(42, 5, "drm-resident-local0:\t1024 MiB", client = 8)
    assert (_fill(_arc()), len(walks)) == ([3.0], 1)
    gpu_memory_events.invalidate_gpu_memory("test")
    assert (_fill(_arc()), len(walks)) == ([4.0], 2)
    linux.now += 21
    assert (_fill(_arc()), len(walks)) == ([4.0], 3)


@posix_only
def test_two_arc_cards_and_their_neighbours_keep_their_own_numbers(linux):
    other, amd = "0000:07:00.0", "0000:0a:00.0"
    linux.card(ARC, "i915")
    linux.card(other, "xe")
    linux.card(amd, "amdgpu")
    linux.opens(41, 5, "drm-resident-local0:\t1024 MiB")
    linux.opens(41, 6, "drm-resident-vram0:\t2048 MiB", bdf = other)
    linux.opens(41, 7, "drm-resident-vram:\t4096 MiB", bdf = amd)
    igpu = _arc(pci_id = "0000:00:02.0", shared_memory = True, vram_used_gb = None)
    linux.card("0000:00:02.0", "i915")
    cards = [_arc(), _arc(pci_id = other), _arc(pci_id = amd, vram_used_gb = 9.0), igpu]
    assert _fill(*cards) == [1.0, 2.0, 9.0, None]
    assert igpu["vram_free_gb"] == 14.4


@posix_only
def test_torch_xpu_shows_the_same_number_on_the_monitor_only(linux, monkeypatch):
    linux.card(ARC, "xe")
    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.XPU)
    monkeypatch.setattr(hw.platform, "system", lambda: "Linux")
    monkeypatch.setattr(hw, "_lone_intel_xpu_pci_id", lambda: ARC)

    def row(used):
        return {"index": 0, "index_kind": "relative", "vram_used_gb": used, "vram_total_gb": 16.0}

    def shown(used):
        device = row(used)
        with gpu_sensors.card_sensors():
            hw._add_torch_card_sensors([device], [""])
        return device["vram_used_gb"], device.get("vram_free_gb")

    assert (shown(0.0), shown(2.5)) == ((None, 16.0), (2.5, None))
    linux.opens(41, 5, "drm-resident-vram0:\t8192 MiB")
    linux.now += 60
    assert (shown(0.0), shown(2.5)) == ((8.0, 16.0), (8.0, 13.5))
    launch = row(0.0)
    hw._add_torch_card_sensors([launch], [""])
    assert launch == row(0.0)


def test_windows_reads_the_adapter_of_a_card_but_not_of_an_integrated_gpu(monkeypatch):
    monkeypatch.setattr(gpu_sensors.sys, "platform", "win32")
    adapters = {7: {"name": "Intel(R) Arc(TM) A770 Graphics"}, 8: {"name": "Intel(R) UHD Graphics"}}
    monkeypatch.setattr(
        hw,
        "_windows_amd_adapter_records_by_luid",
        lambda vendor: adapters if vendor == hw._INTEL_PCI_VENDOR_ID else {},
    )
    monkeypatch.setattr(hw, "_rocm_windows_perf_counter_gpu_util_pct", lambda luid: None)
    monkeypatch.setattr(hw, "_rocm_windows_d3dkmt_temperature_c", lambda luid: None)
    used = {7: 12 * GIB, 8: GIB}
    monkeypatch.setattr(
        hw, "_rocm_windows_adapter_memory_bytes", lambda luid, names: used.get(luid)
    )
    card = _arc(name = "Intel(R) Arc(TM) A770 Graphics", pci_id = "")
    igpu = _arc(name = "Intel(R) UHD Graphics", pci_id = "", shared_memory = True, vram_used_gb = None)
    assert _fill(card, igpu) == [12.0, None]
    assert card["vram_free_gb"] == 14.4
    used.clear()
    assert _fill(_arc(name = "Intel(R) Arc(TM) A770 Graphics", pci_id = "")) == [1.6]


@posix_only
@pytest.mark.parametrize("held", [None, 8192])
def test_system_info_keeps_the_free_memory_the_picker_reads(linux, monkeypatch, held):
    import logging

    import main
    import utils.hardware as public

    linux.card(ARC, "xe")
    if held:
        linux.opens(41, 5, f"drm-resident-vram0:\t{held} MiB")
    inventory = {"index": 0, "index_kind": "relative", "memory_total_gb": 16.0}

    def utilization():
        row = {"index": 0, "index_kind": "relative", "vram_used_gb": 0.5, "vram_total_gb": 16.0}
        gpu_sensors._set_used_memory(row, gpu_sensors._drm_used_bytes().get(ARC))
        return {"backend": "xpu", "devices": [row]}

    monkeypatch.setattr(main, "_system_gpu_cache", None)
    monkeypatch.setattr(
        public,
        "get_backend_visible_gpu_info",
        lambda: {"available": True, "backend": "xpu", "devices": [dict(inventory)]},
    )
    monkeypatch.setattr(public, "get_visible_gpu_utilization", utilization)
    for name in (
        "get_vulkan_inference_gpu_info",
        "get_cross_vendor_inference_gpu_info",
        "get_apple_metal_inference_gpu_info",
    ):
        monkeypatch.setattr(public, name, lambda: None)
    monkeypatch.setattr(public, "get_mixed_vulkan_inference_gpu_info", lambda info: None)
    monkeypatch.setattr(main, "_gguf_pin_support", lambda logger, refresh: (False, False))
    card = main._get_cached_system_gpu_info(logging.getLogger(__name__))[0]["devices"][0]
    assert (card["vram_used_gb"], card["vram_free_gb"]) == (held and held / 1024, 15.5)
