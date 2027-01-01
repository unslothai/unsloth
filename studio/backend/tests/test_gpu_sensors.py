# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import io
import os
from types import SimpleNamespace

import pytest

import routes.system_live as system_live
from utils.hardware import gpu_sensors, hardware as hw, nvidia

posix_only = pytest.mark.skipif(os.name == "nt", reason = "simulates Linux sysfs")


def _card(root, bdf, driver, files, hwmon):
    device = root / bdf
    (root / "drivers" / driver).mkdir(parents = True, exist_ok = True)
    device.mkdir()
    (device / "driver").symlink_to(root / "drivers" / driver)
    for name, value in files.items():
        (device / name).write_text(f"{value}\n")
    for index, (name, sensors) in enumerate(hwmon):
        path = device / "hwmon" / f"hwmon{index}"
        path.mkdir(parents = True)
        (path / "name").write_text(f"{name}\n")
        for file, value in sensors.items():
            (path / file).write_text(f"{value}\n")


@pytest.fixture
def linux(monkeypatch, tmp_path):
    monkeypatch.setattr(gpu_sensors.sys, "platform", "linux")
    monkeypatch.setattr(gpu_sensors, "_PCI_ROOT", str(tmp_path))
    monkeypatch.setattr(gpu_sensors, "_energy", {})
    return tmp_path


def _vulkan(name, pci_id, **extra):
    return {"index": 0, "index_kind": "vulkan", "name": name, "pci_id": pci_id, **extra}


@posix_only
def test_a_vulkan_amd_card_gets_its_own_sensors(linux):
    _card(
        linux,
        "0000:03:00.0",
        "amdgpu",
        {"gpu_busy_percent": 93},
        [
            (
                "amdgpu",
                {"temp1_input": 71000, "power1_average": 281500000, "power1_cap": 304000000},
            )
        ],
    )
    info = {"devices": [_vulkan("AMD Radeon RX 7900 XTX", "0000:03:00.0", vram_used_gb = 18.2)]}
    gpu_sensors.fill_vulkan_devices(info)
    (device,) = info["devices"]
    assert device["gpu_utilization_pct"] == 93.0
    assert device["temperature_c"] == 71.0
    assert (device["power_draw_w"], device["power_limit_w"]) == (281.5, 304.0)
    assert device["vram_used_gb"] == 18.2


@posix_only
def test_linux_card_reads_pcie_link_gen_and_width_from_sysfs(linux):
    _card(
        linux,
        "0000:0c:00.0",
        "amdgpu",
        {
            "gpu_busy_percent": 14,
            "current_link_width": 16,
            "max_link_speed": "16.0 GT/s PCIe",
            "current_link_speed": "2.5 GT/s PCIe",
        },
        [("amdgpu", {"temp1_input": 38000})],
    )
    reading = gpu_sensors.linux_card("0000:0c:00.0")
    assert (reading["pcie_link_gen"], reading["pcie_link_width"]) == (4, 16)
    assert isinstance(reading["pcie_link_gen"], int)
    assert isinstance(reading["pcie_link_width"], int)

    _card(
        linux,
        "0000:0d:00.0",
        "xe",
        {
            "current_link_width": 8,
            "max_link_speed": "Unknown",
            "current_link_speed": "32.0 GT/s PCIe",
        },
        [],
    )
    assert gpu_sensors.linux_card("0000:0d:00.0") == {
        "pcie_link_gen": 5,
        "pcie_link_width": 8,
    }


@posix_only
def test_intel_reads_the_package_sensor_and_derives_watts_from_energy(linux, monkeypatch):
    clock = {"now": 100.0}
    monkeypatch.setattr(gpu_sensors.time, "monotonic", lambda: clock["now"])
    sensors = {
        "temp2_input": 58000,
        "temp3_input": 70000,
        "energy1_input": 1_000_000,
        "power1_max": 0,
    }
    _card(linux, "0000:03:00.0", "xe", {}, [("i915_gt0", {"temp2_input": 1}), ("xe", sensors)])
    assert gpu_sensors.linux_card("0000:03:00.0") == {"temperature_c": 58.0}
    clock["now"] += 2.0
    (linux / "0000:03:00.0" / "hwmon" / "hwmon1" / "energy1_input").write_text("241000000")
    assert gpu_sensors.linux_card("0000:03:00.0") == {"temperature_c": 58.0, "power_draw_w": 120.0}
    clock["now"] += 3600.0
    assert gpu_sensors.linux_card("0000:03:00.0") == {"temperature_c": 58.0}


@posix_only
def test_an_unknown_card_or_driver_reads_nothing(linux):
    _card(linux, "0000:01:00.0", "nouveau", {"gpu_busy_percent": 5}, [])
    assert gpu_sensors.linux_card("0000:01:00.0") == {}
    assert gpu_sensors.linux_card("0000:09:00.0") == {}


def test_a_vulkan_nvidia_card_is_matched_to_smi_by_bus(linux, monkeypatch):
    monkeypatch.setattr(nvidia, "get_pci_bus_ids", lambda: {0: (0, "01:00.0"), 1: (0, "41:00.0")})
    monkeypatch.setattr(
        nvidia,
        "get_visible_gpu_utilization",
        lambda ids: {
            "devices": [
                {
                    "index": i,
                    "gpu_utilization_pct": 50.0 + i,
                    "pcie_link_gen": 4,
                    "pcie_link_width": 16,
                }
                for i in ids
            ]
        },
    )
    info = {"devices": [_vulkan("NVIDIA GeForce RTX 4090", "0000:41:00.0")]}
    gpu_sensors.fill_vulkan_devices(info)
    assert info["devices"][0]["gpu_utilization_pct"] == 51.0
    assert (info["devices"][0]["pcie_link_gen"], info["devices"][0]["pcie_link_width"]) == (4, 16)


def _windows_adapters(monkeypatch, amd):
    monkeypatch.setattr(gpu_sensors.sys, "platform", "win32")
    monkeypatch.setattr(
        hw,
        "_windows_amd_adapter_records_by_luid",
        lambda vendor: amd if vendor == hw._AMD_PCI_VENDOR_ID else {},
    )
    monkeypatch.setattr(hw, "_rocm_windows_perf_counter_gpu_util_pct", lambda luid: float(luid))
    monkeypatch.setattr(hw, "_rocm_windows_d3dkmt_temperature_c", lambda luid: None)


def test_windows_cards_match_by_name_and_twins_get_nothing(monkeypatch):
    _windows_adapters(monkeypatch, {7: {"name": "AMD Radeon(TM) RX 7900 XTX"}})
    info = {"devices": [_vulkan("AMD Radeon RX 7900 XTX", "")]}
    gpu_sensors.fill_vulkan_devices(info)
    assert info["devices"][0]["gpu_utilization_pct"] == 7.0
    assert "temperature_c" not in info["devices"][0]

    twins = {7: {"name": "AMD Radeon RX 7900 XTX"}, 8: {"name": "AMD Radeon RX 7900 XTX"}}
    _windows_adapters(monkeypatch, twins)
    info = {"devices": [_vulkan("AMD Radeon RX 7900 XTX", "") for _ in range(2)]}
    gpu_sensors.fill_vulkan_devices(info)
    assert all("gpu_utilization_pct" not in device for device in info["devices"])


def test_windows_rocm_sensors_are_read_for_the_monitor_only(monkeypatch):
    card = {
        "index": 0,
        "visible_ordinal": 0,
        "name": "AMD Radeon RX 9070 XT",
        "used_gb": 11.0,
        "total_gb": 15.9,
        "luid": 5,
    }
    reads = []
    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CUDA)
    monkeypatch.setattr(hw, "IS_ROCM", True)
    monkeypatch.setattr(hw.platform, "system", lambda: "Windows")
    monkeypatch.setattr(hw, "_smi_visible_utilization", lambda spec: None)
    monkeypatch.setattr(hw, "_get_parent_visible_gpu_spec", lambda: {"numeric_ids": [0]})
    monkeypatch.setattr(hw, "_rocm_windows_per_device_vram", lambda ids: ([card], 11.0))
    monkeypatch.setattr(
        hw, "_rocm_windows_perf_counter_gpu_util_pct", lambda luid: reads.append(luid) or 87.0
    )
    monkeypatch.setattr(hw, "_rocm_windows_d3dkmt_temperature_c", lambda luid: 71.0)

    (plain,) = hw.get_visible_gpu_utilization()["devices"]
    assert (plain["gpu_utilization_pct"], reads) == (None, [])
    with gpu_sensors.card_sensors():
        (device,) = hw.get_visible_gpu_utilization()["devices"]
    assert (device["gpu_utilization_pct"], device["temperature_c"]) == (87.0, 71.0)
    assert "luid" not in device


def test_a_rocm_card_without_amd_smi_reads_its_own_pci_device(monkeypatch):
    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CUDA)
    monkeypatch.setattr(hw, "IS_ROCM", True)
    monkeypatch.setattr(
        hw, "_rocm_linux_pci_by_index", lambda devices, allow_numeric_mask: {1: "0000:0a:00.0"}
    )
    heat = {"0000:0a:00.0": {"temperature_c": 61.0}}
    monkeypatch.setattr(gpu_sensors, "linux_card", lambda pci_id: heat.get(pci_id, {}))
    devices = [{"index": n, "index_kind": "physical"} for n in (0, 1)]
    hw._add_torch_card_sensors(devices, [])
    assert not any("temperature_c" in device for device in devices)
    with gpu_sensors.card_sensors():
        hw._add_torch_card_sensors(devices, [])
    assert [device.get("temperature_c") for device in devices] == [None, 61.0]


@posix_only
def test_an_intel_card_is_named_only_when_it_is_the_only_one(monkeypatch, tmp_path):
    def add(card, vendor):
        device = tmp_path / f"0000:0{card}:00.0"
        device.mkdir()
        (device / "vendor").write_text(vendor)
        (tmp_path / "drm" / f"card{card}").mkdir(parents = True)
        (tmp_path / "drm" / f"card{card}" / "device").symlink_to(device)

    monkeypatch.setattr(hw, "_intel_pci_device_is_xpu_class", lambda device: True)
    root = str(tmp_path / "drm")
    assert hw._lone_intel_xpu_pci_id(root) is None
    add(0, "0x10de")
    add(1, "0x8086")
    assert hw._lone_intel_xpu_pci_id(root) == "0000:01:00.0"
    add(2, "0x8086")
    assert hw._lone_intel_xpu_pci_id(root) is None


def test_the_system_info_asks_for_sensors_and_fills_the_llama_cpp_cards(monkeypatch):
    import main
    import utils.hardware as package

    asked = []
    vulkan = {"available": True, "backend": "vulkan", "devices": [_vulkan("AMD Radeon", "")]}
    monkeypatch.setattr(main, "_system_gpu_cache", None)
    monkeypatch.setattr(package, "get_vulkan_inference_gpu_info", lambda: vulkan)
    monkeypatch.setattr(
        package, "get_visible_gpu_utilization", lambda: asked.append(gpu_sensors.wanted())
    )
    monkeypatch.setattr(
        gpu_sensors,
        "fill_vulkan_devices",
        lambda info: info["devices"][0].update(temperature_c = 58.0),
    )
    _, inference = main._get_cached_system_gpu_info(gpu_sensors.logger)
    assert (asked, inference["devices"][0]["temperature_c"]) == ([True], 58.0)
    assert not gpu_sensors.wanted()


def test_mig_slices_share_their_cards_temperature(monkeypatch):
    monkeypatch.setattr(
        nvidia, "query_rows", lambda fields: [["0", "61"], ["1", "[N/A]"], ["2", "40"]]
    )
    rows = [{"physical_index": "0"}, {"physical_index": 0}, {"physical_index": "1"}]
    assert hw._mig_parent_temperatures(rows) == {}
    with gpu_sensors.card_sensors():
        assert hw._mig_parent_temperatures(rows) == {"0": 61.0}


@posix_only
def test_disk_rate_counts_a_write_once_under_luks_and_lvm(monkeypatch):
    counted = SimpleNamespace(read_bytes = 10, write_bytes = 100)
    names = ("nvme0n1", "nvme0n1p3", "dm-0", "dm-1", "loop0")
    fake = SimpleNamespace(disk_io_counters = lambda perdisk = False: dict.fromkeys(names, counted))
    present = {f"/sys/block/{n}" for n in names if n != "nvme0n1p3"} | {"/sys/block/nvme0n1/device"}
    monkeypatch.setattr(system_live.sys, "platform", "linux")
    monkeypatch.setattr(system_live.os.path, "exists", lambda path: path in present)
    assert system_live._read_disk(fake) == (10, 100)
    present.discard("/sys/block/nvme0n1/device")
    assert system_live._read_disk(fake) == (40, 400)


@pytest.mark.parametrize(
    ("platform", "nics", "real"),
    [
        pytest.param(
            "linux", ("lo", "eth0", "docker0", "veth12", "tun0"), "eth0", marks = posix_only
        ),
        ("darwin", ("lo0", "en0", "utun3", "bridge0"), None),
        (
            "win32",
            ("Loopback Pseudo-Interface 1", "Ethernet", "vEthernet (WSL (Hyper-V firewall))"),
            None,
        ),
    ],
)
def test_network_rate_leaves_out_tunnels_and_bridges(monkeypatch, platform, nics, real):
    counters = {n: SimpleNamespace(bytes_recv = 5, bytes_sent = 7) for n in nics}
    fake = SimpleNamespace(net_io_counters = lambda pernic: counters)
    monkeypatch.setattr(system_live.sys, "platform", platform)
    monkeypatch.setattr(
        system_live.os.path, "exists", lambda path: path == f"/sys/class/net/{real}/device"
    )
    assert system_live._read_network(fake) == (5, 7)


def test_an_arm_host_takes_its_cpu_name_from_lscpu(monkeypatch):
    out = "Architecture: aarch64\nModel name:   Cortex-X925\nModel: 1\nModel name: Cortex-A725\n"
    monkeypatch.setattr(system_live.sys, "platform", "linux")
    monkeypatch.setattr(
        system_live, "open", lambda *a, **k: io.StringIO("CPU part\t: 0xd85\n"), raising = False
    )
    monkeypatch.setattr(system_live.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout = out))
    system_live.cpu_name.cache_clear()
    try:
        assert system_live.cpu_name() == "Cortex-X925 + Cortex-A725"
    finally:
        system_live.cpu_name.cache_clear()
