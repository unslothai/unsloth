# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Display-only sensors for cards the vendor CLIs miss; never raises."""

import contextlib
import contextvars
import os
import re
import sys
import threading
import time
from typing import Any, Iterator, Optional

from loggers import get_logger

logger = get_logger(__name__)

_PCI_ROOT = "/sys/bus/pci/devices"
# xe puts the package sensor at temp2 (sysfs-driver-intel-{i915,xe}-hwmon ABI).
_TEMPERATURE_FILE = {"amdgpu": "temp1_input", "i915": "temp1_input", "xe": "temp2_input"}
_POWER_LIMIT_FILE = {"amdgpu": "power1_cap", "i915": "power1_max", "xe": "power1_max"}
_PCIE_GTS_TO_GEN = {2.5: 1, 5.0: 2, 8.0: 3, 16.0: 4, 32.0: 5, 64.0: 6}
_ENERGY_MIN_WINDOW_S = 0.5
_ENERGY_MAX_WINDOW_S = 30.0

_wanted: contextvars.ContextVar[bool] = contextvars.ContextVar("unsloth_gpu_sensors", default = False)
_energy_lock = threading.Lock()
_energy: dict[str, tuple[float, int, Optional[float]]] = {}


@contextlib.contextmanager
def card_sensors() -> Iterator[None]:
    token = _wanted.set(True)
    try:
        yield
    finally:
        _wanted.reset(token)


def wanted() -> bool:
    return _wanted.get()


def normalize_bdf(pci_id: Any) -> Optional[str]:
    match = re.fullmatch(
        r"(?:([0-9a-f]+):)?([0-9a-f]+):([0-9a-f]+)\.([0-7])", str(pci_id or "").strip().lower()
    )
    if match is None:
        return None
    domain, bus, device = (int(part or "0", 16) for part in match.groups()[:3])
    return f"{domain:04x}:{bus:02x}:{device:02x}.{match[4]}"


def _read_int(*parts: str) -> Optional[int]:
    try:
        with open(os.path.join(*parts), encoding = "utf-8") as fh:
            return int(fh.read().strip())
    except (OSError, ValueError):
        return None


def _pcie_link_gen(device: str) -> Optional[int]:
    for name in ("max_link_speed", "current_link_speed"):
        try:
            with open(os.path.join(device, name), encoding = "utf-8") as fh:
                raw = fh.read().strip()
        except OSError:
            continue
        match = re.match(r"^(\d+(?:\.\d+)?)\s*GT/s\b", raw, re.IGNORECASE)
        if match:
            gen = _PCIE_GTS_TO_GEN.get(float(match.group(1)))
            if gen is not None:
                return gen
    return None


def _card_hwmon(device: str, driver: str) -> Optional[str]:
    root = os.path.join(device, "hwmon")
    try:
        entries = sorted(os.listdir(root))
    except OSError:
        return None
    for entry in entries:
        path = os.path.join(root, entry)
        try:
            with open(os.path.join(path, "name"), encoding = "utf-8") as fh:
                # i915 also registers one "i915_gtN" per tile.
                if fh.read().strip() == driver:
                    return path
        except OSError:
            continue
    return None


def _energy_watts(path: str) -> Optional[float]:
    joules = _read_int(path, "energy1_input")
    if joules is None:
        return None
    now = time.monotonic()
    with _energy_lock:
        before = _energy.get(path)
        if before is not None and now - before[0] < _ENERGY_MIN_WINDOW_S:
            return before[2]
        watts = None
        recent = before is not None and now - before[0] <= _ENERGY_MAX_WINDOW_S
        if recent and joules >= before[1]:
            watts = round((joules - before[1]) / 1e6 / (now - before[0]), 1)
        _energy[path] = (now, joules, watts)
        return watts


def linux_card(pci_id: Any) -> dict[str, float]:
    bdf = normalize_bdf(pci_id)
    if bdf is None or not sys.platform.startswith("linux"):
        return {}
    device = os.path.join(_PCI_ROOT, bdf)
    driver = os.path.basename(os.path.realpath(os.path.join(device, "driver")))
    if driver not in _TEMPERATURE_FILE:
        return {}
    found: dict[str, Optional[float]] = {}
    busy = _read_int(device, "gpu_busy_percent")
    if busy is not None:
        found["gpu_utilization_pct"] = float(max(0, min(100, busy)))
    link_width = _read_int(device, "current_link_width")
    if link_width is not None and link_width >= 1:
        found["pcie_link_width"] = link_width
    link_gen = _pcie_link_gen(device)
    if link_gen is not None:
        found["pcie_link_gen"] = link_gen
    hwmon = _card_hwmon(device, driver)
    if hwmon is not None:
        temperature = _read_int(hwmon, _TEMPERATURE_FILE[driver])
        if temperature is not None and temperature > 0:
            found["temperature_c"] = round(temperature / 1000, 1)
        microwatts = _read_int(hwmon, "power1_average")
        if microwatts is None:
            microwatts = _read_int(hwmon, "power1_input")
        found["power_draw_w"] = (
            round(microwatts / 1e6, 1) if microwatts is not None else _energy_watts(hwmon)
        )
        limit = _read_int(hwmon, _POWER_LIMIT_FILE[driver])
        # 0 means the limit is off.
        if limit:
            found["power_limit_w"] = round(limit / 1e6, 1)
    return {key: value for key, value in found.items() if value is not None}


def _windows_cards(names: list[str]) -> list[dict[str, float]]:
    from . import hardware as hw

    luids: dict[str, list[int]] = {}
    for vendor in (hw._AMD_PCI_VENDOR_ID, hw._INTEL_PCI_VENDOR_ID):
        for luid, record in (hw._windows_amd_adapter_records_by_luid(vendor) or {}).items():
            luids.setdefault(hw._normalize_adapter_name(record["name"]), []).append(luid)
    keys = [hw._normalize_adapter_name(name) for name in names]
    rows = []
    for key in keys:
        matches = luids.get(key, []) if key and keys.count(key) == 1 else []
        rows.append(windows_card(matches[0]) if len(matches) == 1 else {})
    return rows


def windows_card(luid: Optional[int]) -> dict[str, float]:
    from . import hardware as hw

    if luid is None:
        return {}
    found = {
        "gpu_utilization_pct": hw._rocm_windows_perf_counter_gpu_util_pct(luid),
        "temperature_c": hw._rocm_windows_d3dkmt_temperature_c(luid),
    }
    return {key: value for key, value in found.items() if value is not None}


def _nvidia_cards(pci_ids: list[str]) -> list[dict[str, float]]:
    from . import nvidia

    smi_rows = {bus: index for index, bus in nvidia.get_pci_bus_ids().items()}
    wanted_rows = [smi_rows.get(nvidia._normalize_bus_id(pci_id)) for pci_id in pci_ids]
    ids = [index for index in wanted_rows if index is not None]
    if not ids:
        return [{} for _ in pci_ids]
    usage = {
        row.get("index"): row
        for row in nvidia.get_visible_gpu_utilization(ids).get("devices") or []
    }
    keys = (
        "gpu_utilization_pct",
        "temperature_c",
        "power_draw_w",
        "power_limit_w",
        "pcie_link_width",
        "pcie_link_gen",
    )
    return [
        {key: usage[index][key] for key in keys if usage[index].get(key) is not None}
        if index in usage
        else {}
        for index in wanted_rows
    ]


def _merge(devices: list[dict[str, Any]], rows: list[dict[str, float]]) -> None:
    for device, row in zip(devices, rows):
        for key, value in row.items():
            if device.get(key) is None:
                device[key] = value


def fill_by_name(devices: list[dict[str, Any]], names: list[str]) -> None:
    try:
        if sys.platform == "win32":
            _merge(devices, _windows_cards(names))
    except Exception as e:  # noqa: BLE001
        logger.debug("Windows GPU sensors unavailable: %s", e)


def fill_vulkan_devices(info: Optional[dict[str, Any]]) -> None:
    try:
        rows = [d for d in (info or {}).get("devices") or [] if d.get("index_kind") == "vulkan"]
        smi = [d for d in rows if "nvidia" in str(d.get("name") or "").lower() and d.get("pci_id")]
        others = [d for d in rows if d not in smi]
        if smi:
            _merge(smi, _nvidia_cards([d["pci_id"] for d in smi]))
        if others and sys.platform == "win32":
            _merge(others, _windows_cards([str(d.get("name") or "") for d in others]))
        elif others:
            _merge(others, [linux_card(d.get("pci_id")) for d in others])
    except Exception as e:  # noqa: BLE001
        logger.debug("Vulkan GPU sensors unavailable: %s", e)
