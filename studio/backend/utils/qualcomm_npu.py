# SPDX-License-Identifier: AGPL-3.0-only
"""Windows Hexagon discovery shared by the installer, Studio and telemetry."""

from __future__ import annotations

import ctypes
import sys
from typing import Any, Optional
from uuid import UUID

_ENUM = r"SYSTEM\CurrentControlSet\Enum"
_KNOWN_ID = r"ACPI\QCOM0D0A"
_COMPUTE_ACCELERATOR = "{f01a9d53-3ff6-48d2-9f97-c8a7004be10c}"


def _present_accelerators() -> Optional[list[str]]:
    """None means Config Manager failed. An empty list means no active adapters."""
    try:
        cfg = ctypes.WinDLL("cfgmgr32")
        flags = 0x200 | 0x100  # CM_GETIDLIST_FILTER_CLASS | CM_GETIDLIST_FILTER_PRESENT
        size = ctypes.c_ulong()
        for _ in range(2):
            if cfg.CM_Get_Device_ID_List_SizeW(ctypes.byref(size), _COMPUTE_ACCELERATOR, flags):
                break
            buf = ctypes.create_unicode_buffer(size.value)
            rc = cfg.CM_Get_Device_ID_ListW(_COMPUTE_ACCELERATOR, buf, size, flags)
            if rc == 0:
                return [s for s in buf[:].split("\0") if s]
            if rc != 0x1A:  # CR_BUFFER_SMALL when the device list changed
                break
    except (OSError, AttributeError):
        pass
    return None


def _registry_instances() -> list[str]:
    import winreg

    ids = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, rf"{_ENUM}\{_KNOWN_ID}") as key:
            while True:
                ids.append(_KNOWN_ID + "\\" + winreg.EnumKey(key, len(ids)))
    except OSError:
        pass
    return ids


def _value(key: Any, name: str) -> str:
    import winreg
    try:
        return str(winreg.QueryValueEx(key, name)[0] or "")
    except OSError:
        return ""


def probe() -> dict[str, Any]:
    """Use the same present device instance for identification and utilization."""
    if sys.platform != "win32":
        return {"present": False}
    import winreg

    candidates = _present_accelerators()
    if candidates is None:
        candidates = _registry_instances()
    for instance in candidates:
        known = instance.upper().startswith(_KNOWN_ID + "\\")
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, rf"{_ENUM}\{instance}") as key:
                name = (_value(key, "FriendlyName") or _value(key, "DeviceDesc")).rsplit(";", 1)[-1]
                vendor = _value(key, "Mfg") + " " + name
                driver_key = _value(key, "Driver")
        except OSError:
            continue
        if not known:
            qualcomm = instance.upper().startswith("ACPI\\QCOM") or "qualcomm" in vendor.lower()
            if not qualcomm or not any(
                token in name.lower() for token in ("hexagon", "npu", "neural processing")
            ):
                continue
        version = None
        if driver_key:
            try:
                path = rf"SYSTEM\CurrentControlSet\Control\Class\{driver_key}"
                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as driver:
                    version = _value(driver, "DriverVersion") or None
            except OSError:
                pass  # Missing driver metadata must not hide the adapter.
        return {
            "present": True,
            "vendor": "qualcomm",
            "family": "Hexagon",
            "name": name or "Qualcomm Hexagon NPU",
            "driver": "installed" if version else None,
            "driver_version": version,
            "firmware_version": None,
            "device_node": instance,
        }
    return {"present": False}


def adapter_luid(instance: Optional[str]) -> Optional[int]:
    """Read DEVPKEY_GPU_LUID directly, without a PowerShell process."""
    if not instance or sys.platform != "win32":
        return None

    class PropertyKey(ctypes.Structure):
        _fields_ = [("guid", ctypes.c_ubyte * 16), ("pid", ctypes.c_ulong)]

    guid = UUID("60b193cb-5276-4d0f-96fc-f173abad3ec6").bytes_le
    key = PropertyKey((ctypes.c_ubyte * 16).from_buffer_copy(guid), 2)
    dev = ctypes.c_ulong()
    kind = ctypes.c_ulong()
    luid = ctypes.c_uint64()
    size = ctypes.c_ulong(ctypes.sizeof(luid))
    try:
        cfg = ctypes.WinDLL("cfgmgr32")
        if cfg.CM_Locate_DevNodeW(ctypes.byref(dev), instance, 0):
            return None
        rc = cfg.CM_Get_DevNode_PropertyW(
            dev, ctypes.byref(key), ctypes.byref(kind), ctypes.byref(luid), ctypes.byref(size), 0
        )
        if not rc and size.value == ctypes.sizeof(luid) and luid.value:
            return luid.value
    except (OSError, AttributeError):
        pass
    return None
