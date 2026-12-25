# SPDX-License-Identifier: AGPL-3.0-only
"""Windows ACPI thermal zones via PDH. Firmware zone names cannot identify a CPU die."""

import ctypes as c
import sys
import time
import threading
from typing import Optional


class _Value(c.Structure):
    _fields_ = [("status", c.c_uint32), ("number", c.c_double)]


class _Item(c.Structure):
    _fields_ = [("name", c.c_wchar_p), ("value", _Value)]


def _summary(temperatures, limits, reasons):
    # High Precision Temperature is in tenths of kelvin. Some firmware
    # publishes inactive zones as zero. Exclude them from throttle reports too.
    zones = {
        name: round(value / 10 - 273.15, 1)
        for name, value in temperatures.items()
        if 2500 <= value <= 4100
    }
    if not zones:
        return None
    active = [name for name in zones if name in limits or name in reasons]
    return {
        "peak_c": max(zones.values()),
        "zone_count": len(zones),
        "throttled": any(
            0 <= limits.get(name, 100) < 100 or reasons.get(name, 0) > 0 for name in active
        )
        if active
        else None,
    }


def _values(pdh, query, name):
    counter = c.c_void_p()
    path = f"\\Thermal Zone Information(*)\\{name}"
    if pdh.PdhAddEnglishCounterW(query, path, 0, c.byref(counter)):
        return {}
    if pdh.PdhCollectQueryData(query):
        return {}
    size, count = c.c_uint32(), c.c_uint32()
    get = pdh.PdhGetFormattedCounterArrayW
    fmt_double = 0x200
    get(counter, fmt_double, c.byref(size), c.byref(count), None)
    if not 0 < size.value <= 1024 * 1024:
        return {}
    buf = c.create_string_buffer(size.value)
    if get(counter, fmt_double, c.byref(size), c.byref(count), buf):
        return {}
    if count.value * c.sizeof(_Item) > len(buf):
        return {}
    items = c.cast(buf, c.POINTER(_Item))
    return {
        items[i].name: items[i].value.number
        for i in range(count.value)
        if items[i].value.status in (0, 1) and items[i].name
    }


def _read():
    pdh = c.WinDLL("pdh")
    query = c.c_void_p()
    if pdh.PdhOpenQueryW(None, 0, c.byref(query)):
        return None
    try:
        return _summary(
            *(
                _values(pdh, query, name)
                for name in ("High Precision Temperature", "% Passive Limit", "Throttle Reasons")
            )
        )
    finally:
        pdh.PdhCloseQuery(query)


_cached = None
_expires = 0.0
_lock = threading.Lock()


def thermal_zones() -> Optional[dict]:
    """Return None for absent counters. Cache negative probes as well."""
    global _cached, _expires
    if sys.platform != "win32":
        return None
    with _lock:
        if time.monotonic() >= _expires:
            try:
                _cached = _read()
            except (OSError, AttributeError):
                _cached = None
            _expires = time.monotonic() + 5
        return _cached
