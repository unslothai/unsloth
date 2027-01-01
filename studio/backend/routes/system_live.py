# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Monitor page counters; rates come from one sample pair shared by every caller."""

from __future__ import annotations

import functools
import os
import platform
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

from fastapi import APIRouter, Depends

from utils.windows_thermal import thermal_zones
from auth.authentication import get_current_subject
from loggers import get_logger
from utils.process_tree import linux_descendant_pids

router = APIRouter()
logger = get_logger(__name__)

MIN_WINDOW_S = 0.5
# An older baseline means the page was hidden; its rate would average the gap.
MAX_WINDOW_S = 15.0
SOFTWARE_TTL_S = 300.0
# macOS reads ~100 SMC sensors per call; die temperature moves slower than this.
TEMPERATURE_TTL_S = 5.0


@dataclass
class _Process:
    pid: int
    name: str
    cpu_s: float
    rss_bytes: int
    threads: int


@dataclass
class _Sample:
    at: float
    cores: Optional[list[tuple[float, float]]]
    disk: Optional[tuple[int, int]]
    network: Optional[tuple[int, int]]
    processes: Optional[list[_Process]]
    cpu_temperature_c: Optional[float] = None
    started_at: Optional[float] = None
    thermal_zones: Optional[dict] = None


_lock = threading.Lock()
_previous: Optional[_Sample] = None
_reading: Optional[dict[str, Any]] = None


def _busy_and_total(times: Any) -> tuple[float, float]:
    # As /api/system: Linux already counts guest time in user and nice.
    total = sum(times) - getattr(times, "guest", 0.0) - getattr(times, "guest_nice", 0.0)
    return total - times.idle - getattr(times, "iowait", 0.0), total


def _read_cores(psutil: Any) -> Optional[list[tuple[float, float]]]:
    try:
        return [_busy_and_total(times) for times in psutil.cpu_times(percpu = True)]
    except Exception as e:
        logger.debug("Per-core CPU times unavailable: %s", e)
        return None


def _linux_hardware_names(root: str, names: Any) -> list[str]:
    if not sys.platform.startswith("linux"):
        return list(names)
    # The kernel writes "/" in a disk name as "!".
    real = [n for n in names if os.path.exists(os.path.join(root, n.replace("/", "!"), "device"))]
    return real or list(names)


def _read_disk(psutil: Any) -> Optional[tuple[int, int]]:
    try:
        if not sys.platform.startswith("linux"):
            counters = psutil.disk_io_counters()
            return None if counters is None else (counters.read_bytes, counters.write_bytes)
        # psutil's total double-counts writes through LUKS, LVM and RAID layers.
        disks = {
            name: disk
            for name, disk in (psutil.disk_io_counters(perdisk = True) or {}).items()
            if os.path.exists(f"/sys/block/{name.replace('/', '!')}")
        }
        kept = [disks[name] for name in _linux_hardware_names("/sys/block", disks)]
    except Exception as e:
        logger.debug("Disk I/O counters unavailable: %s", e)
        return None
    if not kept:
        return None
    return sum(disk.read_bytes for disk in kept), sum(disk.write_bytes for disk in kept)


# lo (Linux), lo0 (macOS), "Loopback Pseudo-Interface 1" (Windows); not "Local Area Connection".
_LOOPBACK = re.compile(r"^lo\d*$|loopback", re.IGNORECASE)
_VIRTUAL_NIC = {
    "darwin": re.compile(r"^(?:utun|ipsec|ppp|bridge|vmnet|feth|vmenet)\d+$"),
    "win32": re.compile(r"^vEthernet \("),
}


def _read_network(psutil: Any) -> Optional[tuple[int, int]]:
    # Loopback is Studio's own traffic to llama-server.
    try:
        per_nic = psutil.net_io_counters(pernic = True)
    except Exception as e:
        logger.debug("Network counters unavailable: %s", e)
        return None
    if not per_nic:
        return None
    names = [name for name in per_nic if not _LOOPBACK.search(name)]
    # The physical card already counts VPN and bridge traffic.
    virtual = _VIRTUAL_NIC.get(sys.platform)
    if virtual:
        names = [name for name in names if not virtual.match(name)] or names
    received = sent = 0
    for name in _linux_hardware_names("/sys/class/net", names):
        counters = per_nic[name]
        received += counters.bytes_recv
        sent += counters.bytes_sent
    return received, sent


def _descendants(psutil: Any, root: Any) -> list[Any]:
    # As /api/system: psutil's recursive children() reads every process on the host, each tick.
    pids = linux_descendant_pids(root.pid)
    if pids is None:
        return root.children(recursive = True)
    children = []
    for pid in pids:
        try:
            children.append(psutil.Process(pid))
        except psutil.Error:
            continue
    return children


def _read_processes(psutil: Any) -> tuple[Optional[list[_Process]], Optional[float]]:
    try:
        root = psutil.Process()
        tree = [root, *_descendants(psutil, root)]
        started_at = root.create_time()
    except Exception as e:
        logger.debug("Process tree unavailable: %s", e)
        return None, None
    rows = []
    for process in tree:
        try:
            with process.oneshot():
                times = process.cpu_times()
                rows.append(
                    _Process(
                        pid = process.pid,
                        name = "Unsloth Studio" if process.pid == root.pid else process.name(),
                        cpu_s = times.user + times.system,
                        rss_bytes = process.memory_info().rss,
                        threads = process.num_threads(),
                    )
                )
        except Exception:
            continue
    return rows, started_at


def read_counters(*, with_processes: bool = False) -> _Sample:
    import psutil
    processes, started_at = _read_processes(psutil) if with_processes else (None, None)
    return _Sample(
        at = time.monotonic(),
        cores = _read_cores(psutil),
        disk = _read_disk(psutil),
        network = _read_network(psutil),
        processes = processes,
        cpu_temperature_c = _cached_cpu_temperature(),
        thermal_zones = thermal_zones(),
        started_at = started_at,
    )


def _take_sample() -> _Sample:
    return read_counters(with_processes = True)


def _rate(now: Optional[int], before: Optional[int], seconds: float) -> Optional[float]:
    if now is None or before is None:
        return None
    # Counters reset when a NIC or disk goes away.
    return round(max(0, now - before) / seconds, 1)


def _core_percents(
    now: Optional[list[tuple[float, float]]], before: Optional[list[tuple[float, float]]]
) -> Optional[list[float]]:
    if now is None or before is None or len(now) != len(before):
        return None
    percents = []
    for (busy, total), (busy_before, total_before) in zip(now, before):
        span = total - total_before
        share = (busy - busy_before) / span * 100 if span > 0 else 0.0
        percents.append(round(max(0.0, min(100.0, share)), 1))
    return percents


def _lscpu_name() -> str:
    """ARM's /proc/cpuinfo has part numbers only."""
    result = subprocess.run(
        ["lscpu"],
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        timeout = 2,
        env = {**os.environ, "LC_ALL": "C"},
    )
    rows = [line.partition(":") for line in result.stdout.splitlines()]
    names = [value.strip() for key, _, value in rows if key.strip() == "Model name"]
    return " + ".join(dict.fromkeys(name for name in names if name not in ("", "-")))


@functools.cache
def cpu_name() -> Optional[str]:
    try:
        if sys.platform == "darwin":
            result = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output = True,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                timeout = 2,
            )
            name = result.stdout.strip()
        elif sys.platform == "win32":
            import winreg
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            ) as key:
                name = str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        else:
            name = ""
            with open("/proc/cpuinfo", encoding = "utf-8", errors = "replace") as cpuinfo:
                for line in cpuinfo:
                    if line.lower().startswith("model name"):
                        name = line.split(":", 1)[1].strip()
                        break
            name = name or _lscpu_name()
    except Exception as e:
        logger.debug("CPU name unavailable: %s", e)
        return None
    return " ".join(name.split()) or None


# Package sensor first; per-core only as a fallback.
_LINUX_CPU_CHIPS = ("coretemp", "k10temp", "zenpower", "cpu_thermal", "cpu-thermal")
_LINUX_PACKAGE_LABELS = ("package id 0", "tctl", "tdie")


def _linux_cpu_temperature(psutil: Any) -> Optional[float]:
    readers = getattr(psutil, "sensors_temperatures", None)
    if readers is None:
        return None
    chips = readers()
    for chip in _LINUX_CPU_CHIPS:
        entries = [entry for entry in chips.get(chip, []) if entry.current and entry.current > 0]
        if not entries:
            continue
        for entry in entries:
            if (entry.label or "").lower() in _LINUX_PACKAGE_LABELS:
                return round(entry.current, 1)
        return round(max(entry.current for entry in entries), 1)
    return None


def cpu_temperature_c() -> Optional[float]:
    try:
        if sys.platform == "darwin":
            from utils.hardware import apple
            return apple.read_cpu_temperature_c()
        if sys.platform.startswith("linux"):
            import psutil
            return _linux_cpu_temperature(psutil)
    except Exception as e:
        logger.debug("CPU temperature unavailable: %s", e)
    return None


_temperature: Optional[tuple[float, Optional[float]]] = None


def _cached_cpu_temperature() -> Optional[float]:
    global _temperature
    now = time.monotonic()
    if _temperature is None or now - _temperature[0] >= TEMPERATURE_TTL_S:
        _temperature = (now, cpu_temperature_c())
    return _temperature[1]


@functools.cache
def _rocm_version() -> Optional[str]:
    try:
        with open("/opt/rocm/.info/version", encoding = "utf-8") as handle:
            return handle.read().strip().split("-")[0] or None
    except OSError:
        return None


def _llama_cpp_version() -> Optional[str]:
    try:
        from utils.llama_cpp_update import get_installed_llama_version
        return get_installed_llama_version()
    except Exception as e:
        logger.debug("llama.cpp version unavailable: %s", e)
        return None


def _studio_version() -> Optional[str]:
    try:
        from utils.studio_version import get_studio_version
        return get_studio_version()
    except Exception:
        return None


_software_lock = threading.Lock()
_software: Optional[tuple[float, dict[str, Optional[str]]]] = None


def software_versions() -> dict[str, Optional[str]]:
    global _software
    with _software_lock:
        if _software is not None and time.monotonic() - _software[0] < SOFTWARE_TTL_S:
            return _software[1]
        from utils.hardware.nvidia import driver_versions

        driver, cuda = (None, None) if sys.platform == "darwin" else driver_versions()
        versions = {
            "studio": _studio_version(),
            "llama_cpp": _llama_cpp_version(),
            "python": platform.python_version(),
            "os": (
                f"macOS {platform.mac_ver()[0]}"
                if sys.platform == "darwin"
                else f"{platform.system()} {platform.release()}"
            ),
            "nvidia_driver": driver,
            "cuda": cuda,
            "rocm": _rocm_version() if sys.platform.startswith("linux") else None,
        }
        _software = (time.monotonic(), versions)
        return versions


def _load_average() -> Optional[list[float]]:
    # Not psutil: its Windows emulation reads 0 for the first 5 s.
    if not hasattr(os, "getloadavg"):
        return None
    try:
        return [round(value, 2) for value in os.getloadavg()]
    except OSError:
        return None


def _process_rows(
    now: Optional[list[_Process]], before: Optional[list[_Process]], seconds: float, logical: int
) -> Optional[list[dict[str, Any]]]:
    if now is None:
        return None
    earlier = {process.pid: process for process in before or []}
    rows = []
    for process in now:
        previous = earlier.get(process.pid)
        percent = None
        if previous is not None and seconds > 0:
            share = (process.cpu_s - previous.cpu_s) / seconds / logical * 100
            percent = round(max(0.0, min(100.0, share)), 1)
        rows.append(
            {
                "pid": process.pid,
                "name": process.name,
                "cpu_percent": percent,
                "rss_bytes": process.rss_bytes,
                "threads": process.threads,
            }
        )
    return sorted(rows, key = lambda row: row["rss_bytes"], reverse = True)


def build_reading(now: _Sample, before: Optional[_Sample]) -> dict[str, Any]:
    seconds = now.at - before.at if before is not None else 0.0
    rated = before is not None and seconds > 0
    logical = len(now.cores) if now.cores else (os.cpu_count() or 1)
    processes = _process_rows(now.processes, before.processes if rated else None, seconds, logical)
    process_percent = None
    if processes is not None and rated:
        known = [row["cpu_percent"] for row in processes if row["cpu_percent"] is not None]
        process_percent = round(min(100.0, sum(known)), 1) if known else None
    disk = network = None
    if rated and now.disk is not None and before.disk is not None:
        disk = {
            "read_bytes_per_s": _rate(now.disk[0], before.disk[0], seconds),
            "write_bytes_per_s": _rate(now.disk[1], before.disk[1], seconds),
        }
    if rated and now.network is not None and before.network is not None:
        network = {
            "recv_bytes_per_s": _rate(now.network[0], before.network[0], seconds),
            "sent_bytes_per_s": _rate(now.network[1], before.network[1], seconds),
        }
    return {
        **({"thermal_zones": now.thermal_zones} if now.thermal_zones else {}),
        "sampled_at": time.time(),
        "interval_s": round(seconds, 3) if rated else None,
        "cpu": {
            "name": cpu_name(),
            "temperature_c": now.cpu_temperature_c,
            "per_core_percent": _core_percents(now.cores, before.cores if before else None),
            "load_average": _load_average(),
        },
        "disk": disk,
        "network": network,
        "process": {
            "cpu_percent": process_percent,
            "threads": (
                sum(process.threads for process in now.processes)
                if now.processes is not None
                else None
            ),
            "started_at": now.started_at,
            "processes": processes,
        },
    }


@router.get("/live")
def get_live_counters(current_subject: str = Depends(get_current_subject)) -> dict[str, Any]:
    """Rates since the previous sample; the first call only takes the baseline, so its rates are null."""
    global _previous, _reading
    with _lock:
        if _reading is None or _previous is None or time.monotonic() - _previous.at >= MIN_WINDOW_S:
            sample = _take_sample()
            fresh = _previous is not None and sample.at - _previous.at <= MAX_WINDOW_S
            _reading = build_reading(sample, _previous if fresh else None)
            _previous = sample
        reading = _reading
    # Outside the lock: the first nvidia-smi read is slow.
    return {**reading, "software": software_versions()}
