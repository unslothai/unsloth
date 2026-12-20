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

from auth.authentication import get_current_subject
from loggers import get_logger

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


def _read_disk(psutil: Any) -> Optional[tuple[int, int]]:
    try:
        counters = psutil.disk_io_counters()
    except Exception as e:
        logger.debug("Disk I/O counters unavailable: %s", e)
        return None
    return None if counters is None else (counters.read_bytes, counters.write_bytes)


# lo (Linux), lo0 (macOS), "Loopback Pseudo-Interface 1" (Windows); not "Local Area Connection".
_LOOPBACK = re.compile(r"^lo\d*$|loopback", re.IGNORECASE)


def _read_network(psutil: Any) -> Optional[tuple[int, int]]:
    # Loopback is Studio's own traffic to llama-server.
    try:
        per_nic = psutil.net_io_counters(pernic = True)
    except Exception as e:
        logger.debug("Network counters unavailable: %s", e)
        return None
    if not per_nic:
        return None
    received = sent = 0
    for name, counters in per_nic.items():
        if _LOOPBACK.search(name):
            continue
        received += counters.bytes_recv
        sent += counters.bytes_sent
    return received, sent


def _read_processes(psutil: Any) -> tuple[Optional[list[_Process]], Optional[float]]:
    try:
        root = psutil.Process()
        tree = [root, *root.children(recursive = True)]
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


def _take_sample() -> _Sample:
    import psutil
    processes, started_at = _read_processes(psutil)
    return _Sample(
        at = time.monotonic(),
        cores = _read_cores(psutil),
        disk = _read_disk(psutil),
        network = _read_network(psutil),
        processes = processes,
        cpu_temperature_c = _cached_cpu_temperature(),
        started_at = started_at,
    )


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


@functools.cache
def _mapping_api():
    import ctypes as c

    dll = c.WinDLL("kernel32", use_last_error = True)
    for name, result, args in (
        ("OpenFileMappingW", c.c_void_p, [c.c_uint32, c.c_int, c.c_wchar_p]),
        ("MapViewOfFile", c.c_void_p, [c.c_void_p, c.c_uint32, c.c_uint32, c.c_uint32, c.c_size_t]),
        ("UnmapViewOfFile", c.c_int, [c.c_void_p]),
        ("CloseHandle", c.c_int, [c.c_void_p]),
    ):
        fn = getattr(dll, name)
        fn.restype, fn.argtypes = result, args
    return dll


def _read_cpu_map(version: int, size: int) -> Optional[bytes]:
    import ctypes

    api = _mapping_api()
    read = 4  # FILE_MAP_READ. Never create a mapping in the consumer.
    handle = api.OpenFileMappingW(read, False, rf"Local\UnslothLhmCpuV{version}")
    if not handle:
        return None
    try:
        addr = api.MapViewOfFile(handle, read, 0, 0, size)
        if not addr:
            raise OSError("Unreadable CPU mapping")
        try:
            stamp = ctypes.string_at(addr, 8)
            data = ctypes.string_at(addr, size)
            if stamp == data[:8] == ctypes.string_at(addr, 8):
                return data
            raise OSError("CPU update in progress")
        finally:
            api.UnmapViewOfFile(addr)
    finally:
        api.CloseHandle(handle)


def _lhm_sample():
    import struct
    try:
        data = _read_cpu_map(4, 48)
        if data is not None:
            ms, temp, watts, ppt, rating, count, kind = struct.unpack("<qddddii", data)
            stamp = ms / 1000
        else:
            data = _read_cpu_map(3, 32)
            if data is None:
                return None
            stamp, temp, watts, ppt = struct.unpack("<qddd", data)
            count, kind, rating = 1, 0, 0
        if not (0 <= time.time() - stamp <= 8 and 1 <= count <= 256):
            return None
        return (
            round(temp, 1) if 0 < temp < 130 else None,
            round(watts, 1) if 0 <= watts < 10000 * count else None,
            round(ppt, 1) if 1 <= ppt < 10000 * count else None,
            round(rating, 1) if kind in (1, 2) and 1 <= rating < 10000 * count else None,
            kind,
            count,
        )
    except (OSError, ValueError, struct.error):
        return None


@functools.lru_cache(maxsize = 32)
def _cpu_rating(name: Optional[str]):
    # Exact SKU matches only. See tools/live-cpu/README.md for manufacturer sources.
    model = " ".join((name or "").upper().replace("(R)", "").replace("(TM)", "").split())
    if re.fullmatch(r"AMD RYZEN 9 5900X(?: 12-CORE PROCESSOR)?", model):
        return 105, "TDP"
    match = re.fullmatch(
        r"(?:\d{2}TH GEN )?INTEL CORE (I[3579]-\d{4,5}[A-Z]*)(?: CPU)?(?: @ \d+(?:\.\d+)?GHZ)?",
        model,
    )
    if match:
        return {
            "I7-10700": (65, "TDP"),
            "I5-12400": (65, "PBP"),
            "I7-13700K": (125, "PBP"),
            "I9-14900K": (125, "PBP"),
        }.get(match[1], (None, None))
    return None, None


def cpu_telemetry() -> dict:
    sample = _lhm_sample() if sys.platform == "win32" else None
    temp, watts, ppt, rating, kind, count = sample or (None, None, None, None, 0, 0)
    if sys.platform != "win32":
        temp = _cached_cpu_temperature()
    label = "PBP" if kind == 2 else "TDP"
    if rating is None and watts is not None and count == 1:
        rating, label = _cpu_rating(cpu_name())
    return {
        "temperature_c": temp,
        "power_draw_w": watts,
        "ppt_w": ppt,
        "tdp_w": rating if label == "TDP" else None,
        "pbp_w": rating if label == "PBP" else None,
    }


def cpu_temperature_c() -> Optional[float]:
    if sys.platform == "win32":
        sample = _lhm_sample()
        return sample[0] if sample else None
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
    if sys.platform == "win32":
        return cpu_temperature_c()
    now = time.monotonic()
    if _temperature is None or now - _temperature[0] >= TEMPERATURE_TTL_S:
        _temperature = (now, cpu_temperature_c())
    return _temperature[1]


@functools.cache
def _nvidia_versions() -> tuple[Optional[str], Optional[str]]:
    try:
        from utils.hardware import gpu_query
        from utils.hardware.nvidia import _nvidia_smi_executable
        from utils.subprocess_compat import windows_hidden_subprocess_kwargs

        executable = _nvidia_smi_executable()
        if not os.path.isfile(executable):
            return None, None
        result = gpu_query.run_nvidia_smi(
            [executable],
            timeout = 10,
            kind = gpu_query.STATIC,
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            **windows_hidden_subprocess_kwargs(),
        )
    except Exception as e:
        logger.debug("nvidia-smi versions unavailable: %s", e)
        return None, None
    driver = re.search(r"Driver Version:\s*([\d.]+)", result.stdout or "")
    cuda = re.search(r"CUDA Version:\s*([\d.]+)", result.stdout or "")
    return (driver.group(1) if driver else None, cuda.group(1) if cuda else None)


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
        driver, cuda = (None, None) if sys.platform == "darwin" else _nvidia_versions()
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
