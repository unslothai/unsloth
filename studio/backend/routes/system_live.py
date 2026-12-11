# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Live counters for the Monitor page: per-core CPU, disk and network throughput, Studio's process tree.

Cheap psutil reads only; GPUs, memory and packages stay on /api/system. Rates are deltas between
two samples shared by every caller, so a second tab cannot shrink the window to a noisy sliver.
"""

from __future__ import annotations

import functools
import os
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


@dataclass
class _Sample:
    at: float
    cores: Optional[list[tuple[float, float]]]
    disk: Optional[tuple[int, int]]
    network: Optional[tuple[int, int]]
    process_cpu_s: Optional[float]
    process_threads: Optional[int]
    cpu_temperature_c: Optional[float] = None


_lock = threading.Lock()
_previous: Optional[_Sample] = None
_reading: Optional[dict[str, Any]] = None


def _busy_and_total(times: Any) -> tuple[float, float]:
    # Same accounting as /api/system's CPU figure: Linux counts guest time inside user and nice.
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


def _read_network(psutil: Any) -> Optional[tuple[int, int]]:
    # Loopback is left out: it carries Studio's own traffic to llama-server, not the network.
    try:
        per_nic = psutil.net_io_counters(pernic = True)
    except Exception as e:
        logger.debug("Network counters unavailable: %s", e)
        return None
    if not per_nic:
        return None
    received = sent = 0
    for name, counters in per_nic.items():
        if name.lower().startswith("lo"):
            continue
        received += counters.bytes_recv
        sent += counters.bytes_sent
    return received, sent


def _read_process(psutil: Any) -> tuple[Optional[float], Optional[int]]:
    """CPU seconds and threads of Studio and its children (llama-server runs there)."""
    try:
        root = psutil.Process()
        processes = [root, *root.children(recursive = True)]
    except Exception as e:
        logger.debug("Process tree unavailable: %s", e)
        return None, None
    cpu_s = 0.0
    threads = 0
    for process in processes:
        try:
            with process.oneshot():
                times = process.cpu_times()
                cpu_s += times.user + times.system
                threads += process.num_threads()
        except Exception:
            # A child that exited mid-walk drops out of this sample.
            continue
    return cpu_s, threads


def _take_sample() -> _Sample:
    import psutil
    process_cpu_s, process_threads = _read_process(psutil)
    return _Sample(
        at = time.monotonic(),
        cores = _read_cores(psutil),
        disk = _read_disk(psutil),
        network = _read_network(psutil),
        process_cpu_s = process_cpu_s,
        process_threads = process_threads,
        cpu_temperature_c = cpu_temperature_c(),
    )


def _rate(now: Optional[int], before: Optional[int], seconds: float) -> Optional[float]:
    if now is None or before is None:
        return None
    # Counters reset on a NIC or disk going away; a negative delta is not a reading.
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
    """Marketing name of the CPU, read once; None where the platform does not say."""
    try:
        if sys.platform == "darwin":
            result = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output = True,
                text = True,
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


# Package sensors first; a per-core reading is the fallback, never an average with them.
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


def _load_average() -> Optional[list[float]]:
    # os.getloadavg only: psutil's Windows emulation starts a thread and reads 0 for its first 5 s.
    if not hasattr(os, "getloadavg"):
        return None
    try:
        return [round(value, 2) for value in os.getloadavg()]
    except OSError:
        return None


def build_reading(now: _Sample, before: Optional[_Sample]) -> dict[str, Any]:
    seconds = now.at - before.at if before is not None else 0.0
    rated = before is not None and seconds > 0
    logical = len(now.cores) if now.cores else (os.cpu_count() or 1)
    process_percent = None
    if rated and now.process_cpu_s is not None and before.process_cpu_s is not None:
        share = (now.process_cpu_s - before.process_cpu_s) / seconds / logical * 100
        process_percent = round(max(0.0, min(100.0, share)), 1)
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
            "threads": now.process_threads,
        },
    }


@router.get("/live")
def get_live_counters(current_subject: str = Depends(get_current_subject)) -> dict[str, Any]:
    """Rates since the previous sample; the first call only takes the baseline, so its rates are null."""
    global _previous, _reading
    with _lock:
        if (
            _reading is not None
            and _previous is not None
            and time.monotonic() - _previous.at < MIN_WINDOW_S
        ):
            return _reading
        sample = _take_sample()
        _reading = build_reading(sample, _previous)
        _previous = sample
        return _reading
