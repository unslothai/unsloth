# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from __future__ import annotations

import threading
import time
from typing import Any, Callable, Iterable, Optional

from loggers import get_logger
from storage import monitor_history_db as store
from storage.monitor_history_db import DETAIL_STEP_S, GpuReading, Reading
from utils.bool_settings import read_bool_setting, save_bool_setting

logger = get_logger(__name__)

SETTING_KEY = "monitor_history_enabled"
_WRITE_EVERY = 6
_RETRY_LIMIT = 10 * _WRITE_EVERY
_CLOCK_JUMP_S = 60
_CLOCK_SETTLE_S = 600

ReadSystem = Callable[[], dict[str, Any]]


def history_enabled() -> bool:
    return read_bool_setting(SETTING_KEY, False)


def _number(value: Any) -> Optional[float]:
    return float(value) if isinstance(value, (int, float)) and value == value else None


def _gpu_readings(source: str, info: Any) -> Iterable[GpuReading]:
    for position, device in enumerate(info.get("devices") or []):
        index = device.get("index")
        yield GpuReading(
            # Must match recordedGpuKey in recorded-history.ts.
            key = ":".join(
                (
                    source,
                    str(device.get("index_kind") or ""),
                    str(position if index is None else index),
                    str(device.get("name") or ""),
                )
            ),
            load = _number(device.get("gpu_utilization_pct")),
            vram = _number(device.get("vram_used_gb")),
            temp = _number(device.get("temperature_c")),
            power = _number(device.get("power_draw_w")),
        )


def gpu_readings(gpu: Optional[dict], inference_gpu: Optional[dict]) -> list[GpuReading]:
    gpu, inference_gpu = gpu or {}, inference_gpu or {}
    found = list(_gpu_readings("gpu", gpu)) if gpu.get("available") else []
    if inference_gpu.get("available") and not (
        found and inference_gpu.get("backend") == gpu.get("backend")
    ):
        found.extend(_gpu_readings("inference", inference_gpu))
    return found


class MonitorHistoryRecorder:
    def __init__(
        self,
        read_system: ReadSystem,
        *,
        step_s: float = DETAIL_STEP_S,
    ):
        self._read_system = read_system
        self._step_s = step_s
        self._pending: list[Reading] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target = self._run, name = "monitor-history", daemon = True)
        self._counters: Any = None
        self._counted_at = 0.0
        self._clock_offset: Optional[float] = None
        self._clock_since = 0.0
        self._failing = False
        self._revision = 0
        self._new_readings = 0

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._thread.join(timeout)
        self.flush()

    def clear(self) -> None:
        with self._lock:
            # Keep the retry batch intact if deletion fails.
            store.clear()
            self._revision += 1
            self._pending.clear()
            self._new_readings = 0

    def flush(self) -> None:
        with self._lock:
            pending, self._pending = self._pending, []
            self._new_readings = 0
            if not pending:
                return
            try:
                store.save(pending, expire = self._clock_is_settled())
                self._failing = False
            except Exception as exc:
                # Retry transient write failures on the usual cadence. A long
                # outage cannot grow this optional in-memory buffer indefinitely.
                self._pending = pending[-_RETRY_LIMIT:]
                log = logger.debug if self._failing else logger.warning
                log("monitor history not saved: %s", exc)
                self._failing = True

    def _clock_is_settled(self) -> bool:
        """A clock set ahead by mistake would expire all of the history."""
        now = time.monotonic()
        offset = time.time() - now
        if self._clock_offset is None or abs(offset - self._clock_offset) > _CLOCK_JUMP_S:
            self._clock_since = now
        self._clock_offset = offset
        return now - self._clock_since >= _CLOCK_SETTLE_S

    def take(self) -> None:
        with self._lock:
            revision = self._revision
        reading = self._read()
        with self._lock:
            # A hardware probe can finish after the user cleared the chart.
            if revision != self._revision or self._stop.is_set():
                return
            self._pending.append(reading)
            self._new_readings += 1
            due = self._new_readings >= _WRITE_EVERY
        if due:
            self.flush()

    def _slot(self, at: float) -> int:
        return round(round(at / self._step_s) * self._step_s)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.take()
            except Exception as exc:
                logger.debug("monitor history reading failed: %s", exc)
            now = time.time()
            self._stop.wait(self._slot(now) + self._step_s - now)

    def _read(self) -> Reading:
        from core.inference.api_monitor import api_monitor
        from routes.system_live import build_reading, read_counters

        counters, at = read_counters(), time.time()
        elapsed = at - self._counted_at
        fresh = self._counters is not None and 0 < elapsed <= 3 * self._step_s
        rates = build_reading(counters, self._counters if fresh else None)
        speed = api_monitor.generation_speed(elapsed if fresh else self._step_s)
        self._counters, self._counted_at = counters, at

        cores = rates["cpu"]["per_core_percent"]
        disk, network = rates["disk"] or {}, rates["network"] or {}
        system = self._read_system()
        return Reading(
            t = self._slot(at),
            cpu = sum(cores) / len(cores) if cores else None,
            cpu_temp = rates["cpu"]["temperature_c"],
            cpu_power = counters.cpu_power_w,
            ram = _number(system.get("ram_used_gb")),
            decode = speed,
            disk_read = disk.get("read_bytes_per_s"),
            disk_write = disk.get("write_bytes_per_s"),
            net_recv = network.get("recv_bytes_per_s"),
            net_sent = network.get("sent_bytes_per_s"),
            gpus = gpu_readings(system.get("gpu"), system.get("inference_gpu")),
        )


_state_lock = threading.Lock()
_read_system: Optional[ReadSystem] = None
_users = 0
_recorder: Optional[MonitorHistoryRecorder] = None


def _apply_locked(enabled: bool) -> None:
    global _recorder
    if enabled and _read_system is not None:
        if _recorder is None:
            recorder = MonitorHistoryRecorder(_read_system)
            recorder.start()
            _recorder = recorder
    elif _recorder is not None:
        recorder, _recorder = _recorder, None
        recorder.stop()


def start(read_system: ReadSystem) -> None:
    global _read_system, _users
    with _state_lock:
        _read_system = read_system
        _users += 1
        _apply_locked(history_enabled())


def shutdown() -> None:
    global _read_system, _users
    with _state_lock:
        _users = max(0, _users - 1)
        if _users == 0:
            _read_system = None
            _apply_locked(False)


def set_history_enabled(value: Any) -> bool:
    with _state_lock:
        enabled = save_bool_setting(
            SETTING_KEY, value, "Monitor history recording must be true or false."
        )
        _apply_locked(enabled)
    return enabled


def load_history(window_s: int, points: int) -> dict[str, Any]:
    recorder = _recorder
    if recorder is not None:
        recorder.flush()
    return store.load(window_s, points)


def clear_history() -> None:
    with _state_lock:
        if _recorder is None:
            store.clear()
        else:
            _recorder.clear()


def status() -> dict[str, Any]:
    return {
        "enabled": history_enabled(),
        "recording": _recorder is not None,
        "step_s": DETAIL_STEP_S,
        "detail_hours": store.DETAIL_KEEP_S // 3600,
        "keep_days": store.SUMMARY_KEEP_S // 86400,
        **store.usage(),
    }
