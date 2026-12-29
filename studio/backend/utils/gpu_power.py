# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Bounded NVML power history shared by Studio's energy service and Monitor."""

import ctypes as ct
import sys
import threading
import time
from collections import deque


class _Sample(ct.Structure):
    # nvmlSample_t contains an unsigned long long and an eight-byte union.
    _fields_ = [("timestamp", ct.c_ulonglong), ("milliwatts", ct.c_uint), ("_pad", ct.c_uint)]


def _open_driver():
    if sys.platform == "win32":
        # Load the system driver only, never a DLL in the working directory.
        return ct.WinDLL("nvml.dll", winmode = 0x00000800)
    if sys.platform == "linux":
        return ct.CDLL("libnvidia-ml.so.1")
    raise OSError("NVML unavailable")


class _Reader:
    """Keep a single reader alive while any consumer requests samples."""

    def __init__(self):
        self.lock = threading.Lock()
        self.samples = deque(maxlen = 512)
        self.running = False
        self.expires = self.retry = 0.0

        self.device = None
        self.epoch = 0

    def snapshot(self, device = None):
        with self.lock:
            now = time.monotonic()
            if self.device != device:
                self.samples.clear()
                self.device = device
                self.epoch += 1
            self.expires = now + 10
            if not self.running and now >= self.retry:
                self.running = True
                try:
                    threading.Thread(target = self._run, name = "gpu-power", daemon = True).start()
                except RuntimeError:
                    self._stop()
            # A stalled driver or a clock adjustment may leave this buffer
            # untouched for several polls. Never return points from another epoch.
            wall_ms = time.time_ns() / 1_000_000
            if self.samples and self.samples[-1][0] > wall_ms + 500:
                self.samples.clear()
            while self.samples and self.samples[0][0] < wall_ms - 8000:
                self.samples.popleft()
            return list(self.samples)

    def _stop(self):
        # Back off new probes independently of the already collected prefix.
        # snapshot() continues to enforce freshness and device identity.
        self.running = False
        self.retry = time.monotonic() + 60

    def _run(self):
        # The driver ring can be shorter than the three-second accounting
        # interval under load. Drain it on a separate thread.
        try:
            driver = _open_driver()
            if driver.nvmlInit_v2():
                raise OSError("NVML unavailable")
            try:
                self._collect(driver)
            finally:
                driver.nvmlShutdown()
        except (AttributeError, OSError, ValueError, ct.ArgumentError):
            with self.lock:
                self._stop()

    def _collect(self, driver):
        epoch = self.epoch
        count = ct.c_uint()
        handle = ct.c_void_p()
        # A visible CUDA ordinal may not be a physical NVML index.
        if (
            driver.nvmlDeviceGetCount_v2(ct.byref(count))
            or count.value != 1
            or driver.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(handle))
        ):
            raise OSError("ambiguous device")

        batch = (_Sample * 512)()
        kind = ct.c_uint()
        last = 0
        while True:
            with self.lock:
                if epoch != self.epoch or time.monotonic() >= self.expires:
                    self.running = False
                    self.samples.clear()
                    return
            now = time.time_ns() // 1000
            if last > now + 500_000 or last < now - 8_000_000:
                last = now - 8_000_000
                with self.lock:
                    self.samples.clear()
            count.value = len(batch)
            rc = driver.nvmlDeviceGetSamples(
                handle, 0, ct.c_ulonglong(last), ct.byref(kind), ct.byref(count), batch
            )
            if rc == 0 and kind.value == 1:  # TOTAL_POWER_SAMPLES, UNSIGNED_INT
                with self.lock:
                    if epoch != self.epoch:
                        self.running = False
                        return
                    for sample in batch[: count.value]:
                        if last < sample.timestamp <= now + 500_000:
                            last = sample.timestamp
                            # Same 100 kW sanity bound as instantaneous device
                            # readings. Never integrate unsigned error values.
                            if sample.milliwatts <= 100_000_000:
                                self.samples.append((last / 1000, sample.milliwatts / 1000))
                    while self.samples and self.samples[0][0] < now / 1000 - 8000:
                        self.samples.popleft()
            elif rc != 6:  # NVML_ERROR_NOT_FOUND means no new samples
                raise OSError("power history unavailable")
            time.sleep(0.25)


_reader = _Reader()


def history(gpu):
    if gpu.get("available") and gpu.get("backend") == "cuda" and len(gpu.get("devices") or []) == 1:
        card = gpu["devices"][0]
        device = (
            gpu.get("backend_cuda_visible_devices"),
            *(
                card.get(k)
                for k in (
                    "uuid",
                    "index_kind",
                    "index",
                    "visible_ordinal",
                    "name",
                    "memory_total_gb",
                )
            ),
        )
        return _reader.snapshot(device)
    return []
