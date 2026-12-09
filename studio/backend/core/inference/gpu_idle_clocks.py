# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Warn when NVIDIA GPUs in a multi-GPU llama-server split idle in a low P-state while it decodes.

On Windows (WDDM) a GGUF split by layer over several GPUs keeps each card busy for only a
slice of every token, and the driver can hold them in P8 with a 405 MHz memory clock for the
whole generation: decode ran ~12x slower than with locked clocks (#22281). Raising clocks
needs administrator rights (NVML device commands, nvidia-smi -lgc / -lmc, driver profile
writes), which Studio never asks for, so this only detects it, read-only through nvidia-smi
queries, and tells the user what they can do.
"""

from __future__ import annotations

import os
import subprocess
import threading
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from loggers import get_logger

logger = get_logger(__name__)

IDLE_CLOCK_CHECK_ENV = "UNSLOTH_GPU_IDLE_CLOCK_CHECK"
# nvmlClocksEventReasonGpuIdle: "Nothing is running on the GPU and the clocks are dropping to Idle state".
_GPU_IDLE_REASON_BIT = 0x1
# P0-P2 are the compute states; P5 and lower-power states never serve a busy decode.
_MIN_IDLE_PSTATE = 5
# A memory clock under half of its maximum: decode is bandwidth bound, so this is the cost.
_MAX_IDLE_MEM_CLOCK_SHARE = 0.5
_CHECK_INTERVAL_S = 5.0
# Decode seen at normal clocks this many times: the driver boosts here, stop polling.
_MAX_CLEAN_CHECKS = 3
_MAX_QUERY_FAILURES = 3
# Older drivers name the field clocks_throttle_reasons; newer ones accept both.
_QUERY_FIELDS = (
    "index,pstate,clocks.mem,clocks.max.mem,clocks_event_reasons.active",
    "index,pstate,clocks.mem,clocks.max.mem,clocks_throttle_reasons.active",
)


@dataclass(frozen = True)
class ClockRow:
    index: int
    pstate: Optional[int]
    mem_mhz: Optional[float]
    max_mem_mhz: Optional[float]
    reasons: Optional[int]


def check_enabled(env: Optional[Mapping[str, str]] = None) -> bool:
    value = str((os.environ if env is None else env).get(IDLE_CLOCK_CHECK_ENV) or "")
    return value.strip().lower() not in ("0", "off", "false", "no")


def should_watch(
    *,
    platform: str,
    backends: Iterable[str],
    gpu_ids: Optional[Sequence[int]],
    cpu_only: bool = False,
    env: Optional[Mapping[str, str]] = None,
) -> bool:
    """Windows CUDA build spread over 2+ GPUs; WDDM is where #22281 was seen."""
    if not check_enabled(env) or cpu_only or not platform.startswith("win"):
        return False
    backends = frozenset(backends)
    if "cuda" not in backends or "hip" in backends:
        return False
    return len(set(gpu_ids or ())) >= 2


def _number(raw: str) -> Optional[float]:
    try:
        return float(raw.strip().split()[0])
    except (ValueError, IndexError):
        return None


def parse_clock_rows(stdout: str) -> list[ClockRow]:
    """Rows of ``--query-gpu=<_QUERY_FIELDS> --format=csv,noheader,nounits``; [N/A] reads as None."""
    rows = []
    for line in (stdout or "").strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            index = int(parts[0])
        except ValueError:
            continue
        pstate_raw = parts[1].upper()
        pstate = int(pstate_raw[1:]) if pstate_raw[:1] == "P" and pstate_raw[1:].isdigit() else None
        try:
            reasons = int(parts[4], 16) if parts[4].lower().startswith("0x") else int(parts[4])
        except ValueError:
            reasons = None
        rows.append(ClockRow(index, pstate, _number(parts[2]), _number(parts[3]), reasons))
    return rows


def is_idle_clocked(row: ClockRow) -> bool:
    """Low P-state with the driver's own Idle reason, and the memory clock well under its max."""
    if row.pstate is None or row.pstate < _MIN_IDLE_PSTATE:
        return False
    if row.reasons is None or not row.reasons & _GPU_IDLE_REASON_BIT:
        return False
    if row.mem_mhz is not None and row.max_mem_mhz:
        return row.mem_mhz < _MAX_IDLE_MEM_CLOCK_SHARE * row.max_mem_mhz
    return True


def idle_clocked_gpus(rows: Sequence[ClockRow], gpu_ids: Sequence[int]) -> list[int]:
    """The loaded GPUs stuck idle, when at least two and at least half of them are; else []."""
    wanted = sorted({int(i) for i in gpu_ids})
    by_idx = {row.index: row for row in rows}
    stuck = [idx for idx in wanted if idx in by_idx and is_idle_clocked(by_idx[idx])]
    if len(stuck) >= 2 and 2 * len(stuck) >= len(wanted):
        return stuck
    return []


def idle_clock_message(stuck: Sequence[int], gpu_ids: Sequence[int]) -> str:
    ids = ",".join(str(i) for i in sorted(stuck))
    n_loaded = len(set(gpu_ids))
    return (
        f"GPUs {ids} stayed in a low-power state (P8, idle memory clock) while this model was "
        f"generating, which can make decode many times slower. With the model split over "
        f"{n_loaded} GPUs each card is busy for only part of every token, so the NVIDIA driver "
        "keeps it idle. Try fewer GPUs (a higher VRAM budget or a shorter context lets Auto "
        "use fewer, or pick them with --gpus), or set Power management mode to Prefer maximum "
        "performance for llama-server.exe in the NVIDIA Control Panel. Locking clocks from an "
        f"administrator prompt also works: nvidia-smi -i {ids} -lgc <min>,<max> and "
        f"nvidia-smi -i {ids} -lmc <max>,<max> (undo with -rgc and -rmc). "
        f"Set {IDLE_CLOCK_CHECK_ENV}=0 to turn this check off."
    )


def query_clock_rows(gpu_ids: Sequence[int]) -> Optional[list[ClockRow]]:
    """Read-only nvidia-smi query (no elevation, no UAC); None if it cannot answer."""
    from utils.hardware import gpu_query
    from utils.hardware.nvidia import _nvidia_smi_executable
    from utils.native_path_leases import child_env_without_native_path_secret
    from utils.subprocess_compat import windows_hidden_subprocess_kwargs

    ids = ",".join(str(int(i)) for i in sorted(set(gpu_ids)))
    for fields in _QUERY_FIELDS:
        try:
            result = gpu_query.run_nvidia_smi(
                [
                    _nvidia_smi_executable(),
                    f"--query-gpu={fields}",
                    "--format=csv,noheader,nounits",
                    "-i",
                    ids,
                ],
                timeout = 5,
                cache = False,
                capture_output = True,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                env = child_env_without_native_path_secret(),
                **windows_hidden_subprocess_kwargs(),
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        except Exception:
            return None
        if result.returncode == 0 and (result.stdout or "").strip():
            return parse_clock_rows(result.stdout)
    return None


def decoded_tokens(slots: Any) -> Optional[int]:
    """Tokens decoded so far by the busy slots of GET /slots, or None when no slot is decoding."""
    if not isinstance(slots, list):
        return None
    total, busy = 0, False
    for slot in slots:
        if not isinstance(slot, Mapping) or not slot.get("is_processing"):
            continue
        nxt = slot.get("next_token")
        entries = nxt if isinstance(nxt, list) else [nxt]
        for entry in entries:
            if isinstance(entry, Mapping):
                try:
                    total += int(entry.get("n_decoded") or 0)
                    busy = True
                except (TypeError, ValueError):
                    continue
    return total if busy and total > 0 else None


class IdleClockMonitor:
    """Samples clocks only while the server decodes, warns once, then stops.

    A sample counts only if decoded tokens grew across the nvidia-smi query, so an idle
    server between requests (where P8 is correct) never warns."""

    def __init__(
        self,
        *,
        gpu_ids: Sequence[int],
        read_slots: Callable[[], Any],
        query_rows: Callable[[Sequence[int]], Optional[Sequence[ClockRow]]] = query_clock_rows,
        on_warning: Callable[[str], None],
        alive: Callable[[], bool],
        interval_s: float = _CHECK_INTERVAL_S,
        max_clean_checks: int = _MAX_CLEAN_CHECKS,
    ):
        self.gpu_ids = sorted({int(i) for i in gpu_ids})
        self._read_slots = read_slots
        self._query_rows = query_rows
        self._on_warning = on_warning
        self._alive = alive
        self._interval_s = interval_s
        self._max_clean_checks = max_clean_checks
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.warned: Optional[str] = None

    def start(self) -> "IdleClockMonitor":
        self._thread = threading.Thread(target = self.run, daemon = True, name = "gpu-idle-clock-check")
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def step(self) -> Optional[bool]:
        """One check: True warned, False decode ran at normal clocks, None nothing to judge."""
        before = decoded_tokens(self._read_slots())
        if before is None:
            return None
        rows = self._query_rows(self.gpu_ids)
        if rows is None:
            raise RuntimeError("nvidia-smi did not answer")
        after = decoded_tokens(self._read_slots())
        if after is None or after <= before:
            return None
        stuck = idle_clocked_gpus(rows, self.gpu_ids)
        if not stuck:
            return False
        self.warned = idle_clock_message(stuck, self.gpu_ids)
        self._on_warning(self.warned)
        return True

    def run(self) -> None:
        clean = failures = 0
        while not self._stop.wait(self._interval_s):
            try:
                if not self._alive():
                    return
                verdict = self.step()
            except Exception as exc:
                failures += 1
                logger.debug("GPU idle clock check failed: %s", exc)
                if failures >= _MAX_QUERY_FAILURES:
                    return
                continue
            if verdict is True:
                return
            if verdict is False:
                clean += 1
                if clean >= self._max_clean_checks:
                    return
