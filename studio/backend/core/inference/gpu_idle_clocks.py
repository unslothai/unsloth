# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import re
import subprocess
import threading
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from core.inference.llama_server_args import iter_flag_values
from loggers import get_logger

logger = get_logger(__name__)

IDLE_CLOCK_CHECK_ENV = "UNSLOTH_GPU_IDLE_CLOCK_CHECK"
# llama.cpp switch (unslothai/llama.cpp#610): a tiny kernel keeps each card of a split busy only while it waits.
KEEPALIVE_FILL_ENV = "GGML_CUDA_KEEPALIVE_FILL"
_GPU_IDLE_REASON_BIT = 0x1
_MIN_IDLE_PSTATE = 5
_MAX_IDLE_MEM_CLOCK_SHARE = 0.5
_CHECK_INTERVAL_S = 5.0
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
    if not check_enabled(env) or cpu_only or not platform.startswith("win"):
        return False
    backends = frozenset(backends)
    if "cuda" not in backends or "hip" in backends:
        return False
    return len(set(gpu_ids or ())) >= 2


def child_gpu_ids(mask: Optional[str], fallback: Sequence[int]) -> list[int]:
    if mask is None:
        return list(dict.fromkeys(int(i) for i in fallback or ()))
    ids = []
    for part in mask.split(","):
        try:
            idx = int(part.strip())
        except ValueError:
            if part.strip():
                return []
            continue
        if idx < 0:
            return []
        if idx not in ids:
            ids.append(idx)
    return ids


def argv_splits_layers_on_gpus(argv: Sequence[str]) -> bool:
    argv = list(argv or ())
    layers = iter_flag_values(argv, ("--gpu-layers", "-ngl", "--n-gpu-layers"))
    if any(v.strip() == "0" for _, v in layers):
        return False
    modes = iter_flag_values(argv, ("--split-mode", "-sm"))
    return not any(v.strip().lower() == "none" for _, v in modes)


def participating_gpu_ids(argv: Sequence[str], visible: Sequence[int]) -> list[int]:
    """Visible ids (CUDA ordinal order) the final ``--device`` / ``--tensor-split`` give layers to; [] if unresolvable."""
    argv = list(argv or ())
    visible = [int(i) for i in visible]
    devices = [v for _, v in iter_flag_values(argv, ("--device", "-dev"))]
    picked = list(visible)
    if devices:
        picked = []
        for token in devices[-1].split(","):
            match = re.fullmatch(r"cuda(\d+)", token.strip().lower())
            if match is None or int(match.group(1)) >= len(visible):
                return []
            picked.append(visible[int(match.group(1))])
    splits = [v for _, v in iter_flag_values(argv, ("--tensor-split", "-ts"))]
    if splits:
        weights = [_number(w) for w in splits[-1].replace("/", ",").split(",")]
        if len(weights) == len(picked) and all(w is not None for w in weights):
            picked = [idx for idx, w in zip(picked, weights) if w > 0]
    return sorted(set(picked))


def _number(raw: str) -> Optional[float]:
    try:
        return float(raw.strip().split()[0])
    except (ValueError, IndexError):
        return None


def parse_clock_rows(stdout: str) -> list[ClockRow]:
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
    if row.pstate is None or row.pstate < _MIN_IDLE_PSTATE:
        return False
    if row.reasons is None or not row.reasons & _GPU_IDLE_REASON_BIT:
        return False
    if row.mem_mhz is not None and row.max_mem_mhz:
        return row.mem_mhz < _MAX_IDLE_MEM_CLOCK_SHARE * row.max_mem_mhz
    return True


def idle_clocked_gpus(rows: Sequence[ClockRow], gpu_ids: Sequence[int]) -> list[int]:
    wanted = sorted({int(i) for i in gpu_ids})
    by_idx = {row.index: row for row in rows}
    stuck = [idx for idx in wanted if idx in by_idx and is_idle_clocked(by_idx[idx])]
    if len(stuck) >= 2 and 2 * len(stuck) >= len(wanted):
        return stuck
    return []


def idle_clock_message(
    stuck: Sequence[int],
    gpu_ids: Sequence[int],
    *,
    offer_fill: bool = False,
) -> str:
    ids = ",".join(str(i) for i in sorted(stuck))
    n_loaded = len(set(gpu_ids))
    fill = (
        f"To try keeping the cards awake without administrator rights (experimental), set the environment "
        f"variable {KEEPALIVE_FILL_ENV}=1 and restart Unsloth. "
        if offer_fill
        else ""
    )
    return (
        f"GPUs {ids} stayed in a low-power P-state (P5 or lower, idle memory clock) while this model was "
        f"generating, which can make decode many times slower. With the model split over "
        f"{n_loaded} GPUs each card is busy for only part of every token, so the NVIDIA driver "
        "keeps it idle. Try fewer GPUs (a higher VRAM budget or a shorter context lets Auto "
        f"use fewer, or pick them with --gpus). {fill}Locking clocks from an "
        f"administrator prompt works: nvidia-smi -i {ids} -lgc <min>,<max> and "
        f"nvidia-smi -i {ids} -lmc <max>,<max>, for example 2000,3105 and 10501,10501 on an RTX 4090 "
        "(nvidia-smi -q -d CLOCK lists your card's maximum). "
        f"Undo it with nvidia-smi -i {ids} -rgc and nvidia-smi -i {ids} -rmc. "
        f"Set {IDLE_CLOCK_CHECK_ENV}=0 to turn this check off."
    )


def query_clock_rows(gpu_ids: Sequence[int]) -> Optional[list[ClockRow]]:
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


def decoded_tokens(slots: Any) -> Optional[dict[tuple[Any, Any], int]]:
    """Tokens decoded per busy ``(slot id, task id)`` in GET /slots; None when nothing is decoding."""
    if not isinstance(slots, list):
        return None
    decoded = {}
    for slot in slots:
        if not isinstance(slot, Mapping) or not slot.get("is_processing"):
            continue
        nxt = slot.get("next_token")
        entries = nxt if isinstance(nxt, list) else [nxt]
        for entry in entries:
            if isinstance(entry, Mapping):
                try:
                    n = int(entry.get("n_decoded") or 0)
                except (TypeError, ValueError):
                    continue
                if n > 0:
                    key = (slot.get("id"), slot.get("id_task"))
                    decoded[key] = decoded.get(key, 0) + n
    return decoded or None


class IdleClockMonitor:
    """Judges a sample only if decoded tokens grew across its query; idle P8 is correct."""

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
        offer_fill: bool = False,
    ):
        self.gpu_ids = sorted({int(i) for i in gpu_ids})
        self._read_slots = read_slots
        self._query_rows = query_rows
        self._on_warning = on_warning
        self._alive = alive
        self._interval_s = interval_s
        self._max_clean_checks = max_clean_checks
        self._offer_fill = offer_fill
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.warned: Optional[str] = None

    def start(self) -> "IdleClockMonitor":
        self._thread = threading.Thread(target = self.run, daemon = True, name = "gpu-idle-clock-check")
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _read_slots_or_none(self) -> Any:
        # A busy or restarting server is nothing to judge; only nvidia-smi failures stop the check.
        try:
            return self._read_slots()
        except Exception:
            return None

    def step(self) -> Optional[bool]:
        before = decoded_tokens(self._read_slots_or_none())
        if before is None:
            return None
        rows = self._query_rows(self.gpu_ids)
        if rows is None:
            raise RuntimeError("nvidia-smi did not answer")
        after = decoded_tokens(self._read_slots_or_none())
        # Same task on both sides: a request ending and another starting mid-query is no decode.
        if after is None or not any(after.get(key, 0) > n for key, n in before.items()):
            return None
        stuck = idle_clocked_gpus(rows, self.gpu_ids)
        if not stuck:
            return False
        self.warned = idle_clock_message(stuck, self.gpu_ids, offer_fill = self._offer_fill)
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
