# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""NVIDIA cards that answered earlier and no longer do."""

from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from typing import Any

from loggers import get_logger

from . import nvidia

logger = get_logger(__name__)

_CHECK_EVERY_S = 30.0
_WATCH_EVERY_S = 60.0
# A child stuck in the driver may never exit; a driver without cards is a laptop GPU switched off.
_IDLE_CHECK_S = 900.0
# "GPU0000:0B:00.0", or "GPU2: 0000:0B:00.0" on newer drivers.
_LOST_CARD = re.compile(
    r"device handle for GPU\s*(?:\d+:\s+)?([0-9a-f]+:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f])",
    re.IGNORECASE,
)

_lock = threading.Lock()
_checking = threading.Lock()
_seen: dict[str, dict[str, Any]] = {}
_hidden: set[str] = set()
# uuid -> time of the first read that missed it
_suspects: dict[str, float] = {}
_drops: dict[str, dict[str, Any]] = {}
_most_listed = 0
_next_check = 0.0


def _visible(index: str, uuid: str) -> bool:
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        return True
    tokens = [token.strip() for token in mask.split(",") if token.strip()]
    # MIG ids, and numbers in another card order, do not match nvidia-smi's rows: watch every card.
    smi_order = os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
    if any(t.startswith("MIG-") or (t.isdecimal() and not smi_order) for t in tokens):
        return True
    return any(
        token == index or (token.startswith("GPU-") and uuid.startswith(token)) for token in tokens
    )


def _record(result: subprocess.CompletedProcess) -> None:
    global _most_listed
    present = set()
    for line in (result.stdout or "").splitlines():
        parts = [part.strip() for part in line.split(",", 3)]
        if len(parts) < 4 or not parts[1].startswith("GPU-"):
            continue
        index, uuid, bus_id, name = parts
        present.add(uuid)
        # Decided once: indexes move when a card goes.
        if uuid not in _seen and not _visible(index, uuid):
            _hidden.add(uuid)
        if uuid not in _hidden:
            _seen[uuid] = {"name": name, "pci_id": bus_id, "bus": nvidia._normalize_bus_id(bus_id)}
    _most_listed = max(_most_listed, len(present))
    lost = {
        nvidia._normalize_bus_id(bus_id)
        for bus_id in _LOST_CARD.findall(f"{result.stdout or ''}\n{result.stderr or ''}")
    }
    absent = {uuid for uuid, card in _seen.items() if card["bus"] in lost} - present
    # A failed read can stop early; all gone at once is a driver restart or a laptop GPU switched off.
    if result.returncode == 0 and present:
        absent |= set(_seen) - present

    now = time.time()
    for uuid in absent:
        first_missed = _suspects.setdefault(uuid, now)
        # Two reads, so a driver reset is not reported.
        if first_missed == now or (uuid in _drops and _drops[uuid]["returned_at"] is None):
            continue
        _drops[uuid] = {"lost_at": first_missed, "returned_at": None}
        card = _seen[uuid]
        logger.warning("%s at %s stopped responding to nvidia-smi", card["name"], card["pci_id"])
    for uuid in present & set(_suspects):
        del _suspects[uuid]
        drop = _drops.get(uuid)
        if drop is not None and drop["returned_at"] is None:
            drop["returned_at"] = now
            card = _seen[uuid]
            logger.warning(
                "%s at %s is answering nvidia-smi again after %.0f s",
                card["name"],
                card["pci_id"],
                now - drop["lost_at"],
            )


def check(timeout: float = 5) -> bool:
    """False: this host has no nvidia-smi."""
    global _next_check
    if not _checking.acquire(blocking = False):
        return True
    try:
        now = time.monotonic()
        if now < _next_check:
            return True
        _next_check = now + _CHECK_EVERY_S
        result = nvidia.run_smi(
            "--query-gpu=index,uuid,pci.bus_id,name",
            "--format=csv,noheader",
            timeout = timeout,
            cache = False,
        )
        with _lock:
            _record(result)
    except subprocess.TimeoutExpired:
        _next_check = now + _IDLE_CHECK_S
    except FileNotFoundError:
        return False
    except OSError as e:
        logger.debug("Could not check for missing GPUs: %s", e)
    finally:
        _checking.release()
    return True


def dropouts() -> list[dict[str, Any]]:
    # Off the request: the caller holds the /api/system lock and a stuck driver takes seconds.
    if _most_listed == 1 and time.monotonic() >= _next_check:
        threading.Thread(target = check, name = "gpu-dropout-check", daemon = True).start()
    with _lock:
        return [
            {"name": _seen[uuid]["name"], "pci_id": _seen[uuid]["pci_id"], **drop}
            for uuid, drop in _drops.items()
        ]


def _watch_wait_s() -> float:
    if _most_listed == 0:
        return _IDLE_CHECK_S
    with _lock:
        reported = {uuid for uuid, drop in _drops.items() if drop["returned_at"] is None}
        return _CHECK_EVERY_S if _suspects.keys() - reported else _WATCH_EVERY_S


def _watch(stop: threading.Event) -> None:
    present = check(timeout = 20)
    while present and not stop.wait(_watch_wait_s()):
        # nvidia-smi wakes a sleeping laptop GPU.
        if _most_listed != 1:
            present = check(timeout = 20)


def start_watch() -> threading.Event:
    stop = threading.Event()
    threading.Thread(target = _watch, args = (stop,), name = "gpu-dropout-watch", daemon = True).start()
    return stop
