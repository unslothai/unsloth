# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""NVIDIA cards that answered earlier in this process and no longer do; other vendors cannot prove it."""

from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from typing import Any, Optional

from loggers import get_logger

from . import nvidia

logger = get_logger(__name__)

_CHECK_EVERY_S = 30.0
_WATCH_EVERY_S = 60.0
# "Unable to determine the device handle for GPU0000:0B:00.0: GPU is lost."
_LOST_CARD = re.compile(
    r"device handle for GPU\s*([0-9a-f]+:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f])", re.IGNORECASE
)

_lock = threading.Lock()
_seen: dict[str, dict[str, Any]] = {}
# uuid -> time of the first read that missed it
_suspects: dict[str, float] = {}
_drops: dict[str, dict[str, Any]] = {}
_checked_at: Optional[float] = None


def _visible(index: str, uuid: str) -> bool:
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        return True
    tokens = [token.strip() for token in mask.split(",") if token.strip()]
    return any(
        token == index or (token.startswith("GPU-") and uuid.startswith(token)) for token in tokens
    )


def _absent_now() -> Optional[set[str]]:
    """None when nvidia-smi says nothing about a single card."""
    result = nvidia.run_smi(
        "--query-gpu=index,uuid,pci.bus_id,name",
        "--format=csv,noheader",
        timeout = 5,
        cache = False,
    )
    output = result.stdout or ""
    if result.returncode != 0:
        lost = {
            nvidia._normalize_bus_id(bus_id)
            for bus_id in _LOST_CARD.findall(f"{output}\n{result.stderr or ''}")
        }
        return {uuid for uuid, card in _seen.items() if card["bus"] in lost} if lost else None
    present = set()
    for line in output.strip().splitlines():
        parts = [part.strip() for part in line.split(",", 3)]
        if len(parts) < 4 or not parts[1].startswith("GPU-"):
            continue
        index, uuid, bus_id, name = parts
        present.add(uuid)
        if _visible(index, uuid):
            _seen[uuid] = {
                "name": name,
                "pci_id": bus_id,
                "bus": nvidia._normalize_bus_id(bus_id),
            }
    # All gone at once is a driver restart or a laptop switching its GPU off, not one lost card.
    return set(_seen) - present if present else None


def _record(absent: set[str]) -> None:
    now = time.time()
    for uuid in absent:
        first_missed = _suspects.setdefault(uuid, now)
        # Two reads in a row, so a driver reset is not reported.
        if first_missed == now or (uuid in _drops and _drops[uuid]["returned_at"] is None):
            continue
        _drops[uuid] = {"lost_at": first_missed, "returned_at": None}
        card = _seen[uuid]
        logger.warning("%s at %s stopped responding to nvidia-smi", card["name"], card["pci_id"])
    for uuid in set(_suspects) - absent:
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


def dropouts() -> list[dict[str, Any]]:
    """Each card's latest drop, kept after it returns: a loose riser comes and goes."""
    global _checked_at
    with _lock:
        now = time.monotonic()
        if _checked_at is None or now - _checked_at >= _CHECK_EVERY_S:
            _checked_at = now
            try:
                absent = _absent_now()
            except (OSError, subprocess.SubprocessError) as e:
                logger.debug("Could not check for missing GPUs: %s", e)
                absent = None
            if absent is not None:
                _record(absent)
        return [
            {"name": _seen[uuid]["name"], "pci_id": _seen[uuid]["pci_id"], **drop}
            for uuid, drop in _drops.items()
        ]


def _watch(stop: threading.Event) -> None:
    dropouts()
    while not stop.wait(_CHECK_EVERY_S if _suspects else _WATCH_EVERY_S):
        # nvidia-smi wakes a sleeping laptop GPU, so a lone card is left alone.
        if len(_seen) > 1:
            dropouts()


def start_watch() -> threading.Event:
    stop = threading.Event()
    threading.Thread(target = _watch, args = (stop,), name = "gpu-dropout-watch", daemon = True).start()
    return stop
