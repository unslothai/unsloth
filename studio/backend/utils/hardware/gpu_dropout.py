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
# "Unable to determine the device handle for GPU0000:0B:00.0: GPU is lost."
_LOST_CARD = re.compile(
    r"device handle for GPU\s*([0-9a-f]+:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f])", re.IGNORECASE
)

_lock = threading.Lock()
_seen: dict[str, dict[str, Any]] = {}
_suspects: set[str] = set()
_missing: set[str] = set()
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


def missing_gpus() -> list[dict[str, Any]]:
    global _suspects, _missing, _checked_at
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
                # Two reads in a row, so a driver reset is not reported.
                confirmed = absent & (_suspects | _missing)
                for uuid in confirmed - _missing:
                    card = _seen[uuid]
                    logger.warning(
                        "%s at %s stopped responding to nvidia-smi", card["name"], card["pci_id"]
                    )
                _suspects, _missing = absent, confirmed
        return [
            {"name": card["name"], "pci_id": card["pci_id"]}
            for uuid, card in _seen.items()
            if uuid in _missing
        ]
