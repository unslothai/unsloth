# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows gives a shared-memory Radeon memory page by page; take it early."""

from __future__ import annotations

import json
import os
import struct
import sys
import threading
import time
from typing import Any, Iterable, Optional

ENV = "UNSLOTH_DIFFUSION_CARD_ROOM_AHEAD"
_BLOCK_BYTES = 1 << 30
_MIN_BLOCKS = 2
_MIN_TENSOR_BYTES = 1 << 20
_MAX_HEADER_BYTES = 100 << 20
# Loads run in 16 bits, so wider tensors in the file shrink by these factors.
_WIDE = {"F32": 2, "F64": 4}


def enabled() -> bool:
    raw = (os.environ.get(ENV) or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


class _Room:
    def __init__(self, blocks: int, device: Any, logger: Any) -> None:
        self.wanted = blocks
        self.device = device
        self.logger = logger
        self.blocks: list[Any] = []
        self.stopped = threading.Event()
        self.thread = threading.Thread(target = self._run, name = "unsloth-card-room", daemon = True)

    def _run(self) -> None:
        import torch

        started = time.perf_counter()
        try:
            while len(self.blocks) < self.wanted and not self.stopped.is_set():
                self.blocks.append(torch.empty(_BLOCK_BYTES, dtype = torch.uint8, device = self.device))
        except Exception as exc:  # noqa: BLE001 - the upload takes the rest itself
            if self.logger is not None:
                self.logger.debug("diffusion.card_room: stopped early (%r)", exc)
        if self.logger is not None:
            self.logger.info(
                "diffusion.card_room: %d of %d GiB taken in %.1f s while the pipeline was built",
                len(self.blocks),
                self.wanted,
                time.perf_counter() - started,
            )


_lock = threading.Lock()
_room: Optional[_Room] = None


def weight_bytes(paths: Iterable[Any]) -> int:
    total = 0
    for path in paths:
        if not str(path).endswith(".safetensors"):
            continue
        with open(path, "rb") as handle:
            (size,) = struct.unpack("<Q", handle.read(8))
            if size > _MAX_HEADER_BYTES:
                raise ValueError("safetensors header too large")
            header = json.loads(handle.read(size))
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            start, end = entry["data_offsets"]
            held = (end - start) // _WIDE.get(entry.get("dtype"), 1)
            if held >= _MIN_TENSOR_BYTES:
                total += held
    return total


def start(
    paths: Iterable[Any],
    device: Any,
    logger: Any = None,
) -> bool:
    """Take room for the weights in the background. Never raises."""
    global _room
    try:
        if not enabled():
            return False
        from .diffusion_fast_load import (
            _host_room_for,
            _windows_rocm_igpu_ring,
            fast_upload_enabled,
        )

        if not (fast_upload_enabled() and _windows_rocm_igpu_ring(device)):
            return False
        total = weight_bytes(paths)
        blocks = total // _BLOCK_BYTES
        # Twice, so the load's later choices from the remaining RAM do not change.
        if blocks < _MIN_BLOCKS or not _host_room_for(2 * total, device)[0]:
            return False
        drop()
        room = _Room(blocks, device, logger)
        with _lock:
            _room = room
        room.thread.start()
        return True
    except Exception as exc:  # noqa: BLE001 - only a head start
        if logger is not None:
            logger.debug("diffusion.card_room: skipped (%r)", exc)
        return False


def held_bytes() -> int:
    """Memory readings count this as free."""
    room = _room
    return 0 if room is None else len(room.blocks) * _BLOCK_BYTES


def settle() -> None:
    """Call before a timing that decides: side threads keep the card busy."""
    room = _room
    if room is not None and room.thread.ident is not None:
        room.thread.join()
    miopen = sys.modules.get(f"{__package__}.diffusion_rocm_miopen_db")
    if miopen is not None:
        miopen.join_conv_warmup()
    page = sys.modules.get(f"{__package__}.page_checks_ahead")
    if page is not None:
        page.settle()


def hand_over() -> int:
    global _room
    with _lock:
        room, _room = _room, None
    if room is None:
        return 0
    room.stopped.set()
    if room.thread.ident is not None:
        room.thread.join()
    held = len(room.blocks) * _BLOCK_BYTES
    room.blocks.clear()
    return held


def drop() -> None:
    if hand_over():
        import torch
        torch.cuda.empty_cache()
