# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import threading
from collections import deque
from typing import Any, Optional, Sequence

from loggers import get_logger

logger = get_logger(__name__)

READERS = 4
CHUNK_BYTES = 8 << 20
CHUNKS = 15  # with the two pages beside each chunk just under 128 MiB
PACE_ATTR = "_unsloth_h3_te_read_pace"
_PAGE = 4096


def _ring_bytes() -> int:
    return (CHUNK_BYTES + 2 * _PAGE) * CHUNKS + _PAGE


def _page_locked(size: int) -> Any:
    import torch

    from . import diffusion_memory

    if diffusion_memory.is_rocm_torch(torch):  # registering memory is unmeasured there
        return torch.empty(size, dtype = torch.uint8, pin_memory = True)
    return diffusion_memory.registered_pinned_empty(size)


class EncoderReadAhead:
    def __init__(self, device: Any, hosts: Sequence[tuple], cached: Any, passing: Any) -> None:
        import torch

        self.device = torch.device(device)
        self._readers = (cached, passing)
        self._index: dict = {}
        self._first: list = []
        self._chunks: list = []  # (bytes in the mapping, leaves the page cache) in upload order
        for host, leaves in hosts:
            if type(host) is not torch.Tensor or not passing.mapped(host):
                continue
            flat = host.reshape(-1).view(torch.uint8)
            self._index[(int(host.data_ptr()), flat.numel())] = len(self._first)
            self._first.append(len(self._chunks))
            self._chunks.extend((part, leaves) for part in flat.split(CHUNK_BYTES))
        self._first.append(len(self._chunks))
        self._cond = threading.Condition()
        self._threads: list = []
        self._slots: list = []
        self._events: list = [None] * CHUNKS
        self._next_tensor = -1
        self._reset(0)

    @property
    def read_bytes(self) -> int:
        return sum(reader.read_bytes for reader in self._readers)

    def _reset(self, chunk: int) -> None:
        self._stop, self._error = False, None
        self._at = chunk
        self._free = deque(range(CHUNKS))
        self._ready: dict = {}

    def _allocate(self) -> None:
        import torch
        stride = CHUNK_BYTES + 2 * _PAGE
        # an inference tensor could not be written by the reader threads
        with torch.inference_mode(False):
            ring = _page_locked(_ring_bytes())
            if ring is None:
                raise RuntimeError("no page-locked memory")
            at = -int(ring.data_ptr()) % _PAGE  # direct reads need whole pages
            self._slots = list(ring[at : at + stride * CHUNKS].split(stride))

    def _start(self, tensor: int) -> None:
        self._join()
        for reader in self._readers:
            reader.close_files()  # each prompt has new threads
        if not self._slots:
            self._allocate()
        self._reset(self._first[tensor])
        self._readers[1].look_again()
        for i in range(READERS):
            thread = threading.Thread(target = self._read, name = f"h3-encoder-read-{i}", daemon = True)
            thread.start()
            self._threads.append(thread)

    def _read(self) -> None:
        import torch
        try:
            while True:
                with self._cond:
                    self._cond.wait_for(
                        lambda: self._stop or self._at >= len(self._chunks) or self._free
                    )
                    if self._stop or self._at >= len(self._chunks):
                        return
                    # taken together, so the chunk the card waits for always has a slot
                    index, slot = self._at, self._free.popleft()
                    self._at += 1
                if self._events[slot] is not None:
                    self._events[slot].synchronize()  # the card still copies out of this slot
                source, leaves = self._chunks[index]
                room, size = self._slots[slot], source.numel()
                if leaves:
                    skip = self._readers[1].fill_direct(room, source)
                else:
                    skip = 0 if self._readers[0].fill(room[:size], source) else None
                if skip is None:
                    room[:size].copy_(source)
                    skip = 0
                with self._cond:
                    self._ready[index] = room[skip : skip + size], slot
                    self._cond.notify_all()
        except BaseException as exc:  # noqa: BLE001 - the mapping serves the rest
            with self._cond:
                self._error = exc
                self._cond.notify_all()

    def _take(self, index: int) -> tuple:
        with self._cond:
            self._cond.wait_for(lambda: index in self._ready or self._error or self._stop)
            if index not in self._ready:
                raise RuntimeError(f"the reading ended: {self._error!r}")
            return self._ready.pop(index)

    def copy(self, host: Any) -> Any:
        import torch

        if type(host) is not torch.Tensor:
            return None
        tensor = self._index.get((int(host.data_ptr()), host.numel() * host.element_size()))
        if tensor is None:
            return None
        # out of memory here is the caller's, as for any upload
        out = torch.empty(host.shape, dtype = host.dtype, device = self.device)
        try:
            follows, self._next_tensor = tensor == self._next_tensor, -1
            if not follows:
                self._start(tensor)
            flat, at = out.view(-1).view(torch.uint8), 0
            for index in range(self._first[tensor], self._first[tensor + 1]):
                data, slot = self._take(index)
                # on the current stream, which the layer's compute follows
                flat[at : at + data.numel()].copy_(data, non_blocking = True)
                at += data.numel()
                if self.device.type == "cuda":
                    # not the current device's stream: the copy runs on this card's
                    self._events[slot] = torch.cuda.current_stream(self.device).record_event()
                with self._cond:
                    self._free.append(slot)
                    self._cond.notify_all()
            self._next_tensor = tensor + 1
        except RuntimeError as exc:
            logger.warning(
                "diffusion.minimax_h3_image: encoder layers are copied out of the mapping: %s", exc
            )
            self.close()
            return None
        return out

    def _join(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        for thread in self._threads:
            thread.join()
        self._threads = []

    def close(self) -> None:
        self._join()
        for event in self._events:
            if event is not None:
                event.synchronize()
        if self._index and self.read_bytes:
            logger.info(
                "diffusion.minimax_h3_image: %.1f GB of encoder layers read from the file ahead of the card (%s)",
                self.read_bytes / 1e9,
                self._readers[1].pace,
            )
        self._index, self._chunks, self._ready = {}, [], {}
        self._slots, self._events = [], [None] * CHUNKS
        for reader in self._readers:
            reader.close()


def wanted(device: Any) -> bool:
    import torch

    from .diffusion_memory import _is_wsl2
    from .host_pinning import host_pinning_allowed

    # WSL2 is unmeasured
    return torch.device(device).type == "cuda" and not _is_wsl2() and host_pinning_allowed(device)


def encoder_read_ahead(
    pipe: Any, streamer: Any, layers: Sequence[Any], head: int, device: Any
) -> Optional[EncoderReadAhead]:
    from . import diffusion_memory

    if not wanted(device):
        return None
    budget = diffusion_memory._pin_budget_mib()
    if budget is None or budget << 20 < _ring_bytes():
        return None
    hosts = [
        (entry[4], i >= head)
        for i, layer in enumerate(layers)
        for entry in streamer._host.get(id(layer), ())
        if entry[4] is not None
    ]
    return read_ahead(pipe, hosts, device)


def read_ahead(
    owner: Any,
    hosts: Sequence[tuple],
    device: Any,
    *,
    rocm: bool = False,
) -> Optional[EncoderReadAhead]:
    """``hosts`` as in ``EncoderReadAhead``; ``owner`` keeps the measured disk speed for the next prompts; ``rocm`` as in
    ``pinned_file_reader``."""
    from .pinned_file_read import _Pace, pinned_file_reader

    if not wanted(device):
        return None
    # kept for the next prompts, so the disk is measured once per load
    pace = owner.__dict__.setdefault(PACE_ATTR, _Pace((READERS, 1, 0)))
    passing = pinned_file_reader((host for host, _leaves in hosts), pace, rocm)
    cached = pinned_file_reader((host for host, _leaves in hosts), _Pace((READERS,)), rocm)
    if passing is None or cached is None:
        return None
    # Without direct reads, or where the disk is slower with them, copies out of the mapping are faster.
    if pace.keeps_mapping or not any(
        passing.reads_direct(host) for host, _leaves in hosts if passing.mapped(host)
    ):
        passing.close()
        cached.close()
        return None
    return EncoderReadAhead(device, hosts, cached, passing)
