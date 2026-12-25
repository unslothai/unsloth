# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen-Image-2.1 edits with several pictures on cards that cannot hold their stored keys and values.

The denoiser reads the input pictures once and keeps their keys and values for every later step: 2 GiB per 1024 x 1024
picture (32 blocks x K and V x 4096 tokens x 4096 x 2 bytes), twice under guidance. An edit the card has no room for
keeps them in system memory instead; each block gets its own share (64 MiB per picture) for the time it runs, copied
while the block before it computes. Where the card has some room left, part of the blocks keep their share on it. The
values are the same bits, so the picture is too."""

from __future__ import annotations

import copy
import math
import os
import weakref
from dataclasses import replace
from typing import Any, Callable, NamedTuple, Optional

HOST_PREFIX_ENV = "UNSLOTH_DIFFUSION_Q21_HOST_PREFIX"
FAMILY = "qwen-image-2.1"
_ACTIVE_ATTR = "_unsloth_q21_host_prefix"
_HOME_ATTR = "_unsloth_home_device"

# 2,479 MiB at 2048 x 2048 without pictures (``_MEASURED_IMAGE_ACTIVATION_MIB``); while the pictures are read, gfx1151
# measured 545 to 560 MiB more per 1024 x 1024 picture beside its stored keys and values.
_OUTPUT_MIB_PER_MP = 2_479 / 4
_PICTURE_MIB_PER_MP = 560
# Blocks on the card at once while the denoiser streams: the running one and the prefetched ones.
_STREAMED_BLOCKS = 3
_HOST_RESERVE_MIB = 4096
# What an edit the request check lets in must leave free to keep its store on the card.
_CARD_SPARE_MIB = 512
# torch rounds each page-locked block up to a power of two, so K and V alone would take up to twice their size.
_CHUNK_BYTES = 512 << 20
# entry -> its ``Store``; not an attribute: a second card's mirror copies every attribute of an entry
_STORES: Any = weakref.WeakKeyDictionary()


class Need(NamedTuple):
    """MiB of one edit without margin, the denoiser's weights not included."""

    on_card: int  # with the store on the card
    card: int  # with the store in system memory
    host: int


class Store:
    """System memory for one edit's keys and values, page-locked where that helps. A chunk lives as long as an entry
    in it. ``keep_bytes`` of the ``entries`` one render stores stay on the card, spread evenly over the blocks."""

    def __init__(
        self,
        keep_bytes: int = 0,
        entries: int = 0,
    ) -> None:
        self.chunk: Any = None
        self.used = 0
        self.keep_bytes = keep_bytes
        self.entries = entries
        self.stored = 0
        self.kept = False
        self.ahead = Ahead()

    def keeps(self, entry: Any) -> bool:
        """Whether the next entry of this render stays on the card."""
        index, self.stored = self.stored, self.stored + 1
        if self.keep_bytes <= 0 or index >= self.entries:
            return False
        size = sum(t.numel() * t.element_size() for t in (entry.k, entry.v))
        kept = min(self.keep_bytes // size, self.entries)
        keep = (index + 1) * kept // self.entries > index * kept // self.entries
        self.kept = self.kept or keep
        return keep

    def end_render(self) -> None:
        self.stored, self.kept = 0, False
        self.ahead.close()

    def copy(self, tensor: Any) -> Any:
        size = tensor.numel() * tensor.element_size()
        if self.chunk is None or self.used + size > self.chunk.numel():
            self.chunk, self.used = self._new_chunk(max(size, _CHUNK_BYTES), tensor.device), 0
        out = self.chunk[self.used : self.used + size].view(tensor.dtype).view(tensor.shape)
        self.used += -(-size // 64) * 64
        return out.copy_(tensor)

    @staticmethod
    def _new_chunk(size: int, device: Any) -> Any:
        import torch

        from .host_pinning import host_pinning_allowed

        if torch.cuda.is_available() and host_pinning_allowed(device):
            try:
                return torch.empty(size, dtype = torch.uint8, pin_memory = True)
            except Exception:  # noqa: BLE001 - pinned allocation refused: the pageable copy is slower, not wrong
                pass
        return torch.empty(size, dtype = torch.uint8)


class _Slot:
    """Card memory for one entry; compiled blocks guard on ``k`` and ``v`` at offset 0."""

    def __init__(self, sizes: list, device: Any) -> None:
        import torch

        self.buffers = [torch.empty(size, dtype = torch.uint8, device = device) for size in sizes]
        self.entry: Any = lambda: None
        self.ready: Any = None  # event of a copy no block has read yet

    def fill(self, entry: Any) -> None:
        self.entry = lambda: None
        for buffer, tensor in zip(self.buffers, (entry.k, entry.v)):
            self._view(buffer, tensor).copy_(tensor, non_blocking = True)
        self.entry = weakref.ref(entry)

    @staticmethod
    def _view(buffer: Any, like: Any) -> Any:
        size = like.numel() * like.element_size()
        return buffer[:size].view(like.dtype).view(like.shape)

    def views(self, entry: Any) -> tuple:
        return tuple(self._view(b, t) for b, t in zip(self.buffers, (entry.k, entry.v)))


class Ahead:
    """Two places on the card: a block reads one while the next entry is copied into the other on its own stream. The
    order is the stored one until a step shows another (guidance may run both branches block by block)."""

    def __init__(self) -> None:
        self.sizes = [0, 0]
        self.after: dict = {}  # id of an entry -> weak reference to the one read next
        self.first: Any = None
        self.last: Any = None
        self.read: Any = None
        self.slots: list = []
        self.stream: Any = None
        self.misses = 0
        self.off = False
        self.stats = {"ahead": 0, "waited": 0}

    def note_stored(self, entry: Any) -> None:
        self.sizes = [
            max(size, t.numel() * t.element_size())
            for size, t in zip(self.sizes, (entry.k, entry.v))
        ]
        for slot in self.slots:
            if slot.entry() is entry:  # stored anew: its copy is out of date
                slot.entry = lambda: None
        ref = weakref.ref(entry)
        self.first = self.first or ref
        if self.last is not None:
            self.after[self.last] = ref
        self.last = id(entry)
        self.after[self.last] = self.first

    def _open(self, device: Any) -> bool:
        """The two places, made under the caller's inference mode: compiled blocks guard on it."""
        import torch

        if (
            self.slots
            and self.slots[0].buffers[0].is_inference() != torch.is_inference_mode_enabled()
        ):
            self._drop(device)
        if not self.slots:
            try:
                self.slots = [_Slot(self.sizes, device) for _ in range(2)]
            except torch.OutOfMemoryError:
                self.off = True  # one block's share at a time still fits
                return False
            self.stream = self.stream or torch.cuda.Stream(device = device)
        return True

    def onload(self, entry: Any, device: Any) -> Optional[tuple]:
        """``(k, v)`` of ``entry`` on the card, or None where the plain copy has to do. Blocks run in the order of
        these calls, so all work that reads an earlier entry is queued by now."""
        import torch

        from .diffusion_offload_prefetch import async_prefetch_enabled

        if self.off or device.type != "cuda" or not (entry.k.is_pinned() and entry.v.is_pinned()):
            return None
        if not async_prefetch_enabled() or not self._open(device):
            return None
        guessed = self.read is not None
        if guessed:
            self.after[self.read] = weakref.ref(entry)
        self.read = id(entry)
        compute = torch.cuda.current_stream(device)
        idle = torch.cuda.Event()
        idle.record(compute)
        slot = next((s for s in self.slots if s.entry() is entry), None)
        if slot is None:
            self.stats["waited"] += 1
            self.misses += guessed
            slot = next((s for s in self.slots if s.ready is None), self.slots[0])
            if slot.ready is not None:
                compute.wait_event(slot.ready)
                slot.ready = None
            slot.fill(entry)
        else:
            self.stats["ahead"] += 1
            self.misses = 0
            if slot.ready is not None:
                compute.wait_event(slot.ready)
                slot.ready = None
        self._fetch_next(entry, slot, idle)
        return slot.views(entry)

    def _fetch_next(self, entry: Any, reading: _Slot, idle: Any) -> None:
        import torch

        upcoming = self.after.get(id(entry), lambda: None)()
        if upcoming is None or upcoming is entry or not on_host(upcoming):
            return
        other = next(s for s in self.slots if s is not reading)
        # a copy nobody has read yet is most likely the next but one; after two misses the order has changed
        if other.entry() is upcoming or (other.ready is not None and self.misses < 2):
            return
        self.stream.wait_event(idle)
        with torch.cuda.stream(self.stream):
            other.fill(upcoming)
        other.ready = torch.cuda.Event()
        other.ready.record(self.stream)

    def _drop(self, device: Any) -> None:
        """Card memory goes back to the compute stream's pool only behind a copy that still writes to it."""
        import torch

        for slot in self.slots:
            if slot.ready is not None:
                torch.cuda.current_stream(device).wait_event(slot.ready)
        self.slots = []

    def close(self) -> None:
        if self.slots:
            self._drop(self.slots[0].buffers[0].device)
        self.sizes, self.after = [0, 0], {}
        self.first = self.last = self.read = None
        self.misses, self.off = 0, False


def _host_mib(tensor_bytes: float, count: int) -> int:
    per_chunk = max(1, int(_CHUNK_BYTES // tensor_bytes))
    return int(math.ceil(count / per_chunk) * max(_CHUNK_BYTES, tensor_bytes)) >> 20


def active(pipe: Any) -> bool:
    """Whether the current render of ``pipe`` keeps its store in system memory."""
    return _ACTIVE_ATTR in getattr(getattr(pipe, "transformer", None), "__dict__", ())


def on_host(entry: Any) -> bool:
    return getattr(entry, _HOME_ATTR, None) is not None and entry.k.device.type == "cpu"


def _stores(pipe: Any) -> list:
    """The current render's stores: one, or one per card that keeps its half in system memory."""
    held = getattr(getattr(pipe, "transformer", None), "__dict__", {}).get(_ACTIVE_ATTR)
    return [s for s in (held if isinstance(held, tuple) else (held,)) if s is not None]


def card_stores(stack: Any) -> Optional[tuple]:
    """Per card of a two-card denoiser: its ``Store``, or None where the card keeps everything."""
    return stack.__dict__.get(_ACTIVE_ATTR)


def offload(model: Any, entry: Any) -> bool:
    """Move one block's fresh K/V to system memory if this render keeps them there. The copy waits for the block, so
    the card's memory is free after it."""
    store = model.__dict__.get(_ACTIVE_ATTR)
    # a two-card denoiser stores per card (``card_stores``); the entries the model itself holds stay empty
    return isinstance(store, Store) and offload_to(store, entry)


def offload_to(store: Optional[Store], entry: Any) -> bool:
    if store is None or store.keeps(entry):
        return False
    home = entry.k.device
    entry.k, entry.v = store.copy(entry.k), store.copy(entry.v)
    setattr(entry, _HOME_ATTR, home)
    _STORES[entry] = store
    store.ahead.note_stored(entry)
    return True


def onload(entry: Any) -> Any:
    """``entry`` on its block's card for one call; one that is on a card already comes back as it is."""
    if not on_host(entry):
        return entry
    home = getattr(entry, _HOME_ATTR)
    store = _STORES.get(entry)
    pair = None if store is None else store.ahead.onload(entry, home)
    out = copy.copy(entry)
    out.k, out.v = pair or (t.to(home, non_blocking = True) for t in (entry.k, entry.v))
    setattr(out, _HOME_ATTR, None)
    return out


def end_render(pipe: Any) -> None:
    """The denoiser made its last call of this picture, or failed: give the copies on the card back."""
    for store in _stores(pipe):
        store.end_render()


def give_up_room(pipe: Any) -> bool:
    """After an out-of-memory error: True if part of the store is on the card; from now on all of it goes to system
    memory."""
    kept = any(store.kept for store in _stores(pipe))
    if kept:
        for store in _stores(pipe):
            store.keep_bytes = 0
            store.end_render()
    return kept


def _weights_to_come_mib(transformer: Any) -> int:
    """Denoiser weights the card does not hold yet: all of a whole-module offload, a few blocks of a streamed one."""
    from .diffusion_memory import _module_weight_mib, _offload_groups

    if _offload_groups(transformer):
        return _STREAMED_BLOCKS * max(map(_module_weight_mib, transformer.transformer_blocks))
    if any(getattr(sub, "_hf_hook", None) is not None for sub in transformer.modules()):
        return _module_weight_mib(transformer)
    return 0


def _two_card_stack(pipe: Any) -> Any:
    """The block stack of a denoiser that runs half of every block on each card (``diffusion_tp2``), else None."""
    from .diffusion_tp2 import _tp_stack
    return _tp_stack(pipe.transformer)


def _room_mib(memory: Any, refused: bool) -> int:
    from . import diffusion_memory as dm

    if refused:
        return int(dm._safe_device_budget_mib(memory) or 0)
    kept_free = dm._device_user_budget_reserve_mib(memory, memory.total_mib or memory.free_mib)
    return int(memory.free_mib) - max(_CARD_SPARE_MIB, kept_free)


def _other_card_memory(device: Any, primary: Any) -> Any:
    from types import SimpleNamespace

    from .diffusion_device import diffusion_device_scope
    from .diffusion_memory import reclaimable_snapshot_device_memory

    with diffusion_device_scope(int(device.index)):
        return reclaimable_snapshot_device_memory(
            SimpleNamespace(device = primary.device, backend = primary.backend)
        )


def _runs_plain(pipe: Any) -> bool:
    """Studio's own forward on one card or in halves on two: the paths that know a store in system memory."""
    from .diffusion_layer_split_plan import applied_layer_split
    from .diffusion_qwenimage21 import fast_step_disabled
    from .diffusion_tp2 import is_installed

    forward = vars(type(pipe.transformer)).get("forward")
    return (
        not fast_step_disabled()
        and getattr(forward, "__unsloth_q21_fast_step__", False)
        and (not is_installed(pipe.transformer) or _two_card_stack(pipe) is not None)
        and applied_layer_split(pipe) is None
    )


def need_mib(
    pipe: Any,
    *,
    width: int,
    height: int,
    reference_pixels: int,
    branches: int,
    itemsize: int = 2,
    cards: int = 1,
) -> Need:
    """What each card needs; ``cards`` = 2 where each runs half of every block and so stores half of the K/V."""
    from .diffusion_memory import _prefix_kv_bytes_per_token, _reference_pixels_per_token

    mp = 1024 * 1024
    tokens = reference_pixels / _reference_pixels_per_token(pipe)
    stored = tokens * _prefix_kv_bytes_per_token(pipe, itemsize) / mp / cards
    activations = (
        _OUTPUT_MIB_PER_MP * width * height + _PICTURE_MIB_PER_MP * reference_pixels
    ) / mp
    activations *= itemsize / 2
    # the running block's share per branch, and the next one's while it is copied (``Ahead`` needs two in all)
    layers = pipe.transformer.config.num_layers
    shares = (branches + 1) * stored / layers
    return Need(
        int(activations + branches * stored),
        int(activations + shares),
        # 5%: the prompt's own keys and values
        _host_mib(1.05 * stored * mp / (2 * layers), 2 * layers * branches),
    )


def admit(
    pipe: Any,
    guard_kwargs: dict,
    *,
    reference_pixels: int,
    cfg: Optional[bool],
    itemsize: int = 2,
    logger: Any,
) -> tuple[Any, Optional[Callable[[], None]]]:
    """``(verdict, undo)`` for an edit that the card can only run with the store in system memory: the request check
    refuses it, or lets it in although the measured need is higher (it counts a guided edit's store once, and nothing
    beyond a plain picture's plan on 8 GB). ``(None, None)`` leaves the check's own answer. With too little free system
    memory the refusal says how much would do."""
    from . import diffusion_memory as dm

    # the slow fallback attention needs memory with the square of the tokens: not priced here
    if dm._env_off(HOST_PREFIX_ENV) or guard_kwargs.get("quadratic_attention"):
        return None, None
    try:
        verdict = dm.image_activation_verdict(
            **{k: v for k, v in guard_kwargs.items() if k != "logger"}
        )
        if verdict.overridden or verdict.budget_mib is None or not _runs_plain(pipe):
            return None, None
        stack = _two_card_stack(pipe)
        devices = [None] if stack is None else list(stack._devices)
        need = need_mib(
            pipe,
            width = int(guard_kwargs["width"]),
            height = int(guard_kwargs["height"]),
            reference_pixels = reference_pixels,
            branches = 1 if cfg is False else 2,
            itemsize = itemsize,
            cards = len(devices),
        )
        refused = verdict.action == dm.ACTIVATION_REFUSE
        memory = guard_kwargs["device_memory"]
        rooms = [_room_mib(memory, refused) - _weights_to_come_mib(pipe.transformer)]
        rooms += [_room_mib(_other_card_memory(d, memory), refused) for d in devices[1:]]
        room = min(rooms)
        if need.card > room if refused else need.on_card <= room:
            return None, None
        if stack is not None and need.on_card <= room:
            # each card has room for its half: only the one-card price refused it
            return replace(
                verdict, action = dm.ACTIVATION_TILE, tiled_needed_mib = need.on_card, message = None
            ), None
        spills = [stack is None or need.on_card > r for r in rooms]
        host_mib = need.host * sum(spills)
        free_host = dm._available_system_memory_mib() or 0
        if host_mib + _HOST_RESERVE_MIB > free_host:
            dm.release_pinned_host_memory()  # an earlier edit's
            free_host = dm._available_system_memory_mib() or 0
    except Exception as exc:  # noqa: BLE001 - the check's own answer stands
        logger.debug("diffusion.host_prefix: not priced (%s)", exc)
        return None, None
    if host_mib + _HOST_RESERVE_MIB > free_host:
        if not refused:
            return None, None
        logger.error("diffusion.memory: refusing oversized generation: %s", verdict.message)
        raise dm.ImageActivationShortfallError(
            f"{verdict.message} It would also run with {(host_mib + _HOST_RESERVE_MIB) / 1024:.1f} GB of free system "
            f"memory ({free_host / 1024:.1f} GB is free now): closing other applications helps there too."
        )
    keep = max(0, room - need.card)
    logger.info(
        "diffusion.host_prefix: the input pictures' keys and values (~%d MiB) stay in system memory for this edit, up "
        "to %d MiB of them on the card; ~%d MiB needed on the card, %d MiB usable",
        host_mib,
        keep,
        need.card,
        room,
    )
    branches = 1 if cfg is False else 2
    entries = branches * pipe.transformer.config.num_layers
    stores = tuple(
        Store(max(0, r - need.card) << 20, entries) if spill else None
        for r, spill in zip(rooms, spills)
    )
    pipe.transformer.__dict__[_ACTIVE_ATTR] = stores[0] if stack is None else stores
    if stack is not None:
        stack.__dict__[_ACTIVE_ATTR] = stores

    def undo() -> None:
        end_render(pipe)
        pipe.transformer.__dict__.pop(_ACTIVE_ATTR, None)
        if stack is not None:
            stack.__dict__.pop(_ACTIVE_ATTR, None)
        # torch keeps the page-locked chunks for the next edit (locking them again takes seconds) until the unload,
        # unless that leaves the computer short
        if (dm._available_system_memory_mib() or 0) < host_mib + _HOST_RESERVE_MIB:
            from .diffusion_cuda_graph import release_when_capture_idle
            release_when_capture_idle(dm.release_pinned_host_memory)

    admitted = dm.ImageActivationVerdict(
        dm.ACTIVATION_TILE,
        needed_mib = verdict.needed_mib,
        tiled_needed_mib = need.card,
        budget_mib = verdict.budget_mib,
    )
    return admitted, undo
