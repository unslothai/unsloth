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
# torch rounds page-locked blocks to powers of two: a chunk is this size or up to 8 times it, whichever wastes least.
_CHUNK_BYTES = 512 << 20
_CHUNK_DOUBLINGS = 3
# entry -> its ``Store``; not an attribute: a second card's mirror copies every attribute of an entry
_STORES: Any = weakref.WeakKeyDictionary()


class Need(NamedTuple):
    """MiB of one edit without margin, the denoiser's weights not included."""

    on_card: int  # with the store on the card
    card: int  # with the store in system memory
    host: int
    tensor_bytes: int


class Store:
    """System memory for one edit's keys and values, page-locked where that helps. A chunk lives as long as an entry
    in it. ``keep_bytes`` of the entries stay on the card, spread evenly; ``tensor_bytes``: the largest K or V."""

    def __init__(
        self,
        keep_bytes: int = 0,
        entries: int = 0,
        tensor_bytes: int = 0,
    ) -> None:
        self.chunk: Any = None
        self.used = 0
        self.tensor_bytes = tensor_bytes
        self.plan: Optional[list] = None
        self.copied = self.taken = 0
        self.budget: float = math.inf
        self.stale = False  # the last attempt's chunks may have other sizes: give them back first
        self.released = self.refused = False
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

    def chunks(self) -> list:
        return _chunks(self.tensor_bytes, self._tensors()) if self.tensor_bytes else []

    def _tensors(self) -> int:
        kept = min(self.keep_bytes // (2 * self.tensor_bytes), self.entries)
        return 2 * (self.entries - kept)

    def end_render(self) -> None:
        self.stored, self.kept = 0, False
        self.copied = self.taken = 0
        self.stale, self.refused = self.stale or self.refused, False
        # the next render takes the same sizes, which torch has kept
        self.chunk = self.plan = None
        self.ahead.close()

    def copy(self, tensor: Any) -> Any:
        size = tensor.numel() * tensor.element_size()
        if self.chunk is None or self.used + size > self.chunk.numel():
            if self.plan is None:
                self.plan = self.chunks()
                if self.stale:
                    self._release()
            planned = self.plan.pop(0) if self.plan else _CHUNK_BYTES
            self.chunk, self.used = self._new_chunk(max(size, planned), tensor.device, size), 0
            self.taken += self.chunk.numel()
        out = self.chunk[self.used : self.used + size].view(tensor.dtype).view(tensor.shape)
        self.used += -(-size // 64) * 64
        self.copied += 1
        return out.copy_(tensor)

    def _release(self) -> None:
        from .diffusion_cuda_graph import release_when_capture_idle
        from .diffusion_memory import release_pinned_host_memory

        self.stale = False
        release_when_capture_idle(release_pinned_host_memory)

    def _new_chunk(self, size: int, device: Any, needed: int) -> Any:
        """``size`` bytes, page-locked; if refused (Windows locks half the RAM): smaller chunks, then plain memory."""
        import torch

        from .host_pinning import host_pinning_allowed

        if not (torch.cuda.is_available() and host_pinning_allowed(device)):
            return torch.empty(size, dtype = torch.uint8)
        while True:
            try:
                return torch.empty(size, dtype = torch.uint8, pin_memory = True)
            except Exception:  # noqa: BLE001
                self.refused = True
            if not self.released:  # once per edit
                self.released = True
                self._release()
                continue
            smaller = self._smaller_plan(size // 2, needed)
            if not smaller:
                return torch.empty(size, dtype = torch.uint8)
            size, *self.plan = smaller

    def _smaller_plan(self, largest: int, needed: int) -> list:
        if largest < max(needed, self.tensor_bytes, _CHUNK_BYTES) or not self.tensor_bytes:
            return []
        plan = _chunks(self.tensor_bytes, self._tensors() - self.copied, largest)
        return plan if self.taken + sum(plan) <= self.budget else []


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


def _chunks(
    tensor_bytes: int,
    count: int,
    largest: float = math.inf,
) -> list:
    size, out = -(-int(tensor_bytes) // 64) * 64, []
    sizes = [_CHUNK_BYTES << i for i in range(_CHUNK_DOUBLINGS + 1)]
    sizes = [s for s in sizes if size <= s <= largest] or [1 << (size - 1).bit_length()]
    while count > 0:
        chunk = min(sizes, key = lambda s: (s / min(count, s // size), s))
        out.append(chunk)
        count -= chunk // size
    return out


def _picture_tokens(size: tuple, resolution: int) -> int:
    """Tokens of one input picture after the pipeline's own resize (its ``calculate_dimensions``)."""
    ratio = size[0] / size[1]
    width = math.sqrt(resolution * resolution * ratio)
    return 4 * (round(width / 32) * round(width / ratio / 32))


def prefix_tokens(pipe: Any, prompts: list, pictures: list, resolution: int) -> Optional[int]:
    try:
        return _prefix_tokens(pipe, prompts, pictures, resolution)
    except Exception:  # noqa: BLE001 - not the published tokenizer or template
        return None


def _prefix_tokens(pipe: Any, prompts: list, pictures: list, resolution: int) -> Optional[int]:
    marks = "<image{}><|vision_start|><|image_pad|><|vision_end|>"
    template = getattr(pipe, "prompt_template_ti2i", None)
    tokenizer = getattr(getattr(pipe, "processor", None), "tokenizer", None)
    dropped = getattr(pipe, "_drop_idx", None)
    if not isinstance(template, str) or marks.format(1) not in template or not callable(tokenizer):
        return None
    if not isinstance(dropped, int):
        return None
    every = " ".join(marks.format(i + 1) for i in range(len(pictures)))
    template = template.replace(marks.format(1), every)
    text = max(len(tokenizer(template.format(p or " "))["input_ids"]) for p in set(prompts))
    # one placeholder per picture is counted as text and replaced by the picture's tokens
    return text - dropped - len(pictures) + sum(_picture_tokens(s, resolution) for s in pictures)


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
    stores = _stores(pipe)
    if not any(store.kept for store in stores):
        return False
    budget = sum(store.budget for store in stores)
    if sum(sum(_chunks(store.tensor_bytes, 2 * store.entries)) for store in stores) > budget:
        return False
    for store in stores:
        store.keep_bytes = 0
        store.end_render()
        store.stale = True  # its chunks may have other sizes than those of the whole store
    _share_budget(stores, budget)
    return True


def _share_budget(stores: list, budget: float) -> None:
    """Two cards' stores take the same system memory: each gets its own chunks and an even part of the rest."""
    takes = [sum(store.chunks()) for store in stores]
    for store, own in zip(stores, takes):
        store.budget = own + (budget - sum(takes)) / len(stores)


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


def cards_memory(pipe: Any, memory: Any) -> tuple:
    """What ``admit`` reads: the card's memory, and the second card's where each runs half of every block."""
    try:
        stack = _two_card_stack(pipe)
        others = [] if stack is None else stack._devices[1:]
        return (memory, *(_other_card_memory(d, memory) for d in others))
    except Exception:  # noqa: BLE001 - ``admit`` then keeps the check's own answer
        return (memory,)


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
    stored_tokens: Optional[int] = None,
    cards: int = 1,
) -> Need:
    """What each card needs; ``cards`` = 2 where each runs half of every block and so stores half of the K/V.
    ``stored_tokens``: ``prefix_tokens`` of the longer guidance branch; None: the pictures and 5% for the prompt."""
    from .diffusion_memory import _prefix_kv_bytes_per_token, _reference_pixels_per_token

    mp = 1024 * 1024
    tokens = reference_pixels / _reference_pixels_per_token(pipe)
    per_token = _prefix_kv_bytes_per_token(pipe, itemsize) / cards
    stored = tokens * per_token / mp
    activations = (
        _OUTPUT_MIB_PER_MP * width * height + _PICTURE_MIB_PER_MP * reference_pixels
    ) / mp
    activations *= itemsize / 2
    # the running block's share per branch, and the next one's while it is copied (``Ahead`` needs two in all)
    layers = pipe.transformer.config.num_layers
    shares = (branches + 1) * stored / layers
    tensor_bytes = math.ceil((stored_tokens or 1.05 * tokens) * per_token / (2 * layers))
    return Need(
        int(activations + branches * stored),
        int(activations + shares),
        sum(_chunks(tensor_bytes, 2 * layers * branches)) >> 20,
        tensor_bytes,
    )


def admit(
    pipe: Any,
    guard_kwargs: dict,
    *,
    reference_pixels: int,
    cfg: Optional[bool],
    itemsize: int = 2,
    prompts: list,
    pictures: list,
    resolution: int,
    logger: Any,
) -> tuple[Any, Optional[Callable[[], None]]]:
    """``(verdict, undo)`` for an edit that the card can only run with the store in system memory: the request check
    refuses it, or lets it in although the measured need is higher (it counts a guided edit's store once, and nothing
    beyond a plain picture's plan on 8 GB). ``(None, None)`` leaves the check's own answer."""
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
        branches = 1 if cfg is False else 2
        need = need_mib(
            pipe,
            width = int(guard_kwargs["width"]),
            height = int(guard_kwargs["height"]),
            reference_pixels = reference_pixels,
            branches = branches,
            itemsize = itemsize,
            stored_tokens = prefix_tokens(pipe, prompts, pictures, resolution),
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
        keep = max(0, room - need.card)
        entries = branches * pipe.transformer.config.num_layers
        stores = tuple(
            Store(max(0, r - need.card) << 20, entries, need.tensor_bytes)
            if stack is None or need.on_card > r
            else None
            for r in rooms
        )
        spilled = [store for store in stores if store is not None]
        host_mib = sum(sum(store.chunks()) for store in spilled) >> 20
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
    _share_budget(spilled, (free_host - _HOST_RESERVE_MIB) << 20)
    logger.info(
        "diffusion.host_prefix: the input pictures' keys and values take ~%d MiB of system memory for this edit, up "
        "to %d MiB of them stay on the card; ~%d MiB needed on the card, %d MiB usable",
        host_mib,
        keep,
        need.card,
        room,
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
