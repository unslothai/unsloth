# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""torch rounds each per-tensor pin up to a power of two, so weights are packed into slabs."""

from __future__ import annotations

import contextlib
import os
from typing import Any, Callable, Iterator, Optional

from .diffusion_load_stop import raise_if_load_stopped

PIN_ARENA_ENV = "UNSLOTH_DIFFUSION_PIN_ARENA"
DEFAULT_SLAB_BYTES = 1 << 30
_ALIGN = 512


def pin_arena_enabled() -> bool:
    return str(os.environ.get(PIN_ARENA_ENV, "1")).strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def _alloc_slab(nbytes: int) -> Any:
    import torch

    from .diffusion_memory import registered_pinned_empty

    slab = registered_pinned_empty(nbytes)
    if slab is not None:
        return slab
    return torch.empty(nbytes, dtype = torch.uint8, pin_memory = True)


def _alloc_exact(nbytes: int) -> Any:
    """Registered memory is page granular; torch's pinned allocator would round it."""
    from .diffusion_memory import registered_pinned_empty
    return registered_pinned_empty(nbytes)


EXACT_SLAB_BYTES = 256 << 20


def exact_slabs(sizes: Any, cap: Optional[int] = None) -> list[int]:
    cap = EXACT_SLAB_BYTES if cap is None else int(cap)
    slabs: list[int] = []
    used = 0
    for n in sizes:
        n = int(n)
        if n <= 0:
            continue
        start = (used + _ALIGN - 1) // _ALIGN * _ALIGN
        if used and start + n <= cap:
            used = start + n
            continue
        if used:
            slabs.append(used)
        used = n
    if used:
        slabs.append(used)
    return slabs


def _pow2_ceil(n: int) -> int:
    return 1 << max(0, (int(n) - 1).bit_length())


def _slab_size(nbytes: int, slab_bytes: int, remaining: Optional[int]) -> int:
    size = slab_bytes
    if remaining is not None and remaining < slab_bytes:
        size = 1 << (max(int(remaining), 1).bit_length() - 1)
    return max(size, _pow2_ceil(nbytes))


def _first_fit(
    entries: list[list[Any]], nbytes: int, capacity: Callable[[Any], int]
) -> Optional[tuple[int, int]]:
    for index, entry in enumerate(entries):
        start = (entry[1] + _ALIGN - 1) // _ALIGN * _ALIGN
        if start + nbytes <= capacity(entry[0]):
            entry[1] = start + nbytes
            return index, start
    return None


def slabs_reserved_bytes(sizes: Any, slab_bytes: int = DEFAULT_SLAB_BYTES) -> int:
    """Must mirror how ``PinnedArena`` packs ``sizes`` in this order."""
    sizes = [int(n) for n in sizes if int(n) > 0]
    slab_bytes = _pow2_ceil(slab_bytes)
    left = sum(sizes)
    slabs: list[list[int]] = []  # [capacity, used]
    for nbytes in sizes:
        if _first_fit(slabs, nbytes, int) is None:
            slabs.append([_slab_size(nbytes, slab_bytes, max(nbytes, left)), nbytes])
        left -= nbytes
    return sum(cap for cap, _ in slabs)


# The stock pin takes a weight on the card through pageable memory first.
_SLAB_DEVICES = ("cpu", "cuda")


def _packable(tensor: Any, devices: tuple = ("cpu",)) -> bool:
    return (
        tensor.device.type in devices
        and tensor.is_contiguous()
        and tensor.numel() > 0
        and not tensor.dtype.is_complex
    )


class PinnedArena:
    """Views keep their slab alive: dropping the last one returns it to torch's host cache."""

    def __init__(
        self,
        slab_bytes: int = DEFAULT_SLAB_BYTES,
        expected_bytes: Optional[int] = None,
        exact_slabs: Optional[list[int]] = None,
    ) -> None:
        self.slab_bytes = _pow2_ceil(slab_bytes)
        self.expected_bytes = expected_bytes
        self.exact_slabs = list(exact_slabs or ())
        self._slabs: list[list[Any]] = []  # [slab tensor, used bytes]
        self.payload_bytes = 0

    @property
    def reserved_bytes(self) -> int:
        return sum(int(s.numel()) for s, _ in self._slabs)

    def _take(self, nbytes: int) -> Any:
        hit = _first_fit(self._slabs, nbytes, lambda slab: int(slab.numel()))
        if hit is not None:
            slab, start = self._slabs[hit[0]][0], hit[1]
            return slab[start : start + nbytes]
        if self.exact_slabs and nbytes <= self.exact_slabs[0]:
            slab = _alloc_exact(self.exact_slabs.pop(0))
            if slab is None:
                self.exact_slabs = []  # no registered memory: power-of-two slabs from here
            else:
                self._slabs.append([slab, nbytes])
                return slab[:nbytes]
        remaining = (
            None
            if self.expected_bytes is None
            else max(nbytes, self.expected_bytes - self.payload_bytes)
        )
        slab = _alloc_slab(_slab_size(nbytes, self.slab_bytes, remaining))
        self._slabs.append([slab, nbytes])
        return slab[:nbytes]

    def empty(self, nbytes: int) -> Any:
        room = self._take(int(nbytes))
        self.payload_bytes += int(nbytes)
        return room

    def growth(self, nbytes: int) -> int:
        entries = [list(entry) for entry in self._slabs]
        if _first_fit(entries, int(nbytes), lambda slab: int(slab.numel())) is not None:
            return 0
        return _slab_size(int(nbytes), self.slab_bytes, None)

    def give_back(self, room: Any) -> None:
        """``room`` must come from ``empty`` and be unused."""
        self._slabs.insert(0, [room, 0])
        self.payload_bytes -= int(room.numel())

    @property
    def has_returned_room(self) -> bool:
        return any(used == 0 for _slab, used in self._slabs)

    def pin_plain(self, tensor: Any) -> Any:
        if not _packable(tensor, _SLAB_DEVICES):
            return tensor.detach().cpu().pin_memory()
        nbytes = tensor.numel() * tensor.element_size()
        dst = self._take(nbytes).view(tensor.dtype).view(tensor.shape)
        dst.copy_(tensor.detach())
        self.payload_bytes += nbytes
        if tensor.device.type == "cpu":
            from .diffusion_prequant_cache import adopt_pinned
            adopt_pinned(tensor, dst)
        return dst

    def pin(self, tensor: Any) -> Any:
        """Wrapper subclasses are rebuilt from pinned inner tensors, as its pin_memory() does."""
        from torch.utils._python_dispatch import is_traceable_wrapper_subclass

        if is_traceable_wrapper_subclass(tensor):
            names, ctx = tensor.__tensor_flatten__()
            inner = {name: self.pin(getattr(tensor, name)) for name in names}
            return type(tensor).__tensor_unflatten__(inner, ctx, tensor.size(), tensor.stride())
        return self.pin_plain(tensor)


def _plain_leaves(tensor: Any, depth: int = 0) -> list:
    from torch.utils._python_dispatch import is_traceable_wrapper_subclass
    if depth < 4 and is_traceable_wrapper_subclass(tensor):
        names, _ = tensor.__tensor_flatten__()
        return [leaf for name in names for leaf in _plain_leaves(getattr(tensor, name), depth + 1)]
    return [tensor]


def packable_bytes(tensors: Any) -> int:
    return sum(
        int(leaf.numel()) * int(leaf.element_size())
        for tensor in tensors
        for leaf in _plain_leaves(tensor)
        if _packable(leaf, _SLAB_DEVICES)
    )


def arena_reserved_bytes(tensors: Any, slab_bytes: int = DEFAULT_SLAB_BYTES) -> int:
    """pin_memory() tensors are priced at power-of-two rounding."""
    sizes: list[int] = []
    loose = 0
    for tensor in tensors:
        for leaf in _plain_leaves(tensor):
            nbytes = int(leaf.numel()) * int(leaf.element_size())
            if nbytes <= 0:
                continue
            if not _packable(leaf, _SLAB_DEVICES):
                loose += _pow2_ceil(nbytes)
                continue
            sizes.append(nbytes)
    return loose + slabs_reserved_bytes(sizes, slab_bytes)


def _repoint(param: Any, pinned: Any) -> None:
    from torch.utils._python_dispatch import is_traceable_wrapper_subclass
    if is_traceable_wrapper_subclass(param):
        names, _ = pinned.__tensor_flatten__()
        for name in names:
            setattr(param, name, getattr(pinned, name))
    else:
        param.data = pinned


@contextlib.contextmanager
def pinned_arena_for_group_offload(
    *,
    enabled: Optional[bool] = None,
    slab_bytes: int = DEFAULT_SLAB_BYTES,
    expected_bytes: Optional[int] = None,
) -> Iterator[Optional[PinnedArena]]:
    if enabled is None:
        enabled = pin_arena_enabled()
    if not enabled:
        yield None
        return
    try:
        from diffusers.hooks import group_offloading as go
    except Exception:  # no group offloading in this diffusers
        yield None
        return
    group_cls = getattr(go, "ModuleGroup", None)
    original = group_cls.__dict__.get("_to_cpu") if group_cls is not None else None
    if original is None:
        yield None
        return
    arena = PinnedArena(slab_bytes, expected_bytes)

    def _to_cpu(tensor: Any, low_cpu_mem_usage: bool) -> Any:
        if (
            low_cpu_mem_usage
            or getattr(tensor, "device", None) is None
            or tensor.device.type not in _SLAB_DEVICES
        ):
            return original.__func__(tensor, low_cpu_mem_usage)
        raise_if_load_stopped()  # outside the try: a cancelled load must not take the stock pin instead
        try:
            pinned = arena.pin(tensor)
        except Exception:  # any surprise keeps the stock per-tensor pin
            try:
                return original.__func__(tensor, low_cpu_mem_usage)
            except RuntimeError as exc:
                from .diffusion_memory import pin_refused
                if not pin_refused(exc):
                    raise
                return original.__func__(tensor, True)
        if tensor.device.type != "cpu":
            return pinned  # stays on the card until its group is offloaded
        try:
            _repoint(tensor, pinned)
        except Exception:  # the stock path re-points at the first offload anyway
            pass
        return pinned

    from .diffusion_memory import wsl2_pin_headroom

    group_cls._to_cpu = staticmethod(_to_cpu)
    try:
        with wsl2_pin_headroom():
            yield arena
    finally:
        group_cls._to_cpu = original
