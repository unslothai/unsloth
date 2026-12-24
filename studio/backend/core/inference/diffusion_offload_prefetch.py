# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Event-fenced prefetch of streamed offload groups, no host sync; a freed block is reused only
after the compute that read it; bytes in flight never pass window; carry held off under slot
ring, step graph or capture"""

from __future__ import annotations

import os
import sys
import threading
import weakref
from collections import deque
from contextlib import contextmanager
from typing import Any, Iterator, Optional, Sequence

ASYNC_PREFETCH_ENV = "UNSLOTH_DIFFUSION_ASYNC_PREFETCH"
PREFETCH_DEPTH_ENV = "UNSLOTH_DIFFUSION_PREFETCH_DEPTH"
CROSS_FORWARD_ENV = "UNSLOTH_DIFFUSION_PREFETCH_CROSS_FORWARD"
# "0": pins always count on top of the host copies they replace
PIN_REPLACES_HOST_ENV = "UNSLOTH_DIFFUSION_PIN_REPLACES_HOST"
# "0": a streamed list's first forward records its order instead of prefetching in list order
SEED_LIST_ORDER_ENV = "UNSLOTH_DIFFUSION_SEED_LIST_ORDER"
# "0": a block_level streamed module's first forward records its order instead of prefetching in block order
SEED_GROUP_ORDER_ENV = "UNSLOTH_DIFFUSION_SEED_GROUP_ORDER"
# "0": checkpoint pages a streamed member's pinned copies replaced stay mapped until their tensors die
PIN_RELEASE_MAPPED_ENV = "UNSLOTH_DIFFUSION_PIN_RELEASE_MAPPED"
# "0": a background pin leaves the checkpoint pages it copied in the page cache; "1": drops them on any Linux host
PIN_DROP_PAGES_ENV = "UNSLOTH_DIFFUSION_PIN_DROP_PAGES"
# Groups carried while the last streamed block still runs (see GroupPrefetcher._carry).
TAIL_CARRY_GROUPS = 1
DEFAULT_PREFETCH_DEPTH = 2
MAX_PREFETCH_DEPTH = 8
PREFETCHER_ATTR = "_unsloth_group_prefetcher"
_BG_PIN_ATTR = "_unsloth_background_pin"


# Bumped on any denoiser placement change; CUDA graphs recorded under an older epoch are dropped.
_PLACEMENT_EPOCH = [0]


def bump_placement_epoch() -> None:
    _PLACEMENT_EPOCH[0] += 1


def placement_epoch() -> int:
    return _PLACEMENT_EPOCH[0]


def async_prefetch_enabled() -> bool:
    return (os.environ.get(ASYNC_PREFETCH_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def cross_forward_enabled() -> bool:
    return (os.environ.get(CROSS_FORWARD_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def pin_replaces_host_enabled() -> bool:
    return (os.environ.get(PIN_REPLACES_HOST_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def pin_release_mapped_enabled() -> bool:
    return (os.environ.get(PIN_RELEASE_MAPPED_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def pin_release_mapped_needed(
    need: int,
    budget_mib: Optional[int],
    reserve_bytes: int = 0,
) -> bool:
    """Release only where the host could not also hold the mapped source beside ``need`` pinned bytes: unmapping
    costs the load ~2% (page table teardown beside the pin copies), and on a host with room the kernel never needs
    those pages back. Unknown budget releases; ``UNSLOTH_DIFFUSION_PIN_RELEASE_MAPPED=1`` always releases."""
    if (os.environ.get(PIN_RELEASE_MAPPED_ENV) or "").strip().lower() in (
        "1",
        "on",
        "true",
        "yes",
        "force",
    ):
        return True
    if budget_mib is None:
        return True
    room = (int(budget_mib) << 20) - int(reserve_bytes) - int(need)
    return room < int(need)


def _cpu_leaves(module: Any) -> list:
    """Views of the pageable host tensors of ``module`` a pin copies (inner tensors of wrapper subclasses): detached,
    so they still name the old storage after a pin repoints the parameter."""
    from .diffusion_pinned_arena import _plain_leaves

    out = []
    for tensor in list(module.parameters()) + list(module.buffers()):
        for leaf in _plain_leaves(tensor):
            if leaf.device.type == "cpu" and not leaf.is_pinned():
                out.append(leaf.detach())
    return out


class _MappedSourceReleaser:
    """Unmaps, off the load thread, the clean checkpoint pages behind sources a pinned member no longer points at.

    The caller only reads /proc/self/maps once and filters each member's sources to file-backed ones the module dropped;
    one worker thread reads /proc/self/smaps (once, on the first file-backed source) and runs the madvise calls while the
    next members pin. ``finish()`` waits for it and returns the bytes released."""

    def __init__(self, files: list):
        import bisect

        self._bisect = bisect.bisect_right
        self._files = files
        self._starts = [m[0] for m in files]
        self._pool = None
        self._futures: list = []
        self._release: Any = None

    def _file_backed(self, src: Any) -> bool:
        ptr = int(src.data_ptr())
        i = self._bisect(self._starts, ptr) - 1
        return i >= 0 and ptr + int(src.numel()) * int(src.element_size()) <= self._files[i][1]

    def _work(self, sources: list) -> int:
        if self._release is None:
            from .video_minimax_h3_te import _clean_file_mappings, _mapped_page_release
            clean = _clean_file_mappings()
            self._release = (_mapped_page_release(clean) if clean else None) or False
        if self._release is False:
            return 0
        freed = 0
        for src in sources:
            try:
                freed += int(self._release(src) or 0)
            except Exception:  # noqa: BLE001 - accounting only
                pass
        return freed

    def __call__(self, module: Any, sources: Sequence[Any]) -> None:
        try:
            live = {int(leaf.data_ptr()) for leaf in _cpu_leaves(module)}
            dropped = [s for s in sources if int(s.data_ptr()) not in live and self._file_backed(s)]
        except Exception:  # noqa: BLE001 - nothing released is the old behaviour
            return
        if not dropped:
            return
        if self._pool is None:
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(1, thread_name_prefix = "unsloth-pin-release")
        self._futures.append(self._pool.submit(self._work, dropped))

    def finish(self) -> int:
        freed = 0
        for future in self._futures:
            try:
                freed += int(future.result() or 0)
            except Exception:  # noqa: BLE001
                pass
        self._futures.clear()
        if self._pool is not None:
            self._pool.shutdown(wait = True)
            self._pool = None
        return freed


def mapped_source_releaser() -> Optional[_MappedSourceReleaser]:
    """A ``_MappedSourceReleaser``, or None (off, not Linux, no file mapping).

    A pin copies each weight out of its safetensors mmap view, and the views stay mapped while anything still holds
    them, so pins plus the hot mapped source peak at twice the pinned bytes under a memory limit (MiniMax-H3-Image on a
    50.7 GiB container: 31.4 GiB pinned beside 17.2 GiB still mapped, then 2 GiB swapped). MADV_DONTNEED on a clean file
    mapping only drops the page table entries: a later read faults the same bytes back from the file."""
    import sys

    if not pin_release_mapped_enabled() or not sys.platform.startswith("linux"):
        return None
    try:
        from .video_minimax_h3_te import _file_mappings
        files = _file_mappings()
    except Exception:  # noqa: BLE001 - nothing released is the old behaviour
        return None
    return _MappedSourceReleaser(files) if files else None


def pin_drop_pages_wanted(need: int, budget_mib: Optional[int]) -> bool:
    """Whether a pin of ``need`` bytes drops its copied checkpoint pages: by default only where the cache can't hold the unread sources beside the pins."""
    import sys

    raw = (os.environ.get(PIN_DROP_PAGES_ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return False
    if not sys.platform.startswith("linux") or not hasattr(os, "posix_fadvise"):
        return False
    if raw in ("1", "on", "true", "yes", "force"):
        return True
    if budget_mib is None or int(need) <= 0:
        return False
    return (int(budget_mib) << 20) - int(need) < int(need)


class _SourcePageDropper:
    """Unmaps (MADV_DONTNEED) then drops (POSIX_FADV_DONTNEED) copied sources' pages on a clean file mapping, rounded
    inward to the run of byte-contiguous copied tensors, so a page holding an uncopied byte stays (neither its
    neighbour's read nor a copy-on-write page written after the smaps snapshot is lost); a folio straddling two copied
    tensors leaves once both are copied."""

    _FOLIO_SLACK = 2 << 20

    def __init__(self, mappings: list, madvise: Any, page: int):
        import bisect

        self._bisect = bisect.bisect_right
        self._mappings = mappings
        self._starts = [m[0] for m in mappings]
        self._madvise = madvise
        self._page = page
        self._dropped: dict = {}
        self._fds: dict = {}
        self.advised = 0

    def _fd(self, path: str) -> Optional[int]:
        fd = self._fds.get(path)
        if fd is None:
            try:
                fd = os.open(path, os.O_RDONLY)
            except OSError:
                return None
            self._fds[path] = fd
        return fd

    def __call__(self, sources: Sequence[Any]) -> int:
        page = self._page
        spans: dict = {}
        for src in sources:
            try:
                # a strided view's [ptr, ptr + nbytes) holds bytes of uncopied siblings
                if not src.is_contiguous():
                    continue
                ptr = int(src.data_ptr())
                end = ptr + int(src.numel()) * int(src.element_size())
            except Exception:  # noqa: BLE001
                continue
            i = self._bisect(self._starts, ptr) - 1
            if i < 0 or end > self._mappings[i][1] or end <= ptr:
                continue
            spans.setdefault(i, []).append((ptr, end))
        advised = 0
        for i, ranges in spans.items():
            start, map_end, offset, path = self._mappings[i]
            old = self._dropped.get(i, [])
            # a tied source copied for a second group was already dropped: neither advised nor counted again
            new = [r for r in ranges if not _span_covers(old, r)]
            if not new:
                continue
            # runs of byte-contiguous copied tensors: only a page wholly inside one holds no uncopied byte
            merged = _merge_spans(old + new)
            self._dropped[i] = merged
            fd = self._fd(path)
            if fd is None:
                continue
            for lo, hi in _merge_spans(new):
                run = merged[self._bisect([r[0] for r in merged], lo) - 1]
                a = max(-(-run[0] // page) * page, lo // page * page - self._FOLIO_SLACK)
                b = min(run[1] // page * page, -(-hi // page) * page + self._FOLIO_SLACK, map_end)
                if b <= a or self._madvise(a, b - a) != 0:
                    continue
                try:
                    os.posix_fadvise(fd, offset + a - start, b - a, os.POSIX_FADV_DONTNEED)
                    advised += max(0, hi // page * page - -(-lo // page) * page)
                except OSError:
                    pass
        self.advised += advised
        return advised

    def close(self) -> None:
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()


def _merge_spans(spans: list) -> list:
    out: list = []
    for lo, hi in sorted(spans):
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def _span_covers(spans: list, span: tuple) -> bool:
    import bisect
    k = bisect.bisect_right(spans, (span[0], float("inf"))) - 1
    return k >= 0 and spans[k][0] <= span[0] and span[1] <= spans[k][1]


def source_page_dropper() -> Optional[_SourcePageDropper]:
    import sys

    if not sys.platform.startswith("linux") or not hasattr(os, "posix_fadvise"):
        return None
    try:
        import ctypes
        import ctypes.util
        import mmap as _mmap

        from .video_minimax_h3_te import _MADV_DONTNEED, _clean_file_mappings

        mappings = _clean_file_mappings()
        if not mappings:
            return None
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno = True)
        madvise = libc.madvise
        madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        madvise.restype = ctypes.c_int
    except Exception:  # noqa: BLE001
        return None
    return _SourcePageDropper(
        mappings, lambda lo, n: madvise(lo, n, _MADV_DONTNEED), _mmap.PAGESIZE
    )


def seed_list_order_enabled() -> bool:
    return (os.environ.get(SEED_LIST_ORDER_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def seed_group_order_enabled() -> bool:
    return (os.environ.get(SEED_GROUP_ORDER_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


# Per thread: the prefetcher whose forward began last (detects interleaved prefetchers).
_LAST_BEGUN = threading.local()


def prefetch_depth() -> int:
    raw = (os.environ.get(PREFETCH_DEPTH_ENV) or "").strip()
    try:
        depth = int(raw) if raw else DEFAULT_PREFETCH_DEPTH
    except ValueError:
        depth = DEFAULT_PREFETCH_DEPTH
    return max(1, min(MAX_PREFETCH_DEPTH, depth))


def prefetch_depth_override() -> Optional[int]:
    """The depth ``UNSLOTH_DIFFUSION_PREFETCH_DEPTH`` pins (clamped), or None when unset or unparsable."""
    raw = (os.environ.get(PREFETCH_DEPTH_ENV) or "").strip()
    if not raw:
        return None
    try:
        return max(1, min(MAX_PREFETCH_DEPTH, int(raw)))
    except ValueError:
        return None


def tight_prefetch_depth(
    *,
    available_mib: int,
    required_mib: int,
    largest_group_mib: int,
    planned_depth: Optional[int] = None,
) -> int:
    """Groups to copy ahead for one request. ``required_mib`` is the request's admission need with ONE group copied
    ahead (the placement floor prices the running group plus one, diffusers' own footprint); every further group of
    depth adds ``largest_group_mib`` in flight. The deepest depth up to ``planned_depth`` (default ``prefetch_depth``)
    whose need fits ``available_mib``; 1 when even that does not (memory-tight: the budget cannot hold a second group
    ahead beside the plan's margin). An ``UNSLOTH_DIFFUSION_PREFETCH_DEPTH`` override always wins."""
    override = prefetch_depth_override()
    if override is not None:
        return override
    planned = max(1, int(planned_depth if planned_depth is not None else prefetch_depth()))
    largest = max(0, int(largest_group_mib))
    if largest <= 0:
        return planned
    for depth in range(planned, 1, -1):
        if int(required_mib) + (depth - 1) * largest <= int(available_mib):
            return depth
    return 1


def module_prefetchers(module: Any) -> list:
    """The ``GroupPrefetcher`` objects driving ``module``'s offload groups (installed or block-streamer), once each."""
    found: dict = {}
    pf = getattr(module, PREFETCHER_ATTR, None) if module is not None else None
    if pf is not None:
        found[id(pf)] = pf
    try:
        from .diffusion_memory import _offload_groups
        groups = _offload_groups(module) if module is not None else []
    except Exception:  # noqa: BLE001 - not group-offloaded
        groups = []
    for group in groups or ():
        pf = getattr(group, "_unsloth_prefetcher", None)
        if pf is not None:
            found[id(pf)] = pf
    return list(found.values())


def streamed_group_mib(prefetchers: Sequence[Any]) -> int:
    """MiB of the largest group the prefetchers still stream (resident groups never fill the window)."""
    largest = 0
    for pf in prefetchers:
        for group in getattr(pf, "groups", ()) or ():
            if getattr(group, "_unsloth_resident", False):
                continue
            largest = max(largest, int(getattr(pf, "nbytes", {}).get(id(group), 0)))
    return -(-largest // (1 << 20))


def set_request_prefetch_depth(prefetchers: Sequence[Any], depth: int) -> int:
    """Run the next forwards ``depth`` groups ahead (never deeper than each prefetcher was built for), the window
    shrunk by the groups dropped; restores the built depth when ``depth`` reaches it. A prefetcher replaying through
    fixed slots (CUDA graphs) keeps its ring. Returns how many prefetchers changed."""
    changed = 0
    for pf in prefetchers:
        if getattr(pf, "slot_of", None):
            continue
        base_depth = int(getattr(pf, "_unsloth_base_depth", pf.depth))
        base_window = int(getattr(pf, "_unsloth_base_window", pf.window))
        pf._unsloth_base_depth = base_depth
        pf._unsloth_base_window = base_window
        new = max(1, min(int(depth), base_depth))
        largest = max(pf.nbytes.values()) if getattr(pf, "nbytes", None) else 0
        window = max(largest, base_window - (base_depth - new) * largest)
        if new != pf.depth or window != pf.window:
            pf.depth = new
            pf.window = window
            changed += 1
    return changed


def _go() -> Any:
    from diffusers.hooks import group_offloading as go
    return go


def _group_tensors(group: Any) -> list:
    """The tensors diffusers' stream onload moves, in its order (module params, module buffers, then the group's)."""
    out: list = []
    seen: set = set()
    for module in getattr(group, "modules", None) or ():
        for t in module.parameters():
            if id(t) not in seen:
                seen.add(id(t))
                out.append(t)
        for t in module.buffers():
            if id(t) not in seen:
                seen.add(id(t))
                out.append(t)
    for t in list(getattr(group, "parameters", None) or ()) + list(
        getattr(group, "buffers", None) or ()
    ):
        if id(t) not in seen:
            seen.add(id(t))
            out.append(t)
    return out


_GENERIC_TO_COPY_DROPS_NON_BLOCKING: dict = {}


def _generic_to_copy_drops_non_blocking(cls: Any) -> bool:
    """torchao < 0.18's common ``aten._to_copy`` (every tensor class declaring ``tensor_data_names``, e.g. ``Int8Tensor``)
    moves the inner tensors with ``.to(device)``, dropping ``non_blocking``: one host wait per inner tensor. 0.18 passes
    it through. True only for that generic handler on such a torchao, never for a class with its own ``_to_copy``."""
    hit = _GENERIC_TO_COPY_DROPS_NON_BLOCKING.get(cls)
    if hit is not None:
        return hit
    hit = False
    try:
        import torch
        import torchao

        major, minor = (int(x) for x in str(torchao.__version__).split("+")[0].split(".")[:2])
        if (
            (major, minor) < (0, 18)
            and hasattr(cls, "tensor_data_names")
            and hasattr(cls, "tensor_attribute_names")
        ):
            fn = (
                (getattr(cls, "_ATEN_OP_TABLE", {}) or {})
                .get(cls, {})
                .get(torch.ops.aten._to_copy.default)
            )
            inner = getattr(fn, "__wrapped__", None)
            hit = bool(
                inner is not None
                and getattr(inner, "__module__", "") == "torchao.utils"
                and "_implements_common_tensor_ops" in getattr(inner, "__qualname__", "")
            )
    except Exception:  # noqa: BLE001 - unknown layout: keep the stock to()
        hit = False
    _GENERIC_TO_COPY_DROPS_NON_BLOCKING[cls] = hit
    return hit


@contextmanager
def _normal_tensors() -> Iterator[None]:
    import torch
    with torch.inference_mode(False), torch.no_grad():
        yield


def _generic_to_device(src: Any, device: Any) -> Any:
    """torchao 0.18's common ``_to_copy`` (same constructor call, inner tensors moved with ``non_blocking=True``)."""

    def move(t: Any) -> Any:
        return None if t is None else t.to(device, non_blocking = True)

    tensors = [move(getattr(src, n)) for n in src.tensor_data_names]
    optional = [move(getattr(src, n)) for n in getattr(src, "optional_tensor_data_names", ())]
    attrs = [getattr(src, a) if a != "device" else device for a in src.tensor_attribute_names]
    optional_attrs = [
        getattr(src, a) if a != "device" else device
        for a in getattr(src, "optional_tensor_attribute_names", ())
    ]
    return type(src)(*tensors, *attrs, *optional, *optional_attrs)


def _to_device(src: Any, device: Any) -> Any:
    """``src.to(device, non_blocking=True)``; torchao <= 0.17 int8 payloads (whose ``to`` drops it) are moved directly."""
    if _generic_to_copy_drops_non_blocking(type(src)):
        return _generic_to_device(src, device)
    name = type(src).__name__
    if name == "LinearActivationQuantizedTensor":
        inner = getattr(src, "original_weight_tensor", None)
        if type(inner).__name__ == "AffineQuantizedTensor" and type(
            getattr(inner, "tensor_impl", None)
        ).__name__ == ("PlainAQTTensorImpl"):
            return src._apply_fn_to_data(lambda w: _to_device(w, device))
    elif name == "AffineQuantizedTensor":
        if type(getattr(src, "tensor_impl", None)).__name__ == "PlainAQTTensorImpl":
            return src._apply_fn_to_data(
                lambda impl: impl._apply_fn_to_data(lambda x: x.to(device, non_blocking = True))
            )
    return src.to(device, non_blocking = True)


def _inner(t: Any) -> list:
    try:
        from torch.utils._python_dispatch import is_traceable_wrapper_subclass
        if is_traceable_wrapper_subclass(t):
            names, _ = t.__tensor_flatten__()
            return [(n, getattr(t, n)) for n in names]
    except Exception:  # noqa: BLE001
        pass
    return []


_SLOT_ALIGN = 512


def _plain_leaves(t: Any) -> list:
    """The plain tensors holding ``t``'s data, depth first (a wrapper subclass's inner tensors)."""
    inner = _inner(t)
    if not inner:
        return [t]
    out: list = []
    for _, x in inner:
        out.extend(_plain_leaves(x))
    return out


def _packed_bytes(sources: list) -> Optional[int]:
    """Bytes a group's tensors take packed into one slot (each leaf aligned); None if a leaf cannot be viewed in."""
    total = 0
    for src in sources:
        for leaf in _plain_leaves(src):
            if not leaf.is_contiguous():
                return None
            total = (total + _SLOT_ALIGN - 1) // _SLOT_ALIGN * _SLOT_ALIGN
            total += leaf.numel() * leaf.element_size()
    return total


def _carve(raw: Any, offset: int, like: Any) -> tuple:
    """A view of ``raw`` (uint8) shaped like ``like`` at the next aligned offset; returns (view, end offset)."""
    offset = (offset + _SLOT_ALIGN - 1) // _SLOT_ALIGN * _SLOT_ALIGN
    n = like.numel() * like.element_size()
    view = raw[offset : offset + n].view(like.dtype).view(like.shape)
    return view, offset + n


def _slot_views(raw: Any, sources: list, device: Any) -> list:
    """Device tensors laid out in ``raw`` mirroring ``sources`` (plain views, or wrapper subclasses whose inner
    tensors are views), so a fill is an in-place copy and every fill of this group lands at the same addresses."""
    offset = 0
    views: list = []

    def build(src: Any) -> Any:
        nonlocal offset
        inner = _inner(src)
        if not inner:
            view, offset = _carve(raw, offset, src)
            return view
        wrapper = _to_device(src, device)
        for name, x in inner:
            setattr(wrapper, name, build(x))
        return wrapper

    for src in sources:
        views.append(build(src))
    return views


def _copy_into(dst: Any, src: Any) -> None:
    inner = _inner(dst)
    if inner:
        for name, d in inner:
            _copy_into(d, getattr(src, name))
        return
    dst.copy_(src, non_blocking = True)


def _rewrap(buf: Any) -> Any:
    """A new wrapper around ``buf``'s inner tensors (no copy), for ``swap_tensors`` to consume."""
    names, ctx = buf.__tensor_flatten__()
    return type(buf).__tensor_unflatten__(
        {n: getattr(buf, n) for n in names}, ctx, buf.size(), buf.stride()
    )


def _point_at(t: Any, buf: Any, torchao: bool, swap: Any) -> None:
    """Make parameter / buffer ``t`` read ``buf``'s storage, leaving ``buf`` itself untouched."""
    if not torchao:
        t.data = buf
        return
    inner = _inner(t)
    if (
        inner
        and all(x.device.type == buf.device.type for _, x in _inner(buf))
        and t.device == buf.device
    ):
        for name, _ in _inner(buf):
            setattr(t, name, getattr(buf, name))
        return
    # First time on the device: the wrapper itself must report it, so swap in a fresh wrapper over the slot.
    if swap is not None:
        swap(t, _rewrap(buf))
    else:
        for name, _ in _inner(buf):
            setattr(t, name, getattr(buf, name))


def _detach_from_slot(group: Any, buffers: list) -> None:
    ptrs = set()
    for b in buffers:
        for x in _plain_leaves(b):
            ptrs.add(x.data_ptr())

    def detach(obj: Any) -> None:
        for name, x in _inner(obj):
            if _inner(x):
                detach(x)
            elif x.data_ptr() in ptrs:
                setattr(obj, name, x.clone())

    for t in _group_tensors(group):
        if _inner(t):
            detach(t)
        elif t.data_ptr() in ptrs:
            t.data = t.data.clone()


def _pin_or_pageable(src: Any) -> Any:
    """``src`` in pinned memory, or ``src`` itself where WSL2 refuses to pin more (a slower copy, never a failed one)."""
    if src.is_pinned():
        return src
    try:
        return src.pin_memory()
    except RuntimeError as exc:
        from .diffusion_memory import wsl2_pin_refused
        if not wsl2_pin_refused(exc):
            raise
        return src


def _group_nbytes(group: Any) -> int:
    from .diffusion_memory import _storage_nbytes

    cpu = getattr(group, "cpu_param_dict", None) or {}
    total = 0
    for t in _group_tensors(group):
        total += sum(_storage_nbytes(cpu.get(t, t)))
    return int(total)


def _kept_noop(*_a: Any, **_k: Any) -> None:
    return None


def forward_raised(out: Any) -> bool:
    """For an always-called forward hook: torch calls it with None from its ``except`` block when the forward raised.
    A module that returns None did not raise."""
    return out is None and sys.exc_info()[0] is not None


class GroupPrefetcher:
    """``ready``: group id -> CUDA event of its queued copy (None once waited on); a group is on the device exactly
    while its id is in ``ready``."""

    def __init__(
        self,
        module: Any,
        groups: list,
        device: Any,
        depth: int,
        window_bytes: Optional[int] = None,
    ):
        import torch

        self.module = module
        self.device = torch.device(device)
        self.depth = int(depth)
        self.groups = list(groups)
        self.by_id = {id(g): g for g in self.groups}
        self.nbytes = {id(g): _group_nbytes(g) for g in self.groups}
        largest = max(self.nbytes.values()) if self.nbytes else 0
        self.window = int(window_bytes) if window_bytes else (self.depth + 1) * largest
        self.ready: dict = {}
        self.inflight_bytes = 0
        self.peak_inflight_bytes = 0
        self.staged: deque = deque()
        self.staged_bytes = 0
        self.peak_staged_bytes = 0
        self.order: list = []
        self.seen: list = []
        self.pos = 0
        self.active = False
        self.on_order = False
        self.pending = False
        streams = [g.stream for g in self.groups if getattr(g, "stream", None) is not None]
        self.stream = streams[0] if streams else None
        self.fence_first = False
        # True while diffusion_cuda_graph records a forward; copy stream joins the capture as graph nodes.
        self.capturing = False
        self.stats = {"forwards": 0, "copies": 0, "prefetched": 0, "missed": 0, "dropped": 0}
        self.carried: set = set()
        self.carries = True
        self.armed = False
        self.interleaved = False
        self.graph_hold = False
        # Slot ring (``enable_slots``): group id -> slot index; a streamed group's copy lands in place in that slot,
        # always at the same offsets, so the blocks a CUDA graph recorded read the same addresses every step.
        self.slot_of: dict = {}
        self.slot_buffers: dict = {}  # group id -> its views into its slot
        self.slot_raw: dict = {}  # slot index -> uint8 device buffer
        self.slot_owner: dict = {}
        self.slot_size = 0
        self.slot_bytes = 0
        self.slot_bytes_planned = 0
        self.slot_streamed = 0

    def owns(self, group: Any) -> bool:
        return getattr(group, "__dict__", {}).get("onload_") is getattr(
            group, "_unsloth_prefetch_onload", None
        )

    def _compute(self) -> Any:
        import torch
        return torch.cuda.current_stream(self.device)

    def _slot_free(self, group: Any, must: bool) -> Optional[bool]:
        """Whether ``group``'s slot can take its copy now: True, False (wait: the occupant is on the device), or None
        (no slot / a forced onload whose slot is busy: copy to fresh memory instead)."""
        where = self.slot_of.get(id(group))
        if where is None:
            return None
        owner = self.slot_owner.get(where)
        if owner is None or owner == id(group) or owner not in self.ready:
            return True
        if not must:
            return False
        occupant = self.by_id.get(owner)
        if occupant is not None and self.ready.get(owner) is not None:
            # copied ahead but not yet run (the order changed): drop it, it is copied again when reached
            self._release(occupant, self.ready.pop(owner))
            return True
        self.stats["slot_fallbacks"] = self.stats.get("slot_fallbacks", 0) + 1
        return None

    def _issue(
        self,
        group: Any,
        must: bool = True,
    ) -> bool:
        """Queue ``group``'s host-to-device copy on its copy stream and point its tensors at the destinations.
        False (nothing queued) only when ``must`` is False and the group's slot is still occupied."""
        import torch

        slot = self._slot_free(group, must) if getattr(self, "slot_of", None) else None
        if slot is False:
            return False
        pinner = getattr(group, _BG_PIN_ATTR, None)
        if pinner is not None:
            if getattr(self, "capturing", False) and not _pinned_done(pinner, group):
                raise RuntimeError("a background pin is still swapping this group's host copies")
            pinner.wait(group)
        from . import diffusion_go_compat as go_compat

        go = _go()
        is_torchao = go_compat.is_wrapper_or_false(go)
        swap = go_compat.swap_fn(go)
        cpu = group.cpu_param_dict
        stream = group.stream
        where = self.slot_of.get(id(group)) if slot else None
        tensors = _group_tensors(group)
        pinned = [cpu[t].is_pinned() for t in tensors]
        staged = 0
        if not all(pinned) and not getattr(self, "capturing", False):
            from .diffusion_memory import _storage_nbytes
            staged = sum(sum(_storage_nbytes(cpu[t])) for t, p in zip(tensors, pinned) if not p)
            self._bound_staging(staged)
        # compiled blocks guard on dispatch keys: inference-mode copies would recompile every block (FLUX.1)
        touched = 0
        try:
            with _normal_tensors(), torch.cuda.stream(stream):
                # on the copy stream: the allocator never hands these copies a block the compute stream still reads
                buffers = self._views_for(group, where) if where is not None else None
                for i, t in enumerate(tensors):
                    src = cpu[t]
                    if not pinned[i]:
                        if getattr(self, "capturing", False):
                            raise RuntimeError("a streamed group's host copy is not pinned")
                        src = _pin_or_pageable(src)
                    if buffers is not None:
                        _copy_into(buffers[i], src)
                        touched = i + 1
                        _point_at(t, buffers[i], is_torchao(t), swap)
                        continue
                    # not swap_tensors: it refuses a weight a compile traced (its fake-mode memo holds a weakref to it)
                    buf = _to_device(src, self.device)
                    touched = i + 1
                    _point_at(t, buf, is_torchao(t), swap)
                    del buf
            if buffers is not None:
                self.slot_owner[where] = id(group)
                self.stats["slot_fills"] = self.stats.get("slot_fills", 0) + 1
            ready = torch.cuda.Event()
            ready.record(stream)
        except BaseException:
            # end() drains only published groups: undo a partial upload here, before a retry can reuse its slot
            if not getattr(self, "capturing", False):
                from .diffusion_memory import _undo_partial_resident_move
                if where is not None and self.slot_owner.get(where) == id(group):
                    self.slot_owner.pop(where)
                with _normal_tensors():
                    undo = [(t, None, cpu[t]) for t in tensors[:touched]]
                    _undo_partial_resident_move(self.module, undo, [], is_torchao, go, go_compat)
            raise
        gid = id(group)
        self.ready[gid] = ready
        self.inflight_bytes += self.nbytes.get(gid, 0)
        self.peak_inflight_bytes = max(self.peak_inflight_bytes, self.inflight_bytes)
        if staged:
            self._staging().append((ready, staged))
            self.staged_bytes += staged
            self.peak_staged_bytes = max(getattr(self, "peak_staged_bytes", 0), self.staged_bytes)
        self.stats["copies"] += 1
        return True

    def _staging(self) -> deque:
        # lazy: prefetchers built without __init__ (tests) still stage
        if "staged" not in self.__dict__:
            self.staged, self.staged_bytes = deque(), 0
        return self.staged

    def _bound_staging(self, nbytes: int) -> None:
        """Drop landed copies (no wait), then wait on the oldest until ``nbytes`` fits; each is queued, so waits end."""
        staged = self._staging()
        while staged and staged[0][0].query():
            self.staged_bytes -= staged.popleft()[1]
        while staged and self.staged_bytes + int(nbytes) > self.window:
            event, n = staged.popleft()
            event.synchronize()
            self.staged_bytes -= n
            self.stats["staging_waits"] = self.stats.get("staging_waits", 0) + 1

    def onload(self, group: Any) -> None:
        gid = id(group)
        self.kick()  # first block of the forward: this group is order[pos], so it is queued first
        if self.active:
            self.seen.append(gid)
            if self.on_order and self.pos < len(self.order) and self.order[self.pos] == gid:
                self.pos += 1
            else:
                self.on_order = False  # off the recorded order: no prefetch this forward, the next one re-records
        if gid not in self.ready:
            self._issue(group)
            if self.active and self.order:
                self.stats["missed"] += 1
        elif self.ready[gid] is not None:
            self.stats["prefetched"] += 1
        carried = getattr(self, "carried", None)
        if carried and gid in carried:
            carried.discard(gid)
            self.stats["carried_hits"] = self.stats.get("carried_hits", 0) + 1
        event = self.ready[gid]
        if event is not None:
            self._compute().wait_event(event)
            self.ready[gid] = None
        self._fill()

    def offload(self, group: Any) -> None:
        gid = id(group)
        carried = getattr(self, "carried", None)
        if carried:
            carried.discard(gid)
        if gid in getattr(self, "keep_wanted", ()) and self._keep(group):
            self._fill()
            return
        if gid in self.ready and self._keeps_for_next(gid):
            # the next forward runs it first: re-uploading the same weights would only wait on the copy
            self.__dict__.setdefault("carried", set()).add(gid)
            self.stats["kept"] = self.stats.get("kept", 0) + 1
            self._fill()
            return
        if gid in self.ready:
            self._release(group, self.ready.pop(gid))
        else:
            self._release(group, None, counted = False)
        self._fill()

    def _release(
        self,
        group: Any,
        event: Any,
        counted: bool = True,
    ) -> None:
        import torch

        compute = self._compute()
        if event is not None:
            compute.wait_event(event)
            self.stats["dropped"] += 1
        done = torch.cuda.Event()
        done.record(compute)
        # later copy-stream work runs after the compute that read this group, so its freed blocks are reusable at once
        group.stream.wait_event(done)
        if counted:
            self.inflight_bytes -= self.nbytes.get(id(group), 0)
        type(group).offload_(group)

    def _forget_disowned(self) -> None:
        """Groups made resident while on the device (their onload_ replaced) leave the window without a release."""
        import torch

        compute = None
        for gid in list(self.ready):
            group = self.by_id.get(gid)
            if group is not None and self.owns(group):
                continue
            event = self.ready.pop(gid)
            carried = getattr(self, "carried", None)
            if carried:
                carried.discard(gid)
            if event is not None:
                compute = compute or self._compute()
                compute.wait_event(event)
            self.inflight_bytes -= self.nbytes.get(gid, 0)
            if group is not None and getattr(self, "slot_of", None) and self._holds_slot(group):
                # made resident while it sat in a slot: give it its own copy before the slot is refilled
                compute = compute or self._compute()
                with torch.cuda.stream(compute):
                    _detach_from_slot(group, self.slot_buffers[gid])
                # the slot is refilled only after the compute that read it, and this clone, are done
                done = torch.cuda.Event()
                done.record(compute)
                group.stream.wait_event(done)
                self.slot_owner.pop(self.slot_of[gid], None)

    def _fill(self) -> None:
        if not (self.active and self.on_order):
            return
        ahead = 0
        for gid in self.order[self.pos :]:
            if ahead >= self.depth:
                return
            group = self.by_id.get(gid)
            if group is None or not self.owns(group):
                continue  # made resident since the order was recorded
            if gid in self.ready:
                ahead += 1
                continue
            if self.inflight_bytes + self.nbytes.get(gid, 0) > self.window and self.ready:
                return
            if getattr(self, "slot_of", None):
                if not self._issue(group, must = False):
                    return  # its slot still holds a group the compute has not finished with
            else:
                self._issue(group)
            ahead += 1
        if ahead < self.depth and self.pos >= len(self.order) and self.may_carry():
            self._carry(ahead)

    def _keeps_for_next(self, gid: int) -> bool:
        """``keep_first``: keep the top-level group on device; the next forward needs it first."""
        order = self.order
        return bool(
            getattr(self, "keep_first", False)
            and self.active
            and self.on_order
            and order
            and self.pos >= len(order)
            and order[0] == gid
            and self.may_carry()
        )

    def carry_usable(self) -> bool:
        return bool(
            getattr(self, "carries", True)
            and not getattr(self, "interleaved", False)
            and not getattr(self, "graph_hold", False)
            and not getattr(self, "slot_of", None)
            and cross_forward_enabled()
        )

    def may_carry(self) -> bool:
        return bool(
            getattr(self, "armed", False)
            and not getattr(self, "capturing", False)
            and self.carry_usable()
        )

    def _carry(self, ahead: int) -> None:
        """While the last block runs, carry at most TAIL_CARRY_GROUPS: a second group lifts the peak."""
        carried = self.__dict__.setdefault("carried", set())
        running = any(gid not in carried for gid in self.ready)
        limit = min(self.depth, TAIL_CARRY_GROUPS) if running else self.depth
        due = set(self.order[self.pos :])
        for gid in self.order:
            if ahead >= limit or gid in due:
                return  # a short order wraps onto groups this forward still runs: no carry past them
            group = self.by_id.get(gid)
            if group is None or not self.owns(group):
                continue
            if gid in self.ready:
                if gid not in carried:
                    return  # still on the device from this forward (a group reused in the order)
                ahead += 1
                continue
            if self.inflight_bytes + self.nbytes.get(gid, 0) > self.window and self.ready:
                return
            self._issue(group)
            carried.add(gid)
            self.stats["carried"] = self.stats.get("carried", 0) + 1
            ahead += 1

    def drop_carried(self) -> int:
        """Release carried copies (outside a capture). Returns how many."""
        carried = getattr(self, "carried", None)
        if not carried:
            return 0
        n = 0
        for gid in list(carried):
            group = self.by_id.get(gid)
            if gid in self.ready and group is not None:
                self._release(group, self.ready.pop(gid))
                n += 1
        carried.clear()
        self.stats["carried_dropped"] = self.stats.get("carried_dropped", 0) + n
        return n

    def keep_through_phase(self, gids: Sequence[int]) -> int:
        """Keep streamed groups until ``release_kept``; only between forwards, never under a slot ring or capture."""
        if (
            getattr(self, "active", False)
            or getattr(self, "slot_of", None)
            or getattr(self, "capturing", False)
        ):
            return 0
        wanted = {gid for gid in gids if gid in self.by_id and self.owns(self.by_id[gid])}
        self.keep_wanted = wanted
        return len(wanted)

    def _keep(self, group: Any) -> bool:
        gid = id(group)
        self.keep_wanted.discard(gid)
        if (
            gid not in self.ready
            or self.ready[gid] is not None
            or getattr(self, "capturing", False)
        ):
            return False
        if getattr(self, "slot_of", None):
            return False
        self.ready.pop(gid)
        self.inflight_bytes -= self.nbytes.get(gid, 0)
        kept = self.__dict__.setdefault("kept", {})
        kept[gid] = (group.__dict__.get("onload_"), group.__dict__.get("offload_"))
        group.onload_ = _kept_noop
        group.offload_ = _kept_noop
        if gid in self.order:
            at = self.order.index(gid)
            del self.order[at]
            if at < self.pos:
                self.pos -= 1
        self.seen = [g for g in self.seen if g != gid]
        self.stats["phase_kept"] = self.stats.get("phase_kept", 0) + 1
        return True

    def kept_bytes(self) -> int:
        return sum(self.nbytes.get(gid, 0) for gid in getattr(self, "kept", {}) or {})

    def release_kept(self) -> int:
        self.keep_wanted = set()
        kept = getattr(self, "kept", None)
        if not kept:
            return 0
        import torch

        if getattr(self, "active", False):
            self.end()
        done = torch.cuda.Event()
        done.record(self._compute())
        for gid, (onload_, offload_) in list(kept.items()):
            group = self.by_id.get(gid)
            if group is None:
                continue
            for name, fn in (("onload_", onload_), ("offload_", offload_)):
                if fn is None:
                    group.__dict__.pop(name, None)
                else:
                    setattr(group, name, fn)
            # the copy stream reuses the freed blocks only after the compute that read them
            group.stream.wait_event(done)
            type(group).offload_(group)
        released = len(kept)
        position = {id(g): i for i, g in enumerate(self.groups)}
        if self.order and all(gid in position for gid in self.order):
            merged = set(self.order) | set(kept)
            if [position[g] for g in self.order] == sorted(position[g] for g in self.order):
                self.order = sorted(merged, key = position.__getitem__)
        kept.clear()
        self.stats["phase_released"] = self.stats.get("phase_released", 0) + released
        return released

    def _holds_slot(self, group: Any) -> bool:
        where = self.slot_of.get(id(group))
        return where is not None and self.slot_owner.get(where) == id(group)

    def enable_slots(self, logger: Any = None) -> int:
        """Round-robin depth+1 slots sized to the largest group keep copy offsets fixed for graph replay; returns ring MiB; top-level group stays fresh."""
        if self.slot_of:
            return self.slot_bytes_planned >> 20
        if not self.active:
            self.drop_carried()  # carried copies sit at fresh addresses, not in a slot a graph would read
        members: list = []
        size = 0
        for group in self.groups:
            if getattr(group, "offload_leader", None) is self.module:
                continue
            cpu = getattr(group, "cpu_param_dict", None) or {}
            try:
                need = _packed_bytes([cpu.get(t, t) for t in _group_tensors(group)])
            except Exception:  # noqa: BLE001
                need = None
            if need is None:
                continue
            members.append(group)
            size = max(size, need)
        if not members:
            return 0
        # a ring built after a memory-tight request (set_request_prefetch_depth) is sized for the built depth, which
        # it runs from now on: requests never resize a ring, so a depth-1 ring would pin every later request at 1
        base_depth = int(getattr(self, "_unsloth_base_depth", self.depth))
        if base_depth != self.depth:
            self.depth = base_depth
            self.window = int(getattr(self, "_unsloth_base_window", self.window))
        count = min(self.depth + 1, len(members))
        # pinned groups never fill their slot unless a release streams them again; the ring is allocated on first use
        self.slot_streamed = sum(1 for g in members if not getattr(g, "_unsloth_resident", False))
        for i, group in enumerate(members):
            self.slot_of[id(group)] = i % count
        self.slot_size = size
        self.slot_bytes_planned = count * size
        if logger is not None:
            logger.info(
                "diffusion.memory: %s streams %d block groups through %d slots of %d MiB (the prefetch window)",
                type(self.module).__name__,
                len(members),
                count,
                size >> 20,
            )
        return self.slot_bytes_planned >> 20

    def _views_for(self, group: Any, where: int) -> list:
        gid = id(group)
        views = self.slot_buffers.get(gid)
        if views is not None:
            return views
        import torch

        raw = self.slot_raw.get(where)
        if raw is None:
            raw = self._alloc_slot(where)
        cpu = group.cpu_param_dict
        views = _slot_views(raw, [cpu[t] for t in _group_tensors(group)], self.device)
        self.slot_buffers[gid] = views
        return views

    def _alloc_slot(self, where: int) -> Any:
        import torch

        with _normal_tensors():
            raw = torch.empty(self.slot_size, dtype = torch.uint8, device = self.device)
        self.slot_raw[where] = raw
        self.slot_bytes += self.slot_size
        bump_placement_epoch()  # a whole-step graph keys its recorded copies on the ring's addresses
        return raw

    def materialize_slots(self) -> None:
        """Allocate every slot of the ring now (a whole-step capture must not carve one out of its graph pool)."""
        if not self.slot_of or not self.slot_size:
            return
        # Only the slots a streamed group fills: a resident group that is released later allocates its own on use.
        streamed = {
            self.slot_of[id(g)]
            for g in self.groups
            if id(g) in self.slot_of and not getattr(g, "_unsloth_resident", False)
        }
        for where in sorted(streamed):
            if where not in self.slot_raw:
                self._alloc_slot(where)

    def drop_slots_after_forward(self) -> None:
        """Drop the ring once the current forward ends (``end``), or now between forwards."""
        if self.active:
            self._drop_slots_at_end = True
            return
        self._drop_ring()

    def _drop_ring(self) -> None:
        from .diffusion_cuda_graph import flush_now_locked, hold_off_capture
        with hold_off_capture() as safe:
            if not safe:
                # Another thread is recording: its capture prohibits these syncs and frees. Retry after a later forward.
                self._drop_slots_at_end = True
                return
            self._drop_slots_at_end = False
            self.disable_slots()
            # The ring's segments go back to the device, not just to the cache, with a declined step graph's
            # recordings (their pool, and the workspace cuBLAS made for their capture stream): acknowledged as flushed.
            flush_now_locked(clear_cublas = True)

    def disable_slots(self) -> None:
        """Drop the ring. Only between forwards: every streamed group is back on the host by then."""
        import torch

        if self.active:
            return
        if self.slot_raw:
            from .diffusion_cuda_graph import synchronize_outside_capture
            synchronize_outside_capture(self.device)
            bump_placement_epoch()
        self.slot_of = {}
        self.slot_buffers = {}
        self.slot_raw = {}
        self.slot_owner = {}
        self.slot_size = 0
        self.slot_bytes = 0
        self.slot_bytes_planned = 0
        self.slot_streamed = 0

    def begin(self) -> None:
        self.stats["forwards"] += 1
        self._forget_disowned()
        capturing = False
        if self.stream is not None:
            import torch
            capturing = bool(torch.cuda.is_current_stream_capturing())
        if getattr(self, "carried", None):
            if capturing:
                raise RuntimeError(
                    "copies carried from the previous forward are still on the device"
                )
            if not self.carry_usable() and not getattr(self, "active", False):
                self.drop_carried()
        self._note_begun()
        self.seen = []
        self.pos = 0
        self.active = True
        self.on_order = bool(self.order)
        self.pending = True
        self.capturing = False
        if self.__dict__.pop("seeded", False):
            # groups made resident since the order was seeded never reach ``onload``: the recorded order skips them
            self.order = [
                gid for gid in self.order if gid in self.by_id and self.owns(self.by_id[gid])
            ]
            self.on_order = bool(self.order)
        if capturing:
            self.capturing = True
            self.stream.wait_stream(self._compute())

    def _note_begun(self) -> None:
        prev_ref = getattr(_LAST_BEGUN, "pf", None)
        prev = prev_ref() if prev_ref is not None else None
        if prev is not None and prev is not self and getattr(prev, "armed", False):
            prev.interleaved = True
            if not getattr(prev, "active", False):
                prev.drop_carried()
        try:
            _LAST_BEGUN.pf = weakref.ref(self)
        except TypeError:
            _LAST_BEGUN.pf = None

    def kick(self) -> None:
        """First block onload of a forward (streamed or resident): queue the first ``depth`` streamed groups."""
        if self.pending:
            self.pending = False
            if self.fence_first and self.stream is not None and self.on_order:
                import torch

                after_top = torch.cuda.Event()
                after_top.record(self._compute())
                self.stream.wait_event(after_top)
            self._fill()

    def end(self, aborted: bool = False) -> None:
        """``aborted``: the forward raised. The groups it reached are no order: the next forward keeps the one before."""
        if not self.active:
            return
        # carried copies survive only an on-order (or skipped) forward: otherwise the next may read other groups
        finished = bool(self.on_order and self.pos == len(self.order)) or not self.seen
        self.active = False
        self.on_order = False
        self.pending = False
        self._forget_disowned()
        carried = getattr(self, "carried", None) or set()
        keep = set(carried) if carried and finished and self.may_carry() else set()
        if carried and not keep:
            self.stats["carried_dropped"] = self.stats.get("carried_dropped", 0) + sum(
                1 for gid in carried if gid in self.ready
            )
            carried.clear()
        for gid in list(self.ready):
            if gid in keep:
                continue
            group = self.by_id.get(gid)
            if group is not None:
                self._release(group, self.ready.pop(gid))
        for gid in list(self.ready):
            if gid not in keep:
                self.ready.pop(gid)
        self.inflight_bytes = sum(self.nbytes.get(gid, 0) for gid in self.ready)
        if getattr(self, "capturing", False):
            self.capturing = False
            self._compute().wait_stream(self.stream)
        if self.seen and not aborted:
            self.order = list(self.seen)
        if getattr(self, "_drop_slots_at_end", False):
            self._drop_ring()

    def abandon(self) -> None:
        """A capture failed mid-forward: the events and device copies it queued died with it. Forget them (never wait
        on a captured event outside its graph) and put every streamed group back on its host copy. Outside capture."""
        import torch

        self.active = self.on_order = self.pending = self.capturing = False
        self.ready.clear()
        if getattr(self, "carried", None):
            self.carried.clear()
        self.inflight_bytes = 0
        self._staging().clear()  # nothing is staged under capture; the synchronize below lands the rest
        self.staged_bytes = 0
        try:
            from .diffusion_cuda_graph import synchronize_outside_capture
            synchronize_outside_capture(self.device)
        except Exception:  # noqa: BLE001 - the copies below are what matters
            pass
        for group in self.groups:
            if self.owns(group):
                try:
                    type(group).offload_(group)
                except Exception:  # noqa: BLE001 - a group the capture never reached is already on the host
                    pass


def _adopt_top_group(
    module: Any,
    stream: Any,
    logger: Any = None,
    device: Any = None,
) -> Optional[Any]:
    """Give a torchao top-level group (no stream in diffusers: synchronous upload, copy-back every forward) pinned host
    copies and the module's copy stream, so the prefetcher drives it like a block. None if left as it was."""
    import torch

    from .diffusion_memory import (
        GROUP_OFFLOAD_PIN_ENV,
        PIN_TOP_GROUP_ENV,
        _module_host_mib,
        _pin_budget_mib,
        _pinned_memory_capped,
    )

    off = ("0", "off", "false", "no")
    if (os.environ.get(PIN_TOP_GROUP_ENV) or "").strip().lower() in off:
        return None
    if str(os.environ.get(GROUP_OFFLOAD_PIN_ENV, "")).strip().lower() in off:
        return None
    from .host_pinning import host_pinning_allowed

    # ``device``: the module's onload target (None: the current device)
    if not host_pinning_allowed(device):
        return None
    go = _go()
    registry = getattr(module, "_diffusers_hook", None)
    get_hook = getattr(registry, "get_hook", None)
    hook = (
        get_hook(getattr(go, "_GROUP_OFFLOADING", "group_offloading"))
        if callable(get_hook)
        else None
    )
    group = getattr(hook, "group", None)
    if (
        group is None
        or getattr(group, "stream", None) is not None
        or getattr(group, "offload_to_disk_path", None)
        or getattr(getattr(group, "onload_device", None), "type", None) != "cuda"
        or "onload_" in getattr(group, "__dict__", {})
        or getattr(group, "_unsloth_resident", False)
    ):
        return None
    tensors = _group_tensors(group)
    from . import diffusion_go_compat as go_compat

    is_torchao = go_compat.is_wrapper_or_false(go)
    if not tensors or not any(is_torchao(t) for t in tensors):
        return None  # dense: _pin_top_level_group's compute-stream upload already has no host wait
    holder = _tensor_holder(tensors)
    need = _module_host_mib(holder)
    budget = None if _pinned_memory_capped() else _pin_budget_mib()
    if budget is None or need > budget:
        return None
    to_cpu = getattr(type(group), "_to_cpu", None)
    if to_cpu is None:
        return None
    host = {}
    for t in tensors:
        src = t if t.device.type == "cpu" else t.cpu()
        try:
            copy = to_cpu(src, False)
        except RuntimeError as exc:
            from .diffusion_memory import wsl2_pin_refused
            if not wsl2_pin_refused(exc, logger):
                raise
            return None
        if not copy.is_pinned():
            return None
        host[t] = copy
    group.cpu_param_dict = host
    group.stream = stream
    group.record_stream = True
    group.non_blocking = True
    group.low_cpu_mem_usage = False
    type(group).offload_(group)
    if logger is not None:
        logger.info(
            "diffusion.memory: %s torchao top-level weights (%d MiB) stream from a pinned copy on the copy stream",
            type(module).__name__,
            need,
        )
    return group


def _tensor_holder(tensors: list) -> Any:
    class _Holder:
        def parameters(self, recurse: bool = True):
            return iter(tensors)

        def buffers(self, recurse: bool = True):
            return iter(())

    return _Holder()


def seeded_group_order(
    module: Any,
    groups: list,
    top: Any = None,
) -> list:
    """Group ids in run order when the groups other than ``top`` are, in order, one each of the members of
    ``module``'s only block list (diffusers ``block_level``): ``top`` first, then the blocks. Anything else (leaf_level
    groups, several block lists, a group spanning blocks or outside the list): [], the first forward records it."""
    import torch

    lists = [
        c for c in module.children() if isinstance(c, (torch.nn.ModuleList, torch.nn.Sequential))
    ]
    if len(lists) != 1 or not len(lists[0]):
        return []
    index = {id(block): i for i, block in enumerate(lists[0])}
    rest = [g for g in groups if g is not top]
    if top is not None and (not groups or groups[0] is not top):
        return []
    last = -1
    for group in rest:
        members = list(getattr(group, "modules", None) or ())
        at = index.get(id(members[0])) if len(members) == 1 else None
        if at is None or at <= last:
            return []
        last = at
    order = [id(g) for g in rest]
    return [id(top)] + order if top is not None else order


def install_group_prefetch(
    module: Any,
    device: Any,
    logger: Any = None,
    *,
    depth: Optional[int] = None,
    carry: bool = True,
) -> int:
    """Drive ``module``'s streamed diffusers offload groups with a ``GroupPrefetcher``. Returns the number of groups
    covered (0: unchanged, e.g. kill switch, no CUDA, disk offload, or an older diffusers without stream groups).
    ``carry = False``: nothing is copied for a next forward (an encoder's would sit on the card through the denoise)."""
    if not async_prefetch_enabled():
        return 0
    top = None
    try:
        import torch

        if torch.device(device).type != "cuda" or not torch.cuda.is_available():
            return 0
        if getattr(module, PREFETCHER_ATTR, None) is not None:
            return 0
        from .diffusion_memory import _offload_groups

        go = _go()
        hook_name = getattr(go, "_GROUP_OFFLOADING", "group_offloading")
        hooks = []
        for sub in module.modules():
            registry = getattr(sub, "_diffusers_hook", None)
            get_hook = getattr(registry, "get_hook", None)
            hook = get_hook(hook_name) if callable(get_hook) else None
            if hook is not None and getattr(hook, "group", None) is not None:
                hooks.append(hook)
        groups = [g for g in _offload_groups(module) if getattr(g, "stream", None) is not None]

        def _refusal(g: Any) -> Optional[str]:
            if getattr(g, "offload_to_disk_path", None):
                return "disk offload"
            if getattr(g, "_unsloth_resident", False) or "onload_" in getattr(g, "__dict__", {}):
                return "onload already replaced"
            cpu = getattr(g, "cpu_param_dict", None)
            if not isinstance(cpu, dict) or any(t not in cpu for t in _group_tensors(g)):
                return "no host copies"
            if not getattr(g, "record_stream", False):
                return "record_stream off"
            return None

        # All or nothing: a stream group left to diffusers would onload itself with no fence once the chain is cut.
        refused = (
            next((r for r in map(_refusal, groups) if r), None) if groups else "no stream groups"
        )
        if refused:
            if logger is not None:
                logger.info(
                    "diffusion.memory: %s keeps diffusers' stream prefetch (%s)",
                    type(module).__name__,
                    refused,
                )
            return 0
        streams = {id(g.stream) for g in groups}
        if len(streams) != 1:
            return 0
        top = _adopt_top_group(module, groups[0].stream, logger, device = device)
        if top is not None:
            groups = [top] + groups
        pf = GroupPrefetcher(module, groups, device, prefetch_depth() if depth is None else depth)
        pf.carries = carry
        pf.fence_first = top is None
        if seed_group_order_enabled():
            # block_level runs the top group, then the list in order: prefetch from the first forward
            pf.order = seeded_group_order(module, groups, top)
            pf.seeded = bool(pf.order)
        disable = getattr(getattr(torch, "compiler", None), "disable", None)

        def _eager(fn: Any) -> Any:
            return disable(fn) if callable(disable) else fn

        owned = {id(g) for g in groups}
        # diffusers' prefetch chain and its tracer would onload the next group with a host sync
        registry = getattr(module, "_diffusers_hook", None)
        for name in ("_LAZY_PREFETCH_GROUP_OFFLOADING", "_LAYER_EXECUTION_TRACKER"):
            key = getattr(go, name, None)
            if isinstance(key, str) and registry is not None:
                try:
                    registry.remove_hook(key, recurse = True)
                except Exception:  # noqa: BLE001 - not registered on this module
                    pass
        for hook in hooks:
            group = hook.group
            nxt = getattr(hook, "next_group", None)
            if id(group) in owned or (nxt is not None and id(nxt) in owned):
                hook.next_group = None
            if id(group) in owned:
                group.onload_self = True
                group.non_blocking = True
        for group in groups:

            def onload_(
                *_a: Any,
                _g: Any = group,
                **_k: Any,
            ) -> None:
                pf.onload(_g)

            def offload_(
                *_a: Any,
                _g: Any = group,
                **_k: Any,
            ) -> None:
                pf.offload(_g)

            group.onload_ = _eager(onload_)
            group.offload_ = _eager(offload_)
            group._unsloth_prefetch_onload = group.onload_
            group._unsloth_prefetcher = pf
        module.register_forward_pre_hook(_eager(lambda *_a, **_k: pf.begin()))
        module.register_forward_hook(
            _eager(lambda _m, _a, out: pf.end(aborted = forward_raised(out))),
            always_call = True,
        )
        setattr(module, PREFETCHER_ATTR, pf)
        bump_placement_epoch()
        state = getattr(module, "_unsloth_stream_state", None)
        if not isinstance(state, dict):
            state = {"streamed": 1}
            try:
                module._unsloth_stream_state = state
            except AttributeError:
                pass
        state["fenced"] = True
        state["kick"] = pf.kick
        if logger is not None:
            logger.info(
                "diffusion.memory: %s streams %d offload groups with event-fenced prefetch (%d ahead, %d MiB window)",
                type(module).__name__,
                len(groups),
                pf.depth,
                pf.window >> 20,
            )
        return len(groups)
    except Exception as exc:  # noqa: BLE001 - diffusers' own onload stays
        if top is not None and "onload_" not in getattr(top, "__dict__", {}):
            top.stream = None
            top.record_stream = False
        if logger is not None:
            logger.warning("diffusion.memory: event-fenced prefetch unavailable (%s)", exc)
        return 0


def module_prefetcher(module: Any) -> Optional[GroupPrefetcher]:
    return getattr(module, PREFETCHER_ATTR, None)


def match_skipped_order(module: Any, skipped: list, *, skipping: bool) -> None:
    """Call after ``begin``: drop (``skipping``) or restore the groups wholly inside ``skipped`` in the order."""
    pf = module_prefetcher(module)
    if pf is None or not pf.active or pf.seen or pf.pos or not pf.order:
        return
    inside = {id(m) for block in skipped for m in block.modules()}
    ids = {
        gid
        for gid, group in pf.by_id.items()
        if getattr(group, "modules", None) and all(id(m) in inside for m in group.modules)
    }
    if not ids:
        return
    kept = [gid for gid in pf.order if gid not in ids]
    if skipping:
        if len(kept) != len(pf.order):
            pf.__dict__["_unsloth_full_order"] = list(pf.order)
            pf.order = kept
    else:
        full = pf.__dict__.get("_unsloth_full_order")
        if full and len(kept) == len(pf.order) and [g for g in full if g not in ids] == kept:
            pf.order = list(full)
    pf.on_order = bool(pf.order)


def _pinned_done(pinner: Any, group: Any) -> bool:
    event = getattr(pinner, "_done", {}).get(id(group))
    return event is None or event.is_set()


def capture_refusal(module: Any) -> Optional[str]:
    """Replays repeat recorded host addresses: streamed copies must come from stable pinned hosts, and every group must be prefetcher-driven or pinned."""
    pf = module_prefetcher(module)
    if pf is None:
        return "block streaming without the event-fenced prefetch (its stream waits are host synchronizations)"
    if getattr(module, "_unsloth_small_host_mapped", False):
        return "the small-host route casts this memory-mapped denoiser per call (graph replay produced NaN on a T4)"
    try:
        from .diffusion_memory import _offload_groups
        for group in _offload_groups(module):
            if getattr(group, "offload_to_disk_path", None):
                return "a group streams from disk"
            if getattr(group, "_unsloth_pinned_top", False) and getattr(
                group, "_unsloth_top_gguf", False
            ):
                return "a GGUF top-level group onloads from its pinned copy (streamed graphs unmeasured there)"
            if getattr(group, "_unsloth_resident", False) or getattr(
                group, "_unsloth_pinned_top", False
            ):
                continue
            if not pf.owns(group):
                return "a streamed group is not driven by the prefetcher"
            pinner = getattr(group, _BG_PIN_ATTR, None)
            if pinner is not None and not _pinned_done(pinner, group):
                return "host copies are still being pinned in the background"
            cpu = getattr(group, "cpu_param_dict", None) or {}
            for t in _group_tensors(group):
                src = cpu.get(t)
                if src is None or not src.is_pinned():
                    return "a streamed group's host copy is not pinned"
    except Exception as exc:  # noqa: BLE001 - unknown layout: never capture it
        return f"offload layout unreadable ({type(exc).__name__})"
    return None


def _pipe_prefetchers(pipe: Any) -> list:
    out: list = []
    seen: set = set()
    comps = getattr(pipe, "components", None)
    values = list(comps.values()) if isinstance(comps, dict) else [pipe]
    for value in values:
        pf = module_prefetcher(value) if value is not None else None
        if pf is not None and id(pf) not in seen:
            seen.add(id(pf))
            out.append(pf)
    return out


def _disarm(pf: Any) -> None:
    pf.armed = False
    if not getattr(pf, "active", False):
        pf.drop_carried()


@contextmanager
def cross_forward_render(pipe: Any, enabled: bool = True) -> Iterator[list]:
    """Arm carry for one pipeline call; nothing carried stays on exit. Not beside a ControlNet (runs between forwards)."""
    comps = getattr(pipe, "components", None)
    beside = isinstance(comps, dict) and any(
        "controlnet" in str(name).lower() and value is not None for name, value in comps.items()
    )
    # unreadable second-denoiser routing: the next forward's module is unknown
    beside = beside or _experts(pipe) is _UNKNOWN
    pfs = _pipe_prefetchers(pipe) if enabled and not beside and cross_forward_enabled() else []
    if pfs:
        _LAST_BEGUN.pf = None  # interleaving counts within this render only
    for pf in pfs:
        pf.interleaved = False
        pf.armed = True
    try:
        yield pfs
    finally:
        for pf in pfs:
            try:
                _disarm(pf)
            except Exception:  # noqa: BLE001 - leave the render's own error to surface
                pass


def end_cross_forward(pipe: Any) -> int:
    """Disarm ``pipe``'s prefetchers, drop their carry; returns carried copies read so far."""
    hits = 0
    for pf in _pipe_prefetchers(pipe):
        try:
            _disarm(pf)
            hits += int(pf.stats.get("carried_hits", 0))
        except Exception:  # noqa: BLE001 - leave the render's own error to surface
            pass
    return hits


_UNKNOWN = object()


def _experts(pipe: Any) -> Any:
    """``(transformer, transformer_2)`` under diffusers' Wan loop, None for one denoiser, else ``_UNKNOWN``."""
    second = getattr(pipe, "transformer_2", None)
    first = getattr(pipe, "transformer", None)
    if second is None or second is first:
        return None
    if first is None:
        return _UNKNOWN
    # the routing read below is diffusers' Wan loop: an overriding ``__call__`` makes it unknown
    caller = next((c for c in type(pipe).__mro__ if "__call__" in vars(c)), None)
    if caller is None or not str(caller.__module__).startswith("diffusers.pipelines.wan."):
        return _UNKNOWN
    return first, second


def _expert_router(pipe: Any, step_index: int, timestep: Any, total: int) -> Any:
    """Step -> denoiser by the pipeline's ``t >= boundary`` rule; None for one denoiser, ``_UNKNOWN`` if unreadable."""
    experts = _experts(pipe)
    if experts is None or experts is _UNKNOWN:
        return experts
    first, second = experts
    try:
        ratio = getattr(getattr(pipe, "config", None), "boundary_ratio", None)
        if ratio is None:
            return lambda j: first
        boundary = ratio * pipe.scheduler.config.num_train_timesteps
        timesteps = pipe.scheduler.timesteps
        if timesteps is None or len(timesteps) != total:
            return _UNKNOWN
        # the loop's ``t`` is a view into this schedule (no device read); any other schedule is unreadable
        if timestep is not None and (
            not hasattr(timestep, "data_ptr")
            or timestep.data_ptr() != timesteps[step_index].data_ptr()
        ):
            return _UNKNOWN
        high = _high_noise_steps(timesteps, boundary)
        return lambda j: first if high[j] else second
    except Exception:  # noqa: BLE001 - unreadable: carry nothing
        return _UNKNOWN


# one host copy of the schedule per render, not one device read per step
_ROUTES: dict = {}


def _high_noise_steps(timesteps: Any, boundary: float) -> list:
    key = (id(timesteps), timesteps.data_ptr(), len(timesteps), float(boundary))
    hit = _ROUTES.get(key)
    if hit is not None and hit[0]() is timesteps:
        return hit[1]
    # the pipeline's own ``t >= boundary_timestep`` comparison
    high = [bool(v) for v in (timesteps.detach().to("cpu") >= boundary)]
    _ROUTES.clear()
    _ROUTES[key] = (weakref.ref(timesteps), high)
    return high


def cross_forward_step(
    pipe: Any,
    step_index: int,
    total: Optional[int] = None,
    timestep: Any = None,
) -> None:
    """From ``callback_on_step_end``: the final step drops carried copies so nothing is on the card at decode (also
    interrupted or unknown-length renders). Two experts: carry only into the same expert's next forward."""
    pfs = [
        pf
        for pf in _pipe_prefetchers(pipe)
        if getattr(pf, "armed", False) or getattr(pf, "carried", None)
    ]
    if not pfs:
        return
    if total is None:
        total = getattr(pipe, "_num_timesteps", None)
    try:
        total = int(total) if total is not None else None
    except (TypeError, ValueError):
        total = None
    step_index = int(step_index)
    stop = total is None or bool(getattr(pipe, "_interrupt", False))
    router = (
        None
        if stop or step_index + 1 >= total
        else _expert_router(pipe, step_index, timestep, total)
    )
    if router is _UNKNOWN:
        stop = True
    nxt = nxt2 = None
    if router is not None and not stop:
        nxt = module_prefetcher(router(step_index + 1))
        if step_index + 2 < total:
            nxt2 = module_prefetcher(router(step_index + 2))
    for pf in pfs:
        if stop or step_index + 1 >= total:
            _disarm(pf)
        elif step_index + 2 >= total:
            pf.armed = False  # the last step reads what this one carried, and carries nothing on
            if router is not None and pf is not nxt and not getattr(pf, "active", False):
                pf.drop_carried()  # the last step runs another expert
        elif router is not None:
            if pf is not nxt:
                if not getattr(pf, "active", False):
                    pf.drop_carried()  # the next step runs another expert: these copies would not be read
            elif nxt2 is not pf:
                pf.armed = False  # the expert switches after the next step: carry nothing past it


LIST_STREAM_DEPTH = 1


def spread_stream_indices(
    total: int,
    count: int,
    keep: Sequence[int] = (),
) -> list:
    """Sorted indices of the ``count`` of ``total`` list members to stream, spaced evenly and ending on the last one,
    so each streamed copy overlaps the resident members run before it (a streamed tail leaves the copy engine idle
    through the resident head). A superset of ``keep`` (members already streamed) when it fits in ``count``."""
    total = max(0, int(total))
    count = max(0, min(total, int(count)))
    keep = sorted({int(i) for i in keep if 0 <= int(i) < total})
    if len(keep) > count:
        keep = []
    extra = count - len(keep)
    if not extra:
        return keep
    taken = set(keep)
    free = [i for i in range(total) if i not in taken]
    # floor(j * len(free) / extra) strictly increases (len(free) >= extra): distinct, the last free member first
    picked = [free[len(free) - 1 - (j * len(free)) // extra] for j in range(extra)]
    return sorted(taken.union(picked))


class PrefetchedListStreamer:
    """Streams ``blocks[resident:]`` (or as many members spread among the resident ones) via pinned slabs and
    event-fenced copies ``depth`` members ahead, in list order from the first forward (``SEED_LIST_ORDER_ENV`` = 0:
    from the second, the first records the order); a forward that raises still releases its queued copies."""

    def __init__(self) -> None:
        self.handles: list = []
        self.groups: list = []
        self.prefetcher: Optional[GroupPrefetcher] = None
        self.streamed = 0
        # positions of the streamed members in the list (``stream_module_list(..., spread = True)`` spaces them out)
        self.streamed_indices: list = []
        self.spread = False
        self.pinned_bytes = 0
        self.replaced_bytes = 0
        self.arena: Any = None
        # earlier arenas whose slabs reused groups still hold (``stream_module_list(..., reuse = ...)``)
        self.arenas: list = []
        self._fresh: list = []
        # matches ModuleListStreamer, whose release path clears ``_host``
        self._host: dict = {}

    def stats(self) -> dict:
        pf = self.prefetcher
        out = dict(pf.stats) if pf is not None else {}
        out["pinned_bytes"] = int(self.pinned_bytes)
        return out

    def remove(self) -> None:
        for group in self._unhook(offload = False).values():
            cpu = getattr(group, "cpu_param_dict", None)
            if isinstance(cpu, dict):
                cpu.clear()
        self.arenas = []

    def detach(self) -> dict:
        """Unhook, keeping pinned copies as ``{id(block): group}`` for ``stream_module_list(reuse = ...)``
        (pass ``arenas`` as ``reuse_arenas``)."""
        out = self._unhook(offload = True)
        self.streamed = 0
        return out

    def keep_for_phase(self, count: int) -> int:
        pf = self.prefetcher
        count = max(0, min(len(self.groups), int(count)))
        if pf is None or not count:
            return 0
        groups = list(self.groups)
        return pf.keep_through_phase(
            [id(groups[i]) for i in spread_stream_indices(len(groups), count)]
        )

    def release_phase(self) -> int:
        pf = self.prefetcher
        return pf.release_kept() if pf is not None else 0

    def _unhook(self, offload: bool) -> dict:
        for handle in self.handles:
            handle.remove()
        self.handles = []
        pf = self.prefetcher
        if pf is not None and getattr(pf, "active", False):
            pf.end()
        if pf is not None and getattr(pf, "kept", None):
            pf.release_kept()
        if offload and pf is not None and callable(getattr(pf, "drop_carried", None)):
            pf.drop_carried()  # a copy carried into the next forward goes back with the rest
        out = {}
        for group in self.groups:
            for name in ("onload_", "offload_", "_unsloth_prefetch_onload", "_unsloth_prefetcher"):
                group.__dict__.pop(name, None)
            if offload:
                try:
                    type(group).offload_(group)  # every member back on its host copy
                except Exception:  # noqa: BLE001 - already offloaded
                    pass
            leader = getattr(group, "offload_leader", None)
            out[id(leader)] = group
        self.groups = []
        self.prefetcher = None
        if self.arena is not None:
            self.arenas = list(getattr(self, "arenas", [])) + [self.arena]
        self.arena = None
        return out


def _module_device(module: Any) -> Any:
    import torch
    for t in list(module.parameters()) + list(module.buffers()):
        return t.device
    return torch.device("cpu")


def _list_stream_refusal(device: Any) -> Optional[str]:
    if not async_prefetch_enabled():
        return f"{ASYNC_PREFETCH_ENV}=0"
    import torch

    from .diffusion_memory import GROUP_OFFLOAD_PIN_ENV

    if str(os.environ.get(GROUP_OFFLOAD_PIN_ENV, "")).strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    ):
        return f"{GROUP_OFFLOAD_PIN_ENV}=0"
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        return "not a CUDA device"
    from .host_pinning import host_pinning_allowed

    if not host_pinning_allowed(torch.device(device)):
        return "pinned host memory is not used on this device"
    from .diffusion_memory import _pinned_memory_capped

    if _pinned_memory_capped():
        return "pinned host memory is capped on this OS"
    return None


def _end_stream_forward(
    pf: Any,
    release_after_forward: bool,
    aborted: bool = False,
) -> None:
    """``end()`` clears ``capturing``, so read it first; never ``empty_cache`` inside a graph capture."""
    import torch

    capturing = bool(getattr(pf, "capturing", False))
    pf.end(aborted = aborted)
    if release_after_forward and not capturing and not torch.cuda.is_current_stream_capturing():
        torch.cuda.empty_cache()


def stream_module_list(
    owner: Any,
    blocks: Any,
    device: Any,
    resident: int,
    *,
    logger: Any = None,
    depth: int = LIST_STREAM_DEPTH,
    reserve_bytes: int = 0,
    max_pin_bytes: Optional[int] = None,
    replaces_counted: bool = False,
    release_after_forward: bool = False,
    reuse: Optional[dict] = None,
    reuse_arenas: Sequence[Any] = (),
    spread: bool = False,
    keep_going: Any = None,
) -> Optional[PrefetchedListStreamer]:
    """A ``PrefetchedListStreamer`` over ``blocks``, or None (nothing changed) when it does not apply or cannot pin.
    Pins must fit ``_pin_budget_mib`` less ``reserve_bytes``, and ``max_pin_bytes`` if given. ``replaces_counted``:
    pins replace host copies the caller already counts, so only the live budget bounds them.
    ``release_after_forward``: empty the copy stream's cache after each forward (once-per-request owners).
    ``reuse``: ``PrefetchedListStreamer.detach()`` of an earlier streamer over the same blocks: its groups keep their
    pinned copies (only the blocks new to the streamed set are pinned and counted), ``reuse_arenas`` their slabs.
    ``spread``: stream ``len(blocks) - resident`` members spaced evenly among the resident ones
    (``spread_stream_indices``, a superset of the reused ones) instead of ``blocks[resident:]``: the same weights and
    the same number of copies in flight, but each copy overlaps resident compute.
    ``keep_going(block)``: asked before each member is pinned. False ends the list there (``streamed`` says how many
    made it, the rest are left as they are); an error from it gives everything back, as any failure. Not with
    ``reuse`` or ``spread``."""
    import torch

    refused = _list_stream_refusal(device)
    blocks = list(blocks)
    resident = max(0, min(len(blocks), int(resident)))
    reuse = dict(reuse or {})
    if spread:
        indices = spread_stream_indices(
            len(blocks),
            len(blocks) - resident,
            [i for i, b in enumerate(blocks) if id(b) in reuse],
        )
    else:
        indices = list(range(resident, len(blocks)))
    chosen = set(indices)
    streamed = [blocks[i] for i in indices]
    kept_resident = [b for i, b in enumerate(blocks) if i not in chosen]
    fresh = [b for b in streamed if id(b) not in reuse]
    if refused is None and not streamed:
        refused = "nothing streams"
    need = replaced = kept_bytes = 0
    budget = None
    if refused is None:
        from .diffusion_memory import _pin_budget_mib, _storage_nbytes

        need = sum(
            sum(_storage_nbytes(t)) for b in fresh for t in list(b.parameters()) + list(b.buffers())
        )
        kept_bytes = sum(int(_group_nbytes(reuse[id(b)])) for b in streamed if id(b) in reuse)
        budget = _pin_budget_mib()
        replaced = need if replaces_counted and pin_replaces_host_enabled() else 0
        # Only where the credit lets the pin fit; pinned owners keep their cache as before.
        release_after_forward = bool(
            release_after_forward
            and replaced
            and max_pin_bytes is not None
            and need > int(max_pin_bytes)
        )
        if max_pin_bytes is not None and need - replaced > int(max_pin_bytes):
            refused = (
                f"{need / 1e9:.1f} GB to pin exceeds the {max(0, int(max_pin_bytes)) / 1e9:.1f} GB the host plan "
                "leaves for pinned copies"
            )
        elif budget is not None and need + int(reserve_bytes) > int(budget) << 20:
            refused = (
                f"{need / 1e9:.1f} GB to pin (+{int(reserve_bytes) / 1e9:.1f} GB reserved) exceeds the "
                f"{budget / 1024:.1f} GiB host pin budget"
            )
    if refused is None:
        try:
            go = _go()
            group_cls = go.ModuleGroup
        except Exception as exc:  # noqa: BLE001 - an older diffusers
            refused = f"diffusers has no ModuleGroup ({type(exc).__name__})"
    if refused is not None:
        if logger is not None:
            logger.info(
                "diffusion.memory: %s keeps its pageable streamer (%s)",
                type(owner).__name__,
                refused,
            )
        return None
    onload = torch.device(device)
    streamer = PrefetchedListStreamer()
    # a failure puts newly streamed members back here
    origin: dict = {}
    release = None
    try:
        from .diffusion_memory import install_group_offload_buffer_restore

        # diffusers restores only parameters; buffer weights (int8 encoder) would otherwise stay on the device
        install_group_offload_buffer_restore()
        from .diffusion_pinned_arena import packable_bytes, pinned_arena_for_group_offload

        for block in fresh:
            origin[id(block)] = _module_device(block)
            block.to("cpu")
        tensors = [t for b in fresh for t in list(b.parameters()) + list(b.buffers())]
        try:
            expected = packable_bytes(tensors)
        except Exception:  # noqa: BLE001 - whole slabs, as without a size
            expected = None
        stream = next(
            (g.stream for g in reuse.values() if getattr(g, "stream", None) is not None),
            None,
        ) or torch.cuda.Stream(device = onload)
        streamer.arenas = list(reuse_arenas)
        release = (
            mapped_source_releaser()
            if fresh and pin_release_mapped_needed(need, budget, reserve_bytes)
            else None
        )
        with pinned_arena_for_group_offload(expected_bytes = expected) as arena:
            for block in streamed:
                if keep_going is not None and not keep_going(block):
                    streamed = streamed[: len(streamer.groups)]
                    if not streamed:
                        raise RuntimeError("no room for the first member")
                    indices = indices[: len(streamed)]
                    need = sum(int(_group_nbytes(group)) for group in streamer.groups)
                    replaced = min(replaced, need)
                    break
                group = reuse.get(id(block))
                sources = _cpu_leaves(block) if release is not None and group is None else ()
                if group is None:
                    group = group_cls(
                        modules = [block],
                        offload_device = torch.device("cpu"),
                        onload_device = onload,
                        offload_leader = block,
                        onload_leader = block,
                        non_blocking = True,
                        stream = stream,
                        record_stream = True,
                        low_cpu_mem_usage = False,
                    )
                    streamer._fresh.append(group)
                type(group).offload_(group)
                streamer.groups.append(group)
                if sources:
                    # per member, so the mapped source never piles up beside the pins
                    release(block, sources)
                    sources = ()
        streamer.arena = arena
        released = release.finish() if release is not None else 0
        release = None
        if released and logger is not None:
            logger.info(
                "diffusion.memory: %s unmapped %.2f GB of checkpoint pages its pinned copies replaced",
                type(owner).__name__,
                released / 1e9,
            )
        for block in kept_resident:
            block.to(onload)
        pf = GroupPrefetcher(owner, streamer.groups, onload, depth)
        pf.fence_first = True
        if seed_list_order_enabled():
            # a forward leaving list order stops prefetching (``onload``); ``end`` records the order that ran
            pf.order = [id(g) for g in streamer.groups]
        disable = getattr(getattr(torch, "compiler", None), "disable", None)

        def _eager(fn: Any) -> Any:
            return disable(fn) if callable(disable) else fn

        for group, block in zip(streamer.groups, streamed):

            def onload_(
                *_a: Any,
                _g: Any = group,
                **_k: Any,
            ) -> None:
                pf.onload(_g)

            def offload_(
                *_a: Any,
                _g: Any = group,
                **_k: Any,
            ) -> None:
                pf.offload(_g)

            group.onload_ = _eager(onload_)
            group.offload_ = _eager(offload_)
            group._unsloth_prefetch_onload = group.onload_
            group._unsloth_prefetcher = pf
            streamer.handles.append(
                block.register_forward_pre_hook(_eager(lambda *_a, _g = group: _g.onload_()))
            )
            streamer.handles.append(
                block.register_forward_hook(_eager(lambda *_a, _g = group: _g.offload_()))
            )

        def _begin(*_a: Any, **_k: Any) -> None:
            pf.begin()
            pf.kick()  # the first streamed members copy while the resident ones run

        def _end(_module: Any, _args: Any, out: Any) -> None:
            _end_stream_forward(pf, release_after_forward, aborted = forward_raised(out))

        streamer.handles.append(owner.register_forward_pre_hook(_eager(_begin)))
        streamer.handles.append(owner.register_forward_hook(_eager(_end), always_call = True))
        streamer.prefetcher = pf
        streamer.streamed = len(streamed)
        streamer.streamed_indices = list(indices)
        streamer.spread = bool(spread)
        streamer.pinned_bytes = int(need) + int(kept_bytes)
        streamer.replaced_bytes = int(replaced)
        bump_placement_epoch()
    except Exception as exc:  # noqa: BLE001 - the caller's pageable streamer takes the members as they are now
        if release is not None:
            release.finish()
        detached = streamer._unhook(offload = False)
        for group in streamer._fresh:
            cpu = getattr(group, "cpu_param_dict", None)
            if isinstance(cpu, dict):
                cpu.clear()
        del detached
        for block in fresh:
            try:
                block.to(origin.get(id(block)) or "cpu")
            except Exception:  # noqa: BLE001
                pass
        if logger is not None:
            logger.warning(
                "diffusion.memory: pinned prefetch streaming unavailable for %s (%s)",
                type(owner).__name__,
                exc,
            )
        return None
    if logger is not None:
        payload = getattr(arena, "payload_bytes", 0) if arena is not None else 0
        logger.info(
            "diffusion.memory: %s streams %d of %d members with pinned copies (%.2f GB) and event-fenced prefetch "
            "(%d ahead)%s%s",
            type(owner).__name__,
            len(streamed),
            len(blocks),
            payload / 1e9,
            depth,
            " in place of the host copies the plan counts" if replaced else "",
            " spread among the resident ones" if spread and kept_resident else "",
        )
    return streamer
