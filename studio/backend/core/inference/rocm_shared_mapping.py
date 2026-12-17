# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Re-point host weights that are views of a private file mapping at a read-only shared mapping of the same bytes.

Safetensors (``UntypedStorage.from_file(shared = False)``) and Studio's GGUF reader (numpy mode "c") map checkpoints
MAP_PRIVATE. On ROCm, a host to device copy from such pages breaks copy-on-write: every page copied becomes dirty
anonymous memory (a 2 GiB probe on an R9700: +2048 MiB Anonymous; the same copy on CUDA: +0). Under an enforcing
cgroup that is a SIGKILL, since anonymous memory cannot be dropped the way clean file pages can: LTX-2.5 at
1280x704x121 grew the encoder worker to 11.7 GB and the server to 15.8 GB anonymous on a 16 GiB pod. A read-only
MAP_SHARED view of the same file copies at the same speed and stays clean page cache.

Only clean views move: a page already turned anonymous (written, or copied before this ran) may differ from the file,
so its tensor keeps the private view. ``UNSLOTH_ROCM_SHARED_MAPPING=0`` turns this off, ``=1`` forces it on any Linux
host (tests). The new views are read-only: an in-place write into one faults, so this runs only on inference weights.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Iterable, Optional

SHARED_MAPPING_ENV = "UNSLOTH_ROCM_SHARED_MAPPING"
_PAGEMAP_PRESENT = 1 << 63
_PAGEMAP_SWAPPED = 1 << 62
_PAGEMAP_FILE_OR_SHARED = 1 << 61


def shared_mapping_wanted(torch: Any = None) -> bool:
    raw = (os.environ.get(SHARED_MAPPING_ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return False
    if not sys.platform.startswith("linux"):
        return False
    if raw in ("1", "on", "true", "yes", "force"):
        return True
    if torch is None:
        try:
            import torch  # noqa: F811
        except Exception:  # noqa: BLE001
            return False
    from .rocm_bf16 import is_rocm_torch

    return is_rocm_torch(torch)


def _private_file_maps(maps_path: str = "/proc/self/maps") -> list:
    """``(start, end, file_offset, path)`` of every private mapping of a regular file, sorted by start."""
    out = []
    try:
        with open(maps_path, "r", encoding = "utf-8", errors = "replace", newline = "\n") as fh:
            for line in fh:
                fields = line.split(None, 5)
                if len(fields) < 6:
                    continue
                perms, path = fields[1], fields[5].rstrip("\n")
                if (
                    len(perms) < 4
                    or perms[3] != "p"
                    or not path.startswith("/")
                    or fields[4] == "0"
                ):
                    continue
                if path.endswith(" (deleted)"):
                    continue
                lo, _, hi = fields[0].partition("-")
                out.append((int(lo, 16), int(hi, 16), int(fields[2], 16), path, int(fields[4])))
    except (OSError, ValueError):
        return []
    out.sort()
    return out


def _find(maps: list, start: int, end: int) -> Optional[tuple]:
    import bisect

    i = bisect.bisect_right(maps, (start, float("inf"))) - 1
    if i >= 0:
        lo, hi = maps[i][0], maps[i][1]
        if lo <= start and end <= hi:
            return maps[i]
    return None


def _pages_clean(fd: int, start: int, end: int) -> bool:
    """True when no page of ``[start, end)`` is anonymous memory (a broken copy-on-write), resident or swapped out."""
    import numpy as np

    page = os.sysconf("SC_PAGE_SIZE")
    first, last = start // page, (end + page - 1) // page
    step = 1 << 16
    for index in range(first, last, step):
        count = min(step, last - index)
        raw = os.pread(fd, count * 8, index * 8)
        if len(raw) != count * 8:
            return False
        flags = np.frombuffer(raw, dtype = np.uint64)
        present = (flags & np.uint64(_PAGEMAP_PRESENT)) != 0
        file_backed = (flags & np.uint64(_PAGEMAP_FILE_OR_SHARED)) != 0
        swapped = (flags & np.uint64(_PAGEMAP_SWAPPED)) != 0
        if bool((present & ~file_backed).any() or swapped.any()):
            return False
    return True


def _dirty_ranges(smaps_path: str = "/proc/self/smaps") -> Optional[list]:
    dirty: list = []
    span = None
    try:
        with open(smaps_path, "r", encoding = "utf-8", errors = "replace", newline = "\n") as fh:
            for line in fh:
                key, _, rest = line.partition(" ")
                if "-" in key and not key.endswith(":"):
                    lo, _, hi = key.partition("-")
                    span = (int(lo, 16), int(hi, 16))
                elif span is None or (dirty and dirty[-1] == span):
                    continue
                elif key in ("Anonymous:", "Swap:"):
                    if int(rest.split()[0]) != 0:
                        dirty.append(span)
                elif key == "VmFlags:" and "ht" in rest.split():
                    dirty.append(
                        span
                    )  # HugeTLB copy-on-write pages are counted under *_Hugetlb, not Anonymous
    except (OSError, ValueError, IndexError):
        return None
    dirty.sort()
    return dirty


def _overlaps(ranges: list, start: int, end: int) -> bool:
    """Overlap, not start match: smaps may split or merge mappings maps showed. ``ranges`` is sorted and disjoint."""
    import bisect

    i = bisect.bisect_left(ranges, (end,))
    return i > 0 and ranges[i - 1][1] > start


def _shared_file(path: str, inode: int, cache: dict) -> Optional[Any]:
    import numpy as np
    import torch

    try:
        st = os.stat(path)
    except OSError:
        return None
    if st.st_ino != inode or st.st_size == 0:
        return None  # replaced on disk since it was mapped: the private view is the only true copy
    # One mapping per file per call; the views keep it alive and it goes with the last of them (no global cache
    # holding a deleted checkpoint's mapping open).
    if path not in cache:
        import warnings
        with warnings.catch_warnings():
            # A read-only numpy array: torch warns that writes are undefined; nothing writes inference weights.
            warnings.simplefilter("ignore")
            cache[path] = torch.from_numpy(np.memmap(path, dtype = np.uint8, mode = "r"))
    return cache[path]


def _span_bytes(t: Any) -> int:
    if t.numel() == 0:
        return 0
    if any(s < 0 for s in t.stride()):
        return -1
    last = sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
    return (last + 1) * t.element_size()


def _shared_view(
    t: Any,
    maps: list,
    fd: Optional[int],
    cache: dict,
    dirty: Optional[list] = None,
) -> Optional[Any]:
    """A read-only shared-mapping tensor equal to ``t`` (same dtype, shape, strides), or None."""
    if t.device.type != "cpu" or t.is_pinned() or t.is_sparse:
        return None
    span = _span_bytes(t)
    if span <= 0:
        return None
    start = int(t.data_ptr())
    entry = _find(maps, start, start + span)
    if entry is None:
        return None
    lo, _hi, file_offset, path, inode = entry
    offset = file_offset + (start - lo)
    if offset % t.element_size():
        return None
    if fd is not None:
        if not _pages_clean(fd, start, start + span):
            return None
    elif dirty is None or _overlaps(dirty, start, start + span):
        return None
    base = _shared_file(path, inode, cache)
    if base is None or offset + span > base.numel():
        return None
    view = base[offset : offset + span].view(t.dtype)
    return view.as_strided(tuple(t.shape), tuple(t.stride()), view.storage_offset())


def _plain(t: Any) -> Any:
    import torch
    data = t.data if isinstance(t, torch.nn.Parameter) else t
    return data if type(data) is torch.Tensor else data.as_subclass(torch.Tensor)


def share_mapped_weights(
    modules: Iterable[Any],
    logger: Any = None,
    label: str = "",
    skip: Iterable[Any] = (),
) -> tuple[int, int]:
    """Re-point clean private-file-mapped parameters / buffers of ``modules`` (submodules in ``skip`` excepted) at
    shared read-only views. Returns ``(tensors, bytes)`` moved; never raises."""
    if not shared_mapping_wanted():
        return 0, 0
    moved = moved_bytes = 0
    try:
        import torch

        maps = _private_file_maps()
        if not maps:
            return 0, 0
        fd: Optional[int] = None
        dirty: Optional[list] = None
        try:
            fd = os.open("/proc/self/pagemap", os.O_RDONLY)
        except OSError:
            # tools.py clears PR_SET_DUMPABLE: pagemap then turns root-owned (0400), smaps stays readable.
            dirty = _dirty_ranges()
            if dirty is None:
                return 0, 0
    except Exception:  # noqa: BLE001
        return 0, 0
    try:
        seen: set = set()
        cache: dict = {}
        skipped = {id(m) for m in skip}
        for module in modules:
            if not isinstance(module, torch.nn.Module):
                continue
            for sub in module.modules():
                if id(sub) in skipped:
                    continue
                for table, is_param in ((sub._parameters, True), (sub._buffers, False)):
                    for key, tensor in list(table.items()):
                        if tensor is None or id(tensor) in seen:
                            continue
                        seen.add(id(tensor))
                        try:
                            view = _shared_view(_plain(tensor), maps, fd, cache, dirty)
                            if view is None:
                                continue
                            if is_param:
                                tensor.data = view
                            else:
                                table[key] = view
                                seen.add(id(view))
                            moved += 1
                            moved_bytes += view.numel() * view.element_size()
                        except Exception:  # noqa: BLE001 - that tensor keeps its private view
                            continue
    finally:
        if fd is not None:
            os.close(fd)
    if moved and logger is not None:
        try:
            logger.info(
                "diffusion.memory: %s%d mapped host weights (%d MiB) read through a shared read-only mapping "
                "(a ROCm copy to the card would turn private mapped pages into anonymous memory)",
                f"{label}: " if label else "",
                moved,
                moved_bytes >> 20,
            )
        except Exception:  # noqa: BLE001
            pass
    return moved, moved_bytes


class SharedCopySources:
    """Read-only shared views for one copy's source, never kept on a module; never raises (None = private source).
    ``/proc/self/maps`` is reread per view: a cached map resolves reused window addresses to stale offsets. pagemap
    is opened per view, so an interrupted build holds no descriptor."""

    def __init__(self) -> None:
        self._ready: Optional[bool] = None
        self._pagemap = False
        self._dirty: Optional[list] = None
        self._cache: dict = {}
        self.views = 0
        self.bytes = 0

    def _open(self) -> bool:
        if self._ready is None:
            self._ready = False
            try:
                if shared_mapping_wanted():
                    try:
                        os.close(os.open("/proc/self/pagemap", os.O_RDONLY))
                        self._pagemap = True
                    except OSError:
                        self._dirty = _dirty_ranges()
                    self._ready = self._pagemap or self._dirty is not None
            except Exception:  # noqa: BLE001
                self._ready = False
        return bool(self._ready)

    def view(self, tensor: Any) -> Optional[Any]:
        if not self._open():
            return None
        fd: Optional[int] = None
        try:
            maps = _private_file_maps()
            if not maps:
                return None
            if self._pagemap:
                fd = os.open("/proc/self/pagemap", os.O_RDONLY)
            got = _shared_view(_plain(tensor), maps, fd, self._cache, self._dirty)
        except Exception:  # noqa: BLE001
            return None
        finally:
            if fd is not None:
                os.close(fd)
        if got is not None:
            self.views += 1
            self.bytes += got.numel() * got.element_size()
        return got

    def close(self) -> None:
        self._cache.clear()
        self._ready = None
        self._pagemap = False
        self._dirty = None


def share_pipeline_mapped_weights(pipe: Any, logger: Any = None) -> tuple[int, int]:
    components = getattr(pipe, "components", None)
    if not isinstance(components, dict) or not shared_mapping_wanted():
        return 0, 0
    # LoRA-merged quantized layers are rewritten in place on a weight change, which a read-only view would fault on
    # (a layer only a zero-weight adapter touches is still clean at this point).
    from .diffusion_lora_quant_merge import _MERGED_ATTR

    state = getattr(pipe, _MERGED_ATTR, None)
    layers = state.get("layers") if isinstance(state, dict) else None
    skip = [getattr(e, "module", None) for e in layers or ()]
    modules = list(components.values())
    # LTX-2.5 holds its ~1 GB spatial latent upsampler beside pipe.components so the placement plan leaves it alone.
    upsampler = getattr(pipe, "_unsloth_ltx25_upsampler", None)
    if upsampler is not None and all(upsampler is not m for m in modules):
        modules.append(upsampler)
    return share_mapped_weights(modules, logger, skip = skip)
