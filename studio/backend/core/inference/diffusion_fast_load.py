# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Byte-neutral image-load I/O. Off: UNSLOTH_DIFFUSION_PREFETCH=0, UNSLOTH_DIFFUSION_FAST_UPLOAD=0."""

from __future__ import annotations

import contextlib
import json
import os
import re
import sys
import threading
import time
from typing import Any, Iterable, Iterator, Optional, Sequence

from . import card_room_ahead, page_read_ahead

PREFETCH_ENV = "UNSLOTH_DIFFUSION_PREFETCH"
# "0": every slice is read whole, its page-cache-resident chunks included.
PREFETCH_SKIP_CACHED_ENV = "UNSLOTH_DIFFUSION_PREFETCH_SKIP_CACHED"
PREFETCH_TE_ENV = "UNSLOTH_DIFFUSION_PREFETCH_TE"
FAST_UPLOAD_ENV = "UNSLOTH_DIFFUSION_FAST_UPLOAD"
FAST_UPLOAD_GGUF_ENV = "UNSLOTH_DIFFUSION_FAST_UPLOAD_GGUF"
# "0": a Windows ROCm integrated GPU keeps the stock per-tensor ``.to()`` (see _windows_rocm_igpu_ring)
FAST_UPLOAD_WINDOWS_IGPU_ENV = "UNSLOTH_DIFFUSION_FAST_UPLOAD_WINDOWS_IGPU"
FAST_UPLOAD_SPARK_ENV = "UNSLOTH_DIFFUSION_FAST_UPLOAD_SPARK"
_SWITCH_OFF = ("0", "off", "false", "no")

_PREFETCH_THREADS = 8
_PREFETCH_READ_BYTES = 64 << 20
_PREFETCH_MIN_BYTES = 256 << 20
_PREFETCH_THREAD_PREFIX = "unsloth-image-prefetch"
_PREFETCH_TE_THREAD_PREFIX = _PREFETCH_THREAD_PREFIX + "-te"
_PREFETCH_TE_THREADS = 1
_PREFETCH_TE_READ_BYTES = 1 << 20

_UPLOAD_THREADS = 8
_UPLOAD_CHUNK_BYTES = 16 << 20
_UPLOAD_BUFFERS = 16
_UPLOAD_MIN_TENSOR_BYTES = 1 << 20
_UPLOAD_MIN_TOTAL_BYTES = 256 << 20

# variant=None: from_pretrained never opens *.fp16.safetensors-style twins; variant="fp16" opens only those.
_DEFAULT_WEIGHT_RE = re.compile(
    r"^(?:diffusion_pytorch_model|model)(?:-\d{5}-of-\d{5})?\.safetensors$"
)
_FP16_WEIGHT_RE = re.compile(r"^(?:diffusion_pytorch_model|model)\.fp16\.safetensors$")
_DENOISER_COMPONENTS = ("transformer", "unet")


def _switch_on(env: str) -> bool:
    return (os.environ.get(env) or "").strip().lower() not in _SWITCH_OFF


def prefetch_enabled() -> bool:
    return _switch_on(PREFETCH_ENV)


def te_prefetch_enabled() -> bool:
    return prefetch_enabled() and _switch_on(PREFETCH_TE_ENV)


def fast_upload_enabled() -> bool:
    return _switch_on(FAST_UPLOAD_ENV)


class LoadPrefetch:
    """Handle on a running prefetch: ``stop`` ends the reads at the next request boundary."""

    def __init__(
        self,
        files: list[str],
        need: int,
        threads: list[threading.Thread],
        stop: threading.Event,
        read: Optional[list] = None,
    ):
        self.files = files
        self.need = need
        self.threads = threads
        self._stop = stop
        self._read = read if read is not None else []

    @property
    def read_bytes(self) -> int:
        return sum(self._read)

    def stop(self) -> None:
        self._stop.set()

    def join(self, timeout: Optional[float] = None) -> bool:
        for thread in self.threads:
            thread.join(timeout)
        return not any(thread.is_alive() for thread in self.threads)


def _uncached_bytes(path: str) -> int:
    from .video_ltx2 import _uncached_bytes as uncached
    return uncached(path)


_LSB = bytes(b & 1 for b in range(256))  # mincore defines only bit 0 of each byte
_LIBC: list = []


def _mincore() -> Any:
    if not _LIBC:
        import ctypes

        libc = ctypes.CDLL(None, use_errno = True)
        libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        _LIBC.append(libc.mincore)
    return _LIBC[0]


def _chunk_resident(mapped: Any, start: int, length: int) -> bool:
    """True when every page of the chunk is in the page cache; False when it cannot tell."""
    import ctypes
    import mmap

    try:
        page = mmap.PAGESIZE
        first = start - start % page
        span = start + length - first
        pages = (span + page - 1) // page
        mincore = _mincore()
        anchor = ctypes.c_char.from_buffer(mapped, first)
        try:
            vector = (ctypes.c_ubyte * pages)()
            if mincore(ctypes.addressof(anchor), ctypes.c_size_t(span), vector) != 0:
                return False
            return b"\x00" not in bytes(vector).translate(_LSB)
        finally:
            del anchor
    except Exception:  # noqa: BLE001 - unknown residency: read it
        return False


def _residency_map(path: str) -> Any:
    """A mapping for ``mincore``, or None (non-Linux, switch off, unmappable)."""
    import sys

    if not sys.platform.startswith("linux") or not _switch_on(PREFETCH_SKIP_CACHED_ENV):
        return None
    try:
        import mmap
        with open(path, "rb") as handle:
            return mmap.mmap(handle.fileno(), 0, access = mmap.ACCESS_COPY)
    except Exception:  # noqa: BLE001
        return None


def _available_host_mib() -> Optional[int]:
    try:
        from .diffusion_memory import _available_system_memory_mib
        return _available_system_memory_mib()
    except Exception:  # noqa: BLE001
        return None


def _on_rotational_disk(path: str) -> bool:
    """True only when sysfs says the file's block device spins: parallel slice reads would seek-thrash it."""
    try:
        return _rotational(os.stat(path).st_dev)
    except Exception:  # noqa: BLE001 - unreadable: not rotational
        return False


def _rotational(device: int) -> bool:
    try:
        base = f"/sys/dev/block/{os.major(device)}:{os.minor(device)}"
        for queue in (os.path.join(base, "queue"), os.path.join(base, "..", "queue")):
            flag = os.path.join(queue, "rotational")
            if os.path.isfile(flag):
                with open(flag, encoding = "utf-8") as handle:
                    return handle.read().strip() == "1"
    except Exception:  # noqa: BLE001 - unknown (non-Linux, overlay, network): not rotational
        pass
    return False


def read_exactly(handle: Any, offset: int, view: memoryview) -> None:
    """Fill ``view`` from an unbuffered file at ``offset``; OSError when the file ends first."""
    handle.seek(offset)
    got = 0
    while got < len(view):
        read = handle.readinto(view[got:])
        if not read:
            raise OSError(f"{handle.name}: short read at {offset + got}")
        got += read


def _slices(size: int, parts: int) -> list[tuple[int, int]]:
    """``parts`` contiguous [start, end) ranges covering ``size``, aligned to 1 MiB."""
    align = 1 << 20
    step = -(-size // parts)
    step = -(-step // align) * align
    return [(start, min(size, start + step)) for start in range(0, size, step)]


def start_prefetch(
    paths: Sequence[str],
    *,
    logger: Any = None,
    threads: int = _PREFETCH_THREADS,
    min_bytes: int = _PREFETCH_MIN_BYTES,
    after: Optional[LoadPrefetch] = None,
    reserved_bytes: int = 0,
    read_bytes: int = _PREFETCH_READ_BYTES,
    thread_prefix: str = _PREFETCH_THREAD_PREFIX,
    what: str = "",
) -> Optional[LoadPrefetch]:
    page_read_ahead.note(paths)  # skipped here or not, the load reads them
    if not prefetch_enabled():
        return None
    try:
        seen: set[str] = set()
        files: list[str] = []
        for path in paths:
            if not path:
                continue
            real = os.path.realpath(path)
            if real in seen or not os.path.isfile(real):
                continue
            seen.add(real)
            files.append(real)
        pending = []
        need = 0
        for path in files:
            missing = _uncached_bytes(path)
            if missing > 0:
                pending.append(path)
                need += missing
        if not pending or need < min_bytes:
            return None
        if any(_on_rotational_disk(path) for path in pending):
            if logger is not None:
                logger.info("diffusion.prefetch: skipped, the weights are on a rotational disk")
            return None
        available = _available_host_mib()
        reserved = max(0, int(reserved_bytes or 0))
        threads = max(1, int(threads))
        largest = max(os.path.getsize(path) for path in pending)
        buffer_bytes = max(1 << 20, min(int(read_bytes), -(-largest // threads)))
        if available is not None:
            # each worker's read buffer counts too: fewer workers before none
            room = (int(available) << 20) // 2 - need - reserved
            threads = max(1, min(threads, room // buffer_bytes))
        if (
            available is None
            or need + reserved + threads * buffer_bytes > (int(available) << 20) // 2
        ):
            if logger is not None:
                logger.info(
                    "diffusion.prefetch: skipped%s, %.1f GiB uncached against %s MiB available host RAM",
                    what,
                    (need + reserved) / 2**30,
                    available,
                )
            return None
        # Thread i reads slice i of every file, files in load order, so the first file is warm first.
        plan: list[list[tuple[str, int, int]]] = [[] for _ in range(threads)]
        for path in pending:
            for index, (start, end) in enumerate(_slices(os.path.getsize(path), threads)):
                plan[index].append((path, start, end))
    except Exception as exc:  # noqa: BLE001 - a prefetch is only a hint
        if logger is not None:
            logger.debug("diffusion.prefetch: skipped (%r)", exc)
        return None

    stop = threading.Event()
    read = [0] * len(plan)

    def _worker(index: int, jobs: list[tuple[str, int, int]]) -> None:
        if after is not None:
            while not stop.is_set() and not after.join(0.25):
                pass
        if stop.is_set():
            return
        buffer = bytearray(buffer_bytes)
        view = memoryview(buffer)
        try:
            for path, start, end in jobs:
                if stop.is_set():
                    return
                mapped = _residency_map(path)
                try:
                    with open(path, "rb", buffering = 0) as handle:
                        at = start
                        while at < end and not stop.is_set():
                            want = min(buffer_bytes, end - at)
                            if mapped is not None and _chunk_resident(mapped, at, want):
                                at += want
                                continue
                            handle.seek(at)
                            got = handle.readinto(view[:want])
                            if not got:
                                break
                            at += got
                            read[index] += got
                finally:
                    if mapped is not None:
                        mapped.close()
        except Exception:  # noqa: BLE001 - a prefetch is only a hint
            pass

    workers = []
    for index, jobs in enumerate(plan):
        if not jobs:
            continue
        thread = threading.Thread(
            target = _worker, args = (index, jobs), name = f"{thread_prefix}-{index}", daemon = True
        )
        thread.start()
        workers.append(thread)
    if logger is not None:
        logger.info(
            "diffusion.prefetch: warming %.1f GiB of %d file(s) on %d threads%s",
            need / 2**30,
            len(pending),
            len(workers),
            what,
        )
    return LoadPrefetch(pending, need, workers, stop, read)


def stop_prefetch(handle: Optional[LoadPrefetch]) -> None:
    if handle is not None:
        try:
            handle.stop()
        except Exception:  # noqa: BLE001
            pass


def _snapshot_dir(
    base: Optional[str],
    base_local_dir: Optional[str],
    cache_dir: Optional[str],
    revision: Optional[str] = None,
) -> Optional[str]:
    if base_local_dir and os.path.isdir(base_local_dir):
        return base_local_dir
    if base and os.path.isdir(base):
        return base
    if not base:
        return None
    try:
        from huggingface_hub import try_to_load_from_cache
        for root in (cache_dir, None) if cache_dir else (None,):
            hit = try_to_load_from_cache(
                base,
                "model_index.json",
                cache_dir = root,
                **({"revision": revision} if revision else {}),
            )
            if isinstance(hit, str):
                return os.path.dirname(hit)
    except Exception:  # noqa: BLE001 - uncached (the load downloads it) or an unreadable cache
        return None
    return None


def pipeline_component_files(
    snapshot: Optional[str],
    *,
    skip_denoiser: bool,
    skip_components: Iterable[str] = (),
    variant: Optional[str] = None,
) -> list[str]:
    """The weight files ``from_pretrained`` reads from a local diffusers snapshot: every component
    ``model_index.json`` names, text encoders first, then the VAE, then the denoiser. Cache only.
    ``variant="fp16"`` names the ``.fp16`` twins instead."""
    if not snapshot:
        return []
    try:
        with open(os.path.join(snapshot, "model_index.json"), "r", encoding = "utf-8") as handle:
            index = json.load(handle)
    except Exception:  # noqa: BLE001
        return []
    components = [
        name
        for name, value in index.items()
        if not name.startswith("_")
        and isinstance(value, (list, tuple))
        and len(value) == 2
        and value[0]
    ]

    def _rank(name: str) -> int:
        if name.startswith("text_encoder"):
            return 0
        if name in _DENOISER_COMPONENTS:
            return 2
        return 1

    skip = set(skip_components or ())
    files: list[str] = []
    for name in sorted(components, key = lambda n: (_rank(n), n)):
        if skip_denoiser and name in _DENOISER_COMPONENTS:
            continue
        if name in skip:
            continue
        folder = os.path.join(snapshot, name)
        if not os.path.isdir(folder):
            continue
        try:
            entries = sorted(os.listdir(folder))
        except OSError:
            continue
        pattern = _FP16_WEIGHT_RE if variant == "fp16" else _DEFAULT_WEIGHT_RE
        for entry in entries:
            if pattern.match(entry):
                path = os.path.join(folder, entry)
                if os.path.isfile(path):
                    files.append(path)
    return files


# A disk is fast from this rate: on an RTX 2080 Ti box a slow one gave one plain reader 350 to 500 MiB/s, 170 beside page faults.
_SLOW_DISK_BPS = 600 << 20
_SLOW_DISK_LOOK_BYTES = 256 << 20
_SLOW_DISK_LOOK_S = 1.0


def _wait_on_a_slow_disk(
    handle: LoadPrefetch,
    check: Any,
    logger: Any = None,
    clock: Any = time.perf_counter,
) -> None:
    """Return once the reader is judged fast (600 MiB/s, after 256 MiB or 1 s), else when it has finished; ``check`` raises for a stopped load."""
    began = clock()
    slow = None
    while not handle.join(0.02):
        if check is not None:
            check()
        spent = clock() - began
        if slow is not None or (
            handle.read_bytes < _SLOW_DISK_LOOK_BYTES and spent < _SLOW_DISK_LOOK_S
        ):
            continue
        rate = handle.read_bytes / max(spent, 1e-6)
        if rate >= _SLOW_DISK_BPS:
            break
        slow = rate
    if logger is not None and slow is not None:
        logger.info(
            "diffusion.prefetch: slow disk (%d MiB/s at first), the load let the reader finish: %.1f GiB in %.1f s",
            slow / 2**20,
            handle.read_bytes / 2**30,
            clock() - began,
        )


@contextlib.contextmanager
def component_read_ahead(
    source: Optional[str],
    given: Iterable[str],
    *,
    cache_dir: Optional[str] = None,
    revision: Optional[str] = None,
    check: Any = None,
    logger: Any = None,
) -> Iterator[None]:
    """Around a ``from_pretrained`` of ``source``: one plain reader reads ahead the components it loads itself, not ``given`` (passed in) or the denoiser."""
    handle = None
    try:
        import torch

        from .rocm_bf16 import is_rocm_torch
        if prefetch_enabled() and not is_rocm_torch(torch):
            snapshot = _snapshot_dir(source, None, cache_dir, revision)
            files = [
                path
                for path in pipeline_component_files(
                    snapshot, skip_denoiser = True, skip_components = tuple(given)
                )
                # Wan 2.2 14B has a second denoiser, transformer_2
                if "transformer" not in os.path.basename(os.path.dirname(path))
            ]
            if files:
                with open(os.path.join(snapshot, "model_index.json"), encoding = "utf-8") as index:
                    order = list(json.load(index))
                files.sort(key = lambda path: order.index(os.path.basename(os.path.dirname(path))))
                handle = start_prefetch(
                    files, logger = logger, threads = 1, read_bytes = 8 << 20, what = " (video load)"
                )
    except Exception as exc:  # noqa: BLE001 - a prefetch is only a hint
        if logger is not None:
            logger.debug("diffusion.prefetch: skipped (%r)", exc)
    try:
        if handle is not None:
            _wait_on_a_slow_disk(handle, check, logger)
        yield
    finally:
        stop_prefetch(handle)


def te_precast_components(fam: Any, base: str, te_quant_mode: Any, target: Any) -> frozenset:
    """Encoders a hosted pre-cast checkpoint replaces; a runtime cast still reads the dense shards."""
    try:
        from .diffusion_te_prequant import te_prequant_sources_for_base
        return frozenset(
            te_prequant_sources_for_base(fam, base, te_quant_mode = te_quant_mode, target = target)
        )
    except Exception:  # noqa: BLE001 - a prefetch is only a hint
        return frozenset()


def te_precast_files(
    fam: Any,
    base: Optional[str],
    te_quant_mode: Any,
    target: Any,
    *,
    cache_dir: Optional[str] = None,
) -> list[str]:
    if not base:
        return []
    try:
        from .diffusion_comfy_components import active_component_overrides
        from .diffusion_te_prequant import (
            te_candidate_filenames,
            te_candidate_is_readable,
            te_prequant_mirror_path,
            te_prequant_sources_for_base,
        )

        sources = te_prequant_sources_for_base(
            fam, base, te_quant_mode = te_quant_mode, target = target
        )
        overrides = active_component_overrides()
        supplied = set(getattr(overrides, "files", None) or ())
        roots = tuple(dict.fromkeys((cache_dir, None)))
        out: list[str] = []
        for component, source in sources.items():
            if component in supplied:
                continue
            if getattr(source, "kind", None) == "path":
                path = os.path.expanduser(str(source.location))
                if os.path.isfile(path):
                    out.append(path)
                continue
            if getattr(source, "kind", None) != "repo":
                continue
            if getattr(source, "cached_snapshot_path", None):
                from .diffusion_te_prequant import _cached_pick_path

                pinned = _cached_pick_path(source)
                if pinned is not None:
                    out.append(pinned)
                continue
            names = [n for n in te_candidate_filenames(source) if te_candidate_is_readable(n)]
            hit = next(
                (m for m in (te_prequant_mirror_path(source.location, n) for n in names) if m),
                None,
            )
            if hit is None and names:
                from huggingface_hub import try_to_load_from_cache

                # Only names[0]: the loader requests it online even when a fallback is cached.
                for root in roots:
                    cached = try_to_load_from_cache(source.location, names[0], cache_dir = root)
                    if isinstance(cached, str) and os.path.isfile(cached):
                        hit = cached
                        break
            if hit is not None:
                out.append(hit)
        return out
    except Exception:  # noqa: BLE001 - a prefetch is only a hint
        return []


def start_te_prefetch(
    paths: Sequence[str],
    *,
    after: Optional[LoadPrefetch] = None,
    logger: Any = None,
    min_bytes: int = _PREFETCH_MIN_BYTES,
) -> Optional[LoadPrefetch]:
    """Single thread, 1 MiB reads: 8 threads x 64 MiB slowed the int8 probe warm-up from 32 to 51 s on a Colab L4."""
    if not te_prefetch_enabled() or not paths or after is None:
        return None
    try:
        return start_prefetch(
            paths,
            logger = logger,
            after = after,
            threads = _PREFETCH_TE_THREADS,
            read_bytes = _PREFETCH_TE_READ_BYTES,
            min_bytes = min_bytes,
            reserved_bytes = after.need,
            thread_prefix = _PREFETCH_TE_THREAD_PREFIX,
            what = " (text encoder, after the load prefetch)",
        )
    except Exception as exc:  # noqa: BLE001
        if logger is not None:
            logger.debug("diffusion.prefetch: text encoder read-ahead skipped (%r)", exc)
        return None


def start_load_prefetch(
    fam: Any,
    base: Optional[str],
    *,
    base_local_dir: Optional[str] = None,
    prequant_scheme: Optional[str] = None,
    prequant_path_override: Optional[str] = None,
    native_resident_act: Optional[bool] = None,
    prequant_base_repo: Optional[str] = None,
    text_encoders_replaced: Iterable[str] = (),
    cache_dir: Optional[str] = None,
    logger: Any = None,
    variant: Optional[str] = None,
    target: Any = None,
    resident_with: Optional[Iterable[str]] = None,
) -> Optional[LoadPrefetch]:
    """Prefetch what a diffusers pipeline load of ``base`` will read. Never raises.

    ``resident_with``: the text encoder files read beside it when the whole model stays on the card (None: it does not);
    the card's memory for a hosted or stored INT8 denoiser and these files is then taken ahead (``card_room_ahead``)."""
    if not prefetch_enabled():
        return None
    try:
        paths: list[str] = []
        snapshot = _snapshot_dir(base, base_local_dir, cache_dir)
        native = None
        seeded = False
        if prequant_scheme:
            from .diffusion_denoiser_prequant import denoiser_prequant_source
            from .diffusion_prequant import _NATIVE_CONVROT_READ, cached_checkpoint_path
            from .diffusion_rocm_hosted_int8 import rocm_convrot_source, rocm_native_read_scope

            location = None
            # A Radeon reads the hosted ConvRot file itself; outside its scope only the dense shards are found.
            with rocm_native_read_scope(target, prequant_scheme):
                source = denoiser_prequant_source(
                    fam,
                    prequant_scheme,
                    base_repo = prequant_base_repo or base,
                    path_override = prequant_path_override,
                    # Only a cached file is prefetched, so its header is judged from the cache, never the Hub.
                    local_files_only = True,
                    cache_dir = cache_dir,
                )
                if getattr(source, "kind", None) == "repo":
                    if _NATIVE_CONVROT_READ.get():
                        source = rocm_convrot_source(source) or source
                    location = cached_checkpoint_path(source, cache_dir = cache_dir)
            if source is not None:
                if getattr(source, "kind", None) != "repo":
                    location = getattr(source, "location", None)
                if location and os.path.isfile(str(location)):
                    paths.append(str(location))
                    seeded = True
        elif (
            native_resident_act is not None
            # Windows reads nothing ahead here, but the open page's list and the card's memory go by these files.
            and (sys.platform.startswith("linux") or sys.platform == "win32")
            and _switch_on("UNSLOTH_DIFFUSION_NATIVE_CACHE_PREFETCH")
        ):
            from .diffusion_native_cache import resident_prefetch_path
            native = resident_prefetch_path(
                fam, snapshot, prequant_base_repo or base, native_resident_act
            )
            seeded = native is not None
        paths += pipeline_component_files(
            snapshot,
            skip_denoiser = seeded,
            skip_components = text_encoders_replaced,
            variant = variant,
        )
        if native:
            paths.append(native)
        if seeded and resident_with is not None:
            card_room_ahead.start(
                [*paths, *resident_with], getattr(target, "torch_device", None), logger
            )
        return start_prefetch(paths, logger = logger)
    except Exception as exc:  # noqa: BLE001 - a prefetch is only a hint
        if logger is not None:
            logger.debug("diffusion.prefetch: skipped (%r)", exc)
        return None


def _gguf_parameter_class() -> Optional[type]:
    if not _switch_on(FAST_UPLOAD_GGUF_ENV):
        return None
    module = sys.modules.get("diffusers.quantizers.gguf.utils")
    return getattr(module, "GGUFParameter", None) if module is not None else None


def _upload_candidates(modules: Sequence[Any], device: Any) -> list[Any]:
    """Plain, dense, contiguous CPU parameters and buffers worth a ring slot, each tensor once."""
    import torch

    gguf = _gguf_parameter_class()
    out: list[Any] = []
    seen: set[int] = set()
    for module in modules:
        if module is None or not hasattr(module, "parameters"):
            continue
        tensors = list(module.parameters()) + list(module.buffers())
        for tensor in tensors:
            if id(tensor) in seen:
                continue
            seen.add(id(tensor))
            if type(tensor) not in (torch.Tensor, torch.nn.Parameter) and (
                gguf is None or type(tensor) is not gguf
            ):
                continue
            if tensor.device.type != "cpu" or tensor.is_sparse or tensor.is_quantized:
                continue
            if not tensor.is_contiguous() or tensor.storage_offset() < 0:
                continue
            if tensor.numel() * tensor.element_size() < _UPLOAD_MIN_TENSOR_BYTES:
                continue
            out.append(tensor)
    return out


def _wrapper_subclass_parts(tensor: Any) -> Optional[tuple[list[str], Any, list[Any]]]:
    """``(inner names, flatten context, inner tensors)`` of a CPU torchao-style wrapper subclass with plain dense
    contiguous CPU inner tensors; else None. Its own ``.to`` copies inside ``__torch_dispatch__``, bypassing the ring."""
    import torch

    try:
        from torch.utils._python_dispatch import is_traceable_wrapper_subclass
    except ImportError:  # noqa: BLE001 - an older torch keeps the subclass's own .to
        return None
    try:
        if not is_traceable_wrapper_subclass(tensor) or tensor.device.type != "cpu":
            return None
        if not callable(getattr(type(tensor), "__tensor_unflatten__", None)):
            return None
        names, ctx = tensor.__tensor_flatten__()
        inner = [getattr(tensor, name) for name in names]
    except Exception:  # noqa: BLE001
        return None
    # A context that records a device (torchao's ``device`` attribute) would come back still naming the host.
    values = (
        ctx.values() if isinstance(ctx, dict) else ctx if isinstance(ctx, (list, tuple)) else (ctx,)
    )
    if (isinstance(ctx, dict) and "device" in ctx) or any(
        isinstance(v, torch.device) for v in values
    ):
        return None
    for part in inner:
        if type(part) is not torch.Tensor or part.device.type != "cpu":
            return None
        if (
            part.is_sparse
            or part.is_quantized
            or not part.is_contiguous()
            or part.storage_offset() < 0
        ):
            return None
    return list(names), ctx, inner


def _subclass_candidates(
    modules: Sequence[Any], plain_seen: set[int]
) -> list[tuple[Any, list[str], Any, list[Any]]]:
    out: list[tuple[Any, list[str], Any, list[Any]]] = []
    seen: set[int] = set()
    for module in modules:
        if module is None or not hasattr(module, "parameters"):
            continue
        for tensor in list(module.parameters()) + list(module.buffers()):
            if id(tensor) in seen or id(tensor) in plain_seen:
                continue
            seen.add(id(tensor))
            parts = _wrapper_subclass_parts(tensor)
            if parts is not None:
                out.append((tensor, *parts))
    return out


def _windows_rocm_igpu_ring(device: Any) -> bool:
    """Whether a Windows ROCm integrated GPU (Strix Halo) takes the ring although it pins no host weights.

    There the stock ``.to()`` of a placed pipeline is single threaded page faulting of the mapped weights plus one device
    allocation per tensor: Z-Image-Turbo (13.2 GiB staged) took 8.2-9.1 s on gfx1151 Windows against 1.1 s on Linux,
    and 5.3-5.4 s through the ring. The ring's fill threads fault in parallel and its pinned buffers are transient
    (256 MiB, freed after the copy), so no host copy of the weights stays locked. Linux integrated GPUs keep the
    stock copy."""
    if sys.platform != "win32" or not _switch_on(FAST_UPLOAD_WINDOWS_IGPU_ENV):
        return False
    from .host_pinning import rocm_is_integrated

    return rocm_is_integrated(device)


def _mapped_only_ring(device: Any) -> bool:
    """RTX Spark: the ring takes only mapped-file weights, as the stock ``.to()`` faults those in on one thread."""
    if sys.platform != "win32" or not _switch_on(FAST_UPLOAD_SPARK_ENV):
        return False
    from .host_pinning import cuda_is_integrated

    return cuda_is_integrated(device)


def _with_mapped_weights(sources: list[Any], groups: list[list[Any]]) -> list[Any]:
    from .mapped_file_read import mapped_file_reader

    reader = mapped_file_reader(sources)
    if reader is None:
        return []
    try:
        wanted = {id(t) for t in sources if reader.holds(t)}
    finally:
        reader.close()
    for parts in groups:
        if any(id(part) in wanted for part in parts):
            wanted.update(id(part) for part in parts)
    return [t for t in sources if id(t) in wanted]


def _windows_commit_holds(modules: Sequence[Any]) -> bool:
    """Whether Windows can promise the card's copy of these weights beside their mapped files, with 8 GiB to spare: past
    its limit it grows the page file. The tensor by tensor copy needs less at once."""
    from .windows_free_pages import _RESERVE_MIB, _memory_status_mib

    tensors = {
        id(t): t.numel() * t.element_size()
        for module in modules
        if hasattr(module, "parameters")
        for t in (*module.parameters(), *module.buffers())
        if t.device.type == "cpu"
    }
    return _memory_status_mib()[1] - (sum(tensors.values()) >> 20) >= _RESERVE_MIB


def mapped_upload(
    modules: Sequence[Any],
    device: Any,
    logger: Any = None,
    shared_radeon: bool = False,
) -> Any:
    """The ring where it is the better way for a placed module. ``shared_radeon``: also on a Windows Radeon that shares
    the PC's memory, where it takes all of the card's memory before it reads the files."""
    try:
        import torch
        wanted = torch.device(device).type == "cuda" and (
            _mapped_only_ring(device)
            or (
                shared_radeon and _windows_rocm_igpu_ring(device) and _windows_commit_holds(modules)
            )
        )
    except Exception:  # noqa: BLE001
        wanted = False
    return fast_upload(modules, device, logger = logger) if wanted else contextlib.nullcontext(0)


def _commit_room_mib() -> Optional[int]:
    """MiB that Windows can still promise to programs, with what its page file can grow by. None when unreadable."""
    from utils.host_memory import windows_commit_mib

    from .llama_cpp import _windows_pagefile_state

    commit = windows_commit_mib()
    if commit is None:
        return None
    pagefile = _windows_pagefile_state()
    return commit[0] + (max(0, pagefile.growth_mib) if pagefile is not None else 0)


def _host_room_for(nbytes: int, device: Any = None) -> tuple[bool, str]:
    """The ring holds every device copy before the stock swap frees the host side: on an integrated GPU both come out
    of the same RAM, so it steps aside under the safetensors reader's memory-pressure rule. Not where the copies fit
    the memory that the firmware set aside for the GPU: they take no RAM there. Windows still counts them against RAM
    plus page file (Z-Image-Turbo: 8 GB more at the peak than tensor by tensor), so 8 GiB of that must stay free."""
    from utils.hardware import rocm_windows_apu_own_free_bytes

    from .safetensors_pread import pressure_decision
    from .windows_free_pages import _RESERVE_MIB

    own = rocm_windows_apu_own_free_bytes(device)
    if own is not None and nbytes <= own:
        commit = _commit_room_mib()
        if commit is not None and commit - (nbytes >> 20) >= _RESERVE_MIB:
            return True, f"{own / 1024**3:.1f} GiB of the GPU's own memory are free"
    pressure, reason = pressure_decision(nbytes)
    return not pressure, reason


def _ring_copy(
    sources: list[Any],
    device: Any,
    reader: Any = None,
) -> list[Any]:
    """Device copies of ``sources`` (byte-identical), read through a pinned ring on worker threads. ``reader`` (a
    ``MappedFileReader``) takes what still lies in its file from there."""
    from concurrent.futures import ThreadPoolExecutor

    import torch

    # GGUFParameter re-wraps every view: the ring needs plain aliases.
    sources = [
        src
        if type(src) in (torch.Tensor, torch.nn.Parameter)
        else torch.Tensor._make_subclass(torch.Tensor, src, False)
        for src in sources
    ]
    targets = [torch.empty_like(src, device = device) for src in sources]
    jobs = []
    for src, dst in zip(sources, targets):
        nbytes = src.numel() * src.element_size()
        src8 = src.detach().reshape(-1).view(torch.uint8)
        dst8 = dst.view(-1).view(torch.uint8)
        for offset in range(0, nbytes, _UPLOAD_CHUNK_BYTES):
            jobs.append((src8, dst8, offset, min(_UPLOAD_CHUNK_BYTES, nbytes - offset)))
    if not jobs:
        return targets
    buffers = max(1, min(_UPLOAD_BUFFERS, len(jobs)))
    staging = [
        torch.empty(_UPLOAD_CHUNK_BYTES, dtype = torch.uint8, pin_memory = True) for _ in range(buffers)
    ]
    done: list[Any] = [None] * buffers
    stream = torch.cuda.Stream(device = device)
    # The targets come from the current stream's pool: wait for its queued work before the side stream writes them.
    stream.wait_stream(torch.cuda.current_stream(device))

    views = [memoryview(buffer.numpy()) for buffer in staging] if reader is not None else []

    def _fill(slot: int, src8: Any, offset: int, size: int) -> None:
        event = done[slot]
        if event is not None:
            event.synchronize()
        if reader is not None and reader.fill(views[slot], src8.data_ptr() + offset, size):
            return
        staging[slot][:size].copy_(src8[offset : offset + size])

    try:
        with ThreadPoolExecutor(
            max_workers = _UPLOAD_THREADS, thread_name_prefix = "unsloth-upload"
        ) as pool:
            pending = {}
            for index in range(buffers):
                src8, _dst8, offset, size = jobs[index]
                pending[index] = pool.submit(_fill, index, src8, offset, size)
            with torch.cuda.stream(stream):
                for index, (src8, dst8, offset, size) in enumerate(jobs):
                    slot = index % buffers
                    pending.pop(index).result()
                    dst8[offset : offset + size].copy_(staging[slot][:size], non_blocking = True)
                    event = torch.cuda.Event()
                    event.record(stream)
                    done[slot] = event
                    following = index + buffers
                    if following < len(jobs):
                        nsrc8, _ndst8, noffset, nsize = jobs[following]
                        pending[following] = pool.submit(_fill, slot, nsrc8, noffset, nsize)
            stream.synchronize()
    finally:
        try:
            stream.synchronize()
        except Exception:  # noqa: BLE001
            pass
        del staging, views
        try:
            torch._C._host_emptyCache()
        except Exception:  # noqa: BLE001 - older torch keeps the ring cached
            pass
    # The default stream must not read the targets before the side stream wrote them.
    torch.cuda.current_stream(device).wait_stream(stream)
    return targets


def upload_mapped(
    sources: Iterable[Any],
    device: Any,
    logger: Any = None,
    *,
    windows_igpu: bool = False,
) -> dict:
    """``{id(tensor): device copy}`` of those of ``sources`` that lie in a mapped file, read from it through the ring.
    Windows only (``mapped_file_read``); empty when that does not apply or fails: the caller copies as before.
    ``windows_igpu``: also on a Radeon that shares the PC's memory, with enough of it free."""
    import torch

    from .mapped_file_read import mapped_file_read_enabled, mapped_file_reader

    if not (mapped_file_read_enabled() and fast_upload_enabled()):
        return {}
    reader = None
    try:
        from .host_pinning import host_pinning_allowed

        target = torch.device(device)
        igpu = windows_igpu and _windows_rocm_igpu_ring(target)
        if not (igpu or host_pinning_allowed(target)):
            return {}
        unique = {
            id(t): t
            for t in sources
            if type(t) in (torch.Tensor, torch.nn.Parameter)
            and t.device.type == "cpu"
            and t.is_contiguous()
            and t.numel() * t.element_size() >= _UPLOAD_MIN_TENSOR_BYTES
        }
        reader = mapped_file_reader(unique.values())
        if reader is None:
            return {}
        mapped = [t for t in unique.values() if reader.holds(t)]
        total = sum(t.numel() * t.element_size() for t in mapped)
        if total < _UPLOAD_MIN_TOTAL_BYTES or (igpu and not _host_room_for(total, target)[0]):
            return {}
        with torch.no_grad():
            copies = _ring_copy(mapped, target, reader)
        if logger is not None:
            logger.info(
                "diffusion.fast_upload: %.1f GiB of resident groups onto %s, %.1f GiB read from the file",
                total / 2**30,
                target,
                reader.read_bytes / 2**30,
            )
        return {id(src): dst for src, dst in zip(mapped, copies)}
    except Exception as exc:  # noqa: BLE001 - each group still copies its own weights
        if logger is not None:
            logger.warning("diffusion.fast_upload: groups copy one by one (%s)", exc)
        return {}
    finally:
        if reader is not None:
            reader.close()


def _same_device(a: Any, b: Any) -> bool:
    import torch

    a, b = torch.device(a), torch.device(b)
    if a.type != b.type:
        return False
    if a.type != "cuda":
        return a == b
    index_a = a.index if a.index is not None else torch.cuda.current_device()
    index_b = b.index if b.index is not None else torch.cuda.current_device()
    return index_a == index_b


@contextlib.contextmanager
def fast_upload(
    modules: Sequence[Any],
    device: Any,
    *,
    logger: Any = None,
) -> Iterator[int]:
    """Inside the block, Tensor.to from CPU goes through a ring upload; placement itself is unchanged."""
    staged: dict[int, tuple[Any, Any]] = {}
    mode = copies = None
    failed = False
    ahead = 0
    try:
        if fast_upload_enabled():
            import torch
            from .host_pinning import host_pinning_allowed

            target = torch.device(device)
            pinning_ok = (
                target.type == "cuda" and torch.cuda.is_available() and host_pinning_allowed(target)
            )
            windows_igpu = (
                not pinning_ok
                and target.type == "cuda"
                and torch.cuda.is_available()
                and _windows_rocm_igpu_ring(target)
            )
            mapped_only = (
                not (pinning_ok or windows_igpu)
                and target.type == "cuda"
                and torch.cuda.is_available()
                and _mapped_only_ring(target)
            )
            if pinning_ok or windows_igpu or mapped_only:
                if target.index is None:
                    target = torch.device("cuda", torch.cuda.current_device())
                sources = _upload_candidates(modules, target)
                subclasses = _subclass_candidates(modules, {id(t) for t in sources})
                known = {id(t) for t in sources}
                for _tensor, _names, _ctx, inner in subclasses:
                    for part in inner:
                        if id(part) not in known:
                            known.add(id(part))
                            sources.append(part)
                if mapped_only:
                    sources = _with_mapped_weights(sources, [parts[3] for parts in subclasses])
                total = sum(t.numel() * t.element_size() for t in sources)
                ahead = card_room_ahead.hand_over()
                room, room_reason = (
                    (True, "")
                    if not windows_igpu
                    else _host_room_for(max(0, total - ahead), target)
                )
                if not room:
                    sources = []
                    if logger is not None:
                        logger.info(
                            "diffusion.fast_upload: stock copy on this Windows ROCm integrated GPU (%s)",
                            room_reason,
                        )
                if sources and total >= _UPLOAD_MIN_TOTAL_BYTES:
                    from .mapped_file_read import mapped_file_reader

                    reader = mapped_file_reader(sources)
                    try:
                        with torch.no_grad():
                            copies = (
                                _ring_copy(sources, target)
                                if reader is None
                                else _ring_copy(sources, target, reader)
                            )
                    finally:
                        if reader is not None:
                            reader.close()
                    if ahead:
                        torch.cuda.empty_cache()  # blocks no weight went into
                    staged = {id(src): (src, dst) for src, dst in zip(sources, copies)}
                    wrapped = {
                        id(tensor): (tensor, names, ctx, inner)
                        for tensor, names, ctx, inner in subclasses
                    }
                    mode = _StagedTo(staged, target, wrapped)
                    if logger is not None:
                        logger.info(
                            "diffusion.fast_upload: staged %.1f GiB in %d tensor(s) onto %s%s%s",
                            total / 2**30,
                            len(sources),
                            target,
                            f" ({len(wrapped)} quantized weight(s))" if wrapped else "",
                            f", {reader.read_bytes / 2**30:.1f} GiB read from the file"
                            if reader is not None
                            else "",
                        )
    except Exception as exc:  # noqa: BLE001 - the stock .to() still runs inside the block
        if logger is not None:
            logger.warning("diffusion.fast_upload: falling back to the stock copy (%s)", exc)
        failed = True
    if failed:
        # out here the traceback no longer holds the partial device copies: the stock copy needs that memory
        staged, mode, copies = {}, None, None
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    if mode is None:
        yield 0
        if ahead:
            torch.cuda.empty_cache()  # what the stock copy left of it
        return
    with mode:
        yield len(staged)
    staged.clear()


def _staged_to_class():
    from torch.overrides import TorchFunctionMode
    class _StagedToMode(TorchFunctionMode):
        """Answers ``Tensor.to`` for a staged source with its device copy; every other call runs as usual."""

        def __init__(
            self,
            staged: dict[int, tuple[Any, Any]],
            device: Any,
            wrapped: Optional[dict[int, tuple[Any, list[str], Any, list[Any]]]] = None,
        ):
            super().__init__()
            self.staged = staged
            self.device = device
            self.wrapped = wrapped or {}

        def _wrapped_copy(self, tensor: Any, device: Any, dtype: Any) -> Any:
            hit = self.wrapped.get(id(tensor))
            if hit is None or hit[0] is not tensor:
                return None
            if not _same_device(device, self.device) or (
                dtype is not None and dtype != tensor.dtype
            ):
                return None
            _tensor, names, ctx, inner = hit
            parts = {}
            for name, part in zip(names, inner):
                staged = self.staged.get(id(part))
                if staged is None or staged[0] is not part:
                    return None
                parts[name] = staged[1]
            out = type(tensor).__tensor_unflatten__(parts, ctx, tensor.size(), tensor.stride())
            if type(out) is not type(tensor) or not _same_device(out.device, self.device):
                return None
            return out

        def __torch_function__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            import torch

            kwargs = kwargs or {}
            if func is torch.Tensor.to and args:
                hit = self.staged.get(id(args[0]))
                if hit is not None and hit[0] is args[0]:
                    try:
                        device, dtype, _non_blocking, memory_format = torch._C._nn._parse_to(
                            *args[1:], **kwargs
                        )
                    except Exception:  # noqa: BLE001
                        device = None
                    if (
                        device is not None
                        and _same_device(device, self.device)
                        and (dtype is None or dtype == args[0].dtype)
                        and memory_format is None
                        and not kwargs.get("copy", False)
                    ):
                        out = hit[1]
                        if type(args[0]) not in (torch.Tensor, torch.nn.Parameter):
                            out = type(args[0])(
                                out, requires_grad = False, quant_type = args[0].quant_type
                            )
                        elif args[0].requires_grad and torch.is_grad_enabled():
                            out = out.requires_grad_(True)
                        return out
                elif self.wrapped and id(args[0]) in self.wrapped:
                    try:
                        device, dtype, _non_blocking, memory_format = torch._C._nn._parse_to(
                            *args[1:], **kwargs
                        )
                        out = None
                        if (
                            device is not None
                            and memory_format is None
                            and not kwargs.get("copy", False)
                        ):
                            out = self._wrapped_copy(args[0], device, dtype)
                    except Exception:  # noqa: BLE001 - the subclass's own .to below
                        out = None
                    if out is not None:
                        return out
            return func(*args, **kwargs)

    return _StagedToMode


def _StagedTo(
    staged: dict[int, tuple[Any, Any]],
    device: Any,
    wrapped: Optional[dict[int, tuple[Any, list[str], Any, list[Any]]]] = None,
) -> Any:
    return _staged_to_class()(staged, device, wrapped)
