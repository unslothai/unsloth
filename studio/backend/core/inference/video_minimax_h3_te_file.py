# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3's hosted INT8 conditioner read from its file one decoder layer at a time.

For unified-memory machines that cannot hold the conditioner (27 GB) beside the denoiser. A discrete card streams it
from host RAM; here host RAM is the same pool, so between prompts it is held nowhere: a reader thread fills a small
ring of host buffers, the running layer's weights sit in one device buffer, and both go away when the encode ends.
Same weights, same forward, same bits as the resident conditioner."""

from __future__ import annotations

import functools
import json
import os
import queue
import re
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

# Decimal GB alive during an encode: two host buffers and one device buffer of 0.49 GB, plus the 1.2 GB vision tower
# (held twice while it is copied, image prompts only).
H3_TE_FILE_STREAM_GB = 3.0

# Host buffers: one being filled while the other is copied to the device.
_RING = 2
_READERS = 8
_PIECE = 16 << 20
_ALIGN = 64

_LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.")
_VISUAL_PREFIX = "model.visual."
_EMBED_NAME = "model.language_model.embed_tokens.weight"


class H3TeFileError(RuntimeError):
    """The conditioner's file could not be read for this prompt; the next prompt tries again."""


def h3_te_streamed_from_file(name: str) -> bool:
    """Whether the transformers-named tensor stays in the file: decoder layers, vision tower, token table."""
    return (
        name == _EMBED_NAME or name.startswith(_VISUAL_PREFIX) or _LAYER_RE.match(name) is not None
    )


@dataclass
class _Entry:
    owner: Any
    leaf: str
    is_parameter: bool
    offset: int  # in the file
    nbytes: int
    dtype: Any  # stored
    target: Any  # what the module computes with
    shape: tuple
    at: int = 0  # in the buffer


@dataclass
class _Chunk:
    label: str
    entries: list = field(default_factory = list)
    size: int = 0

    def add(self, entry: _Entry) -> None:
        entry.at = self.size
        self.entries.append(entry)
        self.size += -(-entry.nbytes // _ALIGN) * _ALIGN


def _set_tensor(entry: _Entry, tensor: Any) -> None:
    import torch
    if entry.is_parameter:
        entry.owner._parameters[entry.leaf] = torch.nn.Parameter(tensor, requires_grad = False)
    else:
        entry.owner._buffers[entry.leaf] = tensor


class _Files:
    """One unbuffered handle per reader, so reads run in parallel without a shared file position."""

    def __init__(self, path: str, count: int) -> None:
        self._idle: queue.SimpleQueue = queue.SimpleQueue()
        self._all: list = []
        try:
            for _ in range(count):
                handle = open(path, "rb", buffering = 0)  # noqa: SIM115 - closed in close()
                self._all.append(handle)
                self._idle.put(handle)
        except BaseException:
            self.close()
            raise

    def read(self, offset: int, view: memoryview) -> None:
        handle = self._idle.get()
        try:
            handle.seek(offset)
            done = 0
            while done < len(view):
                got = handle.readinto(view[done:])
                if not got:
                    raise OSError("the file ends before its last tensor")
                done += got
        finally:
            self._idle.put(handle)

    def close(self) -> None:
        for handle in self._all:
            handle.close()


class _Run:
    """One encode: the reader thread, its host ring and the device buffer."""

    def __init__(self, path: str, chunks: list) -> None:
        import torch

        self.stopped = threading.Event()
        self.started = time.perf_counter()
        self.waited = 0.0
        self.taken = 0
        self.ready: queue.Queue = queue.Queue()
        self.free: queue.Queue = queue.Queue()
        self.device_buffer: Any = None
        self.files = _Files(path, _READERS)
        self.pool = ThreadPoolExecutor(_READERS, thread_name_prefix = "h3-te-read")
        try:
            size = max(chunk.size for chunk in chunks)
            for _ in range(min(_RING, len(chunks))):
                self.free.put(torch.empty(size, dtype = torch.uint8))
            self.thread = threading.Thread(
                target = self._read_ahead, args = (chunks,), name = "h3-te-file", daemon = True
            )
            self.thread.start()
        except BaseException:
            self.pool.shutdown(wait = True)
            self.files.close()
            raise

    def fill(self, chunk: _Chunk, buffer: Any) -> None:
        view = memoryview(buffer.numpy())
        jobs = [
            (entry.offset + at, view[entry.at + at : entry.at + min(at + _PIECE, entry.nbytes)])
            for entry in chunk.entries
            for at in range(0, entry.nbytes, _PIECE)
        ]

        def read(job: tuple) -> None:
            if not self.stopped.is_set():
                self.files.read(*job)

        list(self.pool.map(read, jobs))

    def _read_ahead(self, chunks: list) -> None:
        try:
            for index, chunk in enumerate(chunks):
                buffer = self.free.get()
                if self.stopped.is_set():
                    return
                self.fill(chunk, buffer)
                self.ready.put((index, buffer))
        except BaseException as exc:  # noqa: BLE001 - handed to the encode, which raises it
            self.ready.put((None, exc))

    def take(self, index: int) -> Any:
        began = time.perf_counter()
        got, value = self.ready.get()
        self.waited += time.perf_counter() - began
        if got is None:
            raise H3TeFileError(
                f"MiniMax-H3's text encoder could not be read from disk ({value}). Check that the model file is "
                "still there and generate again."
            ) from value
        if got != index:
            raise RuntimeError(
                f"MiniMax-H3 text encoder layer {index} ran out of order (read {got})"
            )
        self.taken += 1
        return value

    def stop(self) -> None:
        self.stopped.set()
        self.free.put(None)  # wakes a reader waiting for a buffer
        self.thread.join()
        self.pool.shutdown(wait = True)
        self.files.close()
        self.device_buffer = None
        for ring in (self.ready, self.free):
            while not ring.empty():
                ring.get_nowait()


def _file_identity(path: str) -> tuple:
    stat = os.stat(path)
    return stat.st_size, stat.st_mtime_ns


class H3TeFileStream:
    """Feeds ``encoder`` from ``path``. Built while the streamed tensors are still on meta; ``install`` replaces them
    with empty ones, so ``.to(device)`` moves nothing and no size count sees them."""

    def __init__(
        self,
        encoder: Any,
        path: str,
        names: dict[str, str],
        dtype: Any,
        logger: Any = None,
    ) -> None:
        """``names``: checkpoint name of every streamed tensor to its name in ``encoder``."""
        self.path = str(path)
        self.logger = logger
        self.identity = _file_identity(self.path)
        self.encodes = 0
        self._lock = threading.Lock()
        self._run: Optional[_Run] = None
        self._bound: dict[str, _Chunk] = {}
        self._vision_buffer: Any = None
        self._model = encoder.model
        self._hooks: list = []
        self._device: Any = None

        with UnmappedSafetensors(self.path) as handle:
            stored = {
                name: (handle.dtype(name), tuple(handle.get_slice(name).get_shape()))
                for name in names
            }
            spans = {name: handle.span(name) for name in names}
        layers: dict[int, _Chunk] = {}
        self._vision = _Chunk("vision")
        self._embed: Optional[_Entry] = None
        for source, target in names.items():
            owner_path, _, leaf = target.rpartition(".")
            owner = encoder.get_submodule(owner_path)
            is_parameter = leaf in owner._parameters
            meta = owner._parameters[leaf] if is_parameter else owner._buffers[leaf]
            file_dtype, shape = stored[source]
            offset, nbytes = spans[source]
            if tuple(meta.shape) != shape:
                raise ValueError(f"{target}: checkpoint shape {shape} != model {tuple(meta.shape)}")
            if nbytes != meta.numel() * file_dtype.itemsize:
                raise ValueError(f"{target}: {nbytes} bytes in the file do not hold {shape}")
            converts = file_dtype.is_floating_point and not source.endswith(".weight_scale")
            if file_dtype.is_floating_point != meta.dtype.is_floating_point:
                raise ValueError(f"{target}: stored as {file_dtype}, the model has {meta.dtype}")
            entry = _Entry(
                owner = owner,
                leaf = leaf,
                is_parameter = is_parameter,
                offset = offset,
                nbytes = nbytes,
                dtype = file_dtype,
                target = dtype if converts and dtype is not None else file_dtype,
                shape = shape,
            )
            layer = _LAYER_RE.match(target)
            if target == _EMBED_NAME:
                self._embed = entry
            elif layer is not None:
                index = int(layer.group(1))
                layers.setdefault(index, _Chunk(f"layer {index}")).add(entry)
            elif target.startswith(_VISUAL_PREFIX):
                self._vision.add(entry)
            else:
                raise ValueError(f"{target}: not a streamed tensor")
        if self._embed is None or sorted(layers) != list(range(len(layers))) or not layers:
            raise ValueError("the checkpoint has no complete decoder stack to stream")
        self._layers = [layers[i] for i in range(len(layers))]

    @property
    def file_bytes(self) -> int:
        return sum(c.size for c in self._layers) + self._vision.size + self._embed.nbytes

    def install(self) -> "H3TeFileStream":
        for chunk in (*self._layers, self._vision):
            self._empty(chunk)
        self._empty_entry(self._embed)
        embed = self._embed.owner
        embed.forward = self._embed_rows
        decoder = self._model.language_model.layers
        for index in range(len(self._layers)):
            self._hooks.append(
                decoder[index].register_forward_pre_hook(functools.partial(self._load_layer, index))
            )
        stock = self._model.forward

        @functools.wraps(stock)
        def forward(*args: Any, **kwargs: Any) -> Any:
            with self._lock:
                self._start(any(kwargs.get(k) is not None for k in _PIXEL_KWARGS))
                try:
                    return stock(*args, **kwargs)
                finally:
                    self._finish()

        self._model.forward = forward
        return self

    def place(self, device: Any) -> None:
        import torch
        self._device = torch.device(device)

    # -- one encode ---------------------------------------------------------------------------------------------------

    def _start(self, vision: bool) -> None:
        import torch

        if self._device is None:
            self._device = torch.device("cpu")
        try:
            identity = _file_identity(self.path)
        except OSError as exc:
            raise H3TeFileError(
                f"MiniMax-H3's text encoder file is gone ({Path(self.path).name}). Load the model again to "
                "download it."
            ) from exc
        if identity != self.identity:
            raise H3TeFileError(
                "MiniMax-H3's text encoder file changed since the model was loaded. Load the model again."
            )
        self.encodes += 1
        try:
            self._run = _Run(self.path, self._layers)
        except OSError as exc:
            raise H3TeFileError(
                f"MiniMax-H3's text encoder could not be read from disk ({exc}). Generate again."
            ) from exc
        if vision and self._vision.entries:
            try:
                # Up front, not in a hook on the tower: its wrappers read the position table's shape before calling it.
                host = torch.empty(self._vision.size, dtype = torch.uint8)
                self._run.fill(self._vision, host)
                self._bind(self._vision, host.to(self._device, copy = True))
            except OSError as exc:
                self._finish()
                raise H3TeFileError(
                    f"MiniMax-H3's text encoder could not be read from disk ({exc}). Generate again."
                ) from exc
            except BaseException:
                self._finish()
                raise

    def _finish(self) -> None:
        run, self._run = self._run, None
        for chunk in list(self._bound.values()):
            self._empty(chunk)
        if run is not None:
            run.stop()
            if self.logger is not None:
                self.logger.info(
                    "video.h3_te_file: %d of %d conditioner layers read and run in %.2f s (%.2f s waiting for the file)",
                    run.taken,
                    len(self._layers),
                    time.perf_counter() - run.started,
                    run.waited,
                )
        _release_device_cache(self._device)

    def _load_layer(self, index: int, _module: Any, _args: Any) -> None:
        import torch

        run = self._run
        if run is None:
            raise RuntimeError("MiniMax-H3's text encoder layers only run inside its own forward")
        if index == 0:
            self._empty(self._vision)
        else:
            self._empty(self._layers[index - 1])
        host = run.take(index)
        if run.device_buffer is None:
            run.device_buffer = torch.empty(
                max(c.size for c in self._layers), dtype = torch.uint8, device = self._device
            )
        chunk = self._layers[index]
        # Queued on the same stream as the previous layer's work, so it overwrites that layer only once it has run.
        run.device_buffer[: chunk.size].copy_(host[: chunk.size])
        run.free.put(host)
        self._bind(chunk, run.device_buffer)

    def _bind(self, chunk: _Chunk, buffer: Any) -> None:
        self._bound[chunk.label] = chunk
        for entry in chunk.entries:
            tensor = buffer[entry.at : entry.at + entry.nbytes].view(entry.dtype).view(entry.shape)
            _set_tensor(entry, tensor.to(entry.target))

    def _empty(self, chunk: _Chunk) -> None:
        self._bound.pop(chunk.label, None)
        for entry in chunk.entries:
            self._empty_entry(entry)

    def _empty_entry(self, entry: _Entry) -> None:
        import torch
        _set_tensor(entry, torch.empty(0, dtype = entry.target, device = self._device or "cpu"))

    def _embed_rows(self, input_ids: Any) -> Any:
        """The token table's rows for this prompt, read one by one (10 KB each)."""
        import torch

        entry = self._embed
        ids, inverse = torch.unique(input_ids.detach().to("cpu"), return_inverse = True)
        rows, dim = entry.shape
        if ids.numel() and (int(ids[0]) < 0 or int(ids[-1]) >= rows):
            raise IndexError(f"token id out of range for a table of {rows} rows")
        stride = dim * entry.dtype.itemsize
        host = torch.empty(ids.numel() * stride, dtype = torch.uint8)
        view = memoryview(host.numpy())
        run = self._run
        try:
            for slot, row in enumerate(ids.tolist()):
                run.files.read(
                    entry.offset + row * stride, view[slot * stride : (slot + 1) * stride]
                )
        except OSError as exc:
            raise H3TeFileError(
                f"MiniMax-H3's text encoder could not be read from disk ({exc}). Generate again."
            ) from exc
        table = host.view(entry.dtype).view(ids.numel(), dim)
        return table[inverse].to(input_ids.device, entry.target)


_PIXEL_KWARGS = ("pixel_values", "pixel_values_videos")


class _Slice:
    def __init__(self, entry: dict) -> None:
        self._entry = entry

    def get_shape(self) -> list:
        return list(self._entry["shape"])

    def get_dtype(self) -> str:
        return str(self._entry["dtype"])


class UnmappedSafetensors:
    """``safe_open``'s reading half without its file mapping: Windows charges the whole mapping to commit, 27 GB that
    a 64 GB machine does not have while the denoiser loads."""

    def __init__(self, path: str) -> None:
        from .diffusion_component_sizes import MAX_HEADER_BYTES
        self._handle = open(path, "rb")  # noqa: SIM115 - closed in __exit__
        try:
            total = os.fstat(self._handle.fileno()).st_size
            (size,) = struct.unpack("<Q", self._handle.read(8))
            # The length is file-supplied: bound it before reading.
            if size > MAX_HEADER_BYTES or 8 + size > total:
                raise ValueError(f"{path}: safetensors header length {size} is out of range")
            header = json.loads(self._handle.read(size))
            self._base = 8 + size
            self._entries = {k: v for k, v in header.items() if k != "__metadata__"}
            for name, entry in self._entries.items():
                begin, end = entry["data_offsets"]
                if not 0 <= begin <= end <= total - self._base:
                    raise ValueError(f"{name}: data offsets are outside the file")
        except BaseException:
            self._handle.close()
            raise

    def __enter__(self) -> "UnmappedSafetensors":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._handle.close()

    def keys(self) -> list:
        return list(self._entries)

    def get_slice(self, name: str) -> _Slice:
        return _Slice(self._entries[name])

    def span(self, name: str) -> tuple[int, int]:
        """Absolute (offset, length) of the tensor's bytes."""
        begin, end = self._entries[name]["data_offsets"]
        return self._base + begin, end - begin

    def dtype(self, name: str) -> Any:
        import torch

        kind = str(self._entries[name]["dtype"])
        kinds = {
            "BF16": torch.bfloat16,
            "F16": torch.float16,
            "F32": torch.float32,
            "I8": torch.int8,
            "U8": torch.uint8,
        }
        if kind not in kinds:
            raise ValueError(f"{name}: stored as {kind}, which this reader does not stream")
        return kinds[kind]

    def get_tensor(self, name: str) -> Any:
        import torch

        offset, length = self.span(name)
        data = torch.empty(length, dtype = torch.uint8)
        self._handle.seek(offset)
        if self._handle.readinto(memoryview(data.numpy())) != length:
            raise OSError(f"{name}: the file ends before this tensor")
        return data.view(self.dtype(name)).view(self._entries[name]["shape"])


def _release_device_cache(device: Any) -> None:
    """The encode's buffers go back to the system, not to torch's cache: the denoise wants differently sized blocks."""
    import torch

    module = getattr(torch, str(getattr(device, "type", "cpu")), None)
    empty_cache = getattr(module, "empty_cache", None)
    if callable(empty_cache):
        try:
            empty_cache()
        except Exception:  # noqa: BLE001 - the cache is reused by the denoise instead
            pass


def h3_te_file_stream(text_encoder: Any) -> Optional[H3TeFileStream]:
    """The stream feeding ``text_encoder``, or None for a conditioner that is held in memory."""
    return getattr(text_encoder, "_unsloth_h3_te_file", None)
