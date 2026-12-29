# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The MTP draft head of a Qwen3.5 file published without one, built on the user's machine.

The head is one block of the model and exists in the -MTP-GGUF repository of the same model. Only that block and the header
are downloaded (0.17 GB for the 9B, 0.09 GB for the 4B, pinned by revision and SHA-256); the embedding and the output rows are
copied from the model file on disk. Nothing is quantized again. llama.cpp loads the result with --model-draft.
A shared head leaves both matrices out: a llama.cpp that knows it reads them from the running model, on the card already.
Whatever goes wrong, build_mtp_head returns None and the load goes on without a drafter, as before.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import shutil
import struct
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable, Iterator, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen = True)
class _Source:
    repo: str
    file: str
    revision: str
    head_sha256: str  # bytes 0 .. data: metadata and tensor table
    data: int  # start of the tensor data
    block: int  # the MTP block, one range of the file
    block_size: int
    block_sha256: str


# plain repository (lower case) -> where its head is. One head serves every quant of the model.
_SOURCES = {
    "unsloth/qwen3.5-4b-gguf": _Source(
        "unsloth/Qwen3.5-4B-MTP-GGUF",
        "Qwen3.5-4B-UD-Q4_K_XL.gguf",
        "86835bf9949e4d14d6860f7910b1340ad4f271a9",
        "acbaca5107c22246ff4f9546e9d45feeb90c3824e5a3e96fc9add2c589f1d583",
        10969408,
        2915551552,
        75112448,
        "d09d856bbc5716156d264c068d002c21fae1e8949f112a506950c2c572334acc",
    ),
    "unsloth/qwen3.5-9b-gguf": _Source(
        "unsloth/Qwen3.5-9B-MTP-GGUF",
        "Qwen3.5-9B-UD-Q4_K_XL.gguf",
        "9716a636ee4bddc3fed678220b7a33dd2a4160ae",
        "1cc759df4812bce46d9b28e095b4b93f68acdaa4061b8660bd5fbe7c050a852d",
        10969440,
        5980252512,
        154781696,
        "6c5299eeecb53fbcee09833893689d691379e157ab110d922ba002ab8b88d3fe",
    ),
}
_DRAFT_VOCAB = (
    98304  # the output rows llama.cpp drafts with when the head is inside the model file, too
)
_MAX_ROW_BYTES = (
    1.1  # per weight: a 16-bit file would put a second 16-bit output matrix on the card
)
_SHARED = "-shared"  # end of the file name of a head without matrices of its own
_CHUNK = 16 << 20
_SPARE_DISK = 2 << 30
_DEADLINE_S = 600.0  # a download slower than this is given up
_RETRY_AFTER_S = 24 * 3600.0  # so a machine that cannot build it does not try at every start
_BUILD_LOCK = threading.Lock()
_failed_here: dict[str, float] = {}  # for a cache folder that takes no note

_SCALAR = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}
_STRING, _ARRAY = 8, 9
_I64 = 27  # ggml_type
_NORMAL, _CONTROL, _USER_DEFINED = 1, 3, 4  # tokenizer.ggml.token_type


class _Header:
    """The key/value section (kept as bytes) and the tensor table of a GGUF file."""

    def __init__(self, f: BinaryIO):
        self.f = f
        if self._get("I") != 0x46554747:
            raise ValueError("not a GGUF file")
        self.version, n_tensors, self.n_kv = self._get("I"), self._get("Q"), self._get("Q")
        start = f.tell()
        self.kv = {}
        for _ in range(self.n_kv):
            key = self._str()
            self.kv[key] = self._value(self._get("I"))
        end = f.tell()
        f.seek(start)
        self.kv_bytes = f.read(end - start)
        self.tensors = {}  # name -> (dims, type, offset in the data)
        for _ in range(n_tensors):
            name = self._str()
            dims = [self._get("Q") for _ in range(self._get("I"))]
            self.tensors[name] = (dims, self._get("I"), self._get("Q"))
        self.align = self.kv.get("general.alignment", 32)
        self.data = _padded(f.tell(), self.align)
        self._offsets = sorted(t[2] for t in self.tensors.values())

    def _get(self, fmt: str):
        fmt = "<" + fmt
        return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))[0]

    def _str(self) -> str:
        return self.f.read(self._get("Q")).decode("utf-8", "surrogateescape")

    def _value(self, vtype: int):
        if vtype == _STRING:
            return self._str()
        if vtype != _ARRAY:
            return self._get(_SCALAR[vtype])
        etype, n = self._get("I"), self._get("Q")
        if etype == _STRING:
            return [self._str() for _ in range(n)]
        dtype = np.dtype(_SCALAR[etype]).newbyteorder("<")
        return np.frombuffer(self.f.read(n * dtype.itemsize), dtype = dtype, count = n)

    def size(self, name: str, file_size: int) -> int:
        """Bytes up to the next tensor, with the padding."""
        off = self.tensors[name][2]
        after = [o for o in self._offsets if o > off]
        return (after[0] if after else file_size - self.data) - off


def _padded(n: int, align: int) -> int:
    return -(-n // align) * align


def draft_vocab(kv: dict, n_max: int) -> list[int]:
    """The ids of llama_draft_vocab() in llama-model.cpp: control and user defined tokens, the byte alphabet, then BPE merge rank."""
    tokens, types = kv["tokenizer.ggml.tokens"], kv["tokenizer.ggml.token_type"]
    index: dict[str, int] = {}
    for i, t in enumerate(tokens):
        index.setdefault(t, i)
    ids = {i for i, t in enumerate(types) if t in (_CONTROL, _USER_DEFINED)}
    ranked: list[int] = []
    merged: set[int] = set()
    for m in kv["tokenizer.ggml.merges"]:
        a, _, b = m.partition(" ")
        t = index.get(a + b)
        if t is not None and t not in merged:
            merged.add(t)
            ranked.append(t)
    ids |= {
        i
        for i, t in enumerate(types)
        if i not in merged
        and t == _NORMAL
        and len(tokens[i].encode("utf-8", "surrogateescape")) <= 4
    }
    for t in ranked:
        if len(ids) >= n_max:
            break
        ids.add(t)
    return sorted(ids)


def expected_cost(
    hf_repo: Optional[str], n_embd: int, n_vocab: int, output_bytes: int
) -> Optional[tuple[int, int]]:
    """Card memory of the head before it exists, from the output matrix of the model file: bytes of its weights, and K/V
    bytes per token (one attention layer, 16-bit). None: _write_head would refuse the file."""
    src = _SOURCES.get((hf_repo or "").strip().lower())
    row = output_bytes // n_vocab
    if src is None or not row or row > _MAX_ROW_BYTES * n_embd:
        return None
    return src.block_size + _DRAFT_VOCAB * row, 2 * 4 * 256 * 2


def _copy(f: BinaryIO, offset: int, size: int) -> Iterator[bytes]:
    f.seek(offset)
    while size > 0:
        data = f.read(min(_CHUNK, size))
        if not data:
            raise EOFError("the model file ends early")
        size -= len(data)
        yield data


def _write_head(
    target: BinaryIO,
    target_size: int,
    head: BinaryIO,
    block: bytes,
    src: _Source,
    out: BinaryIO,
    shared: bool = False,
) -> int:
    """Joins the MTP block with the norm and, unless shared, the embedding and output rows of the model file; returns the
    bytes written."""
    h, t = _Header(head), _Header(target)
    arch = h.kv["general.architecture"]
    il = h.kv[f"{arch}.block_count"] - 1
    same = (
        "general.architecture",
        f"{arch}.embedding_length",
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.merges",
    )
    if any(t.kv.get(k) != h.kv.get(k) for k in same) or t.kv.get("split.count", 1) > 1:
        raise ValueError("the model file is not this model in one file")
    if t.kv[f"{arch}.block_count"] != il or t.kv.get(f"{arch}.nextn_predict_layers", 0):
        raise ValueError("the model file has other layers")
    rows_of = "output.weight" if "output.weight" in t.tensors else "token_embd.weight"
    (n_embd, n_vocab), rows_type, rows_off = t.tensors[rows_of]
    row = t.size(rows_of, target_size) // n_vocab  # whole rows; the padding is less than one row
    if row > _MAX_ROW_BYTES * n_embd and not shared:
        raise ValueError("the output matrix of the model file is 16-bit")
    ids = [] if shared else draft_vocab(h.kv, _DRAFT_VOCAB)
    runs: list[list[int]] = []
    for i in ids:
        if runs and runs[-1][0] + runs[-1][1] == i:
            runs[-1][1] += 1
        else:
            runs.append([i, 1])

    def rows() -> Iterator[bytes]:
        for first, n in runs:
            yield from _copy(target, t.data + rows_off + first * row, n * row)

    def whole(name: str) -> tuple:
        dims, kind, off = t.tensors[name]
        size = t.size(name, target_size)
        return name, dims, kind, size, lambda: _copy(target, t.data + off, size)

    d2t = np.asarray(ids, dtype = "<i8").tobytes()
    tensors: list[tuple] = [whole("output_norm.weight")]
    if not shared:
        tensors = [
            ("output.weight", [n_embd, len(ids)], rows_type, len(ids) * row, rows),
            ("d2t", [len(ids)], _I64, len(d2t), lambda: iter((d2t,))),
            *tensors,
        ]
    for name, (dims, kind, off) in h.tensors.items():
        if name.startswith(f"blk.{il}."):
            at, size = h.data + off - src.block, h.size(name, src.block + src.block_size)
            data = block[at : at + size]
            tensors.append((name, dims, kind, size, lambda data = data: iter((data,))))
    if not shared:
        tensors.append(whole("token_embd.weight"))

    table, offset = b"", 0
    for name, dims, kind, size, _chunks in tensors:
        table += struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I", len(dims))
        table += struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", kind, offset)
        offset += _padded(size, h.align)
    start = struct.pack("<IIQQ", 0x46554747, h.version, len(tensors), h.n_kv) + h.kv_bytes + table
    out.write(start + bytes(-len(start) % h.align))
    for _name, _dims, _kind, size, chunks in tensors:
        n = 0
        for data in chunks():
            out.write(data)
            n += len(data)
        if n != size:
            raise EOFError("a tensor ends early")
        out.write(bytes(-size % h.align))
    return out.tell()


def _fetch(
    src: _Source,
    start: int,
    size: int,
    sha256: str,
    cancel: Optional[threading.Event],
    deadline: float,
) -> bytes:
    """One range of a public file, no token; anything but the pinned bytes raises."""
    import httpx
    from huggingface_hub import hf_hub_url

    url = hf_hub_url(src.repo, src.file, revision = src.revision)
    data = bytearray()
    for attempt in range(3):
        try:
            headers = {"Range": f"bytes={start + len(data)}-{start + size - 1}"}
            with httpx.stream(
                "GET",
                url,
                headers = headers,
                follow_redirects = True,
                timeout = httpx.Timeout(30.0, connect = 10.0),
            ) as r:
                if r.status_code != 206:
                    raise OSError(f"HTTP {r.status_code}")
                for piece in r.iter_bytes(1 << 20):
                    data += piece
                    if cancel is not None and cancel.is_set():
                        raise InterruptedError("load cancelled")
                    if time.monotonic() > deadline:
                        raise TimeoutError("the download is too slow")
                    if len(data) > size:
                        raise OSError("the server sent more than the range")
            if len(data) == size:
                break
        except (httpx.ConnectError, httpx.ConnectTimeout):
            raise
        except httpx.TransportError:
            if attempt == 2:
                raise
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError("the downloaded bytes are not the pinned ones")
    return bytes(data)


def _heads_dir() -> Path:
    from utils.paths.storage_roots import cache_root
    return cache_root() / "mtp-heads"


def _head_path(target: str, shared: bool = False) -> Path:
    """One file per model file: a Hub blob is named by its hash; any other file is known by size and time."""
    real = Path(target).resolve()
    st = real.stat()
    key = real.name[:16] if real.parent.name == "blobs" else f"{st.st_size:x}-{st.st_mtime_ns:x}"
    return _heads_dir() / f"mtp-{Path(target).stem}-{key}{_SHARED if shared else ''}.gguf"


def _note(path: Path) -> Path:
    return path.with_suffix(".json")


def built_mtp_head(target: str, shared: bool = False) -> Optional[str]:
    """The head built for this model file earlier, or None."""
    try:
        path = _head_path(target, shared)
        size = path.stat().st_size
        return str(path) if json.loads(_note(path).read_text("utf-8"))["size"] == size else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def is_built_mtp_head(path: Optional[str]) -> bool:
    return bool(path) and Path(path).parent == _heads_dir()


def is_shared_mtp_head(path: Optional[str]) -> bool:
    return is_built_mtp_head(path) and Path(path).stem.endswith(_SHARED)


def prune_mtp_heads() -> None:
    """Drops the heads whose model file was deleted, and what a killed build left."""
    try:
        for path in _heads_dir().iterdir():
            try:
                if path.suffix == ".part":
                    if time.time() - path.stat().st_mtime > _RETRY_AFTER_S:
                        path.unlink()
                elif path.suffix == ".json":
                    model = Path(json.loads(path.read_text("utf-8"))["model"])
                    # its Hub cache or folder is there and the file is not: deleted, not an unplugged drive
                    home = next(
                        (p.parent for p in model.parents if p.name.startswith("models--")),
                        model.parent,
                    )
                    if home.is_dir() and not model.exists():
                        path.with_suffix(".gguf").unlink(missing_ok = True)
                        path.unlink()
            except (OSError, ValueError, KeyError, TypeError):
                continue  # in use on Windows: the next call takes it
    except OSError:
        pass


def _failed_lately(path: Path) -> bool:
    if time.monotonic() - _failed_here.get(path.name, float("-inf")) < _RETRY_AFTER_S:
        return True
    try:
        return 0 <= time.time() - path.with_suffix(".failed").stat().st_mtime < _RETRY_AFTER_S
    except OSError:
        return False


def _build(
    target: str,
    path: Path,
    src: _Source,
    fetch: Callable,
    cancel,
    shared: bool = False,
) -> None:
    path.parent.mkdir(parents = True, exist_ok = True)
    part = path.with_name(f"{path.stem}-{uuid.uuid4().hex}.part")
    model = Path(target).resolve()
    try:
        with (
            open(part, "wb") as out,
            open(model, "rb") as f,
        ):  # a folder that takes no file fails here, before the download
            free = shutil.disk_usage(path.parent).free
            if free < _SPARE_DISK:
                raise OSError(f"only {free / 1e9:.1f} GB of disk space left")
            logger.info(
                "Downloading the MTP head of %s (%.2f GB), once per model file",
                src.repo,
                (src.data + src.block_size) / 1e9,
            )
            deadline = time.monotonic() + _DEADLINE_S
            head = fetch(src, 0, src.data, src.head_sha256, cancel, deadline)
            block = fetch(src, src.block, src.block_size, src.block_sha256, cancel, deadline)
            size = _write_head(f, model.stat().st_size, io.BytesIO(head), block, src, out, shared)
            out.flush()
            os.fsync(out.fileno())
        note = part.with_suffix(".json.part")
        note.write_text(json.dumps({"model": str(model), "size": size}), "utf-8")
        os.replace(note, _note(path))
        try:
            os.replace(part, path)
        except PermissionError:
            if not path.is_file():  # Windows: another start built the same file and runs it
                raise
    finally:
        for left in (part, part.with_suffix(".json.part")):
            try:
                left.unlink(missing_ok = True)
            except OSError:
                pass


def build_mtp_head(
    hf_repo: Optional[str],
    target: str,
    *,
    cancel: Optional[threading.Event] = None,
    offline: bool = False,
    shared: bool = False,
    wanted: Optional[Callable[[], bool]] = None,
    fetch: Callable = _fetch,
) -> Optional[str]:
    """The head for a plain Qwen3.5 file, built once; None when there is none to build or anything fails. wanted: asked
    only for a model that has one, before anything is downloaded."""
    src = _SOURCES.get((hf_repo or "").strip().lower())
    if src is None:
        return None
    path = None
    try:
        if wanted is not None and not wanted():
            return None
        while not _BUILD_LOCK.acquire(timeout = 0.5):
            if cancel is not None and cancel.is_set():
                return None
        try:
            found = built_mtp_head(target, shared)
            if found or offline:
                return found
            prune_mtp_heads()
            path = _head_path(target, shared)
            if _failed_lately(path):
                return None
            _build(target, path, src, fetch, cancel, shared)
            logger.info("Built the MTP head %s", path)
            return built_mtp_head(target, shared)
        finally:
            _BUILD_LOCK.release()
    except InterruptedError:
        return None
    except Exception as e:  # noqa: BLE001 -- no head: the load goes on without a drafter, as before
        logger.warning("No MTP head for %s, loading without a drafter: %s", hf_repo, e)
        if path is not None:
            _failed_here[path.name] = time.monotonic()
            try:
                path.with_suffix(".failed").touch()
            except OSError:
                pass
        return None
