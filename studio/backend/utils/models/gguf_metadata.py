# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GGUF general.* reader; detect_mmproj_file pairs projectors via general.base_model.0.repo_url."""

from __future__ import annotations

import io
import os
import re
import stat
import struct
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, BinaryIO, Callable, Dict, Iterator, Optional, Tuple

from loggers import get_logger

logger = get_logger(__name__)


_GGUF_MAGIC = 0x46554747  # b"GGUF" LE u32

_WANTED_GENERAL_KEYS: frozenset[str] = frozenset(
    {
        "general.architecture",
        "general.type",
        "general.name",
        "general.basename",
        "general.organization",
        "general.size_label",
        "general.finetune",
        "general.base_model.0.name",
        "general.base_model.0.organization",
        "general.base_model.0.repo_url",
        "general.repo_url",
        "general.source.url",
        "general.source.repo_url",
        "general.source.huggingface.repository",
    }
)


_CacheKey = Tuple[str, int, int, int, int, int]
# (parser, file cache key, arguments) -> answer. Failed parses are kept too, so a broken file is not retried each scan.
_CACHE: Dict[tuple, Any] = {}
_CACHE_LOCK = threading.Lock()
_CACHE_MAX_ENTRIES = 1 << 15


def _cache_key(path: str) -> Optional[_CacheKey]:
    try:
        st = os.stat(path)
    except OSError:
        return None
    try:
        resolved = str(Path(path).resolve())
    except OSError:
        resolved = str(path)
    return (
        resolved,
        st.st_mtime_ns,
        st.st_size,
        int(getattr(st, "st_ctime_ns", 0)),
        int(getattr(st, "st_dev", 0)),
        int(getattr(st, "st_ino", 0)),
    )


def _cached(parse: Callable[..., Any], path: str, *args) -> Any:
    """``parse(path, *args)``, remembered until the file changes; ``None`` if the file is missing."""
    file_key = _cache_key(path)
    if file_key is None:
        return None
    key = (parse, file_key, args)
    with _CACHE_LOCK:
        if key in _CACHE:
            return _CACHE[key]
    result = parse(path, *args)
    with _CACHE_LOCK:
        # Arbitrary eviction; header reads are cheap so true LRU is overkill.
        while len(_CACHE) >= _CACHE_MAX_ENTRIES:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = result
    return result


def read_gguf_general_metadata(path: str) -> Optional[Dict[str, str]]:
    """Return ``general.*`` strings from a GGUF header, or ``None`` if the
    file is missing, unreadable, or not a GGUF. ``{}`` means valid but
    carrying none of the wanted keys."""
    return _cached(_parse_gguf_header, path)


def _parse_gguf_header(path: str) -> Optional[Dict[str, str]]:
    out: Dict[str, str] = {}
    try:
        with open(path, "rb") as f:
            _, kv_count = read_gguf_counts(f)
            try:
                for key, vtype in iter_gguf_kv(f, kv_count):
                    if vtype == 8 and key in _WANTED_GENERAL_KEYS:
                        out[key] = read_gguf_string(f).decode("utf-8", "replace")
            except ValueError:
                pass  # a cut-off header still answers with what was read
    except (OSError, ValueError) as e:
        logger.debug(f"read_gguf_general_metadata: cannot read {path}: {e}")
        return None
    return out


def read_gguf_staged_dims(path: str) -> Optional[Dict[str, Optional[int]]]:
    """GGUF header dims for the staged-load UI in one cached pass: ``{"context_length", "layer_count", "moe_layer_count"}``. Each may be None when absent (moe_layer_count is 0 for a dense model), and the result is ``None`` if not a GGUF or unreadable. Cached by (path, mtime, size). Lets the staged sheet size the context, GPU-layers and MoE sliders before the model loads."""
    return _cached(_parse_gguf_staged_dims, path)


def read_gguf_embedding_length(path: str) -> Optional[int]:
    """Return the cached ``{arch}.embedding_length`` value, if readable."""
    return read_gguf_arch_uint(path, "embedding_length")


def read_gguf_context_length(path: str) -> Optional[int]:
    """Native training context length (``{arch}.context_length``), or ``None``. Thin accessor over read_gguf_staged_dims."""
    dims = read_gguf_staged_dims(path)
    return dims["context_length"] if dims else None


def _parse_gguf_arch_uints(path: str, wanted_suffixes: frozenset[str]) -> Optional[Dict[str, int]]:
    """Walk a GGUF header once and return requested architecture-namespaced uint (vtype 4/10) keys, e.g. ``{"block_count": 32}``. GGUF does not guarantee KV order, so matching uints are buffered until ``general.architecture`` identifies the active namespace. Returns ``None`` if the file is unreadable or not GGUF, otherwise a possibly partial dict."""
    arch: Optional[str] = None
    buffered: Dict[str, int] = {}
    found: Dict[str, int] = {}
    endings = tuple(f".{suffix}" for suffix in wanted_suffixes)
    try:
        with open(path, "rb") as f:
            _, kv_count = read_gguf_counts(f)
            try:
                for key, vtype in iter_gguf_kv(f, kv_count):
                    if vtype == 8 and key == "general.architecture":
                        arch = read_gguf_string(f).decode("utf-8", "replace")
                    elif vtype in (4, 10) and key.endswith(endings):
                        buffered[key] = read_gguf_int(f, vtype)
                    else:
                        continue
                    found = {
                        suffix: buffered[f"{arch}.{suffix}"]
                        for suffix in wanted_suffixes
                        if f"{arch}.{suffix}" in buffered
                    }
                    if len(found) == len(wanted_suffixes):
                        break
            except ValueError:
                pass  # a cut-off header still answers with what was read
    except (OSError, ValueError) as e:
        logger.debug(f"_parse_gguf_arch_uints: cannot read {path}: {e}")
        return None
    return found


def _parse_gguf_arch_uint(path: str, suffix: str) -> Optional[int]:
    return (_parse_gguf_arch_uints(path, frozenset({suffix})) or {}).get(suffix)


def read_gguf_arch_uint(path: str, suffix: str) -> Optional[int]:
    """The cached ``{arch}.{suffix}`` uint, or ``None`` when absent / unreadable. The walk stops at the key instead of crossing the tokenizer."""
    return _cached(_parse_gguf_arch_uint, path, suffix)


def read_gguf_nextn_predict_layers(path: str) -> Optional[int]:
    """The selected architecture's embedded NextN/MTP layer count. ``0`` is a real headless verdict; ``None`` means the key is absent or the header is unreadable, so callers that suppress a separate drafter can do so only on a positive value."""
    return read_gguf_arch_uint(path, "nextn_predict_layers")


# Visit-indexed looped Inkling 2: block_count counts visits; the physical-layer layout already stores physical layers.
_LOOP_VISIT_KEYS = ("loop.core_start", "loop.core_end", "num_loops")


def _loop_weight_layers(block: Optional[int], vals: Dict[str, int]) -> Optional[int]:
    """llama.cpp counts -ngl in physical layers, so drop the repeat passes over a visit-indexed loop core."""
    start, end, count = (vals.get(k) for k in _LOOP_VISIT_KEYS)
    if not block or not count or count <= 1 or start is None or not end or not 0 <= start < end:
        return block
    n_phys = block - (count - 1) * (end - start)
    return n_phys if end <= n_phys else block


def _parse_gguf_staged_dims(path: str) -> Optional[Dict[str, Optional[int]]]:
    vals = _parse_gguf_arch_uints(
        path,
        frozenset(
            {
                "context_length",
                "block_count",
                "expert_count",
                "leading_dense_block_count",
                *_LOOP_VISIT_KEYS,
            }
        ),
    )
    if vals is None:
        return None
    ctx = vals.get("context_length")
    block = _loop_weight_layers(vals.get("block_count"), vals)
    # A real context/layer count is positive; treat 0/garbage as absent so the UI never builds a slider with max < min.
    context_length = ctx if ctx and ctx > 0 else None
    layer_count = block if block and block > 0 else None
    # MoE layer count = block_count - leading dense layers, only when experts exist, else 0 (dense, slider hidden). Mirrors n_moe_layers in core/inference/llama_cpp.py.
    if not vals.get("expert_count") or not block:
        moe_layer_count: Optional[int] = 0
    else:
        moe_layer_count = max(0, block - (vals.get("leading_dense_block_count") or 0))
    return {
        "context_length": context_length,
        "layer_count": layer_count,
        "moe_layer_count": moe_layer_count,
    }


# Strings (8) and arrays (9) are handled inline.
_FIXED_VTYPE_SIZES: Dict[int, int] = {
    0: 1,
    1: 1,
    2: 2,
    3: 2,
    4: 4,
    5: 4,
    6: 4,
    7: 1,
    10: 8,
    11: 8,
    12: 8,
}
# GGUF scalar type id -> struct code; GGUF is little-endian, so every read prefixes "<".
_INT_FORMATS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 10: "Q", 11: "q"}

_U64_AT = struct.Struct("<Q").unpack_from
_STRING_SCAN_CHUNK = 1 << 18
# Longer entries are left to the caller's own per-entry loop, which owns the length checks.
_STRING_SCAN_MAX = 1 << 20


def _can_rewind(f) -> bool:
    """False for forward-only streams and ``mmap`` before 3.13: the walks seek back after reading ahead."""
    seekable = getattr(f, "seekable", None)
    try:
        return bool(seekable()) if callable(seekable) else False
    except Exception:  # noqa: BLE001 -- unknown wrapper: take the per-entry path
        return False


# Per-process memo of finished string-array walks, keyed on (dev, ino, size, mtime_ns, ctime_ns),
# offset, count. Remembered only if unchanged across the walk and settled for _WALK_MEMO_SETTLE_NS,
# so a same-size rewrite within one timestamp tick (FAT 2 s, HFS+ 1 s) still moves a timestamp.
_WALK_MEMO: "OrderedDict[tuple, tuple]" = OrderedDict()
_WALK_MEMO_LOCK = threading.Lock()
_WALK_MEMO_MAX_ENTRIES = 256
_WALK_MEMO_MAX_KEPT_BYTES = 1 << 20
_WALK_MEMO_SETTLE_NS = 3_000_000_000


def _walk_file_state(f) -> Optional[tuple]:
    if type(f) is not io.BufferedReader and type(f) is not io.FileIO:
        return None
    try:
        st = os.fstat(f.fileno())
    except (OSError, ValueError):
        return None
    ino = getattr(st, "st_ino", 0)
    if not ino or not stat.S_ISREG(st.st_mode):
        return None
    return (st.st_dev, ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _walk_memo_lookup(f, count: int, tag) -> Tuple[Optional[tuple], Optional[tuple], int]:
    """Return ``(memo key or None, remembered result or None, walk start time ns)``."""
    started = time.time_ns()
    state = _walk_file_state(f)
    if state is None:
        return None, None, started
    try:
        key = state + (f.tell(), count, tag)
    except (OSError, ValueError):
        return None, None, started
    with _WALK_MEMO_LOCK:
        hit = _WALK_MEMO.get(key)
        if hit is not None:
            _WALK_MEMO.move_to_end(key)
    return key, hit, started


def _walk_memo_store(f, key: tuple, started: int, *items: Tuple[tuple, tuple]) -> None:
    state = key[:5]
    if max(state[3], state[4]) > started - _WALK_MEMO_SETTLE_NS:
        return
    if _walk_file_state(f) != state:
        return
    with _WALK_MEMO_LOCK:
        for item_key, value in items:
            _WALK_MEMO[item_key] = value
            _WALK_MEMO.move_to_end(item_key)
        while len(_WALK_MEMO) > _WALK_MEMO_MAX_ENTRIES:
            _WALK_MEMO.popitem(last = False)


def skip_gguf_strings(f, count: int) -> int:
    """Skips up to count GGUF strings (u64 length plus bytes) through one buffer and returns how
    many, leaving f at the next; stops at an entry over 1 MiB, EOF or an unrewindable stream; an
    unchanged file's walk replays as one seek."""
    if not _can_rewind(f):
        return 0
    key, hit, started = _walk_memo_lookup(f, count, None)
    if hit is not None:
        f.seek(hit[1])
        return hit[0]
    done = _skip_gguf_strings_walk(f, count)
    if key is not None:
        _walk_memo_store(f, key, started, (key, (done, f.tell())))
    return done


def _skip_gguf_strings_walk(f, count: int) -> int:
    unpack = _U64_AT
    buf = b""
    size = pos = done = 0
    while True:
        i = done
        try:
            for i in range(done, count):
                n = unpack(buf, pos)[0]
                if n > _STRING_SCAN_MAX:
                    break
                pos += 8 + n
            else:
                i = count
        except struct.error:  # length field not in the buffer
            pass
        done = i
        if done == count or pos + 8 <= size:
            break
        # The buffer ends at the file position; refill from buf[pos].
        if pos >= size:
            if pos > size:
                f.seek(pos - size, 1)
            buf = f.read(_STRING_SCAN_CHUNK)
        else:
            buf = buf[pos:] + f.read(_STRING_SCAN_CHUNK)
        pos = 0
        size = len(buf)
        if size < 8:
            break
    f.seek(pos - size, 1)
    return done


def take_gguf_strings_by_first_byte(
    f, count: int, first_bytes: frozenset[int]
) -> Tuple[int, list[bytes]]:
    """``skip_gguf_strings`` that returns ``(entries read, raw entries whose first byte is in
    first_bytes)``; also stops at an entry cut short by EOF, leaving ``f`` at it."""
    if not _can_rewind(f):
        return 0, []
    tag = ("take", first_bytes)
    key, hit, started = _walk_memo_lookup(f, count, tag)
    if hit is not None:
        f.seek(hit[1])
        return hit[0], list(hit[2])
    done, kept = _take_gguf_strings_walk(f, count, first_bytes)
    if key is not None and sum(map(len, kept)) <= _WALK_MEMO_MAX_KEPT_BYTES:
        end = f.tell()
        items = [(key, (done, end, tuple(kept)))]
        if done == count:
            # Every entry was whole and at most 1 MiB, so a skip of the same array ends here too.
            items.append((key[:-1] + (None,), (done, end)))
        _walk_memo_store(f, key, started, *items)
    return done, kept


def _take_gguf_strings_walk(f, count: int, first_bytes: frozenset[int]) -> Tuple[int, list[bytes]]:
    kept: list[bytes] = []
    unpack = _U64_AT
    keep = kept.append
    buf = b""
    size = pos = done = 0
    eof = False
    while True:
        i = done
        try:
            for i in range(done, count):
                n = unpack(buf, pos)[0]
                end = pos + 8 + n
                if end > size or n > _STRING_SCAN_MAX:
                    break
                if n and buf[pos + 8] in first_bytes:
                    keep(buf[pos + 8 : end])
                pos = end
            else:
                i = count
        except struct.error:  # length field not in the buffer
            pass
        progressed = i > done
        done = i
        if done == count:
            break
        if pos + 8 <= size and unpack(buf, pos)[0] > _STRING_SCAN_MAX:
            break
        if eof and not progressed:
            break
        # pos never passes size here; refill with at least the whole next entry.
        want = _STRING_SCAN_CHUNK
        if pos + 8 <= size:
            want = max(want, 8 + unpack(buf, pos)[0])
        more = f.read(want)
        eof = len(more) < want
        buf = buf[pos:] + more
        pos = 0
        size = len(buf)
    f.seek(pos - size, 1)
    return done, kept


def _skip_gguf_value(f, vtype: int) -> bool:
    """Advance past one GGUF value. ``f.seek(.., 1)`` past EOF is legal on a regular file, so truncation is caught on the next read; return False only for unknown types or sanity-bound overflow."""
    if vtype == 8:  # STRING
        slen_bytes = f.read(8)
        if len(slen_bytes) < 8:
            return False
        slen = struct.unpack("<Q", slen_bytes)[0]
        if slen > 1 << 30:
            return False
        f.seek(slen, 1)
        return True
    if vtype == 9:  # ARRAY
        head = f.read(12)
        if len(head) < 12:
            return False
        atype, alen = struct.unpack("<IQ", head)
        if alen > 1 << 30:
            return False
        if atype == 8:
            for _ in range(alen - skip_gguf_strings(f, alen)):
                slen_bytes = f.read(8)
                if len(slen_bytes) < 8:
                    return False
                slen = struct.unpack("<Q", slen_bytes)[0]
                if slen > 1 << 30:
                    return False
                f.seek(slen, 1)
            return True
        sz = _FIXED_VTYPE_SIZES.get(atype)
        if sz is None:
            return False
        f.seek(sz * alen, 1)
        return True
    sz = _FIXED_VTYPE_SIZES.get(vtype)
    if sz is None:
        return False
    f.seek(sz, 1)
    return True


def _unpack(f, fmt: str) -> tuple:
    size = struct.calcsize(fmt)
    data = f.read(size)
    if len(data) < size:
        raise ValueError("GGUF header is cut off")
    return struct.unpack(fmt, data)


def read_gguf_counts(f) -> Tuple[int, int]:
    """``(tensors, key/value pairs)`` from the start of a GGUF, leaving ``f`` at the first pair. This and the readers below raise ValueError on a file that is not a GGUF, damaged or cut off."""
    magic, _version, tensor_count, kv_count = _unpack(f, "<IIQQ")
    if magic != _GGUF_MAGIC:
        raise ValueError("not a GGUF file")
    return tensor_count, kv_count


def read_gguf_string(f, limit: int = 1 << 22) -> bytes:
    (length,) = _unpack(f, "<Q")
    if length > limit:
        raise ValueError(f"GGUF string of {length} bytes is over the limit")
    data = f.read(length)
    if len(data) < length:
        raise ValueError("GGUF header is cut off")
    return data


def read_gguf_int(f, vtype: int) -> int:
    return _unpack(f, "<" + _INT_FORMATS[vtype])[0]


def iter_gguf_kv(f, kv_count: int) -> Iterator[Tuple[str, int]]:
    """Yield ``(key, value type)`` with ``f`` at the value. A value the caller leaves unread is skipped; one it starts it must read whole."""
    for _ in range(kv_count):
        key = read_gguf_string(f, 1 << 20).decode("utf-8", "replace")
        (vtype,) = _unpack(f, "<I")
        value_at = f.tell()
        yield key, vtype
        if f.tell() == value_at and not _skip_gguf_value(f, vtype):
            raise ValueError(f"cannot skip GGUF value type {vtype}")


def iter_gguf_tensors(f, tensor_count: int) -> Iterator[Tuple[bytes, Tuple[int, ...], int]]:
    """Yield ``(name, dims, ggml type)`` from the tensor table, which follows the key/value pairs."""
    for _ in range(tensor_count):
        name = read_gguf_string(f, 1 << 20)
        (n_dims,) = _unpack(f, "<I")
        if n_dims > 16:
            raise ValueError(f"GGUF tensor with {n_dims} dimensions")
        *dims, ggml_type, _offset = _unpack(f, f"<{n_dims}QIQ")
        yield name, tuple(dims), ggml_type


def _parse_gguf_has_tensor(path: str, matches: Callable[[bytes], bool]) -> Optional[bool]:
    """Whether the GGUF tensor table lists a matching name, without mapping the tensor data in. ``None`` means the file could not be read or parsed, so callers can fail closed or open."""
    try:
        with open(path, "rb") as f:
            tensor_count, kv_count = read_gguf_counts(f)
            for _ in iter_gguf_kv(f, kv_count):
                pass
            return any(matches(name) for name, _, _ in iter_gguf_tensors(f, tensor_count))
    except (OSError, ValueError) as e:
        logger.debug(f"_parse_gguf_has_tensor: cannot read {path}: {e}")
        return None


def _parse_gguf_has_classifier_head(path: str) -> Optional[bool]:
    """Whether the GGUF tensor table contains llama.cpp's ``cls.*`` head."""
    return _parse_gguf_has_tensor(path, lambda name: name.startswith(b"cls."))


def _gguf_has_classifier_head(path: str) -> Optional[bool]:
    try:
        from utils.models.model_config import colocated_split_shards
        shards, complete = colocated_split_shards(Path(path))
    except Exception:
        return None
    if not complete:
        return None
    results = [_cached(_parse_gguf_has_classifier_head, str(shard)) for shard in shards]
    if any(result is True for result in results):
        return True
    return False if results and all(result is False for result in results) else None


def _parse_gguf_has_named_tensor(path: str, wanted_name: str) -> Optional[bool]:
    wanted = wanted_name.encode("utf-8")
    return _parse_gguf_has_tensor(path, lambda name: name == wanted)


def _gguf_shard_has_named_tensor(path: str, wanted_name: str) -> Optional[bool]:
    """Cached single-shard lookup of one exact tensor name."""
    return _cached(_parse_gguf_has_named_tensor, path, wanted_name)


def mtp_drafter_loads_standalone(path: str) -> bool:
    """False for a head lacking both token_embd.weight and nextn_shared_target_tensors, checked across shards; it would fail at launch; fails open if unseen."""
    from utils.models.model_config import colocated_split_shards

    try:
        shards, complete = colocated_split_shards(Path(path))
    except Exception as e:
        logger.debug(f"mtp_drafter_loads_standalone: cannot enumerate shards for {path}: {e}")
        return True
    if not complete or not shards:
        return True

    carries = [_gguf_shard_has_named_tensor(str(shard), "token_embd.weight") for shard in shards]
    if any(result is True for result in carries):
        return True
    if any(result is None for result in carries):
        return True

    architecture = read_gguf_architecture(path)
    if architecture and _read_gguf_bool(path, f"{architecture}.nextn_shared_target_tensors"):
        return True
    return False


def _parse_gguf_bool(path: str, wanted_key: str) -> Optional[bool]:
    """Bool value of ``wanted_key`` (GGUF vtype 7), or ``None`` if absent or unreadable."""
    try:
        with open(path, "rb") as f:
            _, kv_count = read_gguf_counts(f)
            for key, vtype in iter_gguf_kv(f, kv_count):
                if key == wanted_key and vtype == 7:
                    return _unpack(f, "<?")[0]
                if key == wanted_key and vtype == 9:  # BOOL array: whether any is set
                    atype, alen = _unpack(f, "<IQ")
                    if atype != 7 or alen > 1 << 20:
                        return None
                    return any(_unpack(f, f"<{alen}?"))
    except (OSError, ValueError) as e:
        logger.debug(f"_parse_gguf_bool: cannot read {path}: {e}")
    return None


def _read_gguf_bool(path: str, wanted_key: str) -> Optional[bool]:
    return _cached(_parse_gguf_bool, path, wanted_key)


def _parse_gguf_has_mrope_sections(path: str) -> Optional[bool]:
    arch: Optional[str] = None
    nonzero: Dict[str, bool] = {}
    try:
        with open(path, "rb") as f:
            _, kv_count = read_gguf_counts(f)
            for key, vtype in iter_gguf_kv(f, kv_count):
                if vtype == 8 and key == "general.architecture":
                    arch = read_gguf_string(f).decode("utf-8", "replace")
                elif vtype == 9 and key.endswith(".rope.dimension_sections"):
                    atype, alen = _unpack(f, "<IQ")
                    # llama.cpp reads these as int32 (get_key_or_arr, at most 4).
                    if atype not in (4, 5) or alen > 16:
                        return None
                    nonzero[key] = any(_unpack(f, f"<{alen}{_INT_FORMATS[atype]}"))
    except (OSError, ValueError) as e:
        logger.debug(f"_parse_gguf_has_mrope_sections: cannot read {path}: {e}")
        return None
    if arch is None:
        return None
    return nonzero.get(f"{arch}.rope.dimension_sections", False)


def gguf_has_mrope_sections(path: str) -> Optional[bool]:
    """Whether the selected architecture declares a nonzero ``rope.dimension_sections``.

    llama.cpp makes a DFlash drafter M-RoPE exactly when this holds (``llama_model_rope_type``), and an M-RoPE target is what pins an image to one position. ``False`` is a readable header without the key (or all zeros); ``None`` is unreadable, so callers can fail open."""
    return _cached(_parse_gguf_has_mrope_sections, path)


def _parse_gguf_string(path: str, wanted_key: str) -> Optional[str]:
    try:
        with open(path, "rb") as f:
            _, kv_count = read_gguf_counts(f)
            for key, vtype in iter_gguf_kv(f, kv_count):
                if key == wanted_key and vtype == 8:
                    return read_gguf_string(f).decode("utf-8", "replace")
    except (OSError, ValueError) as e:
        logger.debug(f"_parse_gguf_string: cannot read {path}: {e}")
    return None


def _read_gguf_string(path: str, wanted_key: str) -> Optional[str]:
    return _cached(_parse_gguf_string, path, wanted_key)


def _parse_gguf_split_count(path: str) -> Optional[int]:
    try:
        with open(path, "rb") as f:
            _, kv_count = read_gguf_counts(f)
            for key, vtype in iter_gguf_kv(f, kv_count):
                if key == "split.count" and vtype in _INT_FORMATS:
                    return read_gguf_int(f, vtype)
    except (OSError, ValueError) as e:
        logger.debug(f"_parse_gguf_split_count: cannot read {path}: {e}")
        return None
    return 0


def read_gguf_split_count(path: str) -> Optional[int]:
    """``split.count``, ``0`` when absent (as llama.cpp reads it), or ``None`` when the file is not a readable GGUF."""
    return _cached(_parse_gguf_split_count, path)


_MAX_GGUF_VOCAB_ENTRIES = 2_000_000


def _parse_gguf_marker_tokens_stream(f: BinaryIO) -> Optional[Tuple[list[str], bool]]:
    from utils.audio_tokens import GGUF_AUDIO_CLASSIFIER_TOKENS, SNAC_PROBE_TOKEN_IDS

    marker_bytes = {token.encode("utf-8"): token for token in GGUF_AUDIO_CLASSIFIER_TOKENS}

    try:
        _, kv_count = read_gguf_counts(f)
        marker_tokens: dict[str, int] = {}
        token_types: Optional[bytes] = None
        snac_probe: Optional[dict[int, bool]] = None
        for key, vtype in iter_gguf_kv(f, kv_count):
            if key == "tokenizer.ggml.token_type" and vtype == 9:
                atype, alen = _unpack(f, "<IQ")
                if atype != 5 or alen > _MAX_GGUF_VOCAB_ENTRIES:
                    return None
                token_types = f.read(4 * alen)
                if len(token_types) != 4 * alen:
                    return None
                continue
            if key != "tokenizer.ggml.tokens" or vtype != 9:
                continue
            atype, alen = _unpack(f, "<IQ")
            if atype != 8 or alen > _MAX_GGUF_VOCAB_ENTRIES:
                return None
            # SNAC classification depends on the tokens at these exact IDs.
            snac_probe = dict.fromkeys(SNAC_PROBE_TOKEN_IDS, False)
            for index in range(alen):
                raw_length = f.read(8)
                if len(raw_length) != 8:
                    return None
                slen = struct.unpack("<Q", raw_length)[0]
                if slen > 1 << 20:
                    return None
                raw = f.read(slen)
                if len(raw) != slen:
                    return None
                if index in snac_probe:
                    snac_probe[index] = b"<custom_token_" in raw
                marker = marker_bytes.get(raw)
                if marker is not None:
                    if marker in marker_tokens:
                        return None
                    marker_tokens[marker] = index
        if snac_probe is None:
            return None
        # llama.cpp does not parse NORMAL vocabulary entries as special markers.
        markers = [
            token
            for token, index in marker_tokens.items()
            if token_types is not None
            and 4 * (index + 1) <= len(token_types)
            and struct.unpack_from("<i", token_types, 4 * index)[0] in {2, 3, 4}
        ]
        return markers, all(snac_probe.values())
    except (OSError, ValueError) as e:
        logger.debug(f"_parse_gguf_marker_tokens_stream: cannot read stream: {e}")
    return None


def _parse_gguf_marker_tokens(path: str) -> Optional[Tuple[list[str], bool]]:
    try:
        with open(path, "rb") as f:
            return _parse_gguf_marker_tokens_stream(f)
    except OSError as e:
        logger.debug(f"_parse_gguf_marker_tokens: cannot read {path}: {e}")
    return None


def classify_gguf_tts_audio_prefix(data: bytes) -> Tuple[Optional[str], bool]:
    from io import BytesIO
    from utils.audio_tokens import classify_gguf_vocab_audio_type, is_tts_audio_type

    parsed = _parse_gguf_marker_tokens_stream(BytesIO(data))
    if parsed is None:
        return None, False
    audio_type = classify_gguf_vocab_audio_type(set(parsed[0]), parsed[1])
    return (audio_type if is_tts_audio_type(audio_type) else None), True


def _parse_gguf_tts_audio_type(path: str) -> Optional[str]:
    from utils.audio_tokens import classify_gguf_vocab_audio_type, is_tts_audio_type

    parsed = _parse_gguf_marker_tokens(path)
    audio_type = classify_gguf_vocab_audio_type(set(parsed[0]), parsed[1]) if parsed else None
    return audio_type if is_tts_audio_type(audio_type) else None


def read_gguf_tts_audio_type(path: str) -> Optional[str]:
    return _cached(_parse_gguf_tts_audio_type, path)


def read_gguf_chat_template(path: str) -> Optional[str]:
    template = _read_gguf_string(path, "tokenizer.chat_template")
    if isinstance(template, str) and template.strip():
        return template
    return None


def read_gguf_ints(path: str, wanted_keys) -> Dict[str, Any]:
    """{key: int or list of ints} for the wanted integer / integer-array keys present in the header; {} if unreadable."""
    wanted = set(wanted_keys)
    found: Dict[str, Any] = {}
    try:
        with open(path, "rb") as f:
            _, kv_count = read_gguf_counts(f)
            for key, vtype in iter_gguf_kv(f, kv_count):
                if key in wanted and vtype in _INT_FORMATS:
                    found[key] = read_gguf_int(f, vtype)
                elif key in wanted and vtype == 9:
                    atype, alen = _unpack(f, "<IQ")
                    if atype not in _INT_FORMATS or alen > 1 << 24:
                        return {}
                    found[key] = list(_unpack(f, f"<{alen}{_INT_FORMATS[atype]}"))
                if len(found) == len(wanted):
                    break
    except (OSError, ValueError) as e:
        logger.debug(f"read_gguf_ints: cannot read {path}: {e}")
        return {}
    return found


def read_gguf_architecture(path: str) -> Optional[str]:
    """``general.architecture``, or ``None`` when absent / unreadable / not a GGUF. Reads only the requested key instead of walking the rest of the header."""
    architecture = _read_gguf_string(path, "general.architecture")
    if isinstance(architecture, str) and architecture.strip():
        return architecture.strip()
    return None


def read_mmproj_audio_capability(path: str) -> Optional[bool]:
    """``clip.has_audio_encoder`` from an mmproj GGUF (e.g. Gemma 4's gemma4ua): ``True``/``False`` if present, ``None`` if absent or unreadable. Flags audio-input models independently of tokenizer token names."""
    return _read_gguf_bool(path, "clip.has_audio_encoder")


def read_mmproj_vision_projector_type(path: str) -> Optional[str]:
    """The image tower's family (``qwen3vl_merger``, ``gemma4v``, ``pixtral``, ...), which llama.cpp keys its image-token limits on. Mixed-modality projectors (Gemma 4, LFM3) carry it only under ``clip.vision.projector_type``; single-tower ones under ``clip.projector_type``. None if absent or unreadable."""
    return _read_gguf_string(path, "clip.vision.projector_type") or _read_gguf_string(
        path, "clip.projector_type"
    )


def read_mmproj_vision_capability(path: str) -> Optional[bool]:
    """``clip.has_vision_encoder`` from an mmproj GGUF: ``True``/``False`` if
    present, ``None`` if absent/unreadable."""
    return _read_gguf_bool(path, "clip.has_vision_encoder")


def mmproj_capabilities(path: str) -> Tuple[bool, bool]:
    """``(declares_audio_encoder, accepts_image)`` for the projector at *path*. A projector serving both modalities declares both (Qwen2.5-Omni), so an audio-only declaration (ultravox, Voxtral, Qwen3-ASR) is evidence of no vision tower. One declaring neither, an older convert or a file this reader could not open, is unknown rather than audio-only and stays image-capable."""
    vision = read_mmproj_vision_capability(path)
    audio = read_mmproj_audio_capability(path)
    return audio is True, (vision is True or audio is not True)


def mmproj_accepts_image(path: str) -> bool:
    """Whether images may be sent to the model this projector serves; see :func:`mmproj_capabilities`."""
    return mmproj_capabilities(path)[1]


def is_mmproj_by_metadata(meta: Optional[Dict[str, str]]) -> Optional[bool]:
    """True/False from general.type, None to fall back to filename; architecture clip wins, as older converters wrote general.type as clip-vision."""
    if not meta:
        return None
    if (meta.get("general.architecture") or "").lower() == "clip":
        return True
    t = meta.get("general.type")
    if t is None:
        return None
    return t.lower() == "mmproj"


def _normalize_url(url: str) -> Optional[str]:
    value = (url or "").strip().rstrip("/")
    if not value:
        return None
    if value.lower().endswith(".git"):
        value = value[:-4]
    lower = value.lower()
    has_url_host = False
    for scheme in ("https://", "http://"):
        if lower.startswith(scheme):
            value = value[len(scheme) :]
            has_url_host = True
            break
    if not has_url_host:
        return value
    host, separator, path = value.partition("/")
    host = host.lower()
    # Hugging Face owner/repo IDs are case-insensitive, but arbitrary host, file, and revision paths are not.
    if host == "huggingface.co" and len(path.split("/")) == 2:
        path = path.casefold()
    return host + (separator + path if separator else "")


def _repo_path_from_url(url: str) -> Optional[str]:
    value = _normalize_url(url)
    if not value:
        return None
    lower = (url or "").strip().lower()
    if lower.startswith(("https://", "http://")):
        _, separator, path = value.partition("/")
        return path if separator and path else None
    return value


def _same_repo_reference(left: str, right: str) -> bool:
    left_normalized = _normalize_url(left)
    right_normalized = _normalize_url(right)
    if left_normalized == right_normalized:
        return True
    left_is_url = (left or "").strip().lower().startswith(("https://", "http://"))
    right_is_url = (right or "").strip().lower().startswith(("https://", "http://"))
    if left_is_url == right_is_url:
        return False
    hosted = left_normalized if left_is_url else right_normalized
    host, _, _ = hosted.partition("/")
    if host != "huggingface.co":
        return False
    left_path = _repo_path_from_url(left)
    right_path = _repo_path_from_url(right)
    if left_path and right_path and len(left_path.split("/")) == len(right_path.split("/")) == 2:
        return left_path.casefold() == right_path.casefold()
    return left_path == right_path


def _hf_repo_slug_from_url(url: str) -> Optional[str]:
    value = _repo_path_from_url(url)
    if not value:
        return None
    parts = [part for part in value.split("/") if part]
    if len(parts) < 2:
        return None
    return parts[-1]


def _slug_extends_base(derived: str, base: str) -> bool:
    if derived == base or not derived.startswith(base):
        return False
    if derived[len(base)] not in "-_.":
        return False
    suffix = derived[len(base) :].lstrip("-_.").lower()
    if not suffix:
        return False
    qualifier = suffix.split("-", 1)[0].split("_", 1)[0].split(".", 1)[0]
    return qualifier in {
        "gguf",
        "quant",
        "quantized",
        "qat",
        "awq",
        "gptq",
        "mlx",
        "unsloth",
        "bnb",
        "4bit",
        "8bit",
    }


def _weight_url_looks_like_derivative_of_projector(weight_url: str, projector_url: str) -> bool:
    weight_slug = _hf_repo_slug_from_url(weight_url)
    projector_slug = _hf_repo_slug_from_url(projector_url)
    if not weight_slug or not projector_slug:
        return False
    return _slug_extends_base(weight_slug, projector_slug)


# Finetunes inherit the vision tower, so these pair by projector type + width, not branding.
_FUNCTIONAL_PROJECTOR_TYPES = {
    "gemma4": "gemma4v",
    "qwen35": "qwen3vl_merger",
    "qwen35moe": "qwen3vl_merger",
}


def mmproj_functional_match(weight_path: str, mmproj_path: str) -> tuple[Optional[bool], str]:
    """Gemma 4 and Qwen3.5 / 3.6: pair by projector type + projection dim, not branding. None = unknown."""
    arch = read_gguf_architecture(weight_path)
    expected_type = _FUNCTIONAL_PROJECTOR_TYPES.get(arch or "")
    if expected_type is None:
        return None, ""
    projector_type = read_mmproj_vision_projector_type(mmproj_path)
    if projector_type != expected_type:
        return None, ""
    if expected_type == "qwen3vl_merger" and _read_gguf_bool(
        mmproj_path, "clip.vision.is_deepstack_layers"
    ):
        # Qwen3-VL shares the type and width, but its deepstack output is wider and llama-server refuses it.
        return False, "Qwen3-VL deepstack projector"
    embedding_length = read_gguf_embedding_length(weight_path)
    projection_dim = read_gguf_arch_uint(mmproj_path, "vision.projection_dim")
    if not embedding_length or not projection_dim:
        return None, ""
    if embedding_length != projection_dim:
        return False, (
            f"{arch}.embedding_length {embedding_length} != "
            f"clip.vision.projection_dim {projection_dim}"
        )
    # Sizes share widths (Qwen3.5 2B and 35B-A3B are both 2048) but not vision towers, so a
    # size conflict withholds the rescue and leaves the verdict to the identity metadata.
    weight_sizes = _model_size_tokens(weight_path)
    projector_sizes = _model_size_tokens(mmproj_path)
    if weight_sizes and projector_sizes and weight_sizes.isdisjoint(projector_sizes):
        return None, ""
    return True, ""


_SIZE_TOKEN_RE = re.compile(r"[ae]?\d+(?:\.\d+)?b", re.IGNORECASE)


def _model_size_tokens(path: str) -> frozenset[str]:
    """Parameter-count tokens (``35b``, ``a3b``, ``e4b``) in the name, basename and filename."""
    meta = read_gguf_general_metadata(path) or {}
    text = " ".join(
        (meta.get("general.name") or "", meta.get("general.basename") or "", Path(path).stem)
    )
    return frozenset(
        token.lower() for token in re.split(r"[\s_\-]+", text) if _SIZE_TOKEN_RE.fullmatch(token)
    )


def pairing_score(
    weight_meta: Optional[Dict[str, str]], mmproj_meta: Optional[Dict[str, str]]
) -> int:
    """Pairing confidence: 100 = base_model URL match, 90 = derivative URL, 80 = basename + org, 60 = basename, -1 = definitive mismatch, 0 = decide from filename."""
    if not weight_meta or not mmproj_meta:
        return 0

    w_url = weight_meta.get("general.base_model.0.repo_url")
    p_url = mmproj_meta.get("general.base_model.0.repo_url")
    w_base = weight_meta.get("general.basename")
    p_base = mmproj_meta.get("general.basename")
    if w_url and p_url:
        if _same_repo_reference(w_url, p_url):
            return 100
        if _weight_url_looks_like_derivative_of_projector(w_url, p_url):
            if not (w_base and p_base):
                return -1
            if w_base.lower() != p_base.lower():
                return -1
            return 90
        return -1

    w_org = weight_meta.get("general.base_model.0.organization") or weight_meta.get(
        "general.organization"
    )
    p_org = mmproj_meta.get("general.base_model.0.organization") or mmproj_meta.get(
        "general.organization"
    )
    if w_base and p_base and w_org and p_org:
        if w_base.lower() == p_base.lower() and w_org.lower() == p_org.lower():
            return 80
        return -1

    if w_base and p_base:
        return 60 if w_base.lower() == p_base.lower() else -1

    return 0


# GGUF ``general.architecture`` strings that intrinsically identify embedding models. Generic ``bert`` is deliberately absent: without pooling_type its required CLS/MEAN pooling cannot be recovered, and a ``cls.*`` tensor makes an encoder a reranker instead, so matches are gated on the tensor table.
GGUF_EMBEDDING_ARCHITECTURES: frozenset[str] = frozenset(
    {
        "modern-bert",
        "nomic-bert",
        "nomic-bert-moe",
        "neo-bert",
        "jina-bert-v2",
        "jina-bert-v3",
        "eurobert",
        "gemma-embedding",
        "pangu-embedded",
        "llama-embed",
    }
)

# Name hints for model, file and intrinsic GGUF names whose architecture is not yet above.
_EMBEDDING_NAME_HINTS: tuple[str, ...] = (
    "nomic-embed",
    "llama-embed",
    "embed-text",
    "embedding",
    "bge-",
    "gte-",
    "e5-",
    "minilm",
)
_RERANKER_NAME_HINTS: tuple[str, ...] = ("reranker", "rerank")


def is_gguf_embedding_architecture(architecture: Optional[str]) -> bool:
    """True when ``architecture`` is a dedicated llama.cpp embedding arch."""
    return bool(architecture and architecture.strip().lower() in GGUF_EMBEDDING_ARCHITECTURES)


def _has_embedding_name_hint(value: Optional[str]) -> bool:
    return bool(value and any(needle in value.strip().lower() for needle in _EMBEDDING_NAME_HINTS))


def _has_reranker_name_hint(value: Optional[str]) -> bool:
    return bool(value and any(needle in value.strip().lower() for needle in _RERANKER_NAME_HINTS))


def is_gguf_embedding_model(
    gguf_path: str,
    model_identifier: Optional[str] = None,
    architecture: Optional[str] = None,
) -> bool:
    """Whether a GGUF should be launched with ``--embedding`` for /v1/embeddings."""
    meta = read_gguf_general_metadata(gguf_path) or {}
    identifier_basename = None
    if model_identifier:
        identifier_basename = model_identifier.strip().replace("\\", "/").rsplit("/", 1)[-1]
    try:
        file_basename: Optional[str] = Path(gguf_path).name
    except Exception:
        file_basename = None
    name_candidates = (
        identifier_basename,
        file_basename,
        meta.get("general.name"),
        meta.get("general.basename"),
        meta.get("general.base_model.0.name"),
    )
    if any(_has_reranker_name_hint(value) for value in name_candidates):
        return False

    arch = (architecture or meta.get("general.architecture") or "").strip().lower()
    if arch == "bert":
        # A classifier head can prove that generic BERT is a reranker; llama-server otherwise defaults to NONE and /v1/embeddings returns HTTP 400.
        return False
    if is_gguf_embedding_architecture(arch):
        # Generic BERT-family architectures also back cross-encoder rerankers, and their standardized cls.* tensors are intrinsic evidence of that role; an unreadable tensor table stays unclassified rather than guessing.
        return _gguf_has_classifier_head(gguf_path) is False
    return any(_has_embedding_name_hint(value) for value in name_candidates)


# Deliberately not re-exported: importing anything from THIS package runs utils.models.__init__, which pulls in model_config and therefore PyYAML, while core.inference.llama_cpp needs the verdict at import time. Import it from utils.gguf_archs.
