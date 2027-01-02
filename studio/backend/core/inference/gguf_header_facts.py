# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What the header of a media GGUF says about it, from a local file or from the first bytes of one on the Hub."""

from __future__ import annotations

import functools
import os
import struct
from dataclasses import dataclass
from typing import Any, Optional

# In the tags of the stable-diffusion.cpp releases that Studio pinned and that end the load of such tensors with
# "wrong shape". The pull request that pins the first release which loads them empties this tuple.
ENGINES_WITHOUT_TRUE_SHAPES: tuple[str, ...] = ("-u948c5de", "-u12fa72a")
_ORIGINAL_SHAPE_PREFIX = "comfy.gguf.orig_shape."
_GGUF_ARRAY, _GGUF_INT32 = 9, 5


@dataclass(frozen = True)
class GgufHeaderFacts:
    family: Optional[str] = None
    # Tensors stored under another shape than their own, the true one in the metadata.
    reshaped: int = 0


def _ggml_dims(dims: Any) -> tuple[int, ...]:
    dims = [int(d) for d in dims]
    while len(dims) > 1 and dims[-1] == 1:
        dims.pop()
    return tuple(dims)


def read_facts(f: Any) -> Optional[GgufHeaderFacts]:
    """None when the header is cut off or not a GGUF one."""
    from utils.gguf_dims import drop_padded_dims
    from utils.models.gguf_metadata import (
        iter_gguf_kv,
        iter_gguf_tensors,
        read_gguf_counts,
        read_gguf_string,
    )

    from .diffusion_content import ROLE_DIT, classify_tensors

    meta: dict[str, str] = {}
    originals: dict[str, tuple[int, ...]] = {}
    try:
        n_tensors, n_kv = read_gguf_counts(f)
        for key, vtype in iter_gguf_kv(f, n_kv):
            if vtype == 8 and key == "general.architecture":
                meta[key] = read_gguf_string(f).decode("utf-8", "replace")
            elif vtype == _GGUF_ARRAY and key.startswith(_ORIGINAL_SHAPE_PREFIX):
                start = f.tell()
                item, count = struct.unpack("<IQ", f.read(12))
                if item != _GGUF_INT32 or not 1 <= count <= 8:
                    f.seek(start)  # left unread, so it is skipped
                    continue
                shape = struct.unpack(f"<{count}i", f.read(4 * count))
                # outermost dimension first, ggml's the other way round
                originals[key[len(_ORIGINAL_SHAPE_PREFIX) :]] = _ggml_dims(reversed(shape))
        stored = {
            name.decode("utf-8", "replace"): dims
            for name, dims, _type in iter_gguf_tensors(f, n_tensors)
        }
    except (ValueError, struct.error, OverflowError, MemoryError):
        return None
    shapes = {
        name: list(reversed(dims)) for name, dims in zip(stored, drop_padded_dims(stored.values()))
    }
    info = classify_tensors(shapes, meta)
    return GgufHeaderFacts(
        family = info.family if info.role == ROLE_DIT else None,
        reshaped = sum(
            name in stored and _ggml_dims(stored[name]) != dims for name, dims in originals.items()
        ),
    )


@functools.lru_cache(maxsize = 256)
def _file_facts(_real: str, path: str, _size: int, _mtime_ns: int) -> Optional[GgufHeaderFacts]:
    with open(path, "rb") as f:
        return read_facts(f)


def header_facts(path: Any) -> Optional[GgufHeaderFacts]:
    from utils.paths.path_utils import left_unread_in_a_list

    path = str(path or "")
    if not path.lower().endswith(".gguf") or left_unread_in_a_list(path):
        return None
    try:
        st = os.stat(path)
        return _file_facts(os.path.realpath(path), path, st.st_size, st.st_mtime_ns)
    except OSError:
        return None


def engine_reads_reshaped_tensors() -> bool:
    if not ENGINES_WITHOUT_TRUE_SHAPES:
        return True
    try:
        from .sd_cpp_backend import _installer_module

        # No tag means the newest release, which is not known here.
        tag = _installer_module()._pinned_tag() or ENGINES_WITHOUT_TRUE_SHAPES[0]
        return not any(mark in tag for mark in ENGINES_WITHOUT_TRUE_SHAPES)
    except Exception:  # noqa: BLE001 - which engine is unknown: refuse before the download
        return False


def reshaped_refusal(name: Any, facts: Optional[GgufHeaderFacts], instead: str) -> Optional[str]:
    if facts is None or not facts.reshaped or engine_reads_reshaped_tensors():
        return None
    return (
        f"'{os.path.basename(str(name))}' stores {facts.reshaped} of its tensors in another shape than the model "
        f"has, which Unsloth's engine cannot read yet. {instead}"
    )
