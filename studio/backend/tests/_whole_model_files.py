# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Stand-in model files as long as their header says, with sparse data, so a load accepts them as whole."""

import json
import math
import struct
from pathlib import Path

try:
    from ._sparse_file import extend_sparse
except ImportError:
    from _sparse_file import extend_sparse


def gguf_header(
    shapes: dict,
    arch: str | None = None,
    alignment: int = 32,
) -> tuple[bytes, int]:
    """The bytes before the tensor data, and how many the data takes."""

    def s(text):
        b = text.encode()
        return struct.pack("<Q", len(b)) + b

    meta = b""
    if arch:
        meta += s("general.architecture") + struct.pack("<I", 8) + s(arch)
    if alignment != 32:
        meta += s("general.alignment") + struct.pack("<II", 4, alignment)
    out = struct.pack("<IIQQ", 0x46554747, 3, len(shapes), bool(arch) + (alignment != 32)) + meta
    at = 0
    for name, shape in shapes.items():
        out += s(name) + struct.pack("<I", len(shape))
        out += struct.pack(f"<{len(shape)}Q", *reversed(shape)) + struct.pack("<IQ", 0, at)
        at += -(-4 * math.prod(shape) // alignment) * alignment
    return out + b"\0" * (-len(out) % alignment), at


def _safetensors_header(shapes: dict) -> tuple[bytes, int]:
    header, at = {}, 0
    for name, shape in shapes.items():
        end = at + 2 * math.prod(shape)
        header[name] = {"dtype": "BF16", "shape": list(shape), "data_offsets": [at, end]}
        at = end
    raw = json.dumps(header).encode()
    return struct.pack("<Q", len(raw)) + raw, at


def write_whole(
    path: Path,
    shapes: dict | None = None,
    arch: str | None = None,
    alignment: int = 32,
    size: int = 0,
) -> Path:
    """A GGUF or safetensors file, by its suffix, with these tensors. ``size``: a GGUF of at least so many bytes."""
    path = Path(path)
    if path.suffix == ".gguf":
        header, data = gguf_header(shapes or {}, arch, alignment)
    else:
        header, data = _safetensors_header(shapes or {})
    path.parent.mkdir(parents = True, exist_ok = True)
    with open(path, "wb") as handle:
        handle.write(header)
        extend_sparse(handle, max(len(header) + data, size))
    return path
