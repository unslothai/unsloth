# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The diffusion header reader skips a tokenizer in one buffered walk and answers as an entry-by-entry skip."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from core.inference import diffusion_content as dc  # noqa: E402
from utils.models import gguf_metadata  # noqa: E402


def _s(text: bytes) -> bytes:
    return struct.pack("<Q", len(text)) + text


def _gguf(tokens: list[bytes], truncate: int = 0) -> bytes:
    kv = _s(b"tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(tokens))
    kv += b"".join(_s(t) for t in tokens)
    kv += _s(b"general.architecture") + struct.pack("<I", 8) + _s(b"flux")
    tensor = _s(b"model.diffusion_model.img_in.weight") + struct.pack("<I2QIQ", 2, 64, 3072, 1, 0)
    data = b"GGUF" + struct.pack("<IQQ", 3, 1, 2) + kv + tensor
    return data[: len(data) - truncate] if truncate else data


def _per_entry_skip(f, vtype: int) -> bool:
    """The reader's skip before the buffered walk: one read per string."""
    if vtype == 9:
        atype, alen = struct.unpack("<IQ", f.read(12))
        if atype == 8:
            for _ in range(alen):
                if not dc._gguf_skip(f, 8):
                    return False
            return True
        f.seek(dc._GGUF_FIXED[atype] * alen, 1)
        return True
    return dc._gguf_skip(f, vtype)


def _both(tmp_path, monkeypatch, data: bytes, name: str):
    path = tmp_path / name
    path.write_bytes(data)
    walked = []
    real = gguf_metadata.skip_gguf_strings
    monkeypatch.setattr(
        gguf_metadata, "skip_gguf_strings", lambda f, n: walked.append(n) or real(f, n)
    )
    fast = dc._read_gguf_header(str(path))
    monkeypatch.undo()
    with monkeypatch.context() as m:
        real_skip = dc._gguf_skip
        m.setattr(
            dc, "_gguf_skip", lambda f, vt: _per_entry_skip(f, vt) if vt == 9 else real_skip(f, vt)
        )
        slow = dc._read_gguf_header(str(path))
    return fast, slow, walked


def test_a_tokenizer_is_skipped_in_one_walk(tmp_path, monkeypatch):
    tokens = [f"tok{i}".encode() for i in range(20000)]
    fast, slow, walked = _both(tmp_path, monkeypatch, _gguf(tokens), "a.gguf")
    assert walked == [20000]
    assert fast == slow
    assert fast[1] == {"general.architecture": "flux"}
    assert fast[0] == {"model.diffusion_model.img_in.weight": [3072, 64]}


def test_an_entry_over_a_mib_and_a_truncated_file_answer_as_before(tmp_path, monkeypatch):
    tokens = [b"a", b"x" * ((1 << 20) + 5), b"b"]
    fast, slow, _ = _both(tmp_path, monkeypatch, _gguf(tokens), "big.gguf")
    assert fast == slow and fast[1] == {"general.architecture": "flux"}
    cut = _gguf([f"t{i}".encode() for i in range(5000)], truncate = 30_000)
    assert len(cut) > 24_000
    fast, slow, _ = _both(tmp_path, monkeypatch, cut, "cut.gguf")
    assert fast == slow is None
