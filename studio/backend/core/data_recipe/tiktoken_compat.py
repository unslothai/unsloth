# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Data Designer counts tokens with tiktoken, which has no wheel for native ARM64 Python on Windows, so every recipe
failed there. Without it, the same tokens are counted here with the cl100k_base vocabulary Studio ships."""

from __future__ import annotations

import importlib.util
import sys
import types
from contextlib import contextmanager
from functools import lru_cache

_PIECES = (
    r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*"
    r"|\s*[\r\n]|\s+(?!\S)|\s+"
)
# Merging is quadratic, so text without any break is counted in parts, at most a token off for each.
_LONGEST_PIECE = 500


class Encoding:
    def __init__(self):
        import regex
        from core.inference.openai_embedding_tokenizer import _TOKEN_BYTES

        self._find_pieces = regex.compile(_PIECES).findall
        self._ranks = {token: rank for rank, token in _TOKEN_BYTES.items()}
        self._merge = lru_cache(maxsize = 65536)(self._merge)

    def _merge(self, piece: bytes) -> tuple[int, ...]:
        parts = [bytes([byte]) for byte in piece]
        while len(parts) > 1:
            pairs = [self._ranks.get(a + b, sys.maxsize) for a, b in zip(parts, parts[1:])]
            best = min(pairs)
            if best == sys.maxsize:
                break
            at = pairs.index(best)
            parts[at : at + 2] = [parts[at] + parts[at + 1]]
        return tuple(self._ranks[part] for part in parts)

    def encode(self, text: str, **_special_tokens) -> list[int]:
        tokens: list[int] = []
        for piece in self._find_pieces(text):
            raw = piece.encode("utf-8", errors = "replace")
            for start in range(0, len(raw), _LONGEST_PIECE):
                tokens.extend(self._merge(raw[start : start + _LONGEST_PIECE]))
        return tokens


@lru_cache(maxsize = 1)
def _get_encoding(_name: str) -> Encoding:
    return Encoding()


@contextmanager
def tiktoken_or_stand_in():
    """For the import of Data Designer only, so that no other package takes the stand-in for the real one."""
    if "tiktoken" in sys.modules or importlib.util.find_spec("tiktoken") is not None:
        yield
        return
    stand_in = types.ModuleType("tiktoken")
    stand_in.Encoding, stand_in.get_encoding = Encoding, _get_encoding
    sys.modules["tiktoken"] = stand_in
    try:
        yield
    finally:
        sys.modules.pop("tiktoken", None)
