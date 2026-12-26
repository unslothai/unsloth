# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

__all__ = [
    "has_rust_backend",
    "backend_from_str",
    "encoding_view",
]


def has_rust_backend(tokenizer):
    """is_fast misses some tokenizers 1.x backends."""
    if getattr(tokenizer, "is_fast", False):
        return True
    backend = getattr(tokenizer, "_tokenizer", None)
    return backend is not None and callable(getattr(backend, "to_str", None))


def backend_from_str(backend, text):
    from_str = getattr(type(backend), "from_str", None)
    if from_str is None:
        from tokenizers import Tokenizer
        from_str = Tokenizer.from_str
    return from_str(text)


def encoding_view(backend):
    """On tokenizers 1.x this is a compile() snapshot, stale after backend edits."""
    if hasattr(backend, "encode"):
        return backend
    compile_ = getattr(backend, "compile", None)
    return compile_() if callable(compile_) else backend
