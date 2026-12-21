# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

__all__ = [
    "has_rust_backend",
    "backend_from_str",
    "encoding_view",
]


def has_rust_backend(tokenizer):
    """True when ``tokenizer._tokenizer`` is a JSON-editable backend; ``is_fast`` alone misses some on 1.x."""
    if getattr(tokenizer, "is_fast", False):
        return True
    backend = getattr(tokenizer, "_tokenizer", None)
    return backend is not None and callable(getattr(backend, "to_str", None))


def backend_from_str(backend, text):
    """``from_str`` of the backend's own class, or tokenizers' own for a wrapper that has none."""
    from_str = getattr(type(backend), "from_str", None)
    if from_str is None:
        from tokenizers import Tokenizer
        from_str = Tokenizer.from_str
    return from_str(text)


def encoding_view(backend):
    """The backend itself on 0.x, its ``compile()`` snapshot on 1.x (stale after the backend is edited)."""
    if hasattr(backend, "encode"):
        return backend
    compile_ = getattr(backend, "compile", None)
    return compile_() if callable(compile_) else backend
