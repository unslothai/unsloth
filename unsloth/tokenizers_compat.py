# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Feature-detected helpers so the Rust tokenizer edits work on tokenizers 0.x and 1.x.

tokenizers 1.x splits ``Tokenizer`` into an editable config and ``Tokenizer.compile()``, which
alone encodes, decodes and reads the vocab. transformers may then report ``is_fast = False`` for a
Rust-backed tokenizer (1.x has no offsets) and wrap the backend in an object without ``from_str``."""

__all__ = [
    "has_rust_backend",
    "backend_from_str",
    "encoding_view",
]


def has_rust_backend(tokenizer):
    """True when ``tokenizer._tokenizer`` is a tokenizers backend whose JSON can be edited.

    Not ``is_fast`` alone: under tokenizers 1.x transformers may report False for these."""
    if getattr(tokenizer, "is_fast", False):
        return True
    backend = getattr(tokenizer, "_tokenizer", None)
    return backend is not None and callable(getattr(backend, "to_str", None))


def backend_from_str(backend, text):
    """``Tokenizer.from_str(text)`` of the same kind as ``backend``, or tokenizers' own when the
    backend is a wrapper without it (transformers sets either on ``_tokenizer``)."""
    from_str = getattr(type(backend), "from_str", None)
    if from_str is None:
        from tokenizers import Tokenizer
        from_str = Tokenizer.from_str
    return from_str(text)


def encoding_view(backend):
    """An object with encode / decode / get_vocab for a raw tokenizers backend: the backend itself
    on 0.x, its compiled snapshot on 1.x (compile it again after editing the backend)."""
    if hasattr(backend, "encode"):
        return backend
    compile_ = getattr(backend, "compile", None)
    return compile_() if callable(compile_) else backend
