# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tensor shapes of GGUF files written by a llama.cpp from December 2026 or later: every tensor has 4 dimensions, so a
weight of (4096, 2048) is stored as (4096, 2048, 1, 1). Older files leave the ones out. Same rule as Core's
``unsloth/_gguf_load.py``, which cannot be imported here without torch. Imports nothing heavy."""

import functools

GGML_MAX_DIMS = 4


def drop_padded_dims(shapes):
    """One file's tensor shapes, ggml order (columns first), without the ones llama.cpp pads them with. A file with
    any shorter shape was not written that way and is returned as it is."""
    shapes = [tuple(int(d) for d in shape) for shape in shapes]
    if any(len(shape) != GGML_MAX_DIMS for shape in shapes):
        return shapes
    dropped = []
    for shape in shapes:
        while len(shape) > 1 and shape[-1] == 1:
            shape = shape[:-1]
        dropped.append(shape)
    return dropped


def read_padded_ggufs():
    """Make ``gguf.GGUFReader`` (and so diffusers) report the shapes and array views an older file has. Call it before
    a read that uses them; once per process is enough."""
    from gguf import GGUFReader

    original = getattr(GGUFReader, "_build_tensors", None)
    if original is None or getattr(
        original, "_unsloth_padded_dims", False
    ):  # Core sets the same mark
        return

    @functools.wraps(original)
    def _build_tensors(self, *args, **kwargs):
        original(self, *args, **kwargs)
        shapes = drop_padded_dims([tensor.shape for tensor in self.tensors])
        self.tensors = [
            tensor
            if len(shape) == len(tensor.shape)
            else tensor._replace(
                shape = tensor.shape[: len(shape)],
                data = tensor.data.reshape(tensor.data.shape[GGML_MAX_DIMS - len(shape) :]),
            )
            for tensor, shape in zip(self.tensors, shapes)
        ]

    _build_tensors._unsloth_padded_dims = True
    GGUFReader._build_tensors = _build_tensors
