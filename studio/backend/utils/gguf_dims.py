# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Drops the ones newer llama.cpp pads shapes with. Same rule as Core's unsloth/_gguf_load.py, which needs torch."""

import functools

GGML_MAX_DIMS = 4


def drop_padded_dims(shapes):
    """Shapes in ggml order (innermost first); only a file whose shapes all have 4 dims loses its trailing ones."""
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
    from gguf import GGUFReader

    original = getattr(GGUFReader, "_build_tensors", None)
    if original is None or getattr(original, "_unsloth_padded_dims", False):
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
