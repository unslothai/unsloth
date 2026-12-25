# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""`gguf.dequantize` for a dense GGUF load, with the same values bit for bit.

The gguf package decodes one tensor at a time on one CPU thread: over a minute for an 8B model. Here a large tensor is
decoded in pieces on the NVIDIA card (unsloth.kernels.gguf_reference in fp32, the values come back to RAM) or, without
one, by the gguf package's own decoder on several CPU threads. Small tensors, types neither knows and any error take
the stock call. UNSLOTH_GGUF_FAST_DEQUANT=0 turns it off, =cpu keeps it off the card."""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

__all__ = ["dequantize_fast"]

_MIN_VALUES = 1 << 20
_CPU_PIECE = (
    1 << 18
)  # values: larger pieces leave the cache, smaller ones wait for the interpreter lock
_CARD_PIECE = 1 << 24
_CARD_FREE = 1 << 30  # a piece needs about 0.4 GB with its temporaries


def _mode():
    return os.environ.get("UNSLOTH_GGUF_FAST_DEQUANT", "1").strip().lower()


def _card():
    """The device to decode on, or None. Never the first to start CUDA (a process that forks later could not use it)."""
    import torch
    try:
        if not torch.version.cuda or not torch.cuda.is_initialized():
            return None
        device = torch.device("cuda", torch.cuda.current_device())
        return device if torch.cuda.mem_get_info(device)[0] >= _CARD_FREE else None
    except Exception:
        return None


def _on_card(rows, out, ggml_type, rows_per_piece, device):
    import torch
    from ..kernels import gguf_reference as reference

    if not reference.is_supported(ggml_type):
        return False
    with torch.no_grad():
        for start in range(0, len(rows), rows_per_piece):
            piece, target = (
                rows[start : start + rows_per_piece],
                out[start : start + rows_per_piece],
            )
            packed = torch.from_numpy(np.ascontiguousarray(piece).reshape(-1)).to(device)
            values = reference.dequantize_gguf(packed, ggml_type, target.shape, torch.float32)
            torch.from_numpy(target).copy_(values)
    return True


def _on_threads(rows, out, qtype, rows_per_piece, threads):
    from gguf import dequantize

    def decode(start):
        piece = rows[start : start + rows_per_piece]
        target = out[start : start + rows_per_piece]
        # One long row: the gguf package then decodes the piece in one go instead of 16 rows at a time.
        target[...] = dequantize(piece.reshape(1, -1), qtype).reshape(target.shape)

    decode(0)  # builds the type's lookup tables once, before the threads read them
    with ThreadPoolExecutor(threads) as pool:
        for _ in pool.map(decode, range(rows_per_piece, len(rows), rows_per_piece)):
            pass


def dequantize_fast(data, qtype):
    from gguf import GGML_QUANT_SIZES, GGMLQuantizationType, dequantize

    mode = _mode()
    if mode in ("0", "off", "false", "no") or qtype == GGMLQuantizationType.F32:
        return dequantize(data, qtype)
    try:
        block, size = GGML_QUANT_SIZES[qtype]
        data = np.asarray(data)
        stored = data.view(np.uint8)
        columns = stored.shape[-1] // size * block
        values = stored.size // size * block
        if values < _MIN_VALUES or stored.shape[-1] % size:
            return dequantize(data, qtype)
        rows = stored.reshape(-1, stored.shape[-1])
        out = np.empty((len(rows), columns), dtype = np.float32)
        done = False
        device = None if mode == "cpu" else _card()
        if device is not None:
            try:
                done = _on_card(rows, out, int(qtype), max(1, _CARD_PIECE // columns), device)
            except Exception:  # out of memory: the CPU decodes it
                done = False
        if not done:
            import torch

            threads = min(8, torch.get_num_threads())
            if threads < 2:
                return dequantize(data, qtype)
            _on_threads(rows, out, qtype, max(1, _CPU_PIECE // columns), threads)
        return out.reshape(*stored.shape[:-1], columns)
    except Exception:
        return dequantize(data, qtype)
