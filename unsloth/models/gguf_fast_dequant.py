# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""`gguf.dequantize` for a dense GGUF load, with the same values bit for bit.

The gguf package decodes 16 rows at a time on one CPU thread: over a minute for an 8B model. Here a large tensor goes
through unsloth.kernels.gguf_reference in pieces, on the NVIDIA card (the values come back to RAM) or, without one, on
torch's CPU threads. Small tensors, types it does not know and any error take the stock call.
UNSLOTH_GGUF_FAST_DEQUANT=0 turns it off, =cpu keeps it off the card."""

import os

import numpy as np

__all__ = ["dequantize_fast"]

_MIN_VALUES = 1 << 20
_CPU_PIECE = (
    1 << 20
)  # values: the temporaries of a larger piece leave the cache and take fresh pages every time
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


def _decode(rows, out, ggml_type, rows_per_piece, device):
    import torch
    from ..kernels.gguf_reference import dequantize_gguf

    # A default device or inference mode set by the load around this must not reach the decoder.
    with torch.no_grad(), torch.device("cpu"):
        for start in range(0, len(rows), rows_per_piece):
            target = torch.from_numpy(out[start : start + rows_per_piece])
            # A copy: the file is mapped read only, and a piece is small.
            packed = torch.from_numpy(np.array(rows[start : start + rows_per_piece]).reshape(-1))
            values = dequantize_gguf(packed.to(device), ggml_type, target.shape, torch.float32)
            target.copy_(values)


def dequantize_fast(data, qtype):
    from gguf import GGML_QUANT_SIZES, GGMLQuantizationType, dequantize

    mode = _mode()
    if mode in ("0", "off", "false", "no") or qtype == GGMLQuantizationType.F32:
        return dequantize(data, qtype)
    try:
        import torch
        from ..kernels.gguf_reference import is_supported

        block, size = GGML_QUANT_SIZES[qtype]
        stored = np.asarray(data).view(np.uint8)
        columns = stored.shape[-1] // size * block
        values = stored.size // size * block
        if values < _MIN_VALUES or stored.shape[-1] % size or not is_supported(int(qtype)):
            return dequantize(data, qtype)
        rows = stored.reshape(-1, stored.shape[-1])
        out = np.empty((len(rows), columns), dtype = np.float32)
        device = None if mode == "cpu" else _card()
        if device is not None:
            try:
                _decode(rows, out, int(qtype), max(1, _CARD_PIECE // columns), device)
                device = "done"
            except Exception:  # out of memory: the CPU decodes it
                device = None
        if device is None:
            _decode(rows, out, int(qtype), max(1, _CPU_PIECE // columns), torch.device("cpu"))
        return out.reshape(*stored.shape[:-1], columns)
    except Exception:
        return dequantize(data, qtype)
