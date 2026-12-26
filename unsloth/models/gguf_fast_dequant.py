# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""`gguf.dequantize` for a dense GGUF load, with the same values bit for bit.

The gguf package decodes 16 rows at a time on one CPU thread: over a minute for an 8B model. Here a large tensor goes
through unsloth.kernels.gguf_reference in pieces, on the NVIDIA card (the values come back to RAM) or, without one, on
torch's CPU threads. Small tensors, types it does not know and any error take the stock call.
UNSLOTH_GGUF_FAST_DEQUANT=0 turns it off, =cpu keeps it off the card."""

import contextlib
import contextvars
import os

import numpy as np

__all__ = ["dequantize_fast"]

_MIN_VALUES = 1 << 20
_CPU_PIECE = (
    1 << 20
)  # values: the temporaries of a larger piece leave the cache and take fresh pages every time
_CARD_PIECE = 1 << 24
_CARD_FREE = 1 << 30  # a piece needs about 0.4 GB with its temporaries


# The 16 bit dtype the caller converts each tensor to right after decoding it: then the card sends half the bytes.
_WANTED = contextvars.ContextVar("unsloth_gguf_dequant_dtype", default = None)


class NeedsFloat32(Exception):
    """A 16 bit value was used as a number on the way to torch: this load decodes to float32 instead."""


class HalfArray(np.ndarray):
    """Decoded 16 bit values in a uint16 array (numpy has no bfloat16). It can be reshaped and cut; anything that
    reads the numbers raises `NeedsFloat32`."""

    def __array_ufunc__(self, *args, **kwargs):
        raise NeedsFloat32

    def __array_function__(self, func, types, args, kwargs):
        if func is np.expand_dims:
            return super().__array_function__(func, types, args, kwargs)
        raise NeedsFloat32

    def astype(self, *args, **kwargs):
        raise NeedsFloat32

    def to_torch(self):
        import torch
        whole = self if self.flags.c_contiguous and self.flags.writeable else self.copy()
        return torch.from_numpy(whole.view(np.ndarray)).view(self.dtype_of_values)

    def __array_finalize__(self, parent):
        self.dtype_of_values = getattr(parent, "dtype_of_values", None)


@contextlib.contextmanager
def decode_to(dtype):
    """One load: `dequantize_fast` may answer with a `HalfArray` of `dtype` (None: float32, as the gguf package), and
    copies off the card share a buffer."""
    token = _WANTED.set(dtype)
    try:
        with _copies()[0]():
            yield
    finally:
        _WANTED.reset(token)


def _copies():
    """unsloth_zoo's shared buffer for copies off the card, or the plain copy of an older unsloth_zoo."""
    try:
        from unsloth_zoo.host_copy import fast_copies_to_ram, to_ram
        return fast_copies_to_ram, to_ram
    except ImportError:
        return contextlib.nullcontext, lambda values, out: out.copy_(values)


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
    to_ram = _copies()[1]
    dtype = getattr(out, "dtype_of_values", None) or torch.float32
    out = out.view(np.ndarray)
    with torch.no_grad(), torch.device("cpu"):
        for start in range(0, len(rows), rows_per_piece):
            target = torch.from_numpy(out[start : start + rows_per_piece]).view(dtype)
            # A copy: the file is mapped read only, and a piece is small.
            packed = torch.from_numpy(np.array(rows[start : start + rows_per_piece]).reshape(-1))
            values = dequantize_gguf(packed.to(device), ggml_type, target.shape, torch.float32)
            to_ram(values.to(dtype), target)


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
        wanted = _WANTED.get()
        if wanted in (torch.bfloat16, torch.float16):
            out = np.empty((len(rows), columns), dtype = np.uint16).view(HalfArray)
            out.dtype_of_values = wanted
        else:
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
