# SPDX-License-Identifier: Apache-2.0
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""A dead bnb native lib still imports; real ctypes handles have restype."""

__all__ = [
    "bitsandbytes_symbols",
    "check_native_kernels",
    "native_kernels_ready",
]

# Must match the symbols kernels/utils.py binds.
_C_SYMBOLS = (
    "cdequantize_blockwise_fp32",
    "cdequantize_blockwise_fp16_nf4",
    "cdequantize_blockwise_bf16_nf4",
    "cdequantize_blockwise_fp32_nf4",
)
_C_SYMBOLS_XPU = (
    "cgemv_4bit_inference_fp16",
    "cgemv_4bit_inference_bf16",
)
_C_SYMBOLS_GEMM = (
    "cgemm_4bit_inference_naive_fp16",
    "cgemm_4bit_inference_naive_bf16",
)


def bitsandbytes_symbols(device_type):
    tail = _C_SYMBOLS_XPU if device_type == "xpu" else _C_SYMBOLS_GEMM
    return _C_SYMBOLS + tail


def check_native_kernels(bnb, device_type):
    if bnb is None:
        raise ImportError("Unsloth: `bitsandbytes` is not installed.")
    functional = getattr(bnb, "functional", None)
    if functional is None:
        # A half-initialized bnb lacks .functional, but sys.modules may have it.
        import bitsandbytes.functional as functional

    lib = functional.lib
    if lib is None:
        raise AttributeError("Unsloth: `bitsandbytes.functional.lib` is None.")
    for symbol in bitsandbytes_symbols(device_type):
        handle = getattr(lib, symbol)
        if not hasattr(handle, "restype"):
            raise AttributeError(
                f"Unsloth: `bitsandbytes.functional.lib.{symbol}` is not a native "
                "function pointer - the bitsandbytes native library did not load."
            )


# Strong references keep an id from being reused by another module.
_READY = {}


def native_kernels_ready(bnb, device_type):
    functional = getattr(bnb, "functional", None) if bnb is not None else None
    lib = getattr(functional, "lib", None) if functional is not None else None
    key = (id(bnb), id(lib), device_type)
    hit = _READY.get(key)
    if hit is not None and hit[0] is bnb and hit[1] is lib:
        return hit[2]
    try:
        check_native_kernels(bnb, device_type)
        ready = True
    except Exception:
        ready = False
    if lib is not None:
        # Not for a half-initialized module: a retried import may still complete it.
        _READY[key] = (bnb, lib, ready)
    return ready
