# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Leaf module (imports nothing from unsloth) for capability flags, never importability: a dead
native lib still imports (throw_on_call stubs, bnb 0.46+); real ctypes handles have restype."""

__all__ = [
    "bitsandbytes_symbols",
    "check_native_kernels",
    "native_kernels_ready",
]

# The ctypes handles kernels/utils.py binds at module scope; a test asserts they match.
_C_SYMBOLS = (
    "cdequantize_blockwise_fp32",
    "cdequantize_blockwise_fp16_nf4",
    "cdequantize_blockwise_bf16_nf4",
    "cdequantize_blockwise_fp32_nf4",
)
# 4bit inference is gemv on XPU, gemm elsewhere; the wrong pair would reject a good wheel.
_C_SYMBOLS_XPU = (
    "cgemv_4bit_inference_fp16",
    "cgemv_4bit_inference_bf16",
)
_C_SYMBOLS_GEMM = (
    "cgemm_4bit_inference_naive_fp16",
    "cgemm_4bit_inference_naive_bf16",
)


def bitsandbytes_symbols(device_type):
    """Names kernels/utils.py reads off `bitsandbytes.functional.lib`."""
    tail = _C_SYMBOLS_XPU if device_type == "xpu" else _C_SYMBOLS_GEMM
    return _C_SYMBOLS + tail


def check_native_kernels(bnb, device_type):
    """Raise unless every handle kernels/utils.py is about to bind is a real kernel.

    All of them: one that resolves here but not at the bind gives back the AttributeError
    this prevents. Partial export costs 8bit too (`ALLOW_BITSANDBYTES` gates both), but a
    wheel missing a symbol is a shape no flag makes safe. Safe to repeat - ctypes caches
    each handle on first lookup, so these are the ones bound later.
    """
    if bnb is None:
        raise ImportError("Unsloth: `bitsandbytes` is not installed.")
    functional = getattr(bnb, "functional", None)
    if functional is None:
        # Half-init bnb lacks .functional but sys.modules has it; import x.y as z reads it.
        import bitsandbytes.functional as functional

    lib = functional.lib
    if lib is None:
        # 0.45.5, the floor in pyproject.toml, on a native-load failure.
        raise AttributeError("Unsloth: `bitsandbytes.functional.lib` is None.")
    for symbol in bitsandbytes_symbols(device_type):
        handle = getattr(lib, symbol)  # AttributeError here is itself a failed check
        if not hasattr(handle, "restype"):
            raise AttributeError(
                f"Unsloth: `bitsandbytes.functional.lib.{symbol}` is not a native "
                "function pointer - the bitsandbytes native library did not load."
            )


# (module, lib) -> verdict per device type: the stand-in's install probe, device_type.py and kernels/utils.py ask
# about the same module object; strong references keep an id from being reused by another module.
_READY = {}


def native_kernels_ready(bnb, device_type):
    """Is the bitsandbytes native library alive? Gates the flags, never the import. One check per
    module object, `functional.lib` and device type in a process."""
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
        # Not for a half-initialized module (no functional / lib yet): a retried import may still complete it.
        _READY[key] = (bnb, lib, ready)
    return ready
