# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Unsloth's bitsandbytes stand-in, imported as `bitsandbytes` only when the real package is not
installed or cannot load its native library (see unsloth/bnb_shim/__init__.py).

It implements the 4-bit subset transformers, PEFT, accelerate and Unsloth use (Params4bit,
Linear4bit, QuantState, quantize_4bit / dequantize_4bit, blockwise 8-bit quantization of the
double-quant absmax) on Unsloth's Triton kernels, byte compatible with bitsandbytes checkpoints.
LLM.int8 layers (nn.Linear8bitLt) keep bitsandbytes' weight format and multiply in 16 bit; they are on for Windows
only (UNSLOTH_BNB_SHIM_INT8 = 1 / 0 decides anywhere). LAMB and LARS refuse."""

import torch

from . import functional, nn, optim, utils
from .autograd._functions import MatMul4Bit, MatMul8bitLt, MatmulLtState, matmul, matmul_4bit
from .nn import modules

__version__ = "0.49.2"
__unsloth_shim__ = True

features = {"multi_backend"}
supported_torch_devices = {"cpu", "cuda"}
if hasattr(torch, "xpu"):
    supported_torch_devices.add("xpu")

__all__ = [
    "MatMul4Bit",
    "MatMul8bitLt",
    "MatmulLtState",
    "functional",
    "matmul",
    "matmul_4bit",
    "modules",
    "nn",
    "optim",
    "utils",
]
