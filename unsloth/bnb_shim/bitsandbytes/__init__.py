# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Used when the bitsandbytes package is missing or broken, and always on Windows"""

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
