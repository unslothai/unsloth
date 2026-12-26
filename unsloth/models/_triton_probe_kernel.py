# SPDX-License-Identifier: Apache-2.0
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import triton
import triton.language as tl


@triton.jit
def _add_one(X, N, BLOCK: tl.constexpr):  # BLOCK: 16, a fixed probe size
    offsets = tl.arange(0, BLOCK)
    tl.store(X + offsets, tl.load(X + offsets, offsets < N) + 1, offsets < N)
