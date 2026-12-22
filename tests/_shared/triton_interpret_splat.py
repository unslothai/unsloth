# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Triton interpreter fix for scalar comparisons splatted into a block (call it after TRITON_INTERPRET=1 imports).

The interpreter labels the handle of a scalar comparison (`cols > 0` on a loaded scalar) with the operand's dtype
(int64) instead of int1, and create_splat sizes the block from that label rather than from the int1 result type. So
`block_mask & (cols > 0)` is an int1 tensor whose numpy data is int64. Triton 3.8 and earlier load with any nonzero
mask; Triton 3.9's interpreter rejects it ("mask has unsupported dtype") although the compiled kernel is fine, since
the IR type is int1 there. Only the interpreter is patched, and only where the probe shows the bad splat.
"""

from __future__ import annotations


def splat_keeps_the_result_dtype() -> bool:
    """True when the interpreter splats a scalar comparison into a bool block (nothing to fix)."""
    import numpy as np
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def _splat_probe(X, Y):
        n = tl.load(X)
        keep = (tl.arange(0, 2) < 2) & (n > 0)
        tl.store(Y + tl.arange(0, 2), keep.to(tl.int32))

    seen = []
    import triton.runtime.interpreter as interp

    builder = type(interp.interpreter_builder)
    original = builder.binary_op

    def recording(self, lhs, rhs, op, *args, **kwargs):
        out = original(self, lhs, rhs, op, *args, **kwargs)
        if op is np.bitwise_and:
            seen.append(out.data.dtype)
        return out

    builder.binary_op = recording
    try:
        _splat_probe[(1,)](torch.tensor([1]), torch.zeros(2, dtype = torch.int32))
    finally:
        builder.binary_op = original
    return bool(seen) and all(d == np.dtype(bool) for d in seen)


def fix_scalar_splat_dtype() -> bool:
    """Patch create_splat to build the block in its result dtype. Returns True if a patch was applied."""
    if splat_keeps_the_result_dtype():
        return False
    import triton.runtime.interpreter as interp

    builder = type(interp.interpreter_builder)
    original = builder.create_splat
    if getattr(original, "_unsloth_result_dtype", False):
        return False

    import numpy as np
    import triton.language as tl

    def create_splat(self, ret_ty, arg):
        if isinstance(ret_ty, interp.TensorHandle):
            # Triton <= 3.2 signature (arg, shape) carries no result type: relabel bool data as int1.
            arg, shape = ret_ty, arg
            if np.asarray(arg.data).dtype == np.bool_ and arg.dtype != tl.int1:
                arg = interp.TensorHandle(arg.data, tl.int1)
            return original(self, arg, shape)
        out = original(self, ret_ty, arg)
        want = interp._get_np_dtype(ret_ty.scalar)
        if out.data.dtype != want:
            out = interp.TensorHandle(out.data.astype(want), ret_ty.scalar)
        return out

    create_splat._unsloth_result_dtype = True
    builder.create_splat = create_splat
    assert splat_keeps_the_result_dtype(), "create_splat patch did not take"
    return True
