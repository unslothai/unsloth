# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Radeon code of the Adam kernels, compiled offline: no add may take a plain product. LLVM fuses such a pair or not
per kernel, so the per-weight and the all-weights step rounded a float32 weight differently."""

import re

import pytest

pytest.importorskip("triton")
import triton.language as tl  # noqa: E402

from unsloth.kernels import adam8bit_blockwise as K  # noqa: E402

_TYPES = {
    **dict.fromkeys(("P", "G", "Q1", "Q2", "A1", "A2", "CLIP_SCALE"), "*fp32"),
    **dict.fromkeys(("PTRS", "NUMELS", "SEEDS"), "*i64"),
    **dict.fromkeys(("GROUPS", "STEPS", "BLOCK_T", "BLOCK_J"), "*i32"),
    **dict.fromkeys(("N", "N_BLOCKS", "STEP", "T"), "i32"),
}
_SINGLE = dict(HAS_DECAY = True, CAPTURABLE = False, SCALE_PTR = False)
_MULTI = dict(DTYPE = tl.float32, STOCHASTIC = False, ALIGNED = True, CLIP = False)
_EIGHT = dict(S2_PRODUCT_FMA = True, ROWS = 4, BLOCK = 256, V_FLOOR = False)
_CASES = {
    "_adam8bit_blockwise_kernel": {**_SINGLE, **_EIGHT},
    "_adam8bit_multi_kernel": {**_MULTI, **_EIGHT, "OWN": False},
    "_adam32bit_kernel": {**_SINGLE, "FUSED_DECAY": False, "BLOCK": 1024},
    "_adam32bit_multi_kernel": {**_MULTI, "FUSED_DECAY": False, "BLOCK": 1024},
}


def _llvm_ir(name, decay_first):
    try:
        import triton.backends.amd  # noqa: F401
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource, compile
    except Exception:
        pytest.skip("Triton built without the AMD backend")
    fn = getattr(K, name)
    consts = {**_CASES[name], "DECAY_FIRST": decay_first, "EXACT": False}
    state = "*u8" if "8bit" in name else "*fp32"
    sig = {
        n: "constexpr" if n in consts else state if n in ("S1", "S2") else _TYPES.get(n, "fp32")
        for n in fn.arg_names
    }
    ir = compile(
        ASTSource(fn = fn, signature = sig, constexprs = consts),
        target = GPUTarget("hip", "gfx1151", 32),
        options = {"enable_fp_fusion": True},
    ).asm["llir"]
    return ir if isinstance(ir, str) else ir.decode()


@pytest.mark.parametrize("decay_first", [True, False])
@pytest.mark.parametrize("name", list(_CASES))
def test_no_add_is_left_for_llvm_to_fuse(name, decay_first):
    ops = dict(re.findall(r"^\s*(%[\w.]+) = (.*)$", _llvm_ir(name, decay_first), re.M))
    products = {v for v, op in ops.items() if op.startswith("fmul ")}
    assert products
    assert any("@llvm.fma." in op for op in ops.values())
    loose = [
        op
        for op in ops.values()
        if op.startswith(("fadd ", "fsub ")) and products & set(re.findall(r"%[\w.]+", op))
    ]
    assert not loose, loose[:4]
