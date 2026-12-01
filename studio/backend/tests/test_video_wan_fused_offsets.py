# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Every fused Wan kernel takes its row offset in int64: an int32 ``row * D`` wraps past 2**31 elements (row 419,431
at Wan 14B width 5120), reading and writing before the tensor. Checked in sm80 TTIR, CPU only (built, not launched)."""

from __future__ import annotations

import inspect
import re

import pytest

pytest.importorskip("triton")

from triton._C.libtriton import ir  # noqa: E402
from triton.backends.compiler import GPUTarget  # noqa: E402
from triton.compiler import ASTSource  # noqa: E402
from triton.compiler.compiler import make_backend  # noqa: E402

from core.inference import video_wan_fused as wf  # noqa: E402

_TARGET = GPUTarget("cuda", 80, 32)
# Wan 2.1 / 2.2 14B: hidden 5120, 40 heads of 128
_CONSTS = {
    "modnorm": {"K_SHIFT": 0, "K_SCALE": 1, "BLOCK": 1024},
    "gate_residual": {"K_GATE": 2, "BLOCK": 1024},
    "affine_norm": {"BLOCK": 1024},
    "rope": {"PAIRS": 2560, "HALF": 64, "BLOCK": 4096},
}
_FP32 = {"MEAN", "RSTD", "TBL", "W", "BIAS", "COS", "SIN"}


def _jit(name: str):
    fn = wf._kernels()[name]
    for v in inspect.getclosurevars(fn).nonlocals.values():
        if type(v).__name__ == "JITFunction" and v.__name__ == "_" + name:
            return v
    raise AssertionError(name)


def _ttir(name: str) -> str:
    kernel = _jit(name)
    consts = _CONSTS[name]
    sig = {}
    for p in kernel.params:
        if p.is_constexpr:
            sig[p.name] = "constexpr"
        elif p.name.isupper() and p.name not in ("D", "L"):
            sig[p.name] = "*fp32" if p.name in _FP32 else "*bf16"
        else:
            sig[p.name] = "i32"
    # Triton 3.2 keys constants by name; 3.3+ takes constexprs keyed by the argument's index path
    if "constexprs" in inspect.signature(ASTSource.__init__).parameters:
        src = ASTSource(
            kernel, sig, constexprs = {(kernel.arg_names.index(k),): v for k, v in consts.items()}
        )
    else:
        src = ASTSource(kernel, sig, constants = consts)
    backend = make_backend(_TARGET)
    opts = backend.parse_options({"num_warps": 4})
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    try:
        codegen = backend.get_codegen_implementation(opts)
    except TypeError:  # Triton 3.2 takes no options
        codegen = backend.get_codegen_implementation()
    args = (opts, codegen, backend.get_module_map(), ctx)
    if "target" in inspect.signature(ASTSource.make_ir).parameters:
        args = (_TARGET,) + args
    return str(src.make_ir(*args))


@pytest.mark.parametrize("name", sorted(_CONSTS))
def test_row_offsets_are_int64(name):
    # the kernel's own function: inlined helpers (``_mul_rn``) are separate ``tt.func``s that reuse SSA names
    funcs = [f for f in _ttir(name).split("tt.func") if f"public @_{name}(" in f]
    assert len(funcs) == 1
    text = funcs[0]
    pid = re.findall(r"(%[\w.]+) = tt\.get_program_id x : i32", text)
    assert len(pid) == 1
    widened = re.findall(rf"(%[\w.]+) = arith\.extsi {re.escape(pid[0])} : i32 to i64", text)
    # the row id must be widened before any arithmetic, so no int32 product of it can reach a pointer
    users = [
        l.strip()
        for l in text.splitlines()
        if re.search(rf"{re.escape(pid[0])}(?![\w.])", l) and "get_program_id" not in l
    ]
    assert widened and all("arith.extsi" in l for l in users), users
