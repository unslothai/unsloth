# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Offline HIP cross-compile for kernel tests: skip only when the toolchain is absent (a known-good smoke kernel
does not build), so a compile error in the kernel under test fails the test instead of skipping it."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import pytest


@lru_cache(maxsize = None)
def _smoke_kernel() -> Any:
    import importlib

    import triton

    # Older Triton resolves kernel names through __globals__ only, not closures.
    globals()["tl"] = importlib.import_module("triton.language")

    @triton.jit
    def _smoke(x_ptr, n, B: tl.constexpr):
        offs = tl.program_id(0) * B + tl.arange(0, B)
        mask = offs < n
        tl.store(x_ptr + offs, tl.load(x_ptr + offs, mask = mask) + 1.0, mask = mask)

    return _smoke


def hip_compile(
    kernel: Any,
    sig: dict,
    const: dict,
    arch: str = "gfx1151",
    **options: Any,
) -> Any:
    triton = pytest.importorskip("triton")
    try:
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
    except Exception:  # noqa: BLE001
        pytest.skip(reason = "this Triton has no cross-compile API")
    if "amd" not in getattr(triton.backends, "backends", {}):
        pytest.skip(reason = f"this Triton ships no AMD backend to cross-compile for {arch}")
    opts = {"num_warps": 4, "enable_fp_fusion": False, **options}

    def build(k: Any, s: dict, c: dict) -> Any:
        return triton.compile(ASTSource(k, s, c), target = GPUTarget("hip", arch, 32), options = opts)

    try:
        build(_smoke_kernel(), {"x_ptr": "*fp32", "n": "i32", "B": "constexpr"}, {"B": 64})
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no HIP toolchain here: {type(exc).__name__}: {exc}")
    return build(kernel, sig, const)  # the toolchain works: any error here is the kernel's
