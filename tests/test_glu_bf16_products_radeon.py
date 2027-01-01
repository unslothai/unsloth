# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Triton before 3.9 cuts bf16 products off on Radeon gfx11 / gfx12: SwiGLU and GEGLU multiply in fp32 and round."""

import pytest

pytest.importorskip("triton")

from triton.backends import backends  # noqa: E402
from triton.backends.compiler import GPUTarget  # noqa: E402
from triton.compiler import compile as triton_compile  # noqa: E402
from triton.compiler.compiler import ASTSource  # noqa: E402

from unsloth.kernels import geglu, swiglu  # noqa: E402


@pytest.mark.skipif("amd" not in backends, reason = "Triton has no AMD backend")
@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
@pytest.mark.parametrize(
    "name",
    [
        "_exact_forward",
        "_exact_backward",
        "_approx_forward",
        "_approx_backward",
        "_fg",
        "_DWf_DW_dfg",
    ],
)
def test_no_product_is_cut_off(name, dtype):
    fn = getattr(geglu if name.endswith("ward") else swiglu, name + "_kernel")
    names = [p.name for p in fn.params if not p.is_constexpr]
    signature = {p: "i32" if p == "n_elements" else f"*{dtype}" for p in names}
    src = ASTSource(fn, signature, dict(BLOCK_SIZE = 1024, LONG_INDEXING = 0))
    asm = triton_compile(src, target = GPUTarget("hip", "gfx1151", 32)).asm["amdgcn"]
    assert "v_dot2_bf16" not in asm and "_mul_f32" in asm
