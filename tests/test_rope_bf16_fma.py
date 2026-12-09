# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""XPU bf16 RoPE must not lower to llvm.fma.bf16 (aborts on Intel LTS drivers, #21244)."""

import pytest
import torch

pytest.importorskip("triton")

from triton.backends import backends  # noqa: E402
from triton.backends.compiler import GPUTarget  # noqa: E402
from triton.compiler import compile as triton_compile  # noqa: E402
from triton.compiler.compiler import ASTSource  # noqa: E402

from unsloth.kernels import rope_embedding as RE  # noqa: E402

# The IR is built for the CUDA target: Triton wheels without the nvidia backend (ROCm, XPU) skip.
needs_cuda_backend = pytest.mark.skipif(
    "nvidia" not in backends, reason = "Triton has no CUDA backend"
)


_CONSTEXPR = dict(
    q_seq_stride = 128,
    q_dim_stride = 1,
    qo_seq_stride = 128,
    qo_dim_stride = 1,
    k_seq_stride = 128,
    k_dim_stride = 1,
    ko_seq_stride = 128,
    ko_dim_stride = 1,
    n_heads_Q = 4,
    n_heads_K = 2,
    n_groups_Q = 1,
    half_head_dim = 32,
    HAS_ROPE_INDICES = True,
    LONG_INDEXING = False,
    HEADS_Q = 4,
    HEADS_K = 2,
    BLOCK_SIZE = 32,
    EVICT_INDICES = False,
)


def _compile(
    q_dtype,
    cos_dtype,
    *,
    xpu,
    cast = False,
    backward = False,
):
    fn = RE._rope_embedding_QK
    signature = {}
    for param in fn.params:
        if param.is_constexpr:
            continue
        if param.name in ("Q", "Q_out", "K", "K_out"):
            signature[param.name] = q_dtype
        elif param.name in ("cos", "sin"):
            signature[param.name] = cos_dtype
        elif param.name == "rope_embedding_indices":
            signature[param.name] = "*i32"
        else:
            signature[param.name] = "i32"
    constexprs = dict(_CONSTEXPR, CAST_TO_SIN = cast, BACKWARD_PASS = backward, BF16_FMA_FP32 = xpu)
    missing = [p.name for p in fn.params if p.is_constexpr and p.name not in constexprs]
    assert not missing, missing
    try:
        src = ASTSource(fn, signature = signature, constexprs = constexprs)
    except TypeError:  # Triton <= 3.2 names it `constants`
        src = ASTSource(fn, signature = signature, constants = constexprs)
    out = triton_compile(src, target = GPUTarget("cuda", 80, 32))
    return out.asm["ttir"], out.asm["llir"]


def _lines(ttir, op):
    return [line for line in ttir.splitlines() if op in line]


@needs_cuda_backend
@pytest.mark.parametrize("backward", [False, True])
def test_xpu_bf16_rotation_is_fp32_fma(backward):
    ttir, llir = _compile("*bf16", "*bf16", xpu = True, backward = backward)
    fmas = _lines(ttir, "math.fma")
    assert len(fmas) == 4 and all("xf32>" in l and "bf16" not in l for l in fmas), fmas
    assert len(_lines(ttir, "arith.extf")) == 8
    assert len(_lines(ttir, "arith.truncf")) == 4
    assert "llvm.fma.bf16" not in llir and "llvm.fma.f32" in llir


@needs_cuda_backend
@pytest.mark.parametrize("backward", [False, True])
def test_non_xpu_bf16_rotation_unchanged(backward):
    ttir, _ = _compile("*bf16", "*bf16", xpu = False, backward = backward)
    fmas = _lines(ttir, "math.fma")
    assert len(fmas) == 4 and all("xbf16>" in l for l in fmas), fmas
    assert _lines(ttir, "arith.extf") == [] and _lines(ttir, "arith.truncf") == []


@needs_cuda_backend
@pytest.mark.parametrize(
    "q_dtype, cos_dtype, cast",
    [("*bf16", "*fp32", True), ("*fp16", "*fp16", False), ("*fp32", "*fp32", False)],
)
def test_xpu_flag_only_touches_all_bf16(q_dtype, cos_dtype, cast):
    assert (
        _compile(q_dtype, cos_dtype, xpu = True, cast = cast)[0]
        == (_compile(q_dtype, cos_dtype, xpu = False, cast = cast)[0])
    )


@pytest.mark.parametrize("device_type, expected", [("xpu", True), ("cuda", False)])
def test_launch_sets_flag_from_device(device_type, expected, monkeypatch):
    seen = {}

    class _Launcher:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: seen.update(kwargs)

    Q = torch.empty(1, 2, 3, 8, dtype = torch.bfloat16)
    monkeypatch.setattr(RE, "_rope_num_warps", lambda device: 4)

    class _Dev:
        type = device_type

    class _Q(torch.Tensor):
        @property
        def device(self):
            return _Dev()

    q = Q.as_subclass(_Q)
    cos = torch.empty(3, 4, dtype = torch.bfloat16)
    RE._rope_launch(q, q, None, None, cos, cos, None, False, False, False, lambda k: _Launcher())
    assert seen["BF16_FMA_FP32"] is expected
