# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""bf16 RoPE must not lower to a bf16 tl.fma.

Intel XPU LTS drivers abort the process on llvm.fma.bf16 (no
SPV_INTEL_bfloat16_arithmetic). The all-bf16 rotation is an fp32 fma rounded
back to bf16. Gemma's CAST_TO_SIN path keeps sin's dtype, so fp32 tables stay
an fp32 fma with no extra rounding of the coefficients. fp16 and fp32 rotations
stay in their own dtype.

Compiling the kernel does not need an Intel XPU or a GPU: Triton's CUDA backend
still shows the fma's element type, which is what the XPU translator consumes.
A device run checks the values. This machine may have neither; the interpreter
then executes the same source. Triton's interpreter mis-rounds some bf16 casts
and bf16 negation, so the value check allows a small slack there and the dtype
check is the compiled IR.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from triton.backends.compiler import GPUTarget
from triton.compiler import compile as triton_compile
from triton.compiler.compiler import ASTSource

from unsloth.kernels import rope_embedding as RE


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
    BACKWARD_PASS = False,
    HAS_ROPE_INDICES = True,
    LONG_INDEXING = False,
    CAST_TO_SIN = False,
    HEADS_Q = 4,
    HEADS_K = 2,
    BLOCK_SIZE = 32,
    EVICT_INDICES = False,
)


def _compile(q_dtype, cos_dtype, cast, backward, indices):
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
    constexprs = dict(_CONSTEXPR)
    constexprs["CAST_TO_SIN"] = cast
    constexprs["BACKWARD_PASS"] = backward
    constexprs["HAS_ROPE_INDICES"] = indices
    missing = [
        param.name for param in fn.params if param.is_constexpr and param.name not in constexprs
    ]
    assert not missing, missing
    source = ASTSource(fn, signature = signature, constexprs = constexprs)
    return triton_compile(source, target = GPUTarget("cuda", 80, 32))


def _fma_lines(ttir):
    return [line.strip() for line in ttir.splitlines() if "math.fma" in line]


def _extf_lines(ttir):
    return [line.strip() for line in ttir.splitlines() if "arith.extf" in line]


def _truncf_lines(ttir):
    return [line.strip() for line in ttir.splitlines() if "arith.truncf" in line]


def test_bf16_rope_fma_lowers_to_fp32():
    """Default all-bf16 forward and backward: fp32 fma, one round back to bf16."""
    for backward in (False, True):
        compiled = _compile("*bf16", "*bf16", cast = False, backward = backward, indices = True)
        ttir, llir = compiled.asm["ttir"], compiled.asm["llir"]
        fmas = _fma_lines(ttir)
        # Q tile and K tile, two results each.
        assert len(fmas) == 4, fmas
        assert all("tensor<4x32xf32>" in line or "tensor<2x32xf32>" in line for line in fmas), fmas
        assert all("bf16" not in line for line in fmas), fmas
        extf = _extf_lines(ttir)
        # x0, x1, cos and sin, for both tiles.
        assert len(extf) == 8, extf
        assert all("xbf16> to tensor<" in line and "xf32>" in line for line in extf), extf
        truncf = _truncf_lines(ttir)
        assert len(truncf) == 4, truncf
        assert all("xf32> to tensor<" in line and "xbf16>" in line for line in truncf), truncf
        assert "llvm.fma.bf16" not in llir
        assert "llvm.fma.f32" in llir


def test_cast_to_sin_fp32_is_not_widened():
    """Gemma: bf16 Q, fp32 sin, CAST_TO_SIN. fma stays fp32; cos and sin are not upcast."""
    compiled = _compile("*bf16", "*fp32", cast = True, backward = False, indices = False)
    ttir, llir = compiled.asm["ttir"], compiled.asm["llir"]
    fmas = _fma_lines(ttir)
    assert len(fmas) == 4, fmas
    assert all("xf32>" in line and "bf16" not in line for line in fmas), fmas
    extf = _extf_lines(ttir)
    # Only x0 and x1 move to sin's fp32. A widen of bf16 tables would also extf cos and sin.
    assert len(extf) == 4, extf
    assert all("xbf16> to tensor<" in line and "xf32>" in line for line in extf), extf
    assert "tensor<1x32xbf16>" not in ttir
    assert "llvm.fma.bf16" not in llir
    # Store still rounds the fp32 rotation to the bf16 output once.
    truncf = _truncf_lines(ttir)
    assert len(truncf) == 4
    assert all("xf32> to tensor<" in line and "xbf16>" in line for line in truncf)


def test_fp16_and_fp32_rope_fma_stay_in_dtype():
    cases = (("*fp16", "xf16>", "llvm.fma.f16"), ("*fp32", "xf32>", "llvm.fma.f32"))
    for q_dtype, token, intrinsic in cases:
        compiled = _compile(q_dtype, q_dtype, cast = False, backward = False, indices = True)
        ttir, llir = compiled.asm["ttir"], compiled.asm["llir"]
        fmas = _fma_lines(ttir)
        assert len(fmas) == 4, fmas
        assert all(token in line and "bf16" not in line for line in fmas), fmas
        assert _extf_lines(ttir) == []
        assert _truncf_lines(ttir) == []
        assert "llvm.fma.bf16" not in llir
        assert intrinsic in llir


def _tables(rows, head_dim, dtype):
    inv = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
    freqs = torch.outer(torch.arange(rows).float(), inv)
    emb = torch.cat((freqs, freqs), -1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _reference(x, cos, sin, ids, backward):
    # fp64 rotation of the exact stored inputs, then one rounding to x's dtype.
    # Matches an fp32 fma of bf16 / fp32 values well inside a couple of ulps,
    # and an in-dtype fma for fp16.
    seq = x.shape[2]
    half = x.shape[-1] // 2
    if ids is None:
        c = cos[:seq].double()[None, None]
        s = sin[:seq].double()[None, None]
    else:
        c = cos[ids.long()].double()[:, None]
        s = sin[ids.long()].double()[:, None]
    if backward:
        s = -s
    xd = x.double()
    x0, x1 = xd[..., :half], xd[..., half:]
    c0, s0 = c[..., :half], s[..., :half]
    y0 = x0 * c0 - x1 * s0
    if backward:
        y1 = x1 * c0 + x0 * s0
    else:
        y1 = x0 * s0 + x1 * c0
    out = torch.cat((y0, y1), -1).to(x.dtype)
    scale = torch.cat(
        (x0.abs() * c0.abs() + x1.abs() * s0.abs(), x1.abs() * c0.abs() + x0.abs() * s0.abs()),
        -1,
    )
    return out, scale.to(x.dtype)


def _assert_close(got, ref, scale, dtype, slack):
    eps = torch.finfo(dtype).eps
    err = (got.double() - ref.double()).abs()
    bound = eps * (scale.double() + ref.double().abs()) + torch.finfo(dtype).tiny
    worst = (err / bound).max().item()
    assert worst <= slack, f"error {worst:.3f}x the rounding bound"


def _run_numeric():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # CPU has no device index; the indexed launch would ask CUDA for one.
    if device == "cpu":
        RE._eviction_hints_ok = lambda _device: False
    # (dtype, cos dtype, position ids, check backward)
    # Interpreter bf16 negation is wrong, so bf16 backward is CUDA-only.
    # The compiled backward specialization is checked in test_bf16_rope_fma_lowers_to_fp32.
    cases = [
        (torch.bfloat16, torch.bfloat16, True, device == "cuda"),
        (torch.bfloat16, torch.bfloat16, False, device == "cuda"),
        (torch.bfloat16, torch.float32, False, True),
        (torch.bfloat16, torch.float32, True, True),
        (torch.float16, torch.float16, True, True),
        (torch.float32, torch.float32, False, True),
    ]
    slack = 1.0 if device == "cuda" else 2.0
    for dtype, cos_dtype, with_ids, check_backward in cases:
        b, h, s, kv, d = 2, 4, 5, 2, 64
        g = torch.Generator(device = "cpu").manual_seed(0)
        Q = torch.randn(b, h, s, d, generator = g).to(device = device, dtype = dtype)
        K = torch.randn(b, kv, s, d, generator = g).to(device = device, dtype = dtype)
        Q.requires_grad_()
        K.requires_grad_()
        q_in, k_in = Q.detach().clone(), K.detach().clone()
        cos, sin = _tables(s + 5, d, cos_dtype)
        cos, sin = cos.to(device), sin.to(device)
        ids = None
        if with_ids:
            ids = torch.stack(
                [
                    torch.arange(s, dtype = torch.int32),
                    torch.arange(s, dtype = torch.int32) % 3,
                ]
            ).to(device)
        q, k = RE.fast_rope_embedding(Q, K, cos, sin, ids)
        for got, src in ((q, q_in), (k, k_in)):
            ref, scale = _reference(src, cos, sin, ids, False)
            _assert_close(got, ref, scale, dtype, slack)
        if not check_backward:
            continue
        dq = torch.randn(q.shape, generator = g).to(device = device, dtype = dtype)
        dk = torch.randn(k.shape, generator = g).to(device = device, dtype = dtype)
        torch.autograd.backward((q, k), (dq.clone(), dk.clone()))
        for grad, up in ((Q.grad, dq), (K.grad, dk)):
            ref, scale = _reference(up, cos, sin, ids, True)
            _assert_close(grad, ref, scale, dtype, slack)


def test_rope_rotation_matches_reference():
    """Forward and backward values. CUDA runs the device kernel; otherwise the interpreter."""
    if torch.cuda.is_available():
        _run_numeric()
        return
    env = os.environ.copy()
    # The suite disables the CPU backend so `import unsloth` fails without a GPU.
    # This child is the CPU interpreter run of the same kernel source.
    env.pop("UNSLOTH_DISABLE_CPU_FALLBACK", None)
    env["TRITON_INTERPRET"] = "1"
    root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join([root, env.get("PYTHONPATH", "")])
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        env = env,
        capture_output = True,
        text = True,
        timeout = 180,
    )
    tail = proc.stdout[-2000:] + proc.stderr[-4000:]
    assert proc.returncode == 0 and "NUMERIC_OK" in proc.stdout, tail


if __name__ == "__main__":
    _run_numeric()
    print("NUMERIC_OK")
