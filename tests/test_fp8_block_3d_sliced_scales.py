# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import contextlib
import os
import sys

import pytest
import torch

if sys.platform == "darwin":
    pytest.skip("these kernels are not built on macOS", allow_module_level = True)

from unsloth.kernels import fp8 as F8  # noqa: E402

FP8 = torch.float8_e4m3fn


def _make_3d_inputs(
    layout,
    B = 2,
    T = 5,
    N = 128,
    K = 256,
    block_n = 128,
    block_k = 128,
    device = "cpu",
):
    G = K // block_k
    g = torch.Generator().manual_seed(42)
    A = (torch.randn(B, T, K, generator = g) * 2.0).to(FP8).to(device)
    B_w = (torch.randn(N, K, generator = g) * 0.5).to(FP8).to(device)
    Bs = (torch.rand(N // block_n, G, generator = g) + 0.5).to(
        device = device, dtype = torch.float32
    )

    if layout == "sliced":
        # Non-contiguous slice across the sequence dimension: stride(0) != T * stride(1).
        backing = (torch.rand(B, T + 3, G, generator = g) + 0.5).to(
            device = device, dtype = torch.float32
        )
        backing[:, T:, :] = 100.0
        As = backing[:, :T, :]
        assert As.stride(0) != T * As.stride(1)
    elif layout == "per_batch_col_major":
        base = (torch.rand(B, G, T, generator = g) + 0.5).to(device = device, dtype = torch.float32)
        As = base.transpose(1, 2)
        assert As.stride(0) != T * As.stride(1)
    elif layout == "contiguous":
        As = (torch.rand(B, T, G, generator = g) + 0.5).to(device = device, dtype = torch.float32)
    else:
        raise ValueError(f"Unknown layout: {layout}")

    return A, B_w, As, Bs


def _fp64_reference(A, B_w, As, Bs, block_n = 128, block_k = 128):
    a_deq = A.double() * As.double().repeat_interleave(block_k, dim = -1)
    bs_full = Bs.double().repeat_interleave(block_n, dim = 0).repeat_interleave(block_k, dim = 1)
    b_deq = B_w.double() * bs_full
    return a_deq @ b_deq.T


def _flat_storage_tensor(tensor):
    return torch.empty(0, dtype = tensor.dtype, device = tensor.device).set_(
        tensor.untyped_storage(), 0, (tensor.untyped_storage().nbytes() // tensor.element_size(),)
    )


def _can_run_triton():
    if os.environ.get("TRITON_INTERPRET", "0") == "1":
        return True
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability() >= (8, 9)
    )


@pytest.mark.parametrize("layout", ["sliced", "per_batch_col_major", "contiguous"])
def test_w8a8_block_fp8_matmul_triton_3d_scales_pointer_indexing(monkeypatch, layout):
    B, T, N, K = 2, 5, 128, 256
    block_n, block_k = 128, 128
    A, B_w, As, Bs = _make_3d_inputs(
        layout, B = B, T = T, N = N, K = K, block_n = block_n, block_k = block_k
    )
    ref = _fp64_reference(A, B_w, As, Bs, block_n = block_n, block_k = block_k)

    captured = {}

    class _FakeKernel:
        def __getitem__(self, grid):
            def _launch(
                a_arg,
                b_arg,
                c_arg,
                as_arg,
                bs_arg,
                M,
                N_arg,
                K_arg,
                group_n,
                group_k,
                stride_am,
                stride_ak,
                stride_bk,
                stride_bn,
                stride_cm,
                stride_cn,
                stride_as_m,
                stride_as_k,
                stride_bs_k,
                stride_bs_n,
                **kwargs,
            ):
                captured["ndim"] = (a_arg.ndim, as_arg.ndim, c_arg.ndim)
                # Mirror _w8a8_block_fp8_matmul flat indexing: base + m * stride_m + k * stride_k.
                a_flat = _flat_storage_tensor(a_arg).double()
                b_flat = _flat_storage_tensor(b_arg).double()
                as_flat = _flat_storage_tensor(as_arg).double()
                bs_flat = _flat_storage_tensor(bs_arg).double()
                c_flat = _flat_storage_tensor(c_arg)

                a_off = a_arg.storage_offset()
                b_off = b_arg.storage_offset()
                as_off = as_arg.storage_offset()
                bs_off = bs_arg.storage_offset()
                c_off = c_arg.storage_offset()

                ms = torch.arange(M)
                ns = torch.arange(N_arg)
                ks = torch.arange(K_arg)
                a_mat = a_flat[a_off + ms[:, None] * stride_am + ks[None, :] * stride_ak]
                b_mat = b_flat[b_off + ks[:, None] * stride_bk + ns[None, :] * stride_bn]

                acc = torch.zeros((M, N_arg), dtype = torch.float64)
                for g_idx in range(K_arg // group_k):
                    k0 = g_idx * group_k
                    k1 = k0 + group_k
                    a_s = as_flat[as_off + ms * stride_as_m + g_idx * stride_as_k]
                    b_s = bs_flat[bs_off + (ns // group_n) * stride_bs_n + g_idx * stride_bs_k]
                    acc += (a_mat[:, k0:k1] @ b_mat[k0:k1, :]) * a_s[:, None] * b_s[None, :]

                c_idx = c_off + ms[:, None] * stride_cm + ns[None, :] * stride_cn
                c_flat[c_idx] = acc.to(c_arg.dtype)

            return _launch

    monkeypatch.setattr(F8, "_fp8_cublas_blockwise_matmul", lambda *a, **k: None)
    monkeypatch.setattr(F8, "_fp8_tma_gemm_ok", lambda *a, **k: False)
    monkeypatch.setattr(F8, "_fp8_triton_device_context", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(F8, "_w8a8_block_fp8_matmul", _FakeKernel())

    out = F8.w8a8_block_fp8_matmul_triton(
        A, B_w, As, Bs, [block_n, block_k], output_dtype = torch.float32
    )

    assert captured["ndim"] == (2, 2, 2)
    assert out.shape == (B, T, N)
    torch.testing.assert_close(out.double(), ref, rtol = 1e-5, atol = 1e-5)


def test_w8a8_block_fp8_matmul_triton_3d_sliced_scales_tma_args(monkeypatch):
    B, T, N, K = 2, 5, 128, 256
    block_n, block_k = 128, 128
    A, B_w, As, Bs = _make_3d_inputs(
        "sliced", B = B, T = T, N = N, K = K, block_n = block_n, block_k = block_k
    )

    seen = {}

    def _fake_tma(a_arg, b_arg, c_arg, as_arg, bs_arg, M, N_arg, K_arg, bn, bk):
        seen["shapes"] = (tuple(a_arg.shape), tuple(c_arg.shape), tuple(as_arg.shape))
        seen["as_equal"] = torch.equal(as_arg, As.reshape(M, As.shape[-1]))
        c_arg.fill_(1.25)

    monkeypatch.setattr(F8, "_fp8_cublas_blockwise_matmul", lambda *a, **k: None)
    monkeypatch.setattr(F8, "_fp8_tma_gemm_ok", lambda *a, **k: True)
    monkeypatch.setattr(F8, "_fp8_triton_device_context", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(F8, "_launch_fp8_tma_gemm", _fake_tma)

    out = F8.w8a8_block_fp8_matmul_triton(
        A, B_w, As, Bs, [block_n, block_k], output_dtype = torch.float32
    )

    assert seen["shapes"] == ((B * T, K), (B * T, N), (B * T, K // block_k))
    assert seen["as_equal"] is True
    assert out.shape == (B, T, N)
    assert torch.all(out == 1.25)


@pytest.mark.skipif(
    not _can_run_triton(),
    reason = "needs CUDA sm89+ or TRITON_INTERPRET=1",
)
@pytest.mark.parametrize("layout", ["sliced", "per_batch_col_major"])
def test_w8a8_block_fp8_matmul_triton_3d_sliced_scales_kernel(monkeypatch, layout):
    device = "cpu" if os.environ.get("TRITON_INTERPRET", "0") == "1" else "cuda"
    B, T, N, K = 2, 5, 128, 256
    block_n, block_k = 128, 128
    A, B_w, As, Bs = _make_3d_inputs(
        layout, B = B, T = T, N = N, K = K, block_n = block_n, block_k = block_k, device = device
    )
    ref = _fp64_reference(A, B_w, As, Bs, block_n = block_n, block_k = block_k)

    monkeypatch.setattr(F8, "_fp8_cublas_blockwise_matmul", lambda *a, **k: None)
    monkeypatch.setattr(F8, "_fp8_tma_gemm_ok", lambda *a, **k: False)

    out = F8.w8a8_block_fp8_matmul_triton(
        A, B_w, As, Bs, [block_n, block_k], output_dtype = torch.float32
    )
    out_contig = F8.w8a8_block_fp8_matmul_triton(
        A, B_w, As.contiguous(), Bs, [block_n, block_k], output_dtype = torch.float32
    )

    assert out.shape == (B, T, N)
    assert torch.equal(out, out_contig)
    torch.testing.assert_close(out.double(), ref, rtol = 1e-2, atol = 1e-2)
