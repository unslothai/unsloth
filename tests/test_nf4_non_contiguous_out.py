# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch
from real_accelerator import has_real_cuda

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA GPU"),
]
pytest.importorskip("triton")

from unsloth.kernels import utils as kernel_utils
from unsloth.kernels.nf4 import dequantize_nf4
from unsloth.kernels.nf4_gemv import gemv_nf4
from unsloth.kernels.nf4_quantize import quantize_4bit_triton

_NF4_CODE = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)


class _QuantState:
    def __init__(self, absmax, shape, dtype, blocksize, code):
        self.absmax = absmax
        self.shape = torch.Size(shape)
        self.dtype = dtype
        self.blocksize = blocksize
        self.code = code
        self.nested = False
        self.state2 = None
        self.offset = None


def _make_nf4(
    n = 512,
    k = 256,
    dtype = torch.bfloat16,
    blocksize = 64,
):
    gen = torch.Generator(device = "cuda").manual_seed(0)
    w = torch.randn(n, k, dtype = dtype, device = "cuda", generator = gen)
    code = torch.tensor(_NF4_CODE, dtype = torch.float32, device = "cuda")
    thresholds = (code[:-1] + code[1:]) * 0.5
    q, absmax = quantize_4bit_triton(w, thresholds, blocksize, True)
    return q, absmax, code, _QuantState(absmax, (n, k), dtype, blocksize, code)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_dequantize_nf4_non_contiguous_out(dtype):
    n, k, blocksize = 512, 256, 64
    q, absmax, code, _ = _make_nf4(n, k, dtype, blocksize)
    ref = dequantize_nf4(q, absmax, None, None, None, code, blocksize, 256, (n, k), dtype)

    out_t = torch.empty((k, n), dtype = dtype, device = "cuda").t()
    assert not out_t.is_contiguous()
    got_t = dequantize_nf4(
        q, absmax, None, None, None, code, blocksize, 256, (n, k), dtype, out = out_t
    )
    assert got_t is out_t
    assert torch.equal(got_t, ref)

    buf = torch.full((n, k * 2), 7.5, dtype = dtype, device = "cuda")
    out_s = buf[:, ::2]
    assert not out_s.is_contiguous()
    got_s = dequantize_nf4(
        q, absmax, None, None, None, code, blocksize, 256, (n, k), dtype, out = out_s
    )
    assert got_s is out_s
    assert torch.equal(got_s, ref)
    assert torch.equal(buf[:, 1::2], torch.full_like(buf[:, 1::2], 7.5))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fast_gemv_non_contiguous_out_preserves_adjacent_memory(dtype):
    n, k, blocksize = 512, 256, 64
    q, absmax, code, qs_warm = _make_nf4(n, k, dtype, blocksize)
    qs_cold = _QuantState(absmax, (n, k), dtype, blocksize, code)
    gen = torch.Generator(device = "cuda").manual_seed(1)
    x = torch.randn(1, 1, k, dtype = dtype, device = "cuda", generator = gen)
    ref = kernel_utils.fast_gemv(x, q, qs_warm)

    for qs in (qs_warm, qs_cold):
        buf = torch.full((1, 1, n * 2), 7.5, dtype = dtype, device = "cuda")
        out_nc = buf[..., ::2]
        assert out_nc.data_ptr() % 16 == 0 and not out_nc.is_contiguous()
        got = kernel_utils.fast_gemv(x, q, qs, out = out_nc)
        assert got is out_nc
        assert torch.equal(got, ref)
        assert torch.equal(buf[..., 1::2], torch.full_like(buf[..., 1::2], 7.5))


def test_gemv_nf4_non_contiguous_taller_and_undersized_out():
    n, k, blocksize, dtype = 512, 256, 64, torch.bfloat16
    q, absmax, code, qs = _make_nf4(n, k, dtype, blocksize)
    gen = torch.Generator(device = "cuda").manual_seed(2)
    x = torch.randn(1, 1, k, dtype = dtype, device = "cuda", generator = gen)
    ref = gemv_nf4(x, q, absmax, None, None, None, code, blocksize, 256, (n, k), dtype)

    buf = torch.full((1, 1, n * 2), 7.5, dtype = dtype, device = "cuda")
    out_nc = buf[..., ::2]
    got = gemv_nf4(x, q, absmax, None, None, None, code, blocksize, 256, (n, k), dtype, out = out_nc)
    assert got is out_nc
    assert torch.equal(got, ref)
    assert torch.equal(buf[..., 1::2], torch.full_like(buf[..., 1::2], 7.5))

    tall = torch.full((4, 1, n), 7.5, dtype = dtype, device = "cuda")
    got_tall = gemv_nf4(
        x, q, absmax, None, None, None, code, blocksize, 256, (n, k), dtype, out = tall
    )
    assert got_tall is tall
    assert torch.equal(tall[:1], ref)
    assert torch.equal(tall[1:], torch.full_like(tall[1:], 7.5))

    tall_buf = torch.full((4, 1, n * 2), 7.5, dtype = dtype, device = "cuda")
    tall_nc = tall_buf[..., ::2]
    got_tall_nc = gemv_nf4(
        x, q, absmax, None, None, None, code, blocksize, 256, (n, k), dtype, out = tall_nc
    )
    assert got_tall_nc is tall_nc
    assert torch.equal(tall_nc[:1], ref)
    assert torch.equal(tall_nc[1:], torch.full_like(tall_nc[1:], 7.5))
    assert torch.equal(tall_buf[..., 1::2], torch.full_like(tall_buf[..., 1::2], 7.5))

    small = torch.empty((1, 1, n // 2), dtype = dtype, device = "cuda")
    with pytest.raises(ValueError):
        gemv_nf4(x, q, absmax, None, None, None, code, blocksize, 256, (n, k), dtype, out = small)
    with pytest.raises(ValueError):
        kernel_utils.fast_gemv(x, q, qs, out = small)
    assert kernel_utils._USE_NF4_KERNELS


def test_gemv_nf4_multi_row_without_out_allocates_every_row():
    n, k, blocksize, dtype = 512, 256, 64, torch.bfloat16
    q, absmax, code, _ = _make_nf4(n, k, dtype, blocksize)
    gen = torch.Generator(device = "cuda").manual_seed(3)
    x = torch.randn(3, 1, k, dtype = dtype, device = "cuda", generator = gen)
    got = gemv_nf4(x, q, absmax, None, None, None, code, blocksize, 256, (n, k), dtype)
    assert got.shape[0] == 3
    for r in range(3):
        row = gemv_nf4(
            x[r : r + 1], q, absmax, None, None, None, code, blocksize, 256, (n, k), dtype
        )
        assert torch.equal(got[r].reshape(-1), row.reshape(-1))


def test_fast_gemv_bitsandbytes_fallback_non_contiguous_out(monkeypatch):
    pytest.importorskip("bitsandbytes")
    dtype = torch.float16
    n, k, blocksize = 512, 256, 64
    q, absmax, code, qs = _make_nf4(n, k, dtype, blocksize)
    gen = torch.Generator(device = "cuda").manual_seed(4)
    x = torch.randn(1, 1, k, dtype = dtype, device = "cuda", generator = gen)
    monkeypatch.setattr(kernel_utils, "_USE_NF4_KERNELS", False)
    ref = kernel_utils.fast_gemv(x, q, qs)
    buf = torch.full((1, 1, n * 2), 7.5, dtype = dtype, device = "cuda")
    out_nc = buf[..., ::2]
    got = kernel_utils.fast_gemv(x, q, qs, out = out_nc)
    assert got is out_nc
    assert torch.equal(got, ref)
    assert torch.equal(buf[..., 1::2], torch.full_like(buf[..., 1::2], 7.5))

    tall_buf = torch.full((3, 1, n * 2), 7.5, dtype = dtype, device = "cuda")
    tall_nc = tall_buf[..., ::2]
    got_tall = kernel_utils.fast_gemv(x, q, qs, out = tall_nc)
    assert got_tall is tall_nc
    assert torch.equal(tall_nc[:1], ref)
    assert torch.equal(tall_buf[1:], torch.full_like(tall_buf[1:], 7.5))
    assert torch.equal(tall_buf[..., 1::2], torch.full_like(tall_buf[..., 1::2], 7.5))
