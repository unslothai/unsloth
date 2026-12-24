# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch
from real_accelerator import has_real_cuda

needs_gpu = [
    pytest.mark.gpu,
    pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA GPU"),
]


def _make_inputs(
    n = 64,
    k = 256,
    group = 128,
    dtype = torch.bfloat16,
    with_zp = False,
    seed = 0,
):
    gen = torch.Generator(device = "cuda").manual_seed(seed)
    packed = torch.randint(
        -(2**31), 2**31 - 1, (n, k // 8), dtype = torch.int32, device = "cuda", generator = gen
    )
    scale = (
        torch.rand((n, k // group), dtype = torch.float32, device = "cuda", generator = gen) + 0.1
    ).to(dtype)
    zp = None
    if with_zp:
        zp = torch.randint(
            -(2**31),
            2**31 - 1,
            (n // 8, k // group),
            dtype = torch.int32,
            device = "cuda",
            generator = gen,
        )
    return packed, scale, zp


def test_launch_args_cache_invalidates_on_metadata_replacement_cpu():
    import unsloth.kernels.int4_packed as ip

    n, k, group = 64, 256, 128
    packed = torch.empty((n, k // 8), dtype = torch.int32)
    s1 = torch.empty((n, k // group), dtype = torch.bfloat16)
    s2 = torch.empty((n, k // group), dtype = torch.bfloat16)
    zp1 = torch.empty((n // 8, k // group), dtype = torch.int32)
    zp2 = torch.empty((n // 8, k // group), dtype = torch.int32)
    gi1 = torch.empty((k,), dtype = torch.int32)
    gi2 = torch.empty((k,), dtype = torch.int32)

    qs = ip.Int4QuantState(s1, zp1, gi1, (n, k), 4, group, torch.bfloat16)
    tensors1 = ip._launch_args(packed, qs)[0]
    assert tensors1[1] is s1 and tensors1[2] is zp1 and tensors1[3] is gi1

    qs.scale = s2
    assert ip._launch_args(packed, qs)[0][1] is s2
    qs.zero_point = zp2
    assert ip._launch_args(packed, qs)[0][2] is zp2
    qs.g_idx = gi2
    assert ip._launch_args(packed, qs)[0][3] is gi2


@pytest.mark.parametrize("with_zp", [False, True])
@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA GPU")
def test_int4_dequantize_and_matmul_invalidate_stale_scale_zp_and_g_idx(with_zp):
    pytest.importorskip("triton")
    from unsloth.kernels.int4_packed import Int4QuantState, int4_dequantize, int4_matmul

    n, k, group, dtype = 64, 256, 128, torch.bfloat16
    packed, scale1, zp1 = _make_inputs(n, k, group, dtype, with_zp = with_zp, seed = 0)
    gen = torch.Generator(device = "cuda").manual_seed(10)
    x = torch.randn(1, 1, k, dtype = dtype, device = "cuda", generator = gen)

    qs = Int4QuantState(scale1, zp1, None, (n, k), 4, group, dtype)
    _ = int4_dequantize(packed, qs)
    _ = int4_matmul(x, packed, qs)

    scale2 = scale1 * 5.0
    qs.scale = scale2
    qs_ref = Int4QuantState(scale2, zp1, None, (n, k), 4, group, dtype)
    assert torch.equal(int4_dequantize(packed, qs), int4_dequantize(packed, qs_ref))
    assert torch.equal(int4_matmul(x, packed, qs), int4_matmul(x, packed, qs_ref))

    if with_zp:
        _, _, zp2 = _make_inputs(n, k, group, dtype, with_zp = True, seed = 1)
        qs.zero_point = zp2
        qs_zp_ref = Int4QuantState(scale2, zp2, None, (n, k), 4, group, dtype)
        assert torch.equal(int4_dequantize(packed, qs), int4_dequantize(packed, qs_zp_ref))
        assert torch.equal(int4_matmul(x, packed, qs), int4_matmul(x, packed, qs_zp_ref))
        zp_cur = zp2
    else:
        zp_cur = None

    g_idx = torch.arange(k, device = "cuda", dtype = torch.int32).flip(0) // group
    qs.g_idx = g_idx
    qs_gi_ref = Int4QuantState(scale2, zp_cur, g_idx, (n, k), 4, group, dtype)
    assert torch.equal(int4_dequantize(packed, qs), int4_dequantize(packed, qs_gi_ref))
    assert torch.equal(int4_matmul(x, packed, qs), int4_matmul(x, packed, qs_gi_ref))


@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA GPU")
def test_int4_dequantize_and_matmul_non_contiguous_inputs_and_out():
    pytest.importorskip("triton")
    from unsloth.kernels.int4_packed import Int4QuantState, int4_dequantize, int4_matmul

    n, k, group, dtype = 64, 256, 128, torch.bfloat16
    packed, scale, zp = _make_inputs(n, k, group, dtype, with_zp = True, seed = 2)
    g_idx = torch.arange(k, device = "cuda", dtype = torch.int32).flip(0) // group
    gen = torch.Generator(device = "cuda").manual_seed(3)
    x = torch.randn(1, 1, k, dtype = dtype, device = "cuda", generator = gen)

    qs_ref = Int4QuantState(scale, zp, g_idx, (n, k), 4, group, dtype)
    w_ref = int4_dequantize(packed, qs_ref)
    y_ref = int4_matmul(x, packed, qs_ref)

    out_t = torch.empty((k, n), dtype = dtype, device = "cuda").t()
    assert out_t.stride(-1) != 1
    got_out_t = int4_dequantize(packed, qs_ref, out = out_t)
    assert got_out_t is out_t
    assert torch.equal(got_out_t, w_ref)

    buf = torch.full((n, k * 2), 7.5, dtype = dtype, device = "cuda")
    out_s = buf[:, ::2]
    got_out_s = int4_dequantize(packed, qs_ref, out = out_s)
    assert got_out_s is out_s
    assert torch.equal(got_out_s, w_ref)
    assert torch.equal(buf[:, 1::2], torch.full_like(buf[:, 1::2], 7.5))

    packed_t = packed.t().contiguous().t()
    scale_t = scale.t().contiguous().t()
    zp_t = zp.t().contiguous().t()
    g_idx_buf = torch.stack([g_idx, torch.zeros_like(g_idx)], dim = -1)
    g_idx_nc = g_idx_buf[:, 0]
    assert packed_t.stride(-1) != 1 and scale_t.stride(-1) != 1 and zp_t.stride(-1) != 1
    assert not g_idx_nc.is_contiguous()

    qs_nc = Int4QuantState(scale_t, zp_t, g_idx_nc, (n, k), 4, group, dtype)
    assert torch.equal(int4_dequantize(packed_t, qs_nc), w_ref)
    assert torch.equal(int4_matmul(x, packed_t, qs_nc), y_ref)

    y_buf = torch.full((1, 1, n * 2), 7.5, dtype = dtype, device = "cuda")
    y_out_nc = y_buf[..., ::2]
    got_y = int4_matmul(x, packed, qs_ref, out = y_out_nc)
    assert got_y is y_out_nc
    assert torch.equal(got_y, y_ref)
    assert torch.equal(y_buf[..., 1::2], torch.full_like(y_buf[..., 1::2], 7.5))

    with pytest.raises(ValueError):
        int4_dequantize(packed, qs_ref, out = torch.empty((n, k // 2), dtype = dtype, device = "cuda"))


@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA GPU")
def test_int4_transposed_channelwise_and_strided_scale_dtype_change_invalidates_launchers():
    pytest.importorskip("triton")
    from unsloth.kernels.int4_packed import Int4QuantState, int4_dequantize, int4_matmul

    n, k = 64, 256
    packed, scale_bf16, _ = _make_inputs(n, k, k, torch.bfloat16, with_zp = False, seed = 6)
    gen = torch.Generator(device = "cuda").manual_seed(7)
    x = torch.randn(1, 1, k, dtype = torch.bfloat16, device = "cuda", generator = gen)

    qs = Int4QuantState(scale_bf16, None, None, (n, k), 4, k, torch.bfloat16)
    _ = int4_dequantize(packed, qs)
    _ = int4_matmul(x, packed, qs)

    scale_fp32_t = torch.empty((1, n), dtype = torch.float32, device = "cuda")
    scale_fp32_t.copy_(scale_bf16.float().t() * 3.0)
    scale_fp32_t = scale_fp32_t.t()
    assert (
        scale_fp32_t.shape == (n, 1)
        and scale_fp32_t.stride(-1) == n
        and scale_fp32_t.is_contiguous()
    )
    qs.scale = scale_fp32_t
    qs_ref = Int4QuantState(scale_fp32_t, None, None, (n, k), 4, k, torch.bfloat16)
    assert torch.equal(int4_dequantize(packed, qs), int4_dequantize(packed, qs_ref))
    assert torch.equal(int4_matmul(x, packed, qs), int4_matmul(x, packed, qs_ref))

    _, scale_g_bf16, _ = _make_inputs(n, k, 128, torch.bfloat16, with_zp = False, seed = 8)
    qs_g = Int4QuantState(scale_g_bf16, None, None, (n, k), 4, 128, torch.bfloat16)
    _ = int4_dequantize(packed, qs_g)
    _ = int4_matmul(x, packed, qs_g)

    scale_g_fp32_nc = (scale_g_bf16.float().t().contiguous() * 2.0).t()
    assert scale_g_fp32_nc.shape == (n, 2) and scale_g_fp32_nc.stride(-1) == n
    qs_g.scale = scale_g_fp32_nc
    qs_g_ref = Int4QuantState(scale_g_fp32_nc, None, None, (n, k), 4, 128, torch.bfloat16)
    assert torch.equal(int4_dequantize(packed, qs_g), int4_dequantize(packed, qs_g_ref))
    assert torch.equal(int4_matmul(x, packed, qs_g), int4_matmul(x, packed, qs_g_ref))


@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA GPU")
def test_int4_repacked_fast_args_invalidates_on_scale_update_and_non_contig_out(monkeypatch):
    pytest.importorskip("triton")
    import unsloth.kernels.int4_packed as ip

    if torch.version.hip is not None:
        pytest.skip("ROCm never repacks (int4_repack_ keeps the plain layout there)")
    if torch.cuda.get_device_capability()[0] < 8 or not hasattr(
        torch, "_convert_weight_to_int4pack"
    ):
        pytest.skip("needs SM80+ and _convert_weight_to_int4pack")
    monkeypatch.setattr(ip, "_MARLIN_API", False)

    n, k, group, dtype = 128, 256, 128, torch.bfloat16
    packed, scale1, zp = _make_inputs(n, k, group, dtype, with_zp = True, seed = 4)
    gen = torch.Generator(device = "cuda").manual_seed(5)
    x = torch.randn(1, 1, k, dtype = dtype, device = "cuda", generator = gen)
    qs = ip.Int4QuantState(scale1.clone(), zp.clone(), None, (n, k), 4, group, dtype)
    assert ip.int4_repack_(packed, qs) == "tinygemm"

    with torch.no_grad():
        _ = ip.int4_matmul(x, packed, qs)

        scale2 = scale1 * 4.0
        qs.scale = scale2.clone()
        got_reassigned = ip.int4_matmul(x, packed, qs)
        ref_reassigned = (x.float() @ ip.int4_dequantize(packed, qs).float().t()).to(dtype)
        assert (
            got_reassigned - ref_reassigned
        ).abs().max().item() <= 1e-1 * ref_reassigned.abs().max().item() + 1e-2

        qs.scale.mul_(3.0)
        got_inplace = ip.int4_matmul(x, packed, qs)
        ref_inplace = (x.float() @ ip.int4_dequantize(packed, qs).float().t()).to(dtype)
        assert (
            got_inplace - ref_inplace
        ).abs().max().item() <= 1e-1 * ref_inplace.abs().max().item() + 1e-2

        out_t = torch.empty((k, n), dtype = dtype, device = "cuda").t()
        got_dq = ip.int4_dequantize(packed, qs, out = out_t)
        assert got_dq is out_t
        assert torch.equal(got_dq, ip.int4_dequantize(packed, qs))
