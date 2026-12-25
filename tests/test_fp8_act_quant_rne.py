# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""act_quant's fp32 -> e4m3 store rounds once to nearest even (Triton 3.8 on sm89 rounded through fp16)."""

import pytest
import torch

from real_accelerator import (
    has_fp8_e4m3,
    unsloth_device_type,
)  # tests/_shared, on sys.path via tests/conftest.py

DEVICE = unsloth_device_type()

_needs_fp8_cuda = pytest.mark.skipif(
    not has_fp8_e4m3(), reason = "needs fp8 e4m3 on the accelerator (NVIDIA: sm89+)"
)


def _e4m3_table():
    codes = torch.arange(128, dtype = torch.uint8)
    vals = codes.view(torch.float8_e4m3fn).double()
    keep = torch.isfinite(vals)
    return codes[keep], vals[keep]  # ascending, 0 .. 448


def tie_band_values():
    """fp32 values at, just below and just above every e4m3 midpoint, both signs (|v| <= 448)."""
    _, vals = _e4m3_table()
    mids = ((vals[:-1] + vals[1:]) / 2).float()
    ulp = torch.nextafter(mids, torch.full_like(mids, float("inf"))) - mids
    steps = torch.cat(
        [torch.arange(-4, 5), torch.arange(5, 8192, 37), torch.tensor([8191, 8192])]
    ).float()
    v = (mids[:, None] + steps[None, :] * ulp[:, None]).reshape(-1)
    v = v[v.abs() <= 448]
    return torch.cat([v, -v])


def oracle_e4m3_bytes(v32):
    """Round-to-nearest-even of each fp32 value to e4m3fn, decided in fp64; returns the e4m3 bytes."""
    codes, vals = _e4m3_table()
    a = v32.double().abs()
    hi = torch.searchsorted(vals, a).clamp(max = len(vals) - 1)
    lo = (hi - 1).clamp(min = 0)
    d_lo, d_hi = a - vals[lo], vals[hi] - a
    pick_hi = (d_hi < d_lo) | ((d_hi == d_lo) & (codes[hi] % 2 == 0))
    byte = torch.where(pick_hi, codes[hi], codes[lo])
    return byte | ((v32 < 0).to(torch.uint8) << 7)


def test_oracle_matches_torch_cpu_cast():
    v = tie_band_values()
    assert torch.equal(oracle_e4m3_bytes(v), v.to(torch.float8_e4m3fn).view(torch.uint8))


@_needs_fp8_cuda
def test_act_quant_rounds_once_to_nearest_even():
    from unsloth.kernels.fp8 import act_quant

    v = tie_band_values()
    per_row = 127
    rows = -(-v.numel() // per_row)
    body = torch.zeros(rows * per_row)
    body[: v.numel()] = v
    # Column 0 holds 448 so every 128 block's scale is exactly 1 and the kernel stores x itself.
    x = torch.cat([torch.full((rows, 1), 448.0), body.view(rows, per_row)], dim = 1)
    y, s = act_quant(x.to(DEVICE), 128)
    assert torch.all(s == 1)
    got = y.view(torch.uint8).cpu()[:, 1:].reshape(-1)[: v.numel()]
    want = oracle_e4m3_bytes(v)
    bad = (got != want).sum().item()
    assert (
        bad == 0
    ), f"{bad} of {v.numel()} tie-band values rounded differently from fp64 round-to-nearest-even"


def _tie_band_rows(K):
    """tie_band_values() as fp32 rows of K with 448 first, so every per-row scale is exactly 1."""
    v = tie_band_values()
    per_row = K - 1
    rows = -(-v.numel() // per_row)
    body = torch.zeros(rows * per_row)
    body[: v.numel()] = v
    return v, torch.cat([torch.full((rows, 1), 448.0), body.view(rows, per_row)], dim = 1)


def _sm89_two_step_cast(v32):
    """Triton < 3.9 on sm_89: fp32 -> fp16 toward zero, then fp16 -> e4m3 to nearest even."""
    h = v32.to(torch.float16)
    over = h.float().abs() > v32.abs()
    h = torch.where(over, h.view(torch.int16) - 1, h.view(torch.int16)).view(torch.float16)
    return h.float().to(torch.float8_e4m3fn).view(torch.uint8)


def test_fp16_sticky_bit_makes_the_two_step_cast_round_once():
    from unsloth.kernels.fp8 import _fp16_sticky_bit

    g = torch.Generator().manual_seed(0)
    wide = (torch.rand(1 << 20, generator = g) * 2 - 1) * torch.exp2(
        torch.randint(-24, 9, (1 << 20,), generator = g).float()
    )
    for v in (
        tie_band_values(),
        wide.clamp(-448, 448),
        torch.tensor([0.0, 448.0, -448.0, 100.045, 2.0**-10, 2.0**-14]),
    ):
        want = v.to(torch.float8_e4m3fn).view(torch.uint8)  # one round to nearest even
        assert (
            _sm89_two_step_cast(v) != want
        ).any() or v.numel() < 10  # the defect exists without the fix
        assert torch.equal(_sm89_two_step_cast(_fp16_sticky_bit(v)), want)
        assert torch.equal(_fp16_sticky_bit(v).to(torch.float8_e4m3fn).view(torch.uint8), want)
    assert torch.isnan(_fp16_sticky_bit(torch.tensor([float("nan")]))).all()


@_needs_fp8_cuda
@pytest.mark.parametrize("K", [1024, 20000])  # one block; the K > 16384 loop
def test_rowwise_direct_quantizer_rounds_once_to_nearest_even(K):
    import triton
    from unsloth.kernels import fp8 as F8

    v, x = _tie_band_rows(K)
    x = x.to(DEVICE)
    M = x.shape[0]
    y = torch.empty(M, K, device = DEVICE, dtype = torch.float8_e4m3fn)
    s = torch.empty(M, 1, device = DEVICE, dtype = torch.float32)
    block_k = min(triton.next_power_of_2(K), 16384)
    # Same launch as _fp8_rowwise_direct.
    F8._fp8_act_quant_per_row_kernel[(M,)](
        x,
        y,
        s,
        s,
        K,
        x.stride(0),
        HAS_UB = False,
        BLOCK_K = block_k,
        ONE_BLOCK = block_k >= K,
        RN_CAST = F8._fp8_rowwise_rn_cast(x.device),
        num_warps = 4 if block_k <= 4096 else 16,
        enable_fp_fusion = True,
    )
    assert torch.all(s == 1)
    want = oracle_e4m3_bytes(v)
    got = y.view(torch.uint8).cpu()[:, 1:].reshape(-1)[: v.numel()]
    assert (got != want).sum().item() == 0
    # The compiled per-row quantizer (the branch the direct path stands in for) rounds the same way.
    torch._dynamo.reset()
    yc, sc = torch.compile(F8._quantize_fp8_per_row, fullgraph = True)(x)
    assert torch.equal(sc, s)
    assert torch.equal(yc.view(torch.uint8), y.view(torch.uint8))
