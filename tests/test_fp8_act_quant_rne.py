# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""act_quant's fp32 -> e4m3 store rounds once to nearest even (Triton 3.8 on sm89 rounded through fp16)."""

import pytest
import torch

_needs_fp8_cuda = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability() < (8, 9),
    reason = "needs a CUDA GPU with fp8 e4m3 (sm89+)",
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
    y, s = act_quant(x.cuda(), 128)
    assert torch.all(s == 1)
    got = y.view(torch.uint8).cpu()[:, 1:].reshape(-1)[: v.numel()]
    want = oracle_e4m3_bytes(v)
    bad = (got != want).sum().item()
    assert (
        bad == 0
    ), f"{bad} of {v.numel()} tie-band values rounded differently from fp64 round-to-nearest-even"
