# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.


"""int4_dequantize must address rows past 2**31 elements with 64-bit offsets."""

import pytest
import torch
from real_accelerator import has_real_cuda  # tests/_shared, on sys.path via tests/conftest.py

import unsloth  # noqa: F401
from unsloth.kernels.int4_packed import Int4QuantState, int4_dequantize

needs_gpu = pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA device")

K = 2048
GROUP = 128
# Rows so that (N - 1) * K crosses 2**31 (the output element offset of the last row).
N = (2**31) // K + 64


def _free_gib():
    return torch.cuda.mem_get_info()[0] / 2**30


@needs_gpu
def test_dequant_kernel_large_row_offsets():
    # out (bf16) = N*K*2 bytes ~ 4 GiB, packed ~ 1 GiB.
    if _free_gib() < 8:
        pytest.skip("needs ~8 GiB of free GPU memory")
    dev = "cuda"
    gen = torch.Generator(device = dev).manual_seed(0)
    packed = torch.randint(
        -(2**31), 2**31 - 1, (N, K // 8), dtype = torch.int32, device = dev, generator = gen
    )
    scale = (torch.rand((N, K // GROUP), device = dev, generator = gen) + 0.5).to(torch.bfloat16)
    qs = Int4QuantState(scale, None, None, (N, K), 4, GROUP, torch.bfloat16)
    out = int4_dequantize(packed, qs, torch.bfloat16)
    torch.cuda.synchronize()

    # Check rows on both sides of the 2**31-element boundary against an exact decode.
    boundary = (2**31) // K
    rows = torch.tensor([0, boundary - 1, boundary, boundary + 1, N - 1], device = dev)
    p = packed[rows]
    shifts = torch.arange(8, device = dev, dtype = torch.int32) * 4
    q = ((p[:, :, None] >> shifts) & 15).reshape(len(rows), K).to(torch.float32)
    s = scale[rows].to(torch.float32).repeat_interleave(GROUP, dim = 1)
    ref = ((q - 8.0) * s).to(torch.bfloat16)
    torch.testing.assert_close(out[rows], ref, rtol = 0, atol = 0)
