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


"""int4 dequant kernels must address element offsets past 2**31 in int64, and only those."""

import pytest
import torch
from real_accelerator import has_real_cuda  # tests/_shared, on sys.path via tests/conftest.py

import unsloth  # noqa: F401
import unsloth.kernels.int4_packed as ip
from unsloth.kernels.int4_packed import Int4QuantState, int4_dequantize

needs_gpu = pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA device")

K = 2048
GROUP = 128
# Rows so that (N - 1) * K crosses 2**31 (the output element offset of the last row).
N = (2**31) // K + 64


def _need_free_gib(gib):
    if torch.cuda.mem_get_info()[0] < gib * 2**30:
        pytest.skip(f"the > 2**31-element buffers need ~{gib} GiB of free GPU memory")


def test_int64_addressing_only_past_int32():
    meta = lambda *shape, dtype = torch.int32: torch.empty(shape, dtype = dtype, device = "meta")
    for n, k, big in ((14336, 4096, False), (128256, 4096, False), (N, K, True)):
        bf = meta(n, k, dtype = torch.bfloat16)
        assert ip._needs_i64(bf) is big
    # Weights read in int32 offsets until the packed words themselves pass 2**31.
    for n, k, big in ((N, K, False), (2**31 // 256 + 8, 2048, True)):
        qs = Int4QuantState(
            meta(n, k // GROUP, dtype = torch.bfloat16), None, None, (n, k), 4, GROUP, torch.bfloat16
        )
        assert ip._make_launch_args(meta(n, k // 8), qs, store = False)[3]["IDX64"] is big
    # A strided destination counts its stride, not its shape.
    assert ip._needs_i64(meta(16, 2**28, dtype = torch.bfloat16)[:, :2048])


@needs_gpu
def test_dequant_kernel_large_row_offsets():
    # out (bf16) = N*K*2 bytes ~ 4 GiB, packed ~ 1 GiB.
    _need_free_gib(8)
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


@needs_gpu
def test_dequant_repacked_large_row_offsets():
    # Marlin tile layout, raw int8 codes into a destination whose rows past 32 start beyond element 2**31.
    if torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("repacked layouts need sm80+")
    _need_free_gib(6)
    dev, n, k = "cuda", 64, 1024
    gen = torch.Generator(device = dev).manual_seed(0)
    words = torch.randint(
        -(2**31), 2**31 - 1, (n, k // 8), dtype = torch.int32, device = dev, generator = gen
    )
    scale = (torch.rand((n, k // GROUP), device = dev, generator = gen) + 0.5).to(torch.bfloat16)
    qs = Int4QuantState(scale, None, None, (n, k), 4, GROUP, torch.bfloat16)
    qs.layout = "marlin"
    ref = ip._dequant_repacked(words, qs, None, raw = True)
    stride = 2**31 // (n // 2)
    out = torch.zeros((n - 1) * stride + k, dtype = torch.int8, device = dev).as_strided(
        (n, k), (stride, 1)
    )
    ip._dequant_repacked(words, qs, None, out = out, raw = True)
    torch.cuda.synchronize()
    assert torch.equal(out, ref)
