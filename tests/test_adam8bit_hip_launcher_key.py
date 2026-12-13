# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""HIP specializes tensors on storage < 2 GiB: the Adam launcher key must separate a 2 GiB+ tensor."""

import torch

from unsloth.kernels import adam8bit_blockwise as ab


def _keys(monkeypatch, hip):
    monkeypatch.setattr(ab, "_HIP", hip, raising = False)
    small = torch.empty(8192, dtype = torch.float32, device = "meta")
    big = torch.empty(151936 * 4096, dtype = torch.float32, device = "meta")
    edge = torch.empty((1 << 29) - 1, dtype = torch.float32, device = "meta")  # 4 bytes under 2 GiB
    key = lambda t: ab._key("kernel", 0, (t, t, 1024), {"BLOCK": 256})
    byte = lambda n: key(torch.empty(n, dtype = torch.uint8, device = "meta"))
    # newer Triton treats 2**31 - 1 bytes as not small, older Triton as small: the key splits all three
    return key(small), key(big), key(edge), (byte(8192), byte((1 << 31) - 1), byte(1 << 31))


def test_hip_key_separates_tensors_over_2gib(monkeypatch):
    small, big, edge, uint8 = _keys(monkeypatch, True)
    assert small != big
    assert small == edge
    assert len(set(uint8)) == 3


def test_cuda_key_unchanged(monkeypatch):
    small, big, edge, uint8 = _keys(monkeypatch, False)
    assert small == big == edge
    assert len(set(uint8)) == 1
