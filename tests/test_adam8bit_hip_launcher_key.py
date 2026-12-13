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
    return key(small), key(big), key(edge)


def test_hip_key_separates_tensors_over_2gib(monkeypatch):
    small, big, edge = _keys(monkeypatch, True)
    assert small != big
    assert small == edge


def test_cuda_key_unchanged(monkeypatch):
    small, big, edge = _keys(monkeypatch, False)
    assert small == big == edge
