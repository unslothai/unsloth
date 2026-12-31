# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""The key of a cached launch: two launches that Triton compiles apart may never share it."""

import pytest
import torch

pytest.importorskip("triton")
from unsloth.kernels import triton_launch as TL  # noqa: E402


@pytest.fixture(autouse = True)
def _nvidia(monkeypatch):
    monkeypatch.setattr(TL, "_HIP", False)


def _key(*args, tensors = 0):
    return TL._args_key(args, tensors)


def test_integers_of_different_classes_get_different_keys():
    # Triton folds 1, uses the alignment to 16 and widens at 2**31.
    classes = [0, 1, 2, 16, 17, (1 << 31) - 16, 1 << 31, (1 << 31) + 1]
    keys = {n: _key(n) for n in classes}
    assert keys[1] != keys[17]
    assert keys[16] != keys[1 << 31] and keys[17] != keys[(1 << 31) + 1]
    assert keys[16] == _key(48) == keys[(1 << 31) - 16]
    assert _key(True) != _key(1) and _key(1.0) != _key(1) and _key(None) != _key(0)


@pytest.mark.parametrize("tensors", [0, 1])
def test_tensors_by_dtype_and_alignment(tensors):
    base = torch.zeros(64, dtype = torch.float32)
    assert _key(base, tensors = tensors) != _key(base[1:], tensors = tensors)
    assert _key(base, tensors = tensors) == _key(base[4:], tensors = tensors)
    assert _key(base, tensors = tensors) != _key(base.view(torch.int32), tensors = tensors)
    assert _key(base, tensors = tensors) != _key(None)


@pytest.mark.skipif(TL.TensorDescriptor is None, reason = "this Triton has no TensorDescriptor")
def test_descriptors_by_dtype_and_block():
    def desc(dtype, block):
        t = torch.zeros((64, 64), dtype = dtype)
        return TL.tma_descriptor(t, t.shape, t.stride(), block)

    TL._DESCRIPTOR_FIELDS.clear()
    for _ in range(2):  # the first one of a kind is checked, later ones are not
        keys = [
            _key(desc(*kind))
            for kind in (
                (torch.int8, (32, 32)),
                (torch.int8, (32, 64)),
                (torch.bfloat16, (32, 32)),
                (torch.float16, (32, 32)),
            )
        ]
        assert len(set(keys)) == 4
        assert _key(desc(torch.int8, (32, 32))) == keys[0]
