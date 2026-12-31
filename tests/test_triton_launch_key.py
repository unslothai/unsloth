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


class _Compiled:
    packed_metadata, function = b"", 0

    def __init__(self, seen, tag):
        self.run = lambda *a: seen.append((tag, a[9:]))


class _Kernel:
    """Stands for a triton.jit function: every compile gives a new binary."""

    constexprs = ()

    def __init__(self, seen):
        self.seen, self.built = seen, 0
        self.arg_names = ["x", "stride", "BLOCK"]

    def __getitem__(self, grid):
        def build(*args, BLOCK, **options):
            self.built += 1
            compiled = _Compiled(self.seen, self.built)
            compiled.run(*[None] * 9, *args, BLOCK)
            return compiled

        return build


@pytest.fixture
def launched(monkeypatch):
    monkeypatch.setattr(TL, "_ENABLED", True)
    monkeypatch.setattr(TL, "_CACHE", {})
    monkeypatch.setattr(TL, "_KERNELS", {})
    monkeypatch.setattr(TL, "_hooks_set", lambda: False)
    monkeypatch.setattr(TL, "_raw_stream", lambda index: 0)
    return []


def test_every_difference_that_triton_compiles_apart_gets_its_own_binary(launched):
    kernel, x = _Kernel(launched), torch.zeros((32, 32))

    def run(
        x = x,
        card = 0,
        block = 64,
        **options,
    ):
        TL.launch(kernel, (1,), (x, x.stride(1)), 1, dict(BLOCK = block), card, **options)

    kinds = [
        {},
        dict(x = x.half()),
        dict(x = x.t()),  # not contiguous
        dict(card = 1),
        dict(block = 32),
        dict(num_warps = 4),
        dict(num_warps = 8),
        dict(num_stages = 4),
        dict(enable_fp_fusion = True),
        dict(num_warps = 4, enable_fp_fusion = True),
    ]
    for _ in range(3):
        for kind in kinds:
            run(**kind)
    assert kernel.built == len(kinds)


def test_a_cached_launch_takes_the_arguments_of_this_call(launched):
    kernel = _Kernel(launched)
    for _ in range(3):
        x = torch.zeros((32, 32))
        TL.launch(kernel, (1,), (x, 32), 1, dict(BLOCK = 64), 0)
        assert launched[-1][1][0] is x
    assert kernel.built == 1


def test_a_reloaded_kernel_and_a_cleared_cache_compile_again(launched):
    x = torch.zeros((32, 32))
    kernels = [_Kernel(launched) for _ in range(3)]  # a reloaded module makes new kernel objects
    for kernel in kernels * 2:
        TL.launch(kernel, (1,), (x, 1), 1, dict(BLOCK = 64), 0)
    assert [k.built for k in kernels] == [1, 1, 1]
    TL._CACHE.clear()
    TL.launch(kernels[0], (1,), (x, 1), 1, dict(BLOCK = 64), 0)
    assert kernels[0].built == 2
