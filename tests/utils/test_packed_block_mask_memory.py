# SPDX-License-Identifier: AGPL-3.0-only
"""packed_block_mask: same additive mask as the old build, with ~3 bytes per element at peak, not ~14."""

import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

import unsloth  # noqa: F401
from unsloth.utils import packing


def _reference_block_mask(
    length,
    *,
    dtype,
    device,
    sliding_window = None,
    is_causal = True,
):
    """The pre-change build (fp32 ones + triu, int64 distances, two masked_fill copies)."""
    block = torch.zeros((length, length), dtype = dtype, device = device)
    if is_causal:
        upper = torch.triu(torch.ones((length, length), device = device), diagonal = 1).bool()
        block = block.masked_fill(upper, float("-inf"))
    if sliding_window is not None and sliding_window > 0 and length > sliding_window:
        idx = torch.arange(length, device = device)
        dist = idx.unsqueeze(1) - idx.unsqueeze(0)
        block = block.masked_fill(dist >= sliding_window, float("-inf"))
    return block


class _PeakBytes(TorchDispatchMode):
    """Peak live bytes of storages created inside the mode (freed on last tensor reference)."""

    def __init__(self):
        super().__init__()
        self.live = {}
        self.current = 0
        self.peak = 0

    def _release(self, key):
        count, nbytes = self.live[key]
        if count == 1:
            del self.live[key]
            self.current -= nbytes
        else:
            self.live[key] = (count - 1, nbytes)

    def __torch_dispatch__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        out = func(*args, **(kwargs or {}))
        for t in tree_flatten(out)[0]:
            if not isinstance(t, torch.Tensor):
                continue
            storage = t.untyped_storage()
            key = storage.data_ptr()
            if key in self.live:
                count, nbytes = self.live[key]
                self.live[key] = (count + 1, nbytes)
            else:
                self.live[key] = (1, storage.nbytes())
                self.current += storage.nbytes()
                self.peak = max(self.peak, self.current)
            weakref.finalize(t, self._release, key)
        return out


CASES = [
    # (length, sliding_window, is_causal)
    (17, None, True),
    (17, 5, True),
    (17, 1, True),
    (17, None, False),
    (17, 5, False),
    (5, 5, True),
    (4, 8, True),
    (4, 8, False),
    (1, None, True),
    (1, 3, True),
    (1, 3, False),
    (9, 0, True),
    (64, 16, True),
]


@pytest.mark.parametrize("length, window, is_causal", CASES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_mask_bitwise_equal_to_reference(length, window, is_causal, dtype):
    kwargs = dict(
        dtype = dtype, device = torch.device("cpu"), sliding_window = window, is_causal = is_causal
    )
    head = packing.packed_block_mask(length, **kwargs)
    base = _reference_block_mask(length, **kwargs)
    assert head.dtype == base.dtype == dtype
    assert head.shape == base.shape == (length, length)
    assert torch.equal(
        head.view(torch.uint8) if dtype != torch.float32 else head.view(torch.int32),
        base.view(torch.uint8) if dtype != torch.float32 else base.view(torch.int32),
    )


@pytest.mark.parametrize("length, window, is_causal", CASES)
def test_sdpa_output_and_grads_equal(length, window, is_causal):
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 3, length, 8, dtype = torch.float32) for _ in range(3))
    results = []
    for build in (packing.packed_block_mask, _reference_block_mask):
        mask = build(
            length,
            dtype = torch.float32,
            device = torch.device("cpu"),
            sliding_window = window,
            is_causal = is_causal,
        )
        Q, K, V = (x.clone().requires_grad_() for x in (q, k, v))
        out = torch.nn.functional.scaled_dot_product_attention(Q, K, V, attn_mask = mask)
        (out * torch.linspace(-1, 1, out.numel()).view_as(out)).sum().backward()
        results.append((out.detach(), Q.grad, K.grad, V.grad))
    for a, b in zip(*results):
        assert torch.equal(a, b)


@pytest.mark.parametrize("is_causal", [True, False])
def test_windowed_mask_transient_bytes(is_causal):
    length, window = 1024, 128
    kwargs = dict(
        dtype = torch.bfloat16, device = torch.device("cpu"), sliding_window = window, is_causal = is_causal
    )
    peaks = {}
    for name, build in (("head", packing.packed_block_mask), ("base", _reference_block_mask)):
        with _PeakBytes() as mode:
            mask = build(length, **kwargs)
            del mask
        peaks[name] = mode.peak / length**2
    # Result (2 bytes) + one bool band (1 byte); the old build peaked near 13 bytes per element.
    assert peaks["head"] <= 3.01, peaks
    assert peaks["base"] >= 3 * peaks["head"], peaks
