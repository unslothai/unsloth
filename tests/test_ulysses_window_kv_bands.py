# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import types

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import unsloth  # noqa: F401
from unsloth.utils import ulysses_hybrid as uh

transformers = pytest.importorskip("transformers")
from transformers.integrations.sdpa_attention import sdpa_attention_forward  # noqa: E402

SHARD = types.SimpleNamespace(is_causal = True, num_key_value_groups = 1)


def _attention(shard, q, k, v, mask, **kwargs):
    return sdpa_attention_forward(shard, q, k, v, mask, **kwargs)


def _fp32_accumulated(query, key, value, window, rows):
    # The fp32-accumulating form: widen K / V once, slice per query chunk, sum the slice gradients.
    checkpoint = uh._torch_checkpoint()
    key, value, total, outs = key.float(), value.float(), query.shape[2], []
    for lo, q_rows in zip(range(0, total, rows), query.split(rows, dim = 2)):
        hi = min(total, lo + rows)
        key_lo = max(0, lo - window + 1)
        key_lo -= key_lo % 16

        def run(
            q,
            k,
            v,
            lo = lo,
            hi = hi,
            key_lo = key_lo,
        ):
            mask = uh._chunk_mask(lo, hi, key_lo, q.device, q.dtype, window, None)
            return _attention(SHARD, q, k.to(q.dtype), v.to(q.dtype), mask, dropout = 0.0)[0]

        outs.append(
            checkpoint(
                run, q_rows, key[:, :, key_lo:hi], value[:, :, key_lo:hi], use_reentrant = False
            )
        )
    return torch.cat(outs, dim = 1)


class _WideCopies(TorchDispatchMode):
    def __init__(self, shape):
        super().__init__()
        self.shape, self.count = tuple(shape), 0

    def __torch_dispatch__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        out = func(*args, **(kwargs or {}))
        if func is torch.ops.aten._to_copy.default and isinstance(out, torch.Tensor):
            if out.dtype == torch.float32 and tuple(out.shape) == self.shape:
                self.count += 1
        return out


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("total,rows,window", [(512, 32, 16), (520, 32, 32), (256, 32, 1)])
def test_window_chunks_bound_kv_gradients(dtype, total, rows, window):
    # A window no wider than a chunk touches each key from at most two chunks: no full-length fp32 K / V
    # copy, and output plus every gradient bitwise equal to the fp32-accumulated slices.
    g = torch.Generator().manual_seed(0)
    q0, k0, v0 = (torch.randn(1, 2, total, 16, generator = g).to(dtype) for _ in range(3))
    weight = torch.randn(1, total, 2, 16, generator = g)
    results = []
    for fn in ("head", "reference"):
        q, k, v = (x.clone().requires_grad_() for x in (q0, k0, v0))
        mode = _WideCopies(k0.shape)
        with mode:
            if fn == "head":
                out = uh._chunked_masked_attention(
                    SHARD, q, k, v, _attention, {"dropout": 0.0}, window, None, None, rows
                )
            else:
                out = _fp32_accumulated(q, k, v, window, rows)
            (out.float() * weight).sum().backward()
        results.append((mode.count, [out.detach(), q.grad, k.grad, v.grad]))
    (wide, head), (_, reference) = results
    assert wide == 0, wide
    for a, b in zip(head, reference):
        torch.testing.assert_close(a, b, rtol = 0, atol = 0)


def test_wide_window_keeps_fp32_accumulation():
    # Keys reachable from more than two chunks still accumulate in fp32 (one wide copy each for K and V).
    g = torch.Generator().manual_seed(1)
    q, k, v = (
        torch.randn(1, 2, 512, 16, generator = g).to(torch.bfloat16).requires_grad_()
        for _ in range(3)
    )
    mode = _WideCopies(k.shape)
    with mode:
        out = uh._chunked_masked_attention(
            SHARD, q, k, v, _attention, {"dropout": 0.0}, 33, None, None, 32
        )
        out.float().sum().backward()
    assert mode.count >= 2
