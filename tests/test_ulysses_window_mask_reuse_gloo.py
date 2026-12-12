# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Generic Ulysses on CPU sdpa with a sliding window: the layers of one forward share one whole-sequence
mask while backward still holds it (one build instead of one per layer), outputs and gradients stay
bitwise equal to a build per layer, and the shared mask is not kept alive past backward."""

import gc
import os
import tempfile
import types

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import unsloth  # noqa: F401
from unsloth.utils import ulysses_hybrid as uh

LAYERS, HEADS, KV_HEADS, DIM, LOCAL, WINDOW = 4, 4, 2, 16, 48, 24


class _Attention(torch.nn.Module):
    def __init__(self, window):
        super().__init__()
        self.is_causal = True
        self.sliding_window = window
        self.num_key_value_groups = HEADS // KV_HEADS
        self.scaling = DIM**-0.5
        self._unsloth_cp_ulysses_attention = True


def _chain(rank, world, attention, manager, rebuild, dtype, window):
    """LAYERS attention calls, each layer's queries derived from the previous output, then backward."""
    gen = torch.Generator().manual_seed(0)
    total = LOCAL * world
    q0 = torch.randn(1, HEADS, total, DIM, generator = gen, dtype = torch.float64)
    ks = [
        torch.randn(1, KV_HEADS, total, DIM, generator = gen, dtype = torch.float64)
        for _ in range(LAYERS)
    ]
    vs = [
        torch.randn(1, KV_HEADS, total, DIM, generator = gen, dtype = torch.float64)
        for _ in range(LAYERS)
    ]
    rows = slice(rank * LOCAL, (rank + 1) * LOCAL)
    leaf = q0[:, :, rows].to(dtype).requires_grad_(True)
    kv = [
        (k[:, :, rows].to(dtype).requires_grad_(True), v[:, :, rows].to(dtype).requires_grad_(True))
        for k, v in zip(ks, vs)
    ]
    module = _Attention(window)
    hidden = leaf
    for k, v in kv:
        if rebuild:
            manager.__dict__.pop("_window_mask", None)
        out, _ = attention(module, hidden, k, v, None, dropout = 0.0, scaling = module.scaling)
        hidden = out.transpose(1, 2)  # [B, T / N, H, D] -> [B, H, T / N, D]
    loss = (hidden.double() ** 2).sum()
    loss.backward()
    grads = [leaf.grad] + [t.grad for pair in kv for t in pair]
    return hidden.detach(), grads, (q0, ks, vs)


def _oracle(full, window, rank, world):
    """float64, one process, a fresh mask per layer: the whole sequence end to end."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    q0, ks, vs = full
    total = LOCAL * world
    leaf = q0.clone().requires_grad_(True)
    kv = [(k.clone().requires_grad_(True), v.clone().requires_grad_(True)) for k, v in zip(ks, vs)]
    module = _Attention(window)
    hidden = leaf
    for k, v in kv:
        mask = uh._whole_sequence_mask(total, hidden.device, hidden.dtype, window, None)
        out, _ = sdpa_attention_forward(
            module, hidden, k, v, mask, dropout = 0.0, scaling = module.scaling
        )
        hidden = out.transpose(1, 2)
    loss = (hidden**2).sum()
    loss.backward()
    rows = slice(rank * LOCAL, (rank + 1) * LOCAL)
    grads = [leaf.grad[:, :, rows]] + [t.grad[:, :, rows] for pair in kv for t in pair]
    return hidden.detach()[:, :, rows], grads


def _worker(rank, world, window):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    manager = types.SimpleNamespace(
        group = dist.group.WORLD, backend = "ulysses", size = world, packed_seq_lengths = None
    )
    attention = uh._ulysses_attention_wrapper(sdpa_attention_forward, "sdpa", lambda: manager)
    builds = []
    original = uh._whole_sequence_mask

    def counted(*args, **kwargs):
        mask = original(*args, **kwargs)
        builds.append(mask.nbytes)
        return mask

    uh._whole_sequence_mask = counted
    try:
        results = {}
        for rebuild in (True, False):
            builds.clear()
            out, grads, full = _chain(
                rank, world, attention, manager, rebuild, torch.float32, window
            )
            results[rebuild] = (out, grads, len(builds))
            gc.collect()
            cached = getattr(manager, "_window_mask", None)
            assert cached is None or cached[1]() is None, "the shared mask outlived backward"
        # One build per layer before; one build shared by every layer now.
        assert results[True][2] == LAYERS
        assert results[False][2] == 1
        # Bitwise equal to a mask built per layer.
        assert torch.equal(results[True][0], results[False][0])
        for a, b in zip(results[True][1], results[False][1]):
            assert torch.equal(a, b)
        # And close to a float64 single-process oracle.
        ref_out, ref_grads = _oracle(full, window, rank, world)
        torch.testing.assert_close(results[False][0].double(), ref_out, rtol = 1e-4, atol = 1e-5)
        for a, b in zip(results[False][1], ref_grads):
            torch.testing.assert_close(a.double(), b, rtol = 1e-4, atol = 1e-4)
        # No grad (evaluation): nothing is shared, a build per layer as before.
        builds.clear()
        with torch.no_grad():
            _chain_no_grad(rank, world, attention, window)
        assert len(builds) == LAYERS
    finally:
        uh._whole_sequence_mask = original


def _chain_no_grad(rank, world, attention, window):
    module = _Attention(window)
    hidden = torch.randn(1, HEADS, LOCAL, DIM)
    for _ in range(LAYERS):
        k = torch.randn(1, KV_HEADS, LOCAL, DIM)
        out, _ = attention(module, hidden, k, k.clone(), None, dropout = 0.0, scaling = module.scaling)
        hidden = out.transpose(1, 2)


def _entry(rank, world, init_file, window):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method = f"file://{init_file}", rank = rank, world_size = world)
    try:
        _worker(rank, world, window)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("window", [WINDOW, LOCAL * 2 - 1])
def test_ulysses_cpu_sdpa_layers_share_one_window_mask(window):
    if "fork" not in mp.get_all_start_methods():
        pytest.skip("needs the fork start method")
    with tempfile.TemporaryDirectory() as d:
        mp.start_processes(
            _entry,
            args = (2, os.path.join(d, "init"), window),
            nprocs = 2,
            join = True,
            start_method = "fork",
        )
