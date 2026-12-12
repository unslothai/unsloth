# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

# Ulysses hybrid mixers: the input exchange packs straight into wire order, and with packing unsloth_zoo's
# marked (strided seq_idx) conv reads the q | k | v prefix of the receive buffer in place.

import os
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import unsloth  # noqa: F401
from unsloth.utils import ulysses_hybrid as uh

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen3NextConfig"):
    pytest.skip(
        reason = "this transformers has no Qwen3-Next GatedDeltaNet to build the mixer from",
        allow_module_level = True,
    )
from transformers.models.qwen3_next import modeling_qwen3_next as mq

MARK = "_unsloth_triton_causal_conv1d"


def _conv_reference(
    x,
    weight,
    bias = None,
    activation = None,
    seq_idx = None,
):
    # Taps never cross a seq_idx boundary; reads x through its strides like the Triton kernel.
    width, total = weight.shape[-1], x.shape[-1]
    xp = torch.nn.functional.pad(x.float(), (width - 1, 0))
    sp = torch.nn.functional.pad(seq_idx.long(), (width - 1, 0), value = -1)
    out = torch.zeros_like(xp[:, :, :total])
    for j in range(width):
        same = (sp[:, j : j + total] == sp[:, width - 1 :]).unsqueeze(1)
        out = out + xp[:, :, j : j + total] * weight[:, j].float().view(1, -1, 1) * same
    if bias is not None:
        out = out + bias.float().view(1, -1, 1)
    return torch.nn.functional.silu(out).to(x.dtype)


def _conv(seen, marked):
    def causal_conv1d_fn(
        x,
        weight,
        bias = None,
        activation = None,
        seq_idx = None,
    ):
        seen.append(x.transpose(1, 2).is_contiguous())
        return _conv_reference(x, weight, bias, activation, seq_idx)

    if marked:
        setattr(causal_conv1d_fn, MARK, True)
    return causal_conv1d_fn


def _scan(
    q,
    k,
    v,
    g,
    beta,
    initial_state = None,
    output_final_state = False,
    use_qk_l2norm_in_kernel = False,
    cu_seqlens = None,
):
    outs = []
    bounds = cu_seqlens.tolist()
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        out, _ = mq.torch_chunk_gated_delta_rule(
            q[:, lo:hi],
            k[:, lo:hi],
            v[:, lo:hi],
            g = g[:, lo:hi],
            beta = beta[:, lo:hi],
            initial_state = None,
            output_final_state = False,
            use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel,
        )
        outs.append(out)
    return torch.cat(outs, dim = 1), None


def _module(dtype):
    torch.manual_seed(0)
    config = transformers.Qwen3NextConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 1,
        layer_types = ["linear_attention"],
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        linear_num_key_heads = 2,
        linear_num_value_heads = 4,
        linear_key_head_dim = 8,
        linear_value_head_dim = 8,
        linear_conv_kernel_dim = 4,
        num_experts = 2,
        num_experts_per_tok = 1,
        moe_intermediate_size = 16,
        shared_expert_intermediate_size = 16,
    )
    return mq.Qwen3NextGatedDeltaNet(config, layer_idx = 0).to(dtype)


def _run(rank, world, marked, dtype):
    module = _module(dtype)
    seen = []
    module._unsloth_varlen_orig_conv = _conv(seen, marked)
    module._unsloth_varlen_orig_scan = _scan
    local = 12
    torch.manual_seed(1)
    full = torch.randn(1, local * world, 32, dtype = dtype)
    hidden = full[:, rank * local : (rank + 1) * local].clone().requires_grad_()
    # Documents cross the rank cut and the conv window.
    lengths = torch.tensor([5, 2, local * world - 7], dtype = torch.int32)
    out = uh.ulysses_gated_delta_forward(
        module, hidden, group = dist.group.WORLD, packed_seq_lengths = lengths
    )
    out.backward(
        torch.randn(out.shape, generator = torch.Generator().manual_seed(2 + rank), dtype = dtype)
    )
    grads = [hidden.grad] + [p.grad for p in module.parameters()]
    return out.detach(), grads, seen


def _worker(rank, world, dtype):
    out_view, grads_view, seen_view = _run(rank, world, True, dtype)
    out_copy, grads_copy, seen_copy = _run(rank, world, False, dtype)
    # The marked kernel read the receive buffer in place; an unmarked one got dense rows.
    assert seen_view == [False], seen_view
    assert seen_copy == [True], seen_copy
    assert torch.equal(out_view, out_copy)
    for a, b in zip(grads_view, grads_copy):
        assert (a is None) == (b is None)
        if a is not None:
            assert torch.equal(a, b)


def _entry(rank, world, init_file, dtype):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method = f"file://{init_file}", rank = rank, world_size = world)
    try:
        _worker(rank, world, dtype)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_packed_gdn_conv_reads_the_receive_buffer_in_place(dtype):
    if "fork" not in mp.get_all_start_methods():
        pytest.skip(reason = "the Gloo workers are started with fork, which this platform lacks")
    with tempfile.TemporaryDirectory() as d:
        mp.start_processes(
            _entry,
            args = (2, os.path.join(d, "init"), dtype),
            nprocs = 2,
            join = True,
            start_method = "fork",
        )


# Mixer input exchange: packed straight into wire order, bit identical to the generic all-to-all.


def _exchange_worker(rank, world, dtype):
    from unsloth.utils.ulysses import _AllToAll
    for bsz in (1, 2):
        torch.manual_seed(10 + rank + bsz)
        local, widths = 6, (8, 8, 12, 2, 2)
        sources = [torch.randn(bsz, local, w * world, dtype = dtype) for w in widths]
        grads = torch.randn(bsz, local * world, sum(widths), dtype = dtype)
        results = []
        for new in (True, False):
            leaves = [s.clone().requires_grad_() for s in sources]
            pieces = [x.reshape(bsz, local, world, -1) for x in leaves]
            if new:
                mixed = uh._exchange_mixer_inputs(pieces, dist.group.WORLD)
            else:
                mixed = _AllToAll.apply(torch.cat(pieces, dim = -1), 2, 1, dist.group.WORLD).squeeze(
                    2
                )
            if new and bsz == 1:
                # The received buffer itself, not a reordered copy.
                assert mixed._base is not None
            mixed.backward(grads)
            results.append([mixed.detach()] + [x.grad for x in leaves])
        for a, b in zip(*results):
            assert torch.equal(a, b)


def _exchange_entry(rank, world, init_file, dtype):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method = f"file://{init_file}", rank = rank, world_size = world)
    try:
        _exchange_worker(rank, world, dtype)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("world", [2, 3])
def test_mixer_input_exchange_matches_the_generic_all_to_all(world, dtype):
    if "fork" not in mp.get_all_start_methods():
        pytest.skip(reason = "the Gloo workers are started with fork, which this platform lacks")
    with tempfile.TemporaryDirectory() as d:
        mp.start_processes(
            _exchange_entry,
            args = (world, os.path.join(d, "init"), dtype),
            nprocs = world,
            join = True,
            start_method = "fork",
        )
