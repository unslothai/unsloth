# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""DeepSeek-V3.2 Ulysses forward: the local query / key / value are dropped once exchanged, so they are not
alive while attention runs (the all-to-all saves nothing for backward). CPU gloo ranks."""

import os
import tempfile
import weakref

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import unsloth  # noqa: F401
from unsloth.utils import ulysses_deepseek as ud

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "DeepseekV32Config"):
    pytest.skip(
        reason = "installed transformers has no DeepSeek V3.2 model to run the forward on",
        allow_module_level = True,
    )


def _entry(rank, world, init_file, queue):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method = f"file://{init_file}", rank = rank, world_size = world)
    try:
        _worker(rank, world)
        queue.put((rank, "ok"))
    except BaseException:  # pragma: no cover - reported to the parent
        import traceback
        queue.put((rank, traceback.format_exc()))
    finally:
        dist.destroy_process_group()


def _worker(rank, world):
    from transformers.models.deepseek_v32 import modeling_deepseek_v32 as modeling

    config = transformers.DeepseekV32Config(
        vocab_size = 32,
        hidden_size = 64,
        intermediate_size = 96,
        moe_intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 4,
        num_key_value_heads = 4,
        kv_lora_rank = 16,
        q_lora_rank = 24,
        qk_rope_head_dim = 8,
        v_head_dim = 16,
        qk_nope_head_dim = 16,
        first_k_dense_replace = 1,
        index_topk = 6,
        index_head_dim = 16,
        index_n_heads = 8,
    )
    torch.manual_seed(0)
    model = modeling.DeepseekV32Model(config).double()
    attn = model.layers[0].self_attn.train()
    seq, local = 12, 12 // world
    hidden = torch.randn(2, seq, config.hidden_size, dtype = torch.float64)
    hidden = hidden[:, rank * local : (rank + 1) * local].clone().requires_grad_(True)
    positions = torch.arange(rank * local, (rank + 1) * local)[None]
    embeddings = model.rotary_emb(hidden, positions)

    sent, alive_at_attention = [], []
    exchange, attention = ud._AllToAll.apply, ud._sparse_mla_attention

    def recording_exchange(x, *args):
        sent.append(weakref.ref(x))
        return exchange(x, *args)

    def checking_attention(*args, **kwargs):
        alive_at_attention.extend(ref() is not None for ref in sent)
        return attention(*args, **kwargs)

    ud._AllToAll.apply, ud._sparse_mla_attention = recording_exchange, checking_attention
    try:
        out, _ = ud.ulysses_deepseek_v32_forward(
            attn, hidden, position_embeddings = embeddings, group = dist.group.WORLD
        )
    finally:
        ud._AllToAll.apply, ud._sparse_mla_attention = exchange, attention
    out.sum().backward()
    # Backward still reaches the query, key / value and output projections (the indexer runs without grad).
    assert hidden.grad is not None
    for proj in (attn.q_b_proj, attn.kv_b_proj, attn.o_proj):
        assert proj.weight.grad is not None
    # Q, K and V went through the exchange before attention; none of the local tensors outlives it.
    assert len(alive_at_attention) == 3, alive_at_attention
    assert alive_at_attention == [False, False, False], alive_at_attention


def test_local_qkv_released_before_attention():
    if "fork" not in mp.get_all_start_methods():
        pytest.skip(reason = "the gloo ranks are started with the fork start method")
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "init")
        procs = [ctx.Process(target = _entry, args = (r, 2, init_file, queue)) for r in range(2)]
        for p in procs:
            p.start()
        results = dict(queue.get(timeout = 300) for _ in procs)
        for p in procs:
            p.join(30)
    assert results == {0: "ok", 1: "ok"}, results
