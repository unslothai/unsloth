# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""FLUX.2 klein text encoders (Qwen3ForCausalLM): the token table is the first float parameter, so ``module.dtype``
used to pin it as an up-front float16 copy (1187 MiB on klein 9B). An untied table now takes the host gather."""

from __future__ import annotations

import pytest
import torch

import core.inference.diffusion_small_host as sh

pytest.importorskip("diffusers.hooks.layerwise_casting")
transformers = pytest.importorskip("transformers")


def _qwen3(tie: bool):
    cfg = transformers.Qwen3Config(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 96,
        num_hidden_layers = 3,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        max_position_embeddings = 64,
        tie_word_embeddings = tie,
    )
    torch.manual_seed(0)
    model = transformers.Qwen3ForCausalLM(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.2)
    return model.to(torch.bfloat16)


def _pair(tie: bool):
    enc = _qwen3(tie)
    dense = _qwen3(tie)
    dense.load_state_dict(enc.state_dict())
    return enc, dense.to(torch.float16)


def _encode(model, ids):
    # what Flux2KleinPipeline._get_qwen3_prompt_embeds reads
    with torch.no_grad():
        out = model(input_ids = ids, attention_mask = torch.ones_like(ids), output_hidden_states = True)
    dtype = model.dtype
    return torch.stack([out.hidden_states[k] for k in (1, 2, 3)], dim = 1).to(dtype = dtype)


def test_untied_table_is_gathered_on_the_host():
    enc, _dense = _pair(tie = False)
    table = enc.model.embed_tokens.weight
    ptr = table.data_ptr()
    sh.prepare_streamed_encoder_(enc, torch.float16)
    emb = enc.get_input_embeddings()
    assert emb.__dict__.get(sh.HOST_TABLE_ATTR) is True
    assert all(p is not table for p in enc.parameters())
    assert emb.weight.data_ptr() == ptr and emb.weight.dtype == torch.bfloat16
    assert enc.dtype == torch.float16


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_untied_prompt_embeds_are_bit_identical_to_the_stock_cast(seed):
    enc, dense = _pair(tie = False)
    sh.prepare_streamed_encoder_(enc, torch.float16)
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 128, (2, 6 + seed), generator = g)
    got, want = _encode(enc, ids), _encode(dense, ids)
    assert got.dtype == want.dtype == torch.float16
    assert torch.equal(got, want)
    assert torch.equal(enc.get_input_embeddings()(ids), dense.get_input_embeddings()(ids))


def test_first_layer_and_lm_head_still_handled():
    enc, _dense = _pair(tie = False)
    head_ptr = enc.lm_head.weight.data_ptr()
    sh.prepare_streamed_encoder_(enc, torch.float16)
    layer0 = enc.model.layers[0]
    # the new first owner converts like the table did; the rest of layer 0 keeps its host copy in storage dtype
    assert layer0.self_attn.q_proj.weight.dtype == torch.float16
    assert layer0.self_attn.k_proj.weight.dtype == torch.bfloat16
    assert getattr(layer0.self_attn.k_proj, "_unsloth_mmap_streamed", False)
    assert enc.lm_head.weight.data_ptr() == head_ptr


def test_tied_table_keeps_the_stock_path():
    enc, dense = _pair(tie = True)
    sh.prepare_streamed_encoder_(enc, torch.float16)
    emb = enc.get_input_embeddings()
    assert sh.HOST_TABLE_ATTR not in emb.__dict__
    assert "weight" in emb._parameters and emb.weight.dtype == torch.float16
    assert not getattr(emb, "_unsloth_mmap_streamed", False)
    ids = torch.randint(0, 128, (2, 7))
    assert torch.equal(_encode(enc, ids), _encode(dense, ids))


def test_dense_denoiser_route_keeps_the_table_parameter():
    enc, _dense = _pair(tie = False)
    sh.prepare_streamed_encoder_(enc, torch.float16, keep_mapping = False)
    emb = enc.get_input_embeddings()
    assert "weight" in emb._parameters and emb.weight.dtype == torch.float16


def test_kept_fp32_first_param_keeps_the_table_as_first_owner():
    enc, _dense = _pair(tie = False)
    enc._keep_in_fp32_modules = ["layers.0.self_attn.q_proj"]
    sh.prepare_streamed_encoder_(enc, torch.float16)
    emb = enc.get_input_embeddings()
    assert sh.HOST_TABLE_ATTR not in emb.__dict__
    assert enc.dtype == torch.float16


def test_leaf_group_offload_with_gathered_table():
    from diffusers.hooks import apply_group_offloading

    enc, dense = _pair(tie = False)
    sh.prepare_streamed_encoder_(enc, torch.float16)
    apply_group_offloading(
        enc,
        onload_device = torch.device("cpu"),
        offload_device = torch.device("cpu"),
        offload_type = "leaf_level",
    )
    ids = torch.randint(0, 128, (2, 5))
    assert torch.equal(_encode(enc, ids), _encode(dense, ids))
