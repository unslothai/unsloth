# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The small-host streamed encoder's layerwise cast must leave the memory-mapped weights in place.

diffusers' stock hook casts back with ``module.to(storage)``: one host forward (the dead-tail probe, before placement)
swapped every hooked weight it touched for an anonymous copy. On Qwen-Image-2.1's bf16 Qwen3-VL encoder that was the
1187 MiB token embedding + 372 MiB of layer 0 kept for good, and a full float16 table while it ran (Colab T4, 12.7 GB:
anon +2.6 GiB during the probe, then OOM)."""

from __future__ import annotations

import pytest
import torch

import core.inference.diffusion_small_host as sh

pytest.importorskip("diffusers.hooks.layerwise_casting")


class _Enc(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm0 = torch.nn.LayerNorm(64)
        self.embed = torch.nn.Embedding(100, 64, padding_idx = 0)
        self.wi = torch.nn.Linear(64, 128)
        self.wo = torch.nn.Linear(128, 64)

    def forward(self, ids):
        return self.norm0(self.wo(torch.relu(self.wi(self.embed(ids)))))


def _pair():
    torch.manual_seed(0)
    enc = _Enc().to(torch.bfloat16)
    # a weight outside float16's range: the stock round trip rewrote it as inf
    with torch.no_grad():
        enc.wi.weight[0, 0] = 1e6
    dense = _Enc()
    dense.load_state_dict({k: v.to(torch.float16) for k, v in enc.state_dict().items()})
    return enc, dense.to(torch.float16)


def _stored(enc):
    return {
        n: (p.data_ptr(), p.dtype, p.detach().clone())
        for n, p in enc.named_parameters()
        if p.dtype == torch.bfloat16
    }


def test_host_forward_keeps_the_stored_tensors():
    enc, _dense = _pair()
    sh.prepare_streamed_encoder_(enc, torch.float16)
    before = _stored(enc)
    assert {"embed.weight", "wi.weight", "wi.bias", "wo.weight"} <= set(before)
    ids = torch.randint(0, 100, (2, 7))
    with torch.inference_mode():
        enc(ids)
        enc(ids)
    after = _stored(enc)
    assert after.keys() == before.keys()
    for name, (ptr, dtype, value) in before.items():
        assert after[name][0] == ptr, f"{name} was replaced by a copy"
        assert after[name][1] == dtype
        assert torch.equal(after[name][2], value), f"{name} changed"


def test_output_matches_the_dense_float16_load():
    enc, dense = _pair()
    sh.prepare_streamed_encoder_(enc, torch.float16)
    ids = torch.randint(0, 100, (3, 9))
    ids[0, :2] = 0
    with torch.no_grad():
        want = dense(ids)
        got = enc(ids)
        again = enc(ids)
    assert got.dtype == torch.float16
    assert torch.equal(got, want) or (torch.isnan(got) == torch.isnan(want)).all()
    assert torch.equal(got.nan_to_num(), want.nan_to_num())
    assert torch.equal(again.nan_to_num(), got.nan_to_num())
    assert enc.embed(ids).dtype == torch.float16


def test_embedding_never_casts_the_whole_table():
    enc, _dense = _pair()
    sh.prepare_streamed_encoder_(enc, torch.float16)
    seen = []
    real_to = torch.Tensor.to

    def spy(self, *a, **k):
        if self.shape == enc.embed.weight.shape:
            seen.append(self.shape)
        return real_to(self, *a, **k)

    ids = torch.randint(0, 100, (2, 5))
    torch.Tensor.to = spy
    try:
        with torch.no_grad():
            out = enc.embed(ids)
    finally:
        torch.Tensor.to = real_to
    assert out.dtype == torch.float16 and not seen


def test_hook_still_reports_its_compute_dtype():
    # MOSS-Image / layer-split read ``get_hook("layerwise_casting").compute_dtype``
    from diffusers.hooks import HookRegistry

    enc, _dense = _pair()
    sh.prepare_streamed_encoder_(enc, torch.float16)
    hook = HookRegistry.check_if_exists_or_initialize(enc.wi).get_hook("layerwise_casting")
    assert hook is not None and hook.compute_dtype == torch.float16
    assert hook.storage_dtype == torch.bfloat16


def test_dense_denoiser_keeps_the_stock_hook():
    from diffusers.hooks import HookRegistry
    from diffusers.hooks.layerwise_casting import LayerwiseCastingHook

    enc, _dense = _pair()
    sh.prepare_streamed_encoder_(enc, torch.float16, keep_mapping = False)
    hook = HookRegistry.check_if_exists_or_initialize(enc.wi).get_hook("layerwise_casting")
    assert type(hook) is LayerwiseCastingHook


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.up = torch.nn.Linear(64, 64)

    def forward(self, h):
        return h + self.up(h)


class _Lm(torch.nn.Module):
    """HF-shaped encoder: first float parameter (norm0) converts, embed_tokens + a decoder stack stream."""

    def __init__(self, tie = False):
        super().__init__()
        self.norm0 = torch.nn.LayerNorm(64)
        self.embed_tokens = torch.nn.Embedding(100, 64, padding_idx = 0)
        self.layers = torch.nn.ModuleList([_Layer() for _ in range(3)])
        self.lm_head = torch.nn.Linear(64, 100, bias = False)
        if tie:
            self.lm_head.weight = self.embed_tokens.weight

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, ids):
        h = self.embed_tokens(ids)
        for layer in self.layers:
            h = layer(h)
        return self.norm0(h)


def _lm_pair(tie = False):
    torch.manual_seed(0)
    enc = _Lm(tie).to(torch.bfloat16)
    dense = _Lm(tie)
    dense.load_state_dict({k: v.to(torch.float16) for k, v in enc.state_dict().items()})
    return enc, dense.to(torch.float16)


def test_token_table_leaves_the_parameter_set_and_stays_the_stored_tensor():
    # group offload streams every registered parameter; the table must not be one (1187 MiB per encode)
    enc, _dense = _lm_pair()
    table = enc.embed_tokens.weight
    ptr = table.data_ptr()
    sh.prepare_streamed_encoder_(enc, torch.float16)
    assert all(not n.startswith("embed_tokens") for n, _ in enc.named_parameters())
    assert enc.get_input_embeddings().weight.data_ptr() == ptr
    assert enc.get_input_embeddings().weight.dtype == torch.bfloat16
    with torch.inference_mode():
        enc(torch.randint(0, 100, (2, 7)))
    assert enc.get_input_embeddings().weight.data_ptr() == ptr


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_host_gather_is_bit_identical_to_the_stock_cast(seed):
    enc, dense = _lm_pair()
    sh.prepare_streamed_encoder_(enc, torch.float16)
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 100, (2, 5 + seed), generator = g)
    ids[0, 0] = 0
    with torch.no_grad():
        assert torch.equal(enc.embed_tokens(ids), dense.embed_tokens(ids))
        assert torch.equal(enc(ids), dense(ids))


def test_tied_table_keeps_the_stock_parameter():
    enc, _dense = _lm_pair(tie = True)
    sh.prepare_streamed_encoder_(enc, torch.float16)
    assert any(n.startswith("embed_tokens") for n, _ in enc.named_parameters())


def test_first_decoder_layer_is_host_resident_rest_stays_mapped():
    enc, _dense = _lm_pair()
    ptrs = {n: p.data_ptr() for n, p in enc.named_parameters()}
    sh.prepare_streamed_encoder_(enc, torch.float16)
    after = {n: p.data_ptr() for n, p in enc.named_parameters()}
    assert after["layers.0.up.weight"] != ptrs["layers.0.up.weight"]  # own host copy, read once
    assert enc.layers[0].up.weight.dtype == torch.bfloat16
    for n in ("layers.1.up.weight", "layers.2.up.weight", "lm_head.weight"):
        assert after[n] == ptrs[n]


def test_denoiser_keeps_every_parameter():
    enc, _dense = _lm_pair()
    names = {n for n, _ in enc.named_parameters()}
    sh.prepare_streamed_encoder_(enc, torch.float16, keep_mapping = False)
    assert {n for n, _ in enc.named_parameters()} == names


def test_leaf_group_offload_never_holds_the_table():
    from diffusers.hooks import apply_group_offloading

    from core.inference.diffusion_memory import _offload_groups

    enc, _dense = _lm_pair()
    table = enc.embed_tokens.weight
    sh.prepare_streamed_encoder_(enc, torch.float16)
    apply_group_offloading(
        enc,
        onload_device = torch.device("cpu"),
        offload_device = torch.device("cpu"),
        offload_type = "leaf_level",
    )
    held = []
    for g in _offload_groups(enc):
        held += list(getattr(g, "parameters", None) or [])
        for m in getattr(g, "modules", None) or []:
            held += list(m.parameters())
    assert held and all(t is not table and t.data_ptr() != table.data_ptr() for t in held)
    ids = torch.randint(0, 100, (2, 5))
    with torch.no_grad():
        assert enc(ids).dtype == torch.float16
