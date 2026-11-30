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
