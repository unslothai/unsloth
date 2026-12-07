# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Streamed HunyuanVideo-1.5 pairs CFG per block: each branch keeps its own trimmed prompt, so attention stays
mask-free and the guided render equals two serial calls bit for bit. CPU only."""

from __future__ import annotations

import types

import pytest
import torch

from core.inference import diffusion_attention as da
from core.inference import diffusion_cfg_batch as cb
from core.inference import diffusion_cfg_pair as cp

diffusers = pytest.importorskip("diffusers")
_CLS = getattr(diffusers, "HunyuanVideo15Transformer3DModel", None)
pytestmark = pytest.mark.skipif(
    _CLS is None, reason = "diffusers has no HunyuanVideo15Transformer3DModel"
)
from diffusers.hooks import apply_group_offloading  # noqa: E402
from diffusers.models import attention_dispatch  # noqa: E402

_TEXT, _BYT5, _IMAGE, _LEN = 32, 24, 16, 10


class _Pipe:
    def __init__(self, transformer):
        self.transformer = transformer


def _tiny(
    layers = 3,
    offload = True,
    trim = True,
):
    torch.manual_seed(0)
    m = _CLS(
        in_channels = 4,
        out_channels = 4,
        num_attention_heads = 2,
        attention_head_dim = 16,
        num_layers = layers,
        num_refiner_layers = 1,
        text_embed_dim = _TEXT,
        text_embed_2_dim = _BYT5,
        image_embed_dim = _IMAGE,
        rope_axes_dim = (4, 6, 6),
    ).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn_like(p) * 0.2)
    if trim:
        fam = types.SimpleNamespace(transformer_class = "HunyuanVideo15Transformer3DModel")
        assert da.install_hunyuan_attention_trim(_Pipe(m), fam)
    if offload:
        apply_group_offloading(
            m, onload_device = torch.device("cpu"), offload_type = "block_level", num_blocks_per_group = 1
        )
    return m


def _prompts(seed = 3):
    """Both prompts padded to one tokenizer length (the pipeline's fixed length); 7 vs 3 valid tokens."""
    g = torch.Generator().manual_seed(seed)
    pos = torch.randn(1, _LEN, _TEXT, generator = g)
    neg = torch.randn(1, _LEN, _TEXT, generator = g)
    pm = torch.tensor([[1] * 7 + [0] * 3])
    nm = torch.tensor([[1] * 3 + [0] * 7])
    byt5 = torch.randn(1, 5, _BYT5, generator = g)
    bm = torch.zeros(1, 5, dtype = torch.long)
    return (pos, pm), (neg, nm), (byt5, bm)


def _loop(
    model,
    steps = 5,
    guided = True,
):
    """The HunyuanVideo15Pipeline denoise loop: one call per guider batch, keyword arguments only."""
    (pos, pm), (neg, nm), (byt5, bm) = _prompts()
    g = torch.Generator().manual_seed(5)
    latents = torch.randn(1, 4, 2, 4, 4, generator = g)
    image = torch.zeros(1, 3, _IMAGE)
    outs = []
    branches = [(pos, pm)] + ([(neg, nm)] if guided else [])
    with torch.no_grad():
        for i in range(steps):
            timestep = torch.tensor([900.0 - 100 * i]).expand(1)
            preds = []
            for emb, mask in branches:
                preds.append(
                    model(
                        hidden_states = latents,
                        image_embeds = image,
                        timestep = timestep,
                        attention_kwargs = None,
                        return_dict = False,
                        encoder_hidden_states = emb,
                        encoder_attention_mask = mask,
                        encoder_hidden_states_2 = byt5,
                        encoder_attention_mask_2 = bm,
                    )[0]
                )
            pred = preds[0] if not guided else preds[1] + 6.0 * (preds[0] - preds[1])
            latents = latents - 0.1 * pred
            outs.append(pred)
    return latents, outs


def _equal(a, b):
    return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))


def _block_calls(model):
    counts = [0] * len(model.transformer_blocks)
    for i, b in enumerate(model.transformer_blocks):
        b.register_forward_pre_hook(lambda *_a, _i = i: counts.__setitem__(_i, counts[_i] + 1))
    return counts


@pytest.fixture
def masks_seen(monkeypatch):
    """Every block attention call's mask (None = the mask-free path) and the batch it ran at."""
    seen: list = []
    stock = attention_dispatch.dispatch_attention_fn

    def dispatch(
        query,
        key,
        value,
        attn_mask = None,
        *a,
        **k,
    ):
        seen.append((int(query.shape[0]), attn_mask is None))
        return stock(query, key, value, attn_mask, *a, **k)

    monkeypatch.setattr(attention_dispatch, "dispatch_attention_fn", dispatch)
    from diffusers.models.transformers import transformer_hunyuan_video15 as hv

    monkeypatch.setattr(hv, "dispatch_attention_fn", dispatch)
    return seen


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for env in (cb.CFG_BATCH_ENV, cp.CFG_PAIR_ENV, "UNSLOTH_DIFFUSION_CFG_PAIR_HV15"):
        monkeypatch.delenv(env, raising = False)


def test_streamed_hv15_pairs_bit_identical_to_serial_and_mask_free(masks_seen):
    ref, ref_outs = _loop(_tiny())
    serial_calls = list(masks_seen)
    assert serial_calls and all(
        b == 1 and free for b, free in serial_calls
    ), "serial runs trimmed, mask-free"
    masks_seen.clear()
    model = _tiny()
    pipe = _Pipe(model)
    assert cb.cfg_pair_decline(pipe, offload_policy = "group") is None
    assert cb.install_cfg_batch(pipe, offload_policy = "group") is None
    router = cb.router_for(pipe)
    assert router.paired is not None
    counts = _block_calls(model)
    for _render in range(2):
        got, outs = _loop(model)
        assert torch.equal(got, ref) and _equal(outs, ref_outs)
        cb.end_cfg_batch_render(pipe)
    desc = cb.cfg_batch_status(pipe)
    # step 1 plain (records the template), steps 2-5 paired, per render
    assert desc["paired_steps"] == 8 and desc["hits"] == 8 and desc["batched_steps"] == 0
    # one block call per paired step instead of two
    assert counts == [2 * (2 + 4)] * len(counts)
    # every block attention call ran at B=1 with no mask, in both branches
    assert masks_seen and all(b == 1 and free for b, free in masks_seen)
    assert not da._hunyuan_null_mask_state(model), "the flag never latches past a call"


def test_each_branch_keeps_its_own_null_mask_state(monkeypatch, masks_seen):
    """The negative branch's trim fails (its padding stays, masked); the positive's works. Paired, each block's
    second call must take the negative's masked path, not the positive's null-mask flag."""
    stock_plan = da._trim_plan

    def plan(module, kwargs):
        mask = kwargs.get("encoder_attention_mask")
        if torch.is_tensor(mask) and int(mask.sum()) == 3:
            raise RuntimeError("trim unavailable for this branch")
        return stock_plan(module, kwargs)

    monkeypatch.setattr(da, "_trim_plan", plan)
    ref, ref_outs = _loop(_tiny())
    masks_seen.clear()
    model = _tiny()
    pipe = _Pipe(model)
    assert cb.install_cfg_batch(pipe, offload_policy = "group") is None
    got, outs = _loop(model)
    assert cb.cfg_batch_status(pipe)["paired_steps"] == 4
    assert torch.equal(got, ref) and _equal(outs, ref_outs)
    layers = len(model.transformer_blocks)
    # per step: the positive branch's blocks mask-free, the negative's masked (padded text kept)
    assert (
        sum(free for _b, free in masks_seen)
        == sum(not free for _b, free in masks_seen)
        == 5 * layers
    )


def test_branch_null_mask_reads_trimmed_inputs():
    full = torch.ones(1, 4, dtype = torch.long)
    kw = dict(encoder_hidden_states = torch.randn(1, 4, _TEXT), encoder_attention_mask = full)
    reader = getattr(da, "hunyuan_branch_null_mask")
    assert reader(kw)
    assert reader(dict(kw, image_embeds = torch.zeros(1, 0, _IMAGE)))
    assert reader(dict(kw, image_embeds = torch.ones(1, 3, _IMAGE)))
    assert not reader(dict(kw, image_embeds = torch.zeros(1, 3, _IMAGE)))
    assert not reader(dict(kw, encoder_attention_mask = torch.tensor([[1, 1, 0, 0]])))
    padded_byt5 = dict(
        encoder_hidden_states_2 = torch.randn(1, 2, _BYT5),
        encoder_attention_mask_2 = torch.tensor([[1, 0]]),
    )
    assert not reader(dict(kw, **padded_byt5))
    assert not reader(dict(kw, encoder_hidden_states = torch.randn(1, 0, _TEXT)))
    assert not reader({})


def test_pair_decline_reasons():
    resident = _Pipe(_tiny(offload = False))
    assert cb.cfg_pair_decline(resident, offload_policy = "group") == "the denoiser stays on the card"
    assert (
        cp.pair_decline(resident.transformer)
        == "a block runs without an offload hook to pair below"
    )
    streamed = _tiny()
    assert cp.pair_decline(streamed, streamed.forward) is None
    paired = cp.PairedForward(streamed)
    assert (
        paired.blocks_attr == "transformer_blocks" and paired.carry == (0, 1) and paired.positional
    )


@pytest.mark.parametrize("env", ["UNSLOTH_DIFFUSION_CFG_PAIR", "UNSLOTH_DIFFUSION_CFG_PAIR_HV15"])
def test_kill_switches_leave_hv15_on_the_doubled_batch(monkeypatch, env, masks_seen):
    monkeypatch.setenv(env, "0")
    model = _tiny()
    pipe = _Pipe(model)
    assert cb.cfg_pair_decline(pipe, offload_policy = "group") == f"{env}=0"
    assert cb.install_cfg_batch(pipe, offload_policy = "group") is None
    router = cb.router_for(pipe)
    assert router.paired is None
    ref, _ = _loop(_tiny())
    masks_seen.clear()
    got, _ = _loop(model)
    torch.testing.assert_close(got, ref)
    desc = cb.cfg_batch_status(pipe)
    assert desc["paired_steps"] == 0 and desc["batched_steps"] == 4
    # the doubled call pads the shorter prompt and runs masked attention at B=2
    assert any(b == 2 and not free for b, free in masks_seen)


def test_a_paired_call_with_both_inputs_equals_two_serial_calls():
    model = _tiny()
    (pos, pm), (neg, nm), (byt5, bm) = _prompts()
    common = dict(
        hidden_states = torch.randn(1, 4, 2, 4, 4),
        image_embeds = torch.zeros(1, 0, _IMAGE),
        timestep = torch.tensor([500.0]),
        attention_kwargs = None,
        return_dict = False,
        encoder_hidden_states_2 = byt5[:, :0],
        encoder_attention_mask_2 = bm[:, :0],
    )
    first = dict(common, encoder_hidden_states = pos[:, :7], encoder_attention_mask = pm[:, :7])
    second = dict(common, encoder_hidden_states = neg[:, :3], encoder_attention_mask = nm[:, :3])
    with torch.no_grad():
        a = model(**first)[0]
        b = model(**second)[0]
        counts = _block_calls(model)
        # outer = the module call, as the router's: the trim pre-hook sets the first branch's flag
        mine, other = cp.PairedForward(model).run(
            model, model, cp.root_forward(model, model.forward), ((), first), ((), second)
        )
    assert torch.equal(mine[0], a) and torch.equal(other[0], b)
    assert counts == [1] * len(model.transformer_blocks)


def test_guidance_off_never_pairs_and_stays_exact():
    ref, _ = _loop(_tiny(), guided = False)
    model = _tiny()
    pipe = _Pipe(model)
    cb.install_cfg_batch(pipe, offload_policy = "group")
    got, _ = _loop(model, guided = False)
    assert torch.equal(got, ref)
    assert cb.cfg_batch_status(pipe)["paired_steps"] == 0
